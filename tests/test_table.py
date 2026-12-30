import datetime
import enum
import errno
import functools
import io
import json
import math
import operator
import os
import platform
import random
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict, cast

import av
import numpy as np
import pandas as pd
import PIL.Image
import pydantic
import pytest

import pixeltable as pxt
import pixeltable.functions as pxtf
from pixeltable.catalog import RowCountStats
from pixeltable.env import Env
from pixeltable.exprs import ColumnRef
from pixeltable.func import Batch
from pixeltable.functions.video import legacy_frame_iterator
from pixeltable.runtime import get_runtime
from pixeltable.utils.fault_injection import FaultLocation
from pixeltable.utils.filecache import FileCache

from .conftest import SampleFileServer
from .fault_injection import ExceptionFault
from .utils import (
    TESTS_DIR,
    DatabaseRoot,
    DummyIterator,
    DummyIterator2,
    ReloadTester,
    assert_resultset_eq,
    assert_table_metadata_eq,
    check_media_store_count,
    check_temp_store_count,
    create_table_data,
    create_test_tbl,
    get_audio_files,
    get_documents,
    get_image_files,
    get_multimedia_commons_video_uris,
    get_temp_store_count,
    get_video_files,
    make_tbl,
    no_local_db_env,
    pxt_raises,
    read_data_file,
    reload_catalog,
    rerun_on_network_error,
    run_in_new_process,
    sigint_at_pos,
    skip_test_if_not_installed,
    stock_price,
    validate_repr,
    validate_update_status,
)

test_unstored_table_base_val: int = 0


@pxt.udf(batch_size=20)
def add_unstored_table_base_val(vals: Batch[int]) -> Batch[int]:
    results = []
    for val in vals:
        results.append(val + test_unstored_table_base_val)
    return results


@pxt.udf
def square(x: int) -> int:
    return x * x


@pxt.udf
def random_value(s: str) -> float:
    return random.random()


@pxt.udf
def refuse_x(s: str) -> str:
    if s == 'x':
        raise ValueError("refuse_x(): 'x'")
    return s


@pxt.udf
def copy_clip(video: pxt.Video, out_dir: str) -> pxt.Video:
    clip_path = Path(out_dir) / f'{uuid.uuid4()}.mp4'
    shutil.copy(video, clip_path)
    return str(clip_path)


@pxt.udf
def fill_3x4(x: int) -> pxt.Array[(3, 4), pxt.Int]:
    return np.full((3, 4), x)


@pxt.udf
def raises_when_evaluated(x: str) -> str:
    raise AssertionError()


@pxt.udf
def reciprocal(n: int) -> float:
    return 1.0 / n


@pxt.udf
def halve(x: float) -> float:
    return x / 2


@pxt.udf
def os_path_size(path: str) -> int:
    return os.path.getsize(path)


@pxt.udf
def video_size(video: pxt.Video) -> int:
    return os.path.getsize(video)


@pxt.udf
def document_size(doc: pxt.Document) -> int:
    return os.path.getsize(doc)


@pxt.udf
def embed_or_raise(text: str) -> pxt.Array[(4,), np.float32]:
    if text == 'bad':
        raise ValueError('cannot embed')
    return np.ones(4, dtype=np.float32)


@pxt.udf
def provider_fails(x: int) -> int:
    raise pxt.ExternalServiceError(
        pxt.ErrorCode.PROVIDER_ERROR, provider='gemini', status_code=500, provider_error_code='X', retry_after=3
    )


@pxt.udf
def echo_fails(text: str) -> str:
    raise RuntimeError(f'cannot process {text}')


@pxt.udf
def prompt_fails(text: str, prompt: str) -> str:
    raise RuntimeError('cannot process')


class TestTable:
    # exc for a % 10 == 0
    @staticmethod
    @pxt.udf
    def f1(a: int) -> float:
        return a / (a % 10)

    # exception for a == None; this should not get triggered
    @staticmethod
    @pxt.udf
    def f2(a: float) -> float:
        return a + 1

    @staticmethod
    @pxt.expr_udf
    def add1(a: int) -> int:
        return a + 1

    @staticmethod
    @pxt.udf
    def function_with_error(a: int, b: int) -> int:
        if a == b:
            raise KeyboardInterrupt
        return a + 1

    @pxt.uda(requires_order_by=True, allows_window=True)
    class window_fn(pxt.Aggregator):
        def __init__(self) -> None:
            pass

        def update(self, i: int) -> None:
            pass

        def value(self) -> int:
            return 1

    def test_create(self, db_root: DatabaseRoot, reload_tester: ReloadTester, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        pxt.create_dir(p('dir1'))
        schema: dict[str, Any] = {
            'c1': pxt.String | None,
            'c2': pxt.Int | None,
            'c3': pxt.Float | None,
            'c4': pxt.Timestamp | None,
        }
        tbl = pxt.create_table(p('test'), schema, _is_data_versioned=is_data_versioned)
        _ = pxt.create_table(p('dir1/test'), schema, _is_data_versioned=is_data_versioned)

        with pxt_raises(pxt.ErrorCode.INVALID_PATH, match=r'Invalid path: .*1test'):
            pxt.create_table(p('1test'), schema)
        with pxt_raises(pxt.ErrorCode.INVALID_PATH, match=r'Invalid path: .*bad name'):
            pxt.create_table(p('bad name'), {'c1': pxt.String | None})
        with pxt_raises(pxt.ErrorCode.INVALID_PATH, match=r'Versioned path not allowed here: .*test:120'):
            pxt.create_table(p('test:120'), schema)
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing table', guide='tables'):
            pxt.create_table(p('test'), schema)
        with pxt_raises(pxt.ErrorCode.DIRECTORY_NOT_FOUND, match='does not exist'):
            pxt.create_table(p('dir2/test2'), schema)

        _ = pxt.list_tables(p(''))
        _ = pxt.list_tables(p('dir1'))

        with pxt_raises(pxt.ErrorCode.INVALID_PATH, match=r'Invalid path: .*1dir'):
            pxt.list_tables(p('1dir'))
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            pxt.list_tables(p('dir2'))

        # test loading with new client
        _ = tbl.select().collect()
        _ = reload_tester.run_query(tbl.select())
        reload_tester.run_reload_test()

        tbl = pxt.get_table(p('test'))
        tbl.add_column(c5=pxt.Int | None)
        tbl.drop_column('c1')
        tbl.rename_column('c2', 'c17')

        pxt.move(p('test'), p('test2'))

        pxt.drop_table(p('test2'))
        pxt.drop_table(p('dir1/test'))

        # test create with hyphens
        pxt.create_dir(p('hyphenated-dir'))
        _ = pxt.create_table(p('hyphenated-dir/hyphenated-table'), schema)

        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match=r"Path '.*test' does not exist"):
            pxt.drop_table(p('test'))
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match=r"Path '.*dir1/test2' does not exist"):
            pxt.drop_table(p('dir1/test2'))
        with pxt_raises(pxt.ErrorCode.INVALID_PATH, match=r'Invalid path: .*\.test2'):
            pxt.drop_table(p('.test2'))
        with pxt_raises(pxt.ErrorCode.INVALID_PATH, match=r'Versioned path not allowed here: .*test2:120'):
            pxt.drop_table(p('test2:120'))

        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match="'add_column' is a reserved name in Pixeltable"):
            pxt.create_table(p('test'), {'add_column': pxt.Int | None})

        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match="'insert' is a reserved name in Pixeltable"):
            pxt.create_table(p('test'), {'insert': pxt.Int | None})

    def test_create_if_exists(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        """Test the if_exists parameter of create_table API"""
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {
            'c1': pxt.String | None,
            'c2': pxt.Int | None,
            'c3': pxt.Float | None,
            'c4': pxt.Timestamp | None,
        }
        tbl = pxt.create_table(p('test'), schema)
        tbl.insert(create_table_data(tbl, num_rows=5))
        id_before = tbl._id
        res_before = tbl.select().order_by(tbl.c2).collect()
        assert len(res_before) == 5

        # invalid if_exists value is rejected
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=r"if_exists must be one of: \['error', 'ignore', 'replace', 'replace_force'\]",
        ):
            pxt.create_table(p('test'), schema, if_exists='invalid')  # type: ignore[arg-type]

        # scenario 1: a table already exists at the path
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing'):
            pxt.create_table(p('test'), schema)
        assert len(tbl.select().collect()) == 5
        # if_exists='ignore' should return the existing table
        tbl2 = pxt.create_table(p('test'), schema, if_exists='ignore')
        assert tbl2 == tbl
        assert tbl2._id == id_before
        res_after = tbl2.select().order_by(tbl2.c2).collect()
        assert_resultset_eq(res_before, res_after)
        # if_exists='replace' should drop the existing table
        tbl3 = pxt.create_table(p('test'), schema, if_exists='replace')
        assert tbl3 != tbl
        assert tbl3._id != id_before
        res_after = tbl3.select().collect()
        assert len(res_after) == 0
        id_before = tbl3._id

        # sanity check persistence
        _ = reload_tester.run_query(tbl3.select().order_by(tbl3.c2))
        reload_tester.run_reload_test()

        tbl = pxt.get_table(p('test'))
        assert tbl._id == id_before

        tbl.insert(create_table_data(tbl, num_rows=3))
        assert len(tbl.select().collect()) == 3
        view = pxt.create_view(p('test_view'), tbl)
        assert len(view.select().collect()) == 3

        # scenario 2: a table exists at the path, but has dependency
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing'):
            pxt.create_table(p('test'), schema)
        assert len(tbl.select().collect()) == 3
        # if_exists='ignore' should return the existing table
        tbl2 = pxt.create_table(p('test'), schema, if_exists='ignore')
        assert tbl2 == tbl
        assert tbl2._id == id_before
        assert len(tbl2.select().collect()) == 3
        # if_exists='replace' cannot drop a table with a dependent view.
        # it should raise an error and recommend using 'replace_force'
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match='already exists'):
            pxt.create_table(p('test'), schema, if_exists='replace')
        # if_exists='replace_force' should drop the existing table
        # and its dependent view.
        tbl = pxt.create_table(p('test'), schema, if_exists='replace_force')
        assert tbl._id != id_before
        id_before = tbl._id
        assert len(tbl.select().collect()) == 0
        assert p('test_view') not in pxt.list_tables(p(''))

        tbl.insert(create_table_data(tbl, num_rows=1))

        pxt.create_dir(p('dir1'))
        # scenario 3: path exists but is not a table
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing directory'):
            _ = pxt.create_table(p('dir1'), schema)
        assert len(tbl.select().collect()) == 1
        for ie in ('ignore', 'replace', 'replace_force'):
            with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='already exists'):
                pxt.create_table(p('dir1'), schema, if_exists=ie)
            assert len(tbl.select().collect()) == 1, f'with if_exists={ie}'
            assert p('dir1') in pxt.list_dirs(p('')), f'with if_exists={ie}'

        # sanity check persistence
        _ = reload_tester.run_query(tbl.select())
        reload_tester.run_reload_test()

        tbl = pxt.get_table(p('test'))
        assert tbl._id == id_before

    def test_move(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pxt.create_table(p('tbl1'), {'c1': pxt.Int | None})
        assert pxt.list_tables(p('')) == [p('tbl1')]
        pxt.move(p('tbl1'), p('tbl2'))
        assert pxt.list_tables(p('')) == [p('tbl2')]
        pxt.create_table(p('tbl3'), {'c1': pxt.Int | None})
        assert sorted(pxt.list_tables(p(''))) == sorted([p('tbl2'), p('tbl3')])

        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match=r"Path '.*tbl3' already exists."):
            pxt.move(p('tbl2'), p('tbl3'))
        assert sorted(pxt.list_tables(p(''))) == sorted([p('tbl2'), p('tbl3')])

        pxt.move(p('tbl2'), p('tbl3'), if_exists='ignore')
        assert sorted(pxt.list_tables(p(''))) == sorted([p('tbl2'), p('tbl3')])

        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match=r"Path '.*tbl1' does not exist."):
            pxt.move(p('tbl1'), p('tbl4'))
        assert sorted(pxt.list_tables(p(''))) == sorted([p('tbl2'), p('tbl3')])

        pxt.move(p('tbl1'), p('tbl4'), if_not_exists='ignore')
        assert sorted(pxt.list_tables(p(''))) == sorted([p('tbl2'), p('tbl3')])

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'move\(\): source and destination cannot be identical'
        ):
            pxt.move(p('tbl1'), p('tbl1'))

    def test_columns(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {
            'c1': pxt.String | None,
            'c2': pxt.Int | None,
            'c3': pxt.Float | None,
            'c4': pxt.Timestamp | None,
        }
        t = pxt.create_table(p('test'), schema, _is_data_versioned=is_data_versioned)
        assert t.columns() == ['c1', 'c2', 'c3', 'c4']

    def test_table_metadata(self, db_root: DatabaseRoot, local_embed: pxt.Function) -> None:
        p = db_root.make_catalog_path
        pxt.create_dir(p('dir'))
        pxt.create_dir(p('dir/subdir'))
        for rel_tbl_path, media_val in (('test', 'on_read'), ('dir/test', 'on_write'), ('dir/subdir/test', 'on_read')):
            tbl_path = p(rel_tbl_path)
            tbl = pxt.create_table(
                tbl_path,
                {'col': pxt.String | None},
                media_validation=media_val,  # type: ignore[arg-type]
                has_default_idxs=True,
            )
            view_path = f'{tbl_path}_view'
            view = pxt.create_view(view_path, tbl, media_validation=media_val)  # type: ignore[arg-type]
            view.add_embedding_index('col', embedding=local_embed)
            puresnap_path = f'{tbl_path}_puresnap'
            puresnap = pxt.create_snapshot(puresnap_path, tbl, media_validation=media_val)  # type: ignore[arg-type]
            snap_path = f'{tbl_path}_snap'
            snap = pxt.create_snapshot(
                snap_path,
                tbl,
                media_validation=media_val,  # type: ignore[arg-type]
                additional_columns={'col2': tbl.col + 'x'},
            )
            assert_table_metadata_eq(
                {
                    'base': None,
                    'columns': {
                        'col': {
                            'computed_with': None,
                            'defined_in': 'test',
                            'is_primary_key': False,
                            'is_stored': True,
                            'is_computed': False,
                            'is_iterator_col': False,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': None,
                            'depends_on': None,
                            'custom_metadata': None,
                            'comment': None,
                            'name': 'col',
                            'type_': 'String | None',
                            'version_added': 0,
                        }
                    },
                    'comment': None,
                    'indexes': {
                        'idx0': {'name': 'idx0', 'columns': ['col'], 'index_type': 'btree', 'parameters': None}
                    },
                    'is_view': False,
                    'is_snapshot': False,
                    'is_data_versioned': True,
                    'has_default_idxs': True,
                    'kind': 'table',
                    'view_filter': None,
                    'view_sample': None,
                    'iterator_call': None,
                    'name': 'test',
                    'media_validation': media_val,
                    'path': tbl_path,
                    'primary_key': None,
                    'schema_version': 0,
                    'custom_metadata': None,
                    'version': 0,
                },
                tbl.get_metadata(),
            )

            assert_table_metadata_eq(
                {
                    'base': tbl_path,
                    'columns': {
                        'col': {
                            'computed_with': None,
                            'defined_in': 'test',
                            'is_primary_key': False,
                            'is_stored': True,
                            'is_computed': False,
                            'is_iterator_col': False,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': None,
                            'depends_on': None,
                            'custom_metadata': None,
                            'comment': None,
                            'name': 'col',
                            'type_': 'String | None',
                            'version_added': 0,
                        }
                    },
                    'comment': None,
                    'indexes': {
                        'idx0': {
                            'columns': ['col'],
                            'index_type': 'embedding',
                            'name': 'idx0',
                            'parameters': {
                                'embedding': 'local_embedding(col, dim=512)',
                                'embedding_functions': [
                                    'local_embedding(text, dim=512)',
                                    'local_embedding(image, dim=512)',
                                ],
                                'metric': 'cosine',
                                'precision': 'fp16',
                            },
                        }
                    },
                    'is_view': True,
                    'is_snapshot': False,
                    'is_data_versioned': True,
                    'has_default_idxs': False,
                    'kind': 'view',
                    'view_filter': None,
                    'view_sample': None,
                    'iterator_call': None,
                    'name': 'test_view',
                    'media_validation': media_val,
                    'path': view_path,
                    'primary_key': None,
                    'schema_version': 1,
                    'custom_metadata': None,
                    'version': 1,
                },
                view.get_metadata(),
            )

            assert_table_metadata_eq(
                {
                    'base': f'{tbl_path}:0',
                    'columns': {
                        'col': {
                            'computed_with': None,
                            'defined_in': 'test',
                            'is_primary_key': False,
                            'is_stored': True,
                            'is_computed': False,
                            'is_iterator_col': False,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': None,
                            'depends_on': None,
                            'comment': None,
                            'name': 'col',
                            'custom_metadata': None,
                            'type_': 'String | None',
                            'version_added': 0,
                        }
                    },
                    'comment': None,
                    'indexes': {},
                    'is_view': True,
                    'is_snapshot': True,
                    'is_data_versioned': True,
                    'has_default_idxs': False,
                    'kind': 'snapshot',
                    'view_filter': None,
                    'view_sample': None,
                    'iterator_call': None,
                    'name': 'test_puresnap',
                    'media_validation': media_val,
                    'path': puresnap_path,
                    'primary_key': None,
                    'schema_version': 0,
                    'custom_metadata': None,
                    'version': 0,
                },
                puresnap.get_metadata(),
            )

            assert_table_metadata_eq(
                {
                    'base': f'{tbl_path}:0',
                    'columns': {
                        'col': {
                            'computed_with': None,
                            'defined_in': 'test',
                            'is_primary_key': False,
                            'is_stored': True,
                            'is_computed': False,
                            'is_iterator_col': False,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': None,
                            'depends_on': None,
                            'custom_metadata': None,
                            'name': 'col',
                            'comment': None,
                            'type_': 'String | None',
                            'version_added': 0,
                        },
                        'col2': {
                            'computed_with': "col + 'x'",
                            'defined_in': 'test_snap',
                            'is_primary_key': False,
                            'is_stored': True,
                            'is_computed': True,
                            'is_iterator_col': False,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': True,
                            'depends_on': [('test', 'col')],
                            'custom_metadata': None,
                            'name': 'col2',
                            'comment': None,
                            'type_': 'String | None',
                            'version_added': 0,
                        },
                    },
                    'comment': None,
                    'indexes': {},
                    'is_view': True,
                    'is_snapshot': True,
                    'has_default_idxs': False,
                    'is_data_versioned': True,
                    'kind': 'snapshot',
                    'view_filter': None,
                    'view_sample': None,
                    'iterator_call': None,
                    'name': 'test_snap',
                    'media_validation': media_val,
                    'path': snap_path,
                    'primary_key': None,
                    'schema_version': 0,
                    'custom_metadata': None,
                    'version': 0,
                },
                snap.get_metadata(),
            )

    def test_column_metadata(self, db_root: DatabaseRoot) -> None:
        """Test all ColumnMetadata fields across tables and views with various column types."""
        p = db_root.make_catalog_path
        tbl_path = p('test')
        t = pxt.create_table(
            tbl_path, {'c1': pxt.Int | None, 'c2': pxt.Int | None, 'img': pxt.Image | None}, has_default_idxs=True
        )
        # Builtin computed, single dependency
        t.add_computed_column(plus1=t.c1 + 1)
        # Builtin computed, multiple dependencies
        t.add_computed_column(sum12=t.c1 + t.c2)
        # Custom UDF computed
        t.add_computed_column(custom=TestTable.f1(t.c1))

        md = t.get_metadata()
        custom_cw = md['columns']['custom']['computed_with']
        assert custom_cw is not None  # exact string depends on UDF registration; verify it round-trips

        assert_table_metadata_eq(
            {
                'base': None,
                'columns': {
                    'c1': {
                        'name': 'c1',
                        'type_': 'Int | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'c2': {
                        'name': 'c2',
                        'type_': 'Int | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'img': {
                        'name': 'img',
                        'type_': 'Image | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': 'on_write',
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'plus1': {
                        'name': 'plus1',
                        'type_': 'Int | None',
                        'version_added': 1,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'c1 + 1',
                        'is_builtin': True,
                        'depends_on': [('test', 'c1')],
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'sum12': {
                        'name': 'sum12',
                        'type_': 'Int | None',
                        'version_added': 2,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'c1 + c2',
                        'is_builtin': True,
                        'depends_on': [('test', 'c1'), ('test', 'c2')],
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'custom': {
                        'name': 'custom',
                        'type_': 'Float | None',
                        'version_added': 3,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': custom_cw,
                        'is_builtin': False,
                        'depends_on': [('test', 'c1')],
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                },
                'comment': None,
                'custom_metadata': None,
                'indexes': {
                    'idx0': {'name': 'idx0', 'columns': ['c1'], 'index_type': 'btree', 'parameters': None},
                    'idx1': {'name': 'idx1', 'columns': ['c2'], 'index_type': 'btree', 'parameters': None},
                    'idx2': {'name': 'idx2', 'columns': ['img'], 'index_type': 'btree', 'parameters': None},
                    'idx3': {'name': 'idx3', 'columns': ['plus1'], 'index_type': 'btree', 'parameters': None},
                    'idx4': {'name': 'idx4', 'columns': ['sum12'], 'index_type': 'btree', 'parameters': None},
                    'idx5': {'name': 'idx5', 'columns': ['custom'], 'index_type': 'btree', 'parameters': None},
                },
                'is_view': False,
                'is_snapshot': False,
                'has_default_idxs': True,
                'is_data_versioned': True,
                'kind': 'table',
                'view_filter': None,
                'view_sample': None,
                'iterator_call': None,
                'name': 'test',
                'media_validation': 'on_write',
                'path': tbl_path,
                'primary_key': None,
                'schema_version': 3,
                'version': 3,
            },
            md,
        )

        # View: inherits columns from base, adds its own computed column
        view_path = p('test_view')
        v = pxt.create_view(view_path, t)
        v.add_computed_column(derived=v.c1 * 2)
        v.add_btree_index('derived')

        vmd = v.get_metadata()
        assert_table_metadata_eq(
            {
                'base': tbl_path,
                'columns': {
                    'c1': {
                        'name': 'c1',
                        'type_': 'Int | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'c2': {
                        'name': 'c2',
                        'type_': 'Int | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'img': {
                        'name': 'img',
                        'type_': 'Image | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': 'on_write',
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'plus1': {
                        'name': 'plus1',
                        'type_': 'Int | None',
                        'version_added': 1,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'c1 + 1',
                        'is_builtin': True,
                        'depends_on': [('test', 'c1')],
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'sum12': {
                        'name': 'sum12',
                        'type_': 'Int | None',
                        'version_added': 2,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'c1 + c2',
                        'is_builtin': True,
                        'depends_on': [('test', 'c1'), ('test', 'c2')],
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'custom': {
                        'name': 'custom',
                        'type_': 'Float | None',
                        'version_added': 3,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': custom_cw,
                        'is_builtin': False,
                        'depends_on': [('test', 'c1')],
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'derived': {
                        'name': 'derived',
                        'type_': 'Int | None',
                        'version_added': 1,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'c1 * 2',
                        'is_builtin': True,
                        'depends_on': [('test', 'c1')],
                        'defined_in': 'test_view',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                },
                'comment': None,
                'custom_metadata': None,
                'indexes': {
                    'idx0': {'name': 'idx0', 'columns': ['derived'], 'index_type': 'btree', 'parameters': None}
                },
                'is_view': True,
                'is_snapshot': False,
                'is_data_versioned': True,
                'has_default_idxs': False,
                'kind': 'view',
                'view_filter': None,
                'view_sample': None,
                'iterator_call': None,
                'name': 'test_view',
                'media_validation': 'on_write',
                'path': view_path,
                'primary_key': None,
                'schema_version': 2,
                'version': 2,
            },
            vmd,
        )

    def test_iterator_view_metadata(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        tbl_path = p('test')
        t = pxt.create_table(tbl_path, {'n': pxt.Int | None})
        t.insert(n=3)
        view_path = p('iter_view')
        iv = pxt.create_view(view_path, t, iterator=DummyIterator(t.n))
        iv.add_computed_column(derived=iv.out2 + 1)
        iv.add_btree_index('derived')

        assert_table_metadata_eq(
            {
                'name': 'iter_view',
                'path': view_path,
                'kind': 'view',
                'is_view': True,
                'is_snapshot': False,
                'is_data_versioned': True,
                'has_default_idxs': False,
                'base': tbl_path,
                'view_filter': None,
                'view_sample': None,
                'iterator_call': 'DummyIterator(n)',
                'version': 2,
                'schema_version': 2,
                'comment': None,
                'custom_metadata': None,
                'primary_key': None,
                'media_validation': 'on_write',
                'indexes': {
                    'idx0': {'name': 'idx0', 'columns': ['derived'], 'index_type': 'btree', 'parameters': None}
                },
                'columns': {
                    'pos': {
                        'name': 'pos',
                        'type_': 'Int',
                        'version_added': 0,
                        'is_stored': False,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'iter_view',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': True,
                        'destination': None,
                    },
                    'out1': {
                        'name': 'out1',
                        'type_': 'String',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'iter_view',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': True,
                        'destination': None,
                    },
                    'out2': {
                        'name': 'out2',
                        'type_': 'Int',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'iter_view',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': True,
                        'destination': None,
                    },
                    'n': {
                        'name': 'n',
                        'type_': 'Int | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'derived': {
                        'name': 'derived',
                        'type_': 'Int',
                        'version_added': 1,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'out2 + 1',
                        'is_builtin': True,
                        'depends_on': [('iter_view', 'out2')],
                        'defined_in': 'iter_view',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                },
            },
            iv.get_metadata(),
        )

    def test_media_validation(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        tbl_schema: dict[str, Any] = {
            'img': {'type': pxt.Image | None, 'media_validation': 'on_write'},
            'video': pxt.Video | None,
        }
        t = pxt.create_table(p('test'), tbl_schema, media_validation='on_read')
        t_md = t.get_metadata()
        assert t_md['media_validation'] == 'on_read'
        assert t_md['columns']['img']['media_validation'] == 'on_write'
        # table default applies
        assert t_md['columns']['video']['media_validation'] == 'on_read'

        v_schema: dict[str, Any] = {
            'doc': {'type': pxt.Document | None, 'media_validation': 'on_read'},
            'audio': pxt.Audio | None,
        }
        v = pxt.create_view(p('test_view'), t, additional_columns=v_schema, media_validation='on_write')
        v_md = v.get_metadata()
        assert v_md['media_validation'] == 'on_write'
        assert v_md['columns']['doc']['media_validation'] == 'on_read'
        # view default applies
        assert v_md['columns']['audio']['media_validation'] == 'on_write'
        # flags for base still apply
        assert v_md['columns']['img']['media_validation'] == 'on_write'
        assert v_md['columns']['video']['media_validation'] == 'on_read'

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            _ = pxt.create_table(p('validation_error'), {'img': pxt.Image | None}, media_validation='wrong_value')  # type: ignore[arg-type]
        assert "media_validation must be one of: ['on_read', 'on_write']" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            _ = pxt.create_table(
                p('validation_error'),
                {'img': {'type': pxt.Image | None, 'media_validation': 'wrong_value'}},  # type: ignore[dict-item]
            )
        assert "media_validation must be one of: ['on_read', 'on_write']" in str(exc_info.value)

    def test_validate_on_read(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        files = get_video_files(include_bad_video=True)
        rows = [{'id': i, 'media': f, 'is_bad_media': f.endswith('bad_video.mp4')} for i, f in enumerate(files)]
        schema: dict[str, Any] = {'id': pxt.Int | None, 'media': pxt.Video | None, 'is_bad_media': pxt.Bool | None}

        on_read_tbl = pxt.create_table(p('read_validated'), schema, media_validation='on_read')
        validate_update_status(on_read_tbl.insert(rows), len(rows))
        # the media column is compared by content; columns that quote the stored file path (the localpath, and the
        # bad video's error message) are compared only over a collocated store, where the two tables share the
        # source file rather than each holding a distinct shipped copy
        on_read_path_cols = [on_read_tbl.media.localpath, on_read_tbl.media.errormsg] if db_root.id == 'local' else []
        on_read_res = reload_tester.run_query(
            on_read_tbl.select(
                on_read_tbl.media, *on_read_path_cols, on_read_tbl.media.errortype, on_read_tbl.is_bad_media
            ).order_by(on_read_tbl.id)
        )

        on_write_tbl = pxt.create_table(p('write_validated'), schema, media_validation='on_write')
        status = on_write_tbl.insert(rows, on_error='ignore')
        assert status.num_excs == 1
        on_write_path_cols = (
            [on_write_tbl.media.localpath, on_write_tbl.media.errormsg] if db_root.id == 'local' else []
        )
        on_write_res = reload_tester.run_query(
            on_write_tbl.select(
                on_write_tbl.media, *on_write_path_cols, on_write_tbl.media.errortype, on_write_tbl.is_bad_media
            ).order_by(on_write_tbl.id)
        )
        assert_resultset_eq(on_read_res, on_write_res)

        reload_tester.run_reload_test()

    def test_validate_on_read_with_computed_col(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        files = get_video_files(include_bad_video=True)
        rows = [{'id': i, 'media': f, 'is_bad_media': f.endswith('bad_video.mp4')} for i, f in enumerate(files)]
        schema: dict[str, Any] = {
            'id': pxt.Int,
            'media': pxt.Video | None,
            'is_bad_media': pxt.Bool | None,
            'stage': pxt.Int,
        }

        # we are testing a nonsensical scenario: a computed column that references a read-validated media column,
        # which forces validation
        on_read_tbl = pxt.create_table(p('read_validated'), schema, media_validation='on_read')
        on_read_tbl.add_computed_column(md=on_read_tbl.media.get_metadata())
        # the media column is compared by content, so it stays consistent across the two inserts; columns that
        # quote the stored file path (the localpath, and the bad video's error message) are compared only over a
        # collocated store, where the path is the shared source file rather than a distinct per-insert copy
        path_cols = [on_read_tbl.media.localpath, on_read_tbl.media.errormsg] if db_root.id == 'local' else []
        status = on_read_tbl.insert(({**r, 'stage': 0} for r in rows), on_error='ignore')
        assert status.num_excs == 1
        on_read_res_1 = (
            on_read_tbl.select(
                on_read_tbl.media, *path_cols, on_read_tbl.media.errortype, on_read_tbl.is_bad_media, on_read_tbl.md
            )
            .order_by(on_read_tbl.id)
            .collect()
        )

        reload_catalog()
        on_read_tbl = pxt.get_table(p('read_validated'))
        # we can still insert into the table after a catalog reload, and the result is the same
        status = on_read_tbl.insert(({**r, 'stage': 1} for r in rows), on_error='ignore')
        assert status.num_excs == 1
        on_read_res_2 = (
            on_read_tbl.where(on_read_tbl.stage == 1)
            .select(
                on_read_tbl.media, *path_cols, on_read_tbl.media.errortype, on_read_tbl.is_bad_media, on_read_tbl.md
            )
            .order_by(on_read_tbl.id)
            .collect()
        )
        assert_resultset_eq(on_read_res_1, on_read_res_2)

    def test_create_from_query(self, test_tbl: pxt.Table, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        query1 = t.where(t.c2 >= 50).order_by(t.c2, asc=False).select(t.c2, t.c3, t.c7, t.c2 + 26, t.c1.contains('19'))
        t1 = pxt.create_table(p('test1'), source=query1)
        assert list(t1.columns()) == list(query1.schema.keys())
        assert_resultset_eq(t1.order_by(t1.c2, asc=False).collect(), query1.collect())

        t.add_computed_column(c2mod=t.c2 % 5)
        query2 = t.group_by(t.c2mod).select(t.c2mod, pxtf.sum(t.c2))
        t2 = pxt.create_table(p('test2'), source=query2)
        assert list(t2.columns()) == list(query2.schema.keys())
        assert_resultset_eq(t2.order_by(t2.c2mod).collect(), query2.order_by(t.c2mod).collect())

        # Create from table directly
        t3 = pxt.create_table(p('test3'), source=t)
        assert list(t3.columns()) == list(t.columns())
        assert_resultset_eq(t3.order_by(t3.c2).collect(), t.order_by(t.c2).collect())

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='must be a non-empty dictionary'):
            _ = pxt.create_table(p('test3'), ['I am a string.'])  # type: ignore[arg-type]

    def test_create_from_rows(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        rows = [{'c1': i, 'c2': i * 1.5} for i in range(10)]

        # list source: schema is inferred from the rows and the same rows are then inserted
        t1 = pxt.create_table(p('from_list'), source=rows)
        res1 = t1.order_by(t1.c1).collect()
        assert res1['c1'] == [r['c1'] for r in rows]
        assert res1['c2'] == [r['c2'] for r in rows]

        # generator source: schema inference consumes the one-shot iterator, so table creation must insert the
        # rows the conduit already materialized rather than re-reading the (now exhausted) generator
        t2 = pxt.create_table(p('from_gen'), source=(dict(r) for r in rows))
        res2 = t2.order_by(t2.c1).collect()
        assert res2['c1'] == [r['c1'] for r in rows]
        assert res2['c2'] == [r['c2'] for r in rows]

    def test_bulk_scalar_collect(self, db_root: DatabaseRoot) -> None:
        t = pxt.create_table(db_root.make_catalog_path('bulk'), {'id': pxt.Int, 'val': pxt.String})
        for i in range(10):
            t.insert({'id': i * 20_000 + j, 'val': f'row {i}/{j}'} for j in range(20_000))
        assert t.count() == 200_000
        res = t.collect()
        assert len(res) == 200_000

    def test_bulk_json_collect(self, db_root: DatabaseRoot) -> None:
        t = pxt.create_table(db_root.make_catalog_path('bulk_json'), {'id': pxt.Int, 'data': pxt.Json})
        for i in range(10):
            t.insert({'id': i * 20_000 + j, 'data': self._nested_json(i * 20_000 + j)} for j in range(20_000))
        assert t.count() == 200_000
        res = t.collect()
        assert len(res) == 200_000
        # the values of a json column reach the caller as they were inserted, whatever they hold
        assert t.where(t.id == 199_999).collect()[0]['data'] == self._nested_json(199_999)

    def _nested_json(self, i: int) -> dict[str, Any]:
        """A json value holding one of each scalar type, nested in a dict and a list."""
        return {
            'i': i,
            's': f'row {i}',
            'f': i / 3,
            'b': i % 2 == 0,
            'null': None,
            'nested': {'items': [i, f'{i}', None, i % 2 == 1], 'inner': {'k': i * 2}},
        }

    def test_insert_query(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        query1 = t.where(t.c2 >= 50).order_by(t.c2, asc=False).select(t.c2, t.c3, t.c7, t.c2 + 26, t.c1.contains('19'))
        t1 = pxt.create_table(p('test1'), source=query1)
        assert list(t1.columns()) == list(query1.schema.keys())
        assert_resultset_eq(t1.order_by(t1.c2, asc=False).collect(), query1.collect())

        t1.insert(query1)
        assert len(t1.collect()) == 2 * len(query1.collect())

        # Insert from table directly
        t2 = pxt.create_table(p('test2'), source=t)
        t2.insert(t)
        assert len(t2.collect()) == 2 * len(t.collect())

    def test_join_query_as_source(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t1 = pxt.create_table(p('ints'), {'id': pxt.Int, 'n': pxt.Int}, _is_data_versioned=is_data_versioned)
        t1.insert({'id': i, 'n': i * 10} for i in range(3))
        t2 = pxt.create_table(p('strs'), {'id': pxt.Int, 's': pxt.String}, _is_data_versioned=is_data_versioned)
        t2.insert({'id': i, 's': f'str_{i}'} for i in range(3))
        src_query = t1.join(t2, on=t1.id == t2.id).select(t1.n, t2.s)

        t3 = pxt.create_table(p('from_join'), source=src_query)
        assert list(t3.columns()) == ['n', 's']
        expected = [{'n': 0, 's': 'str_0'}, {'n': 10, 's': 'str_1'}, {'n': 20, 's': 'str_2'}]
        assert list(t3.select(t3.n, t3.s).order_by(t3.n).collect()) == expected

        status = t3.insert(src_query, return_rows=True)
        assert status.rows is not None
        assert sorted(status.rows, key=lambda row: row['n']) == expected
        assert list(t3.select(t3.n, t3.s).order_by(t3.n).collect()) == [row for row in expected for _ in range(2)]

    def test_component_view_query_as_source(self, db_root: DatabaseRoot) -> None:
        """A component view's rowid columns do not perfectly line up with those of the target table."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('cv_base'), {'id': pxt.Int, 'n': pxt.Int})
        t.insert([{'id': 0, 'n': 3}])
        v = pxt.create_view(p('cv'), t, iterator=DummyIterator(limit=t.n))
        assert v.count() == 3
        query = v.select(v.out1, v.out2, v.n)

        t2 = pxt.create_table(p('from_cv'), source=query)
        assert list(t2.columns()) == ['out1', 'out2', 'n']
        expected = [
            {'out1': 'str0', 'out2': 0, 'n': 3},
            {'out1': 'str1', 'out2': 1, 'n': 3},
            {'out1': 'str2', 'out2': 2, 'n': 3},
        ]
        assert list(t2.select(t2.out1, t2.out2, t2.n).order_by(t2.out2).collect()) == expected

        t2.insert(query)
        assert list(t2.select(t2.out1, t2.out2, t2.n).order_by(t2.out2).collect()) == [
            row for row in expected for _ in range(2)
        ]

    def _setup_pydantic_scalars(
        self, p: Callable[[str], str]
    ) -> tuple[
        pxt.Table,
        type[pydantic.BaseModel],
        list[pydantic.BaseModel],
        type[pydantic.BaseModel],
        list[pydantic.BaseModel],
    ]:
        schema: dict[str, Any] = {
            's': pxt.String,
            'opt_s': pxt.String | None,
            'i': pxt.Int,
            'f': pxt.Float,
            'b': pxt.Bool,
            't': pxt.Timestamp,
            'r': pxt.String,
            'en': pxt.Int,
            'en_s': pxt.String,
        }
        t = pxt.create_table(p('test_pydantic_basic'), schema)
        t.add_computed_column(c1=t.i + 1)

        class E1(enum.Enum):
            A = 1
            B = 2

        class E2(enum.Enum):
            X = 'x'
            Y = 'y'

        class TestModel1(pydantic.BaseModel):
            s: str
            i: int
            f: float
            b: bool
            t: datetime.datetime
            r: Literal['abc', 'def']
            en: E1  # a plain Enum with int values is stored as its int value
            en_s: E2  # a plain Enum with str values is stored as its str value
            opt_s: str | None = None

        # tz-aware timestamps: a tz-aware value is stored as-is, so compute()/insert() return exactly the input
        # (a naive value would come back localized to the session time zone, which complicates comparisons)
        now = datetime.datetime.now(datetime.timezone.utc)
        rows1: list[pydantic.BaseModel] = [
            TestModel1(
                s=f'str_{i}',
                i=i,
                f=i * 1.0,
                b=i % 2 == 0,
                t=now + datetime.timedelta(hours=i),
                r='abc' if i % 2 == 0 else 'def',
                en=E1.A if i % 2 == 0 else E1.B,
                en_s=E2.X if i % 2 == 0 else E2.Y,
                opt_s=f'opt_{i}' if i % 2 == 0 else None,
            )
            for i in range(100)
        ]

        # optional fields are accepted if present in the input
        class TestModel2(pydantic.BaseModel):
            s: str | None = None
            i: int | None = None
            f: float | None = None
            b: bool | None = None
            t: datetime.datetime | None = None
            r: Literal['abc', 'def'] | None = None
            en: E1 | None = None
            en_s: E2 | None = None

        rows2: list[pydantic.BaseModel] = [
            TestModel2(s=f'str_{i}', i=i, f=i * 1.0, b=i % 2 == 0, t=now, r='abc', en=E1.A, en_s=E2.X)
            for i in range(100)
        ]

        return t, TestModel1, rows1, TestModel2, rows2

    def test_insert_pydantic_scalars(self, db_root: DatabaseRoot) -> None:
        t, TestModel1, rows1, TestModel2, rows2 = self._setup_pydantic_scalars(db_root.make_catalog_path)  # noqa: N806

        # return_rows reports the stored rows; they reconstruct exactly to the input models (same as compute())
        status = t.insert(rows1, return_rows=True)
        assert status.num_rows == 100
        assert status.num_excs == 0
        assert t.where(t.i < 50).count() == 50
        assert status.rows is not None
        assert all(TestModel1(**r) == row for r, row in zip(status.rows, rows1))

        status = t.insert(rows2, return_rows=True)
        assert status.num_rows == 100
        assert status.num_excs == 0
        assert t.where(t.i < 50).count() == 100
        assert status.rows is not None
        assert all(TestModel2(**r) == row for r, row in zip(status.rows, rows2))

        # missing required keys in input
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match="Missing required column 'en'"):
            now = datetime.datetime.now()
            rows3 = [TestModel2(i=i, f=i * 1.0, b=i % 2 == 0, t=now) for i in range(100)]
            _ = t.insert(rows3)

        # mixed models
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='Expected an instance of `TestModel1`; got `TestModel2`'):
            _ = t.insert(cast(list[pydantic.BaseModel], rows1 + rows2))

    def test_pydantic_serializer_reads_table(self, db_root: DatabaseRoot) -> None:
        """A model serializer can call Pixeltable during insert() and compute()."""
        p = db_root.make_catalog_path
        lookup = pxt.create_table(p('lookup'), {'name': pxt.String})
        validate_update_status(lookup.insert(name='a'), expected_rows=1)
        t = pxt.create_table(p('tbl'), {'s': pxt.String})

        class Row(pydantic.BaseModel):
            s: str

            @pydantic.field_serializer('s')
            def serialize_s(self, s: str) -> str:
                return f'{s}{pxt.get_table(p("lookup")).count()}'

        validate_update_status(t.insert([Row(s='x')]), expected_rows=1)
        assert t.select(t.s).collect()['s'] == ['x1']
        assert [out['s'] for out in t.compute([Row(s='y')])] == ['y1']

    def test_compute_with_errors(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_null_handling'), {'id': pxt.Int | None, 'data': pxt.Json | None})
        t.add_computed_column(inv=1 / t.id)
        # unstored computed col: no persisted cellmd slot, but compute() must still report the error
        t.add_computed_column(inv2=2 / t.id, stored=False)

        # ZeroDivisionError for first row, ignored
        rows: list[dict[str, Any]] = [{'id': 0, 'data': None}, {'id': 2, 'data': {'k': 'v'}}]
        out = t.compute(rows, on_error='ignore')
        assert isinstance(out, pxt.RowBatch)
        assert out.schema == {'id': 'Int | None', 'data': 'Json | None', 'inv': 'Float | None', 'inv2': 'Float | None'}
        assert out.column_names == ['id', 'data', 'inv', 'inv2']
        assert out[0] == {'id': 0, 'data': None, 'inv': None, 'inv2': None}
        assert out[0].errors == {
            'inv': {'errortype': 'ZeroDivisionError', 'errormsg': 'division by zero'},
            'inv2': {'errortype': 'ZeroDivisionError', 'errormsg': 'division by zero'},
        }
        assert out[1] == {'id': 2, 'data': {'k': 'v'}, 'inv': 0.5, 'inv2': 1.0}
        assert out[1].errors == {}
        assert out.to_json() == [
            {'id': 0, 'data': None, 'inv': None, 'inv2': None},
            {'id': 2, 'data': {'k': 'v'}, 'inv': 0.5, 'inv2': 1.0},
        ]

        # same row with on_error='abort' raises
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='ZeroDivisionError'):
            t.compute([{'id': 0, 'data': None}], on_error='abort')

    def test_compute_media_errors(self, db_root: DatabaseRoot) -> None:
        """compute() with a computed column on a media input, exercising media validation errors."""
        p = db_root.make_catalog_path
        files = get_video_files(include_bad_video=True)
        rows = [{'media': f} for f in files]
        t = pxt.create_table(p('test_compute_media_errors'), {'media': pxt.Video | None}, media_validation='on_write')
        t.add_computed_column(md=t.media.get_metadata())

        # on_error='ignore': the bad row carries error info for 'media' (validation) and 'md' (computed col)
        out = t.compute(rows, on_error='ignore')
        assert len(out) == len(rows)
        bad_idx = next(i for i, f in enumerate(files) if f.endswith('bad_video.mp4'))
        bad, good = out[bad_idx], [r for i, r in enumerate(out) if i != bad_idx]
        assert bad['media'] is None and bad['md'] is None
        assert bad.errors['media']['errortype'] == 'RequestError'
        assert bad.errors['md']['errortype'] == 'RequestError'
        assert all(isinstance(r['md'], dict) for r in good)
        assert all(r.errors == {} for r in good)

        # on_error='abort': the bad row raises
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match='bad_video'):
            t.compute(rows, on_error='abort')

    def test_compute_input_errors(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_compute_input_errors'), {'id': pxt.Int | None})
        t.add_computed_column(plus1=t.id + 1)

        # empty sequence
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='non-empty sequence'):
            t.compute([])

        # not a sequence (DataFrame)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='non-empty sequence'):
            t.compute(pd.DataFrame([{'id': 1}]))  # type: ignore[arg-type]

        # str and bytes are technically Sequences but must be rejected, not interpreted as file paths
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='non-empty sequence'):
            t.compute('some_path.csv')  # type: ignore[arg-type]
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='non-empty sequence'):
            t.compute(b'\x00\x01')  # type: ignore[arg-type]

        # non-list sequences of dicts (eg tuples) must work
        out = t.compute(({'id': 1}, {'id': 2}))
        assert out == [{'id': 1, 'plus1': 2}, {'id': 2, 'plus1': 3}]

        # outputs must name existing columns, at least one
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column: nope'):
            t.compute([{'id': 1}], outputs=['nope'])
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match='At least one output column'):
            t.compute([{'id': 1}], outputs=[])

        # a row must supply the required (non-nullable) columns that the requested outputs read
        r = pxt.create_table(p('test_compute_required'), {'req': pxt.Int, 'x': pxt.Int | None})
        r.add_computed_column(y=r.x + 1)
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'Missing required column\(s\) \(req\)'):
            r.compute([{'x': 1}])
        assert r.compute([{'x': 1}], outputs=['y']) == [{'y': 2}]
        # a required column that is itself an output must be supplied
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'\(req\)'):
            r.compute([{'x': 1}], outputs=['y', 'req'])
        # values for columns the outputs don't read are validated and ignored
        assert r.compute([{'x': 1, 'req': 5}], outputs=[r.y, 'x']) == [{'x': 1, 'y': 2}]
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column name nope'):
            r.compute([{'x': 1, 'nope': 5}], outputs=['y'])

        # a pydantic model only needs the fields the outputs read
        class XOnly(pydantic.BaseModel):
            x: int

        assert r.compute([XOnly(x=3)], outputs=['y']) == [{'y': 4}]

        # a view's filter and iterator arguments are always evaluated, so the columns they read are required too
        rv = pxt.create_view(p('test_compute_required_v'), r.where(r.req > 0))
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'\(req\)'):
            rv.compute([{'x': 1}], outputs=['y'])
        assert rv.compute([{'x': 1, 'req': 0}, {'x': 2, 'req': 1}], outputs=['y']) == [{'y': 3}]
        rcv = pxt.create_view(p('test_compute_required_cv'), r, iterator=DummyIterator(limit=r.req))
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'\(req\)'):
            rcv.compute([{'x': 1}], outputs=['y'])
        assert rcv.compute([{'x': 1, 'req': 2}], outputs=['y', 'pos']) == [{'y': 2, 'pos': 0}, {'y': 2, 'pos': 1}]

    def test_array_and_media_columns(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        # arrays and in-memory images cross the wire inlined; a file-backed media path is read directly (the
        # daemon shares this client's filesystem and media store)
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('array_media'),
            {'id': pxt.Int | None, 'a': pxt.Array | None, 'img': pxt.Image | None},
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(rotated=t.img.rotate(180), stored=False)
        img_file = get_image_files()[0]
        arr = np.arange(12, dtype=np.int64).reshape(3, 4)

        # insert (array + file-backed media), then read both back
        t.insert([{'id': 1, 'a': arr, 'img': img_file}])
        res = t.where(t.id == 1).select(t.a, t.img, t.rotated).collect()[0]
        assert np.array_equal(res['a'], arr)
        # selecting an Image column returns a (loaded) PIL image, inlined over the wire
        assert isinstance(res['img'], PIL.Image.Image)
        assert isinstance(res['rotated'], PIL.Image.Image)

        # compute() also runs over the proxy for an array/media table without persisting
        out = t.compute([{'id': 2, 'a': arr * 2, 'img': img_file}])[0]
        assert np.array_equal(out['a'], arr * 2)
        assert isinstance(out['rotated'], PIL.Image.Image)

    @pytest.mark.resource_intensive
    def test_compute_with_idx(self, db_root: DatabaseRoot, clip_embed: pxt.Function) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('transformers')
        t = pxt.create_table(p('test_compute_with_idx'), {'img': pxt.Image | None})
        t.add_computed_column(rotated=t.img.rotate(90), stored=False)
        t.add_computed_column(md=t.img.get_metadata())
        t.add_embedding_index('img', idx_name='img_idx1', metric='cosine', embedding=clip_embed)

        files = get_image_files()[:2]
        imgs: list[PIL.Image.Image] = []
        for f in files:
            with PIL.Image.open(f) as img:
                imgs.append(img)
        out = t.compute([{'img': f} for f in files])
        assert out.column_names == ['img', 'rotated', 'md']
        assert all(set(row.keys()) == {'img', 'rotated', 'md'} for row in out)
        assert all(isinstance(row['img'], str) for row in out)
        assert all(isinstance(row['rotated'], PIL.Image.Image) for row in out)
        assert all(row['rotated'].size == img.size for row, img in zip(out, imgs))
        assert all(row['md']['width'] == img.width for row, img in zip(out, imgs))
        assert all(row['md']['height'] == img.height for row, img in zip(out, imgs))
        # index values aren't part of the output
        assert all(row.index_values == {} for row in out)

        # same for a view with its own embedding index
        v = pxt.create_view(p('test_compute_with_idx_view'), t)
        v.add_embedding_index('img', idx_name='img_idx2', metric='cosine', embedding=clip_embed)
        view_out = v.compute([{'img': files[0]}])
        assert view_out.column_names == ['img', 'rotated', 'md']
        assert all(row.index_values == {} for row in view_out)

    def test_compute_view(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_compute_view_base'), {'id': pxt.Int | None, 's': pxt.String | None})
        t.add_computed_column(plus1=t.id + 1)
        v = pxt.create_view(
            p('test_compute_view_v'),
            t.where(t.id > 0),
            additional_columns={'double': t.id * 2, 'note': pxt.String | None},
        )

        # input rows that fail the view's filter are dropped; output rows contain base and view columns
        input_rows: list[dict[str, Any]] = [{'id': 0, 's': 'a'}, {'id': 2, 's': 'b'}, {'id': 3, 's': 'c'}]
        out = v.compute(input_rows)
        assert isinstance(out, pxt.RowBatch)
        assert out.column_names == ['id', 's', 'plus1', 'double', 'note']
        assert out == [
            {'id': 2, 's': 'b', 'plus1': 3, 'double': 4, 'note': None},
            {'id': 3, 's': 'c', 'plus1': 4, 'double': 6, 'note': None},
        ]

        # the output matches what inserting the same rows into the base produces in the view
        t.insert(input_rows)
        assert out == [dict(r) for r in v.order_by(v.id).collect()]

        # requested outputs only; the view's filter still applies
        out = v.compute(input_rows, outputs=['double', 'note'])
        assert out.column_names == ['double', 'note']
        assert out == [{'double': 4, 'note': None}, {'double': 6, 'note': None}]

        # a predicate that rejects every input row yields an empty batch that still carries the view's schema
        out = v.compute([{'id': 0, 's': 'x'}, {'id': -1, 's': 'y'}])
        assert isinstance(out, pxt.RowBatch)
        assert len(out) == 0
        assert out == []
        assert out.column_names == ['id', 's', 'plus1', 'double', 'note']

        # pydantic input, validated against the base table's schema
        class BaseRow(pydantic.BaseModel):
            id: int
            s: str

        out = v.compute([BaseRow(id=2, s='b')])
        assert out == [{'id': 2, 's': 'b', 'plus1': 3, 'double': 4, 'note': None}]

        # input rows must conform to the base table's schema; view columns aren't valid input
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column name'):
            v.compute([{'id': 1, 'double': 5}])

        # errors in view columns are reported per row under on_error='ignore' and raise under 'abort'
        ev = pxt.create_view(p('test_compute_view_err'), t, additional_columns={'inv': 1 // t.id})
        out = ev.compute([{'id': 0, 's': 'a'}, {'id': 2, 's': 'b'}], on_error='ignore')
        assert out[0]['inv'] is None
        assert out[0].errors['inv']['errortype'] == 'ZeroDivisionError'
        assert out[1]['inv'] == 0
        assert out[1].errors == {}
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='ZeroDivisionError'):
            ev.compute([{'id': 0, 's': 'a'}], on_error='abort')

        # view of a view: both levels' filters and columns apply
        vv = pxt.create_view(
            p('test_compute_view_vv'), v.where(v.double > 4), additional_columns={'quad': v.double * 2}
        )
        out = vv.compute([{'id': 0, 's': 'a'}, {'id': 2, 's': 'b'}, {'id': 3, 's': 'c'}])
        assert out == [{'id': 3, 's': 'c', 'plus1': 4, 'double': 6, 'note': None, 'quad': 12}]

        # select-list view: only the view's visible columns appear in the output, but hidden base columns
        # still drive the computation
        sl = pxt.create_view(p('test_compute_view_sl'), t.where(t.id > 0).select(t.s, double=t.id * 2))
        out = sl.compute([{'id': 0, 's': 'a'}, {'id': 2, 's': 'b'}])
        assert out.column_names == ['s', 'double']
        assert out == [{'s': 'b', 'double': 4}]

        # select-list columns as requested outputs, with the view's filter still applied
        out = sl.compute([{'id': 0, 's': 'a'}, {'id': 2, 's': 'b'}], outputs=['double'])
        assert out.column_names == ['double']
        assert out == [{'double': 4}]

        # snapshots don't support compute()
        snap = pxt.create_snapshot(p('test_compute_view_snap'), t)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not supported for snapshots'):
            snap.compute([{'id': 1, 's': 'a'}])

        # neither do views defined with a sample clause
        sv = pxt.create_view(p('test_compute_view_sample'), t.sample(fraction=0.5, seed=1))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='sample clause'):
            sv.compute([{'id': 1, 's': 'a'}])

    def test_compute_component_view(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_compute_cv_base'), {'id': pxt.Int | None})
        t.add_computed_column(plus1=t.id + 1)
        v = pxt.create_view(p('test_compute_cv'), t, iterator=DummyIterator(limit=t.id))
        v.add_computed_column(o2x2=v.out2 * 2)

        # each input row expands into one output row per iterator component, in input-then-iteration order
        out = v.compute([{'id': 2}, {'id': 1}])
        assert out.column_names == ['id', 'plus1', 'pos', 'out1', 'out2', 'o2x2']
        assert out == [
            {'id': 2, 'plus1': 3, 'pos': 0, 'out1': 'str0', 'out2': 0, 'o2x2': 0},
            {'id': 2, 'plus1': 3, 'pos': 1, 'out1': 'str1', 'out2': 1, 'o2x2': 2},
            {'id': 1, 'plus1': 2, 'pos': 0, 'out1': 'str0', 'out2': 0, 'o2x2': 0},
        ]

        # the output matches what inserting the same rows into the base produces in the view
        t.insert([{'id': 2}, {'id': 1}])
        assert sorted((dict(r) for r in out), key=lambda r: (r['id'], r['pos'])) == [
            dict(r) for r in v.order_by(v.id, v.pos).collect()
        ]

        # the iterator still fans out when no iterator column is requested
        assert v.compute([{'id': 2}], outputs=['o2x2']) == [{'o2x2': 0}, {'o2x2': 2}]

        # stacked iterators; the filter between the levels applies to the first level's component rows, and the
        # second level's pos/out1 shadow the first level's, which are no longer visible
        vv = pxt.create_view(p('test_compute_cv2'), v.where(v.out2 == 1), iterator=DummyIterator2(limit=v.out2 + 1))
        out = vv.compute([{'id': 2}, {'id': 3}])
        assert out.column_names == ['id', 'plus1', 'out2', 'o2x2', 'pos', 'out1', 'out3']
        expected_l1 = {'out2': 1, 'o2x2': 2}
        assert out == [
            {'id': 2, 'plus1': 3, **expected_l1, 'pos': 0, 'out1': 'str0', 'out3': 0},
            {'id': 2, 'plus1': 3, **expected_l1, 'pos': 1, 'out1': 'str1', 'out3': 1},
            {'id': 3, 'plus1': 4, **expected_l1, 'pos': 0, 'out1': 'str0', 'out3': 0},
            {'id': 3, 'plus1': 4, **expected_l1, 'pos': 1, 'out1': 'str1', 'out3': 1},
        ]

        # the output matches the stored view rows: id 2 was loaded when vv was created, id 3 propagates
        # from this insert
        t.insert([{'id': 3}])
        assert out == [dict(r) for r in vv.order_by(vv.id, vv.pos).collect()]

        # id 1 expands to a single out2=0 component, so vv's out2==1 filter leaves no rows: an empty batch
        # that still carries the full schema
        out = vv.compute([{'id': 1}])
        assert isinstance(out, pxt.RowBatch)
        assert len(out) == 0
        assert out.column_names == ['id', 'plus1', 'out2', 'o2x2', 'pos', 'out1', 'out3']

    def test_insert_return_rows_with_idx(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test_insert_return_rows_with_idx'),
            {'id': pxt.Int | None, 'name': pxt.String | None, 'ts': pxt.Timestamp | None},
            _is_data_versioned=is_data_versioned,
        )
        now = datetime.datetime.now()
        status = t.insert([{'id': 1, 'name': 'a', 'ts': now}, {'id': 2, 'name': 'b', 'ts': now}], return_rows=True)
        rows = status.rows or []
        assert all(None not in row for row in rows)
        assert all({'id', 'name', 'ts'} <= row.keys() for row in rows)
        assert [{'id': r['id'], 'name': r['name']} for r in rows] == [{'id': 1, 'name': 'a'}, {'id': 2, 'name': 'b'}]
        # return_rows reports exactly what was stored: a naive Timestamp comes back as the localized datetime a
        # subsequent read returns
        assert all(isinstance(r['ts'], datetime.datetime) for r in rows)
        stored = {row['id']: row['ts'] for row in t.select(t.id, t.ts).collect()}
        assert all(r['ts'] == stored[r['id']] for r in rows)

    def test_compute_pydantic_scalars(self, db_root: DatabaseRoot) -> None:
        t, TestModel1, rows1, TestModel2, rows2 = self._setup_pydantic_scalars(db_root.make_catalog_path)  # noqa: N806

        output = t.compute(rows1)
        assert all(out['c1'] == out['i'] + 1 for out in output)
        assert all(TestModel1(**out) == row for out, row in zip(output, rows1))
        as_json = output.to_json()
        assert all(json_row['t'] == out['t'].isoformat() for json_row, out in zip(as_json, output))
        _ = json.dumps(as_json)

        output = t.compute(rows2)
        assert all(out['c1'] == out['i'] + 1 for out in output)
        assert all(TestModel2(**out) == row for out, row in zip(output, rows2))

        # required fields left at None
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Error in column 's' \(row 0\): expected non-None",
            guide='tables',
        ):
            now = datetime.datetime.now()
            rows3 = [TestModel2(i=i, f=i * 1.0, b=i % 2 == 0, t=now) for i in range(100)]
            _ = t.compute(rows3)

        # mixed models
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='Expected an instance of `TestModel1`; got `TestModel2`'):
            _ = t.compute(cast(list[pydantic.BaseModel], rows1 + rows2))

    def test_pydantic_errors(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        # value provided for computed column
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='has fields for computed columns: c1'):
            t = pxt.create_table(p('bad1'), {'i': pxt.Int | None})
            t.add_computed_column(c1=t.i + 1)

            class BadModel1(pydantic.BaseModel):
                i: int
                c1: int

            _ = t.insert([BadModel1(i=0, c1=1)])

        # wrong enum value type
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match=r"incompatible type `E1` for column 'en' \(of Pixeltable type `String`\)"
        ):
            t = pxt.create_table(p('bad2'), {'i': pxt.Int | None, 'en': pxt.String})

            class E1(enum.Enum):
                A = 1
                B = 2

            class BadModel2(pydantic.BaseModel):
                i: int
                en: E1

            _ = t.insert([BadModel2(i=0, en=E1.A)])

        # wrong enum value type, other direction: str-valued enum into an Int column
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match=r"incompatible type `E2` for column 'en' \(of Pixeltable type `Int`\)"
        ):
            t = pxt.create_table(p('bad2b'), {'i': pxt.Int | None, 'en': pxt.Int})

            class E2(enum.Enum):
                A = 'a'
                B = 'b'

            class BadModel2b(pydantic.BaseModel):
                i: int
                en: E2

            _ = t.insert([BadModel2b(i=0, en=E2.A)])

        # wrong Literal type
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH,
            match=r"incompatible type `Literal` for column 'r' \(of Pixeltable type `String`\)",
        ):
            t = pxt.create_table(p('bad7'), {'i': pxt.Int | None, 'r': pxt.String})

            class BadModel3(pydantic.BaseModel):
                i: int
                r: Literal[1, 2, 3]

            _ = t.insert([BadModel3(i=0, r=1)])

        # missing required field in model
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match='is missing required columns: s'):
            t = pxt.create_table(p('bad3'), {'i': pxt.Int | None, 's': pxt.String})

            class BadModel4(pydantic.BaseModel):
                i: int

            _ = t.insert([BadModel4(i=0)])

        # missing required field in model instance
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match="Missing required column 's' in row 0"):
            t = pxt.create_table(p('bad6'), {'i': pxt.Int | None, 's': pxt.String})

            class BadModel5(pydantic.BaseModel):
                i: int
                s: str | None = None

            _ = t.insert([BadModel5(i=0)])

        # incompatible field type
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH,
            match=r"has incompatible type `str` for column 'i' \(of Pixeltable type `Int`\)",
        ):
            t = pxt.create_table(p('bad4'), {'i': pxt.Int})

            class BadModel6(pydantic.BaseModel):
                i: str

            _ = t.insert([BadModel6(i='0')])

        # bad field type
        with pxt_raises(pxt.ErrorCode.INVALID_TYPE, match="cannot infer Pixeltable type for column 's'"):
            t = pxt.create_table(p('bad5'), {'s': pxt.String | None})

            class BadModel7(pydantic.BaseModel):
                s: set[int]

            _ = t.insert([BadModel7(s={1, 2, 3})])

        # no matching fields
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='has no fields that map to columns'):
            t = pxt.create_table(p('errors'), {'s': pxt.String | None}, if_exists='replace')

            class BadModel8(pydantic.BaseModel):
                t: str

            _ = t.insert([BadModel8(t='0')])

    def test_insert_nested_pydantic(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'s': pxt.String, 'j': pxt.Json}
        t = pxt.create_table(p('test_nested_pydantic'), schema)

        class N(pydantic.BaseModel):
            n: int

        class M1(pydantic.BaseModel):
            s: str
            i: int
            h: Literal['abc', 'def']
            u: str
            r: list[int]
            t: tuple[int, str]
            d: dict[str, int]
            n: N

        class M2(pydantic.BaseModel):
            s: str
            j: M1

        rows = [
            M2(
                s=f'str_{i}',
                j=M1(
                    s=f'str_{i}',
                    i=i,
                    h='abc' if i % 2 == 0 else 'def',
                    u=f'str_{i}',
                    r=[i, i + 1],
                    t=(i, f'str_{i}'),
                    d={'a': i},
                    n=N(n=i),
                ),
            )
            for i in range(100)
        ]

        status = t.insert(rows)
        assert status.num_rows == 100
        assert status.num_excs == 0
        rs = t.select(t.s, i=t.j.i).collect()
        assert rs['s'] == [f'str_{i}' for i in rs['i']]

        # nested model with field that's not json-convertible
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match="field 'j' with nested model `N2`, which is not JSON-convertible"
        ):

            class N2(pydantic.BaseModel):
                s: str
                i: int
                c: PIL.Image.Image

                class Config:
                    arbitrary_types_allowed = True

            class BadModel1(pydantic.BaseModel):
                s: str
                j: N2

            _ = t.insert([BadModel1(s='str_0', j=N2(s='str_0', i=0, c=PIL.Image.new('RGB', (100, 100))))])

        # nested model with field that's not json-convertible
        with pxt_raises(
            pxt.ErrorCode.INVALID_TYPE,
            match=r"Field 's' in Pydantic model `N3` is not a valid Pixeltable type: set\[int\]",
        ):

            class N3(pydantic.BaseModel):
                s: set[int]

            class N4(pydantic.BaseModel):
                s: str
                n: N3

            class BadModel2(pydantic.BaseModel):
                s: str
                j: N4

            _ = t.insert([BadModel2(s='str_0', j=N4(s='str_0', n=N3(s={1, 2, 3})))])

    def test_pydantic_media(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'img': pxt.Image}
        t = pxt.create_table(p('test_pydantic_media'), schema)

        class M1(pydantic.BaseModel):
            img: str

        rows1 = [M1(img=f) for f in get_image_files()[:10]]
        status = t.insert(rows1)
        assert status.num_rows == 10
        assert status.num_excs == 0

        class M2(pydantic.BaseModel):
            img: Path

        rows2 = [M2(img=Path(f)) for f in get_image_files()[:10]]
        status = t.insert(rows2)
        assert status.num_rows == 10
        assert status.num_excs == 0

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Column 'img' requires a `str` or `Path` field in `M3`, but it is `int`",
        ):

            class M3(pydantic.BaseModel):
                img: int

            _ = t.insert([M3(img=1)])

    # Test the various combinations of type hints available in schema definitions and validate that they map to the
    # correct ColumnType instances.
    def test_schema_types(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        test_columns: dict[str, Any] = {
            'str_col': pxt.String | None,
            'req_str_col': pxt.String,
            'int_col': pxt.Int | None,
            'req_int_col': pxt.Int,
            'float_col': pxt.Float | None,
            'req_float_col': pxt.Float,
            'bool_col': pxt.Bool | None,
            'req_bool_col': pxt.Bool,
            'ts_col': pxt.Timestamp | None,
            'req_ts_col': pxt.Timestamp,
            'date_col': pxt.Date | None,
            'req_date_col': pxt.Date,
            'uuid_col': pxt.UUID | None,
            'req_uuid_col': pxt.UUID,
            'binary_col': pxt.Binary | None,
            'req_binary_col': pxt.Binary,
            'json_col': pxt.Json | None,
            'req_json_col': pxt.Json,
            'array_col': pxt.Array[(5, None, 3), pxt.Int] | None,
            'req_array_col': pxt.Array[(5, None, 3), pxt.Int],
            'gen_array_col': pxt.Array[pxt.Float] | None,
            'req_gen_array_col': pxt.Array[pxt.Float],
            'full_gen_array_col': pxt.Array | None,
            'req_full_gen_array_col': pxt.Array,
            'img_col': pxt.Image | None,
            'req_img_col': pxt.Image,
            'spec_img_col': pxt.Image[(300, 300), 'RGB'] | None,
            'req_spec_img_col': pxt.Image[(300, 300), 'RGB'],
            'video_col': pxt.Video | None,
            'req_video_col': pxt.Video,
            'audio_col': pxt.Audio | None,
            'req_audio_col': pxt.Audio,
            'doc_col': pxt.Document | None,
            'req_doc_col': pxt.Document,
        }

        t = pxt.create_table(p('test'), test_columns, _is_data_versioned=is_data_versioned)

        # Test all the types with add_column as well
        for col_name, col_type in test_columns.items():
            t.add_column(**{f'added_{col_name}': col_type})

        expected_strings = [
            'String | None',
            'String',
            'Int | None',
            'Int',
            'Float | None',
            'Float',
            'Bool | None',
            'Bool',
            'Timestamp | None',
            'Timestamp',
            'Date | None',
            'Date',
            'UUID | None',
            'UUID',
            'Binary | None',
            'Binary',
            'Json | None',
            'Json',
            'Array[(5, None, 3), int64] | None',
            'Array[(5, None, 3), int64]',
            'Array[float32] | None',
            'Array[float32]',
            'Array | None',
            'Array',
            'Image | None',
            'Image',
            "Image[(300, 300), 'RGB'] | None",
            "Image[(300, 300), 'RGB']",
            'Video | None',
            'Video',
            'Audio | None',
            'Audio',
            'Document | None',
            'Document',
        ]
        # the type string in get_metadata() is repr(col_type), same as expected_strings
        expected_by_name = dict(zip(test_columns.keys(), expected_strings, strict=True))
        expected_by_name.update(
            {f'added_{name}': type_str for name, type_str in zip(test_columns.keys(), expected_strings, strict=True)}
        )
        actual_by_name = {name: col['type_'] for name, col in t.get_metadata()['columns'].items()}
        assert actual_by_name == expected_by_name

    def test_empty_table(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='must be a non-empty dictionary'):
            pxt.create_table(p('empty_table'), {})

    def test_drop_table(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test1'), {'c1': pxt.String | None})
        pxt.drop_table(p('test1'))
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('test1'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = t.show(1)
        # assert 'table test1 has been dropped' in str(exc_info.value).lower()
        t = pxt.create_table(p('test2'), {'c1': pxt.String | None})
        t = pxt.get_table(p('test2'))
        pxt.drop_table(p('test2'))
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('test2'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = t.show(1)
        # assert 'table test2 has been dropped' in str(exc_info.value).lower()
        t = pxt.create_table(p('test3'), {'c1': pxt.String | None})
        _ = pxt.create_view(p('view3'), t)
        pxt.drop_table(p('view3'))
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('view3'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = v.show(1)
        # assert 'view view3 has been dropped' in str(exc_info.value).lower()
        _ = pxt.get_table(p('test3'))
        _ = pxt.create_view(p('view4'), t)
        pxt.drop_table(p('view4'))
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('view4'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = v.show(1)
        # assert 'view view4 has been dropped' in str(exc_info.value).lower()
        _ = pxt.get_table(p('test3'))
        pxt.drop_table(p('test3'))

    def test_drop_table_via_handle(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test1'), {'c1': pxt.String | None})
        pxt.drop_table(t)
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('test1'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = t.show(1)
        # assert 'table test1 has been dropped' in str(exc_info.value).lower()
        t = pxt.create_table(p('test2'), {'c1': pxt.String | None})
        t = pxt.get_table(p('test2'))
        pxt.drop_table(t)
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('test2'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = t.show(1)
        # assert 'table test2 has been dropped' in str(exc_info.value).lower()
        t = pxt.create_table(p('test3'), {'c1': pxt.String | None})
        v = pxt.create_view(p('view3'), t)
        pxt.drop_table(v)
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('view3'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = v.show(1)
        # assert 'view view3 has been dropped' in str(exc_info.value).lower()
        _ = pxt.get_table(p('test3'))
        _ = pxt.create_view(p('view4'), t)
        v = pxt.get_table(p('view4'))
        pxt.drop_table(v)
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('view4'))
        # with pytest.raises(pxt.Error) as exc_info:
        #     _ = v.show(1)
        # assert 'view view4 has been dropped' in str(exc_info.value).lower()
        _ = pxt.get_table(p('test3'))
        pxt.drop_table(t)

    def test_drop_table_force(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.get_table(p('test_tbl'))
        v1 = pxt.create_view(p('v1'), t)
        v2 = pxt.create_view(p('v2'), t)
        _v3 = pxt.create_view(p('v3'), v1)
        _v4 = pxt.create_view(p('v4'), v2)
        _v5 = pxt.create_view(p('v5'), t)
        assert len(pxt.list_tables(p(''))) == 6
        pxt.drop_table(p('v2'), force=True)  # Drops v2 and v4, but not the others
        assert len(pxt.list_tables(p(''))) == 4
        pxt.drop_table(p('test_tbl'), force=True)  # Drops everything else
        assert len(pxt.list_tables(p(''))) == 0

    def test_drop_table_force_via_handle(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.get_table(p('test_tbl'))
        v1 = pxt.create_view(p('v1'), t)
        v2 = pxt.create_view(p('v2'), t)
        _v3 = pxt.create_view(p('v3'), v1)
        _v4 = pxt.create_view(p('v4'), v2)
        _v5 = pxt.create_view(p('v5'), t)
        assert len(pxt.list_tables(p(''))) == 6
        pxt.drop_table(v2, force=True)  # Drops v2 and v4, but not the others
        assert len(pxt.list_tables(p(''))) == 4
        assert p('v2') not in pxt.list_tables(p(''))
        assert p('v4') not in pxt.list_tables(p(''))
        pxt.drop_table(t, force=True)  # Drops everything else
        assert len(pxt.list_tables(p(''))) == 0

    def test_drop_table_if_not_exists(self, db_root: DatabaseRoot) -> None:
        """Test the if_not_exists parameter of drop_table API"""
        p = db_root.make_catalog_path
        non_existing_t = 'non_existing_table'
        table_list = pxt.list_tables(p(''))
        assert p(non_existing_t) not in table_list
        # invalid if_not_exists value is rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            pxt.drop_table(p(non_existing_t), if_not_exists='invalid')  # type: ignore[arg-type]
        assert "if_not_exists must be one of: ['error', 'ignore']" in str(exc_info.value).lower()

        # if_not_exists='error' should raise an error if the table exists
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            pxt.drop_table(p(non_existing_t), if_not_exists='error')
        # default behavior is to raise an error if the table does not exist
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            pxt.drop_table(p(non_existing_t))
        # if_not_exists='ignore' should not raise an error
        pxt.drop_table(p(non_existing_t), if_not_exists='ignore')
        # force=True should not raise an error, irrespective of if_not_exists value
        pxt.drop_table(p(non_existing_t), force=True)
        # same if the parent dir does not exist
        pxt.drop_table(p('not_a_parent_dir/non_existing_table'), if_not_exists='ignore')
        pxt.drop_table(p('not_a_parent_dir/non_existing_table'), force=True)
        assert table_list == pxt.list_tables(p(''))

    def test_image_table(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        n_sample_rows = 20
        schema: dict[str, Any] = {
            'img': pxt.Image | None,
            'category': pxt.String | None,
            'split': pxt.String | None,
            'img_literal': pxt.Image | None,
        }
        tbl = pxt.create_table(p('test'), schema, _is_data_versioned=is_data_versioned)
        check_media_store_count(tbl, 0, db_root, default_input_dest=True)

        rows = read_data_file('imagenette2-160', 'manifest.csv', ['img'])
        sample_rows = random.sample(rows, n_sample_rows)

        # add literal image data and column
        for r in rows:
            with open(r['img'], 'rb') as f:
                r['img_literal'] = f.read()

        # img is inserted from local file paths: stored in place (counted as 0) for a local catalog, but shipped
        # to and persisted in the daemon's media store over the proxy; img_literal is inline bytes, persisted in
        # both. So the proxy media store additionally holds one img file per row.
        shipped_img = n_sample_rows if db_root.id == 'proxy' else 0

        tbl.insert(sample_rows)
        check_media_store_count(tbl, n_sample_rows + shipped_img, db_root, default_input_dest=True)

        # compare img and img_literal
        # TODO: make tbl.select(tbl.img == tbl.img_literal) work
        query = tbl.select(tbl.img, tbl.img_literal).show()
        pdf = query.to_pandas()
        for tup in pdf.itertuples():
            assert tup.img == tup.img_literal

        # Test adding stored image transformation
        tbl.add_computed_column(rotated=tbl.img.rotate(30), stored=True)
        if Env.get().default_input_media_dest == Env.get().default_output_media_dest:
            check_media_store_count(tbl, 2 * n_sample_rows + shipped_img, db_root, default_input_dest=True)

        if is_data_versioned:
            # Test that version-specific images are cleared when table is reverted
            tbl.revert()
            check_media_store_count(tbl, n_sample_rows + shipped_img, db_root, default_input_dest=True)

        # Test that all stored images are cleared when table is dropped
        pxt.drop_table(p('test'))
        check_media_store_count(tbl, 0, db_root, default_input_dest=True)

    def test_schema_spec(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME) as exc_info:
            pxt.create_table(p('test'), {'c 1': pxt.Int | None})
        assert 'invalid column name' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED) as exc_info:
            pxt.create_table(p('test'), {'c1': {}})
        assert "'type' or 'value' must be specified" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            pxt.create_table(p('test'), {'c1': {'xyz': pxt.Int}})  # type: ignore[dict-item]
        assert "invalid key 'xyz'" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED) as exc_info:
            pxt.create_table(p('test'), {'c1': {'stored': True}})
        assert "'type' or 'value' must be specified" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            pxt.create_table(p('test'), {'c1': {'type': 'string'}})  # type: ignore[dict-item]
        assert 'must be a type' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            pxt.create_table(p('test'), {'c1': {'value': 1, 'type': pxt.String | None}})  # type: ignore[dict-item]
        assert "'type' is redundant" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION) as exc_info:
            pxt.create_table(p('test'), {'c1': {'value': pytest}})  # type: ignore[dict-item]
        assert "Column 'c1': 'value' must be a Pixeltable expression" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION) as exc_info:

            def f() -> float:
                return 1.0

            pxt.create_table(p('test'), {'c1': {'value': f}})  # type: ignore[dict-item]
        assert "Column 'c1': 'value' must be a Pixeltable expression" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH) as exc_info:
            pxt.create_table(p('test'), {'c1': {'type': pxt.String | None, 'stored': 'true'}})  # type: ignore[dict-item]
        assert "'stored' must be a bool" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND) as exc_info:
            pxt.create_table(p('test'), {'c1': pxt.String}, primary_key='c2')
        assert "primary key column 'c2' not found" in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND) as exc_info:
            pxt.create_table(p('test'), {'c1': pxt.String}, primary_key=['c1', 'c2'])
        assert "primary key column 'c2' not found" in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND) as exc_info:
            pxt.create_table(p('test'), {'c1': pxt.String}, primary_key=['c2'])
        assert "primary key column 'c2' not found" in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            pxt.create_table(p('test'), {'c1': pxt.String}, primary_key=0)  # type: ignore[arg-type]
        assert 'primary_key must be a' in str(exc_info.value).lower()

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'cannot be nullable. Declare it as non-nullable instead: `pxt.String`',
        ) as exc_info:
            pxt.create_table(p('test'), {'c1': pxt.String | None}, primary_key='c1')

        for badtype, name, suggestion in [
            (str, 'str', 'pxt.String'),
            (int, 'int', 'pxt.Int'),
            (float, 'float', 'pxt.Float'),
            (bool, 'bool', 'pxt.Bool'),
            (datetime.datetime, 'datetime.datetime', 'pxt.Timestamp'),
            (datetime.date, 'datetime.date', 'pxt.Date'),
            (uuid.UUID, 'uuid.UUID', 'pxt.UUID'),
            (bytes, 'bytes', 'pxt.Binary'),
            (list, 'list', 'pxt.Json'),
            (dict, 'dict', 'pxt.Json'),
            (PIL.Image.Image, 'PIL.Image.Image', 'pxt.Image'),
        ]:
            with pxt_raises(pxt.ErrorCode.INVALID_TYPE) as exc_info:
                pxt.create_table(p('test'), {'c1': badtype})
            assert f'Standard Python type `{name}` cannot be used here; use `{suggestion}` instead' in str(
                exc_info.value
            )

    def check_bad_media(
        self, p: Callable[[str], str], rows: list[dict[str, Any]], col_type: type, validate_local_path: bool = True
    ) -> None:
        schema: dict[str, Any] = {'media': col_type, 'is_bad_media': pxt.Bool | None}
        tbl = pxt.create_table(p('test'), schema)

        assert len(rows) > 0
        total_bad_rows = sum(int(row['is_bad_media']) for row in rows)
        assert total_bad_rows > 0

        # Mode 1: Validation error on bad input (default)
        # we ignore the exact error here, because it depends on the media type
        with pytest.raises((pxt.RequestError, pxt.ExternalServiceError)):
            tbl.insert(rows, on_error='abort')

        # Mode 2: ignore_errors=True, store error information in table
        status = tbl.insert(rows, on_error='ignore')
        _ = tbl.select(tbl.media, tbl.media.errormsg).show()
        assert status.num_rows == len(rows)
        assert status.num_excs >= total_bad_rows

        # check that we have the right number of bad and good rows
        assert tbl.where(tbl.is_bad_media == True).count() == total_bad_rows
        assert tbl.where(tbl.is_bad_media == False).count() == len(rows) - total_bad_rows

        # check error type is set correctly
        assert tbl.where((tbl.is_bad_media == True) & (tbl.media.errortype == None)).count() == 0
        assert (
            tbl.where((tbl.is_bad_media == False) & (tbl.media.errortype == None)).count() == len(rows) - total_bad_rows
        )

        # check fileurl is set for valid images, and check no file url is set for bad images
        assert tbl.where((tbl.is_bad_media == False) & (tbl.media.fileurl == None)).count() == 0
        assert tbl.where((tbl.is_bad_media == True) & (tbl.media.fileurl != None)).count() == 0

        if validate_local_path:
            # check that tbl.media is a valid local path
            paths = tbl.where(tbl.media != None).select(output=tbl.media).collect()['output']
            for path in paths:
                assert os.path.exists(path) and os.path.isfile(path)

    def test_validate_json(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path

        class MySchema(TypedDict):
            a: str
            b: int
            c: float
            d: bool

        class MySchemaOpt(TypedDict, total=False):
            a: str
            b: int
            c: float
            d: bool

        t = pxt.create_table(
            p('test'),
            {
                'json_col_1': MySchema | None,
                'json_col_2': MySchemaOpt | None,
                'json_col_3': pxt.Json[tuple[pxt.Int, pxt.String]] | None,
                'json_col_4': pxt.Json[tuple[pxt.Int, ...]] | None,
                'json_col_5': pxt.Json[(pxt.Int, pxt.String, ...)] | None,  # noqa: RUF031
            },
            _is_data_versioned=is_data_versioned,
        )
        t.insert(json_col_1={'a': 'coconuts', 'b': 1, 'c': 3.0, 'd': True})
        t.update({'json_col_2': {'a': 'mangoes', 'b': 2}})  # Omit optional properties ok since total=False
        t.update({'json_col_3': [1, 'two']})  # List of correct length ok
        t.update({'json_col_4': []})  # Variadic list of minimal length ok
        assert t.select(t.json_col_4).collect()[0]['json_col_4'] == []
        t.update({'json_col_4': [1, 2, 3, 4]})  # Longer variadic list ok
        t.update({'json_col_5': [1]})  # Variadic list of minimal length ok
        t.update({'json_col_5': [1, 'two', 'three', 'four']})  # Longer variadic list ok
        assert t.collect()[0] == {
            'json_col_1': {'a': 'coconuts', 'b': 1, 'c': 3.0, 'd': True},
            'json_col_2': {'a': 'mangoes', 'b': 2},
            'json_col_3': [1, 'two'],
            'json_col_4': [1, 2, 3, 4],
            'json_col_5': [1, 'two', 'three', 'four'],
        }

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"expected a list; got `str`: 'not a list'"):
            t.insert(json_col_3='not a list')  # Wrong type

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected string, got int'):
            t.insert(json_col_3=[1, 2])  # Wrong type of list item

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected int, got str'):
            t.insert(json_col_4=[1, 2, 3, 'four'])  # Wrong type of variadic list item

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected string, got float'):
            t.insert(json_col_5=[1, 'two', 'three', 4.0])  # Wrong type of variadic list item

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'too few items in list: expected exactly 2; got 1'):
            t.insert(json_col_3=[1])  # List is too short

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'too many items in list: expected exactly 2; got 3'
        ):
            t.insert(json_col_3=[1, 'two', 'three'])  # Non-variadic list is too long

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'too few items in list: expected at least 1; got 0'
        ):
            t.insert(json_col_5=[])  # Variadic list is too short

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"expected a dict; got `str`: 'not a dict'"):
            t.insert(json_col_1='not a dict')  # Wrong type

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected int, got str'):
            t.insert(json_col_2={'a': 'apples', 'b': 'elephant'})  # Wrong type of dict value

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"missing required key: 'b'", guide='json'):
            t.insert(json_col_1={'a': 'apples'})  # Missing required field

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not a valid Pixeltable JSON object', guide='json'):
            t.insert(json_col_1=datetime.datetime.now())  # Not a Json value

        # Dict schemas are closed on insert and update: keys the schema doesn't declare are rejected
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"unexpected key: 'e'"):
            t.insert(json_col_1={'a': 'apples', 'b': 1, 'c': 3.0, 'd': True, 'e': 'extra'})
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"unexpected key: 'z'"):
            t.insert(json_col_2={'z': None})
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH,
            match=r"Column 'json_col_2': the value .* has type .*, which is not compatible with the column type",
        ):
            t.update({'json_col_2': {'a': 'mangoes', 'z': 1}})

        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH,
            match=r"Column 'json_col_2': the value .* has type .*, which is not compatible with the column type",
        ):
            t.update({'json_col_2': {'a': 15}})  # Validation error on update

    def test_update_expr_type_mismatch(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        counts = pxt.create_table(p('acct_counts'), {'acct': pxt.String, 'n': pxt.Int})
        counts.insert([{'acct': 'a', 'n': 3}])
        accts = pxt.create_table(p('accts'), {'acct': pxt.String, 'n': pxt.Int | None})
        accts.insert([{'acct': 'a'}])

        @pxt.query
        def acct_counts(acct: str) -> pxt.Query:
            return counts.where(counts.acct == acct).select(counts.n)

        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH,
            match=r"Column 'n': the value acct_counts\(acct\) has type `Json\[\(Int, \.\.\.\)\]`, which is not "
            r'compatible with the column type `Int \| None`$',
        ):
            accts.update({'n': acct_counts(accts.acct)})

        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH,
            match=r"Column 'n': the value acct has type `String`, which is not compatible with the column type",
        ):
            accts.update({'n': accts.acct})

    def test_update_json_expr(self, db_root: DatabaseRoot) -> None:
        # An update expression's values aren't validated, so its type may declare no keys that the column's doesn't
        class Schema(TypedDict, total=False):
            a: str
            b: int

        t = pxt.create_table(db_root.make_catalog_path('test'), {'s': pxt.String, 'j': Schema | None})
        t.insert(s='x')
        t.update({'j': {'a': t.s}})  # omitting an optional key is fine
        assert t.collect()['j'] == [{'a': 'x'}]
        with pxt_raises(
            pxt.ErrorCode.TYPE_MISMATCH, match=r"Column 'j': the value .* is not compatible with the column type"
        ):
            t.update({'j': {'a': t.s, 'z': t.s}})

    def test_insert_pydantic_json(self, db_root: DatabaseRoot) -> None:
        # A nested model's values have exactly its fields, so it fits a dict schema that declares more, as optional
        class Schema(TypedDict, total=False):
            a: int
            b: str

        class Inner(pydantic.BaseModel):
            a: int

        class Row(pydantic.BaseModel):
            meta: Inner

        t = pxt.create_table(db_root.make_catalog_path('test'), {'meta': Schema})
        t.insert([Row(meta=Inner(a=1))])
        assert t.collect()['meta'] == [{'a': 1}]

        # but not one whose fields the schema doesn't declare
        class Inner2(pydantic.BaseModel):
            a: int
            z: int

        class Row2(pydantic.BaseModel):
            meta: Inner2

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match=r"has incompatible type `Inner2` for column 'meta'"):
            t.insert([Row2(meta=Inner2(a=1, z=2))])

    def test_validate_image(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        rows = read_data_file('imagenette2-160', 'manifest_bad.csv', ['img'])
        rows = [{'media': r['img'], 'is_bad_media': r['is_bad_image']} for r in rows]
        self.check_bad_media(p, rows, pxt.Image, validate_local_path=False)

        # with on_read validation, the error properties don't need the image in the select list
        t = pxt.create_table(p('on_read'), {'id': pxt.Int, 'img': pxt.Image | None}, media_validation='on_read')
        t.insert([{'id': 0, 'img': get_image_files()[0]}, {'id': 1, 'img': get_image_files(include_bad_image=True)[0]}])
        res = t.select(msg=t.img.errormsg, err=t.img.errortype).order_by(t.id).collect()
        assert res[0] == {'msg': None, 'err': None}
        assert 'Not a valid image' in res[1]['msg'] and res[1]['err'] == 'RequestError'
        assert t.where(t.img.errortype != None).select(t.id).collect()['id'] == [1]

    def test_validate_truncated_image(self, db_root: DatabaseRoot, tmp_path: Path) -> None:
        """An image with a valid header and incomplete pixel data is invalid."""
        p = db_root.make_catalog_path
        img_path = get_image_files()[0]
        truncated_path = tmp_path / 'truncated.jpg'
        truncated_path.write_bytes(Path(img_path).read_bytes()[:-1000])
        msg = 'Not a valid image: .*: image file is truncated .* Check that the file is complete'

        t = pxt.create_table(p('on_write'), {'img': pxt.Image | None}, media_validation='on_write')
        t.add_computed_column(w=t.img.width)
        for val in (str(truncated_path), truncated_path.read_bytes()):
            with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=f"Column 'img': {msg}"):
                t.insert([{'img': img_path}, {'img': val}])
        assert t.count() == 0
        status = t.insert([{'img': str(truncated_path)}], on_error='ignore')
        assert status.num_excs == 2
        row = t.select(t.img, t.w, msg=t.img.errormsg).collect()[0]
        assert row['img'] is None and row['w'] is None
        assert re.match(msg, row['msg']) is not None

        t = pxt.create_table(p('on_read'), {'id': pxt.Int, 'img': pxt.Image | None}, media_validation='on_read')
        validate_update_status(t.insert([{'id': 0, 'img': img_path}, {'id': 1, 'img': str(truncated_path)}]))
        rows = t.select(t.img, msg=t.img.errormsg, err=t.img.errortype).order_by(t.id).collect()
        assert rows[0]['img'].size == PIL.Image.open(img_path).size
        assert rows[0]['msg'] is None and rows[0]['err'] is None
        assert rows[1]['img'] is None and rows[1]['err'] == 'RequestError'
        assert re.match(msg, rows[1]['msg']) is not None
        # the error properties also work without the image in the select list
        assert re.match(msg, t.where(t.id == 1).select(msg=t.img.errormsg).collect()[0]['msg']) is not None
        assert t.where(t.img.errortype != None).select(t.id).collect()['id'] == [1]

    def test_validate_video(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        files = get_video_files(include_bad_video=True)
        rows = [{'media': f, 'is_bad_media': f.endswith('bad_video.mp4')} for f in files]
        self.check_bad_media(p, rows, pxt.Video, validate_local_path=db_root.id == 'local')

    def test_validate_audio(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        files = get_audio_files(include_bad_audio=True)
        rows = [{'media': f, 'is_bad_media': f.endswith('bad_audio.mp3')} for f in files]
        self.check_bad_media(p, rows, pxt.Audio, validate_local_path=db_root.id == 'local')

    def test_validate_docs(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('markitdown', 'mistune')

        valid_doc_paths = get_documents()
        invalid_doc_paths = [get_video_files()[0], get_audio_files()[0], get_image_files()[0]]
        doc_paths = valid_doc_paths + invalid_doc_paths
        is_valid = [True] * len(valid_doc_paths) + [False] * len(invalid_doc_paths)
        rows = [{'media': f, 'is_bad_media': not is_valid} for f, is_valid in zip(doc_paths, is_valid)]
        self.check_bad_media(p, rows, pxt.Document, validate_local_path=db_root.id == 'local')

    @rerun_on_network_error()
    def test_validate_external_url(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        rows = [
            {'media': 's3://open-images-dataset/validation/doesnotexist.jpg', 'is_bad_media': True},
            {'media': 'https://archive.random.org/download?file=2024-01-28.bin', 'is_bad_media': True},  # 403 error
            {'media': 's3://open-images-dataset/validation/3c02ca9ec9b2b77b.jpg', 'is_bad_media': True},  # wrong media
            # test s3 url
            {
                'media': 's3://multimedia-commons/data/videos/mp4/ffe/ff3/ffeff3c6bf57504e7a6cecaff6aefbc9.mp4',
                'is_bad_media': False,
            },
            # test http url
            {
                'media': 'https://raw.githubusercontent.com/pixeltable/pixeltable/d8b91c5/tests/data/videos/bangkok_half_res.mp4',
                'is_bad_media': False,
            },
        ]
        self.check_bad_media(p, rows, pxt.Video, validate_local_path=db_root.id == 'local')

    def test_file_paths(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'img': pxt.Image | None})

        # the localpath points to a loadable copy of the image: the original file locally, a fetched copy over
        # the proxy (whose name is a cache hash, not the source path)
        # File path contains unusual characters such as '#'
        path = TESTS_DIR / 'data/images/#_strange_file name!@$.jpg'
        validate_update_status(t.insert(img=str(path)), 1)
        # Run a query that selects both the image and its path, to ensure it's loadable
        res = reload_tester.run_query(t.select(t.img, path=t.img.localpath))
        if db_root.id == 'local':
            assert res[0]['path'] == str(path)
        else:
            assert PIL.Image.open(res[0]['path']).size == res[0]['img'].size

        # File path is a relative path
        validate_update_status(t.insert(img='tests/data/images/#_strange_file name!@$.jpg'), 1)
        res = reload_tester.run_query(t.select(t.img, path=t.img.localpath))
        if db_root.id == 'local':
            assert res[1]['path'] == str(Path('tests/data/images/#_strange_file name!@$.jpg').absolute())
        else:
            assert PIL.Image.open(res[1]['path']).size == res[1]['img'].size

    @pytest.mark.db_roots(
        'local', 'proxy', reason="copy_clip() runs in the database process, which can't see the client's temp dir"
    )
    def test_temp_dir_file_paths(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'video': pxt.Video})
        with tempfile.TemporaryDirectory() as tmp_dir:
            t.add_computed_column(clip=copy_clip(t.video, tmp_dir))
            video_path = Path(tmp_dir) / 'video.mp4'
            shutil.copy(get_video_files()[0], video_path)
            validate_update_status(t.insert(video=str(video_path)), 1)
            assert video_path.exists()

        res = t.select(video=t.video.localpath, clip=t.clip.localpath).collect()
        assert Path(res[0]['video']).exists()
        assert Path(res[0]['clip']).exists()

    def test_temp_dir_file_in_two_rows(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'id': pxt.Int, 'img': pxt.Image})
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_file = get_image_files()[0]
            img_path = Path(tmp_dir) / Path(img_file).name
            shutil.copy(img_file, img_path)
            validate_update_status(t.insert([{'id': 0, 'img': str(img_path)}, {'id': 1, 'img': str(img_path)}]), 2)

        res = t.select(img=t.img.localpath).collect()
        assert len(res) == 2
        paths = [Path(row['img']) for row in res]
        assert all(path.read_bytes() == Path(img_file).read_bytes() for path in paths)
        # locally both rows wait on one save; through the proxy, the client sends each row's file separately
        if db_root.id == 'local':
            assert paths[0] == paths[1]

    @pytest.mark.skipif(
        'PIXELTABLE_INPUT_MEDIA_DEST' in os.environ or 'PIXELTABLE_OUTPUT_MEDIA_DEST' in os.environ,
        reason='Specifying a default media destination disrupts the file cache counts',
    )
    # TODO: cannot be converted because it inspects the local file cache via FileCache and tbl._id
    @pytest.mark.db_roots('local', reason='inspects the local file cache via FileCache and tbl._id')
    @rerun_on_network_error()
    def test_create_s3_image_table(self, uses_db: None) -> None:
        tbl = pxt.create_table('test', {'img': pxt.Image | None})
        # this is needed because reload_db() doesn't call TableVersion.drop(), which would
        # clear the file cache
        # TODO: change reset_catalog() to drop tables
        FileCache.get().clear()
        cache_stats = FileCache.get().stats()
        assert cache_stats.num_requests == 0, f'{cache_stats} tbl_id={tbl._id}'
        # add computed column to make sure that external files are cached locally during insert
        tbl.add_computed_column(rotated=tbl.img.rotate(30), stored=True)
        urls = [
            's3://open-images-dataset/validation/3c02ca9ec9b2b77b.jpg',
            's3://open-images-dataset/validation/3c13e0015b6c3bcf.jpg',
            's3://open-images-dataset/validation/3ba5380490084697.jpg',
            's3://open-images-dataset/validation/3afeb4b34f90c0cf.jpg',
            's3://open-images-dataset/validation/3b07a2c0d5c0c789.jpg',
        ]

        validate_update_status(tbl.insert({'img': url} for url in urls), expected_rows=len(urls))
        # check that we populated the cache
        cache_stats = FileCache.get().stats()
        assert cache_stats.num_requests == len(urls), f'{cache_stats} tbl_id={tbl._id}'
        assert cache_stats.num_hits == 0
        assert FileCache.get().num_files() == len(urls)
        assert FileCache.get().num_files(tbl._id) == len(urls)
        assert FileCache.get().avg_file_size() > 0

        # query: we read from the cache
        _ = tbl.collect()
        cache_stats = FileCache.get().stats()
        assert cache_stats.num_requests == 2 * len(urls)
        assert cache_stats.num_hits == len(urls)

        # after clearing the cache, we need to re-fetch the files
        FileCache.get().clear()
        _ = tbl.collect()
        cache_stats = FileCache.get().stats()
        assert cache_stats.num_requests == len(urls)
        assert cache_stats.num_hits == 0

        # start with fresh client and FileCache instance to test FileCache initialization with pre-existing files
        reload_catalog()
        FileCache.init()
        t = pxt.get_table('test')
        _ = t.collect()
        cache_stats = FileCache.get().stats()
        assert cache_stats.num_requests == len(urls)
        assert cache_stats.num_hits == len(urls)

        # dropping the table also clears the file cache
        pxt.drop_table('test')
        cache_stats = FileCache.get().stats()
        assert cache_stats.total_size == 0

    def test_image_formats(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        tbl = pxt.create_table(p('test'), {'img': pxt.Image | None})
        files = [
            'sewing-threads.heic'  # HEIC format
        ]
        tbl.insert({'img': f'{TESTS_DIR}/data/images/{file}'} for file in files)

    @rerun_on_network_error()
    def test_video_url(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'payload': pxt.Int | None, 'video': pxt.Video | None}
        tbl = pxt.create_table(p('test'), schema)
        url = 's3://multimedia-commons/data/videos/mp4/ffe/ff3/ffeff3c6bf57504e7a6cecaff6aefbc9.mp4'
        tbl.insert(payload=1, video=url)
        row = tbl.select(tbl.video.fileurl, tbl.video.localpath).collect()[0]
        assert row['video_fileurl'] == url
        # row[1] contains valid path to an mp4 file
        local_path = row['video_localpath']
        assert os.path.exists(local_path) and os.path.isfile(local_path)
        with av.open(local_path) as container:
            assert container.streams.video[0].codec_context.name == 'h264'

    @rerun_on_network_error()
    def test_create_video_table(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        tbl = pxt.create_table(p('test_tbl'), {'payload': pxt.Int | None, 'video': pxt.Video | None})
        view = pxt.create_view(p('test_view'), tbl, iterator=legacy_frame_iterator(tbl.video))
        view.add_computed_column(c1=view.frame.rotate(30), stored=True)
        view.add_computed_column(c2=view.c1.rotate(40), stored=False)
        view.add_computed_column(c3=view.c2.rotate(50), stored=True)
        # a non-materialized column that refers to another non-materialized column
        view.add_computed_column(c4=view.c2.rotate(60), stored=False)

        # cols computed with window functions are stored by default
        view.add_computed_column(c5=self.window_fn(view.frame_idx, 1, group_by=view.video))

        # reload to make sure that metadata gets restored correctly
        reload_catalog()
        tbl = pxt.get_table(p('test_tbl'))
        view = pxt.get_table(p('test_view'))
        # we're inserting only a single row and the video column is not in position 0
        url = 's3://multimedia-commons/data/videos/mp4/ffe/ff3/ffeff3c6bf57504e7a6cecaff6aefbc9.mp4'
        status = tbl.insert(payload=1, video=url)
        assert status.num_excs == 0
        # * 2: we have 2 stored img cols
        check_media_store_count(view, view.count() * 2, db_root, default_output_dest=True)
        # also insert a local file
        tbl.insert(payload=1, video=get_video_files()[0])
        check_media_store_count(view, view.count() * 2, db_root, default_output_dest=True)

        # TODO: test inserting Nulls
        # status = tbl.insert(payload=1, video=None)
        # assert status.num_excs == 0

        # revert() clears stored images
        tbl.revert()
        tbl.revert()
        check_media_store_count(view, 0, db_root, default_output_dest=True)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'because the following columns depend on it:\nc1'):
            view.drop_column('frame')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'because the following columns depend on it:\nc5'):
            view.drop_column('frame_idx')

        # drop() clears stored images and the cache
        tbl.insert(payload=1, video=get_video_files()[0])
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match=r"the following depend on it: '.*test_view'"):
            pxt.drop_table(p('test_tbl'))
        pxt.drop_table(p('test_view'))
        pxt.drop_table(p('test_tbl'))
        check_media_store_count(view, 0, db_root, default_output_dest=True)

    @rerun_on_network_error()
    def test_video_urls(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        tbl = pxt.create_table(p('test'), {'video': pxt.Video | None})

        # create a list of uris with duplicates, to test the duplicate-handling logic of CachePrefetchNode
        uris = get_multimedia_commons_video_uris(n=pxt.exec.CachePrefetchNode.BATCH_SIZE * 2)
        uris = [uri for uri in uris for _ in range(10)]
        random.seed(0)
        random.shuffle(uris)

        # clearing the file cache here makes the tests fail on Windows
        # TODO: investigate why
        # FileCache.get().clear()  # make sure we need to download the files
        validate_update_status(tbl.insert({'video': uri} for uri in uris), expected_rows=len(uris))
        row = tbl.select(tbl.video.fileurl, tbl.video.localpath).head(1)[0]
        assert row['video_fileurl'] == uris[0]
        # tbl.video.localpath contains valid path to an mp4 file
        local_path = row['video_localpath']
        assert os.path.exists(local_path) and os.path.isfile(local_path)
        with av.open(local_path) as container:
            assert container.streams.video[0].codec_context.name == 'h264'

    def test_insert_nulls(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {
            'c1': pxt.String | None,
            'c2': pxt.Int | None,
            'c3': pxt.Float | None,
            'c4': pxt.Bool | None,
            'c5': pxt.Array[(2, 3), pxt.Int] | None,
            'c6': pxt.Json | None,
            'c7': pxt.Image | None,
            'c8': pxt.Video | None,
        }
        t = pxt.create_table(p('test1'), schema, _is_data_versioned=is_data_versioned)
        status = t.insert(c1='abc')
        assert status.num_rows == 1
        assert status.num_excs == 0

    def test_insert(self, db_root: DatabaseRoot, is_data_versioned: bool, fault_injection: None) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {
            'c1': pxt.String,
            'c2': pxt.Int,
            'c3': pxt.Float,
            'c4': pxt.Bool,
            'c5': pxt.Array[(2, 3), pxt.Int],
            'c6': pxt.Json,
            'c7': pxt.Image,
            'c8': pxt.Video,
            'c9': pxt.Timestamp,
        }
        tbl_name = p('test1')
        t = pxt.create_table(tbl_name, schema, _is_data_versioned=is_data_versioned)
        rows = create_table_data(t)
        status = t.insert(rows)
        assert t.count() == len(rows)
        assert status.num_rows == len(rows)
        assert status.num_excs == 0

        # alternate (**kwargs: Any) insert syntax
        status = t.insert(
            c1='string',
            c2=91,
            c3=1.0,
            c4=True,
            c5=np.ones((2, 3), dtype=np.dtype(np.int64)),
            c6={'key': 'val'},
            c7=get_image_files()[0],
            c8=get_video_files()[0],
            c9=datetime.datetime.now(tz=datetime.timezone.utc),
        )
        assert status.num_rows == 1
        assert status.num_excs == 0

        # a non-finite float is a valid Float value and survives the round trip
        status = t.insert([{**rows[0], 'c3': math.nan}, {**rows[0], 'c3': math.inf}])
        assert status.num_excs == 0
        c3_vals = t.select(t.c3).collect()['c3']
        assert any(math.isnan(val) for val in c3_vals)
        assert math.inf in c3_vals
        assert t.where(t.c3 == math.inf).count() == 1

        # drop column, then add it back; insert still works
        t.drop_column('c4')
        t.add_column(c4=pxt.Bool | None)
        reload_catalog()
        t = pxt.get_table(tbl_name)
        status = t.insert(rows)
        assert status.num_rows == len(rows)
        assert status.num_excs == 0

        # empty input
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot insert an empty sequence'):
            t.insert([])

        # missing column
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED) as exc_info:
            # drop first column
            col_names = list(rows[0].keys())[1:]
            new_rows = [{col_name: row[col_name] for col_name in col_names} for row in rows]
            t.insert(new_rows)
        assert 'Missing' in str(exc_info.value)

        # incompatible schema
        for (col_name, col_type), value_col_name in zip(
            schema.items(), ['c2', 'c3', 'c5', 'c5', 'c6', 'c9', 'c2', 'c2', 'c2']
        ):
            pxt.drop_table(tbl_name, if_not_exists='ignore')
            t = pxt.create_table(tbl_name, {col_name: col_type}, _is_data_versioned=is_data_versioned)
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected|not a valid Pixeltable JSON object'):
                t.insert({col_name: r[value_col_name]} for r in rows)

        # rows not list of dicts
        pxt.drop_table(tbl_name, if_not_exists='ignore')
        t = pxt.create_table(tbl_name, {'c1': pxt.String | None}, _is_data_versioned=is_data_versioned)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Unsupported data source type'):
            t.insert(['1'])  # xtype: ignore[list-item]
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'pass `list\(result_set\)`'):
            t.insert(t.collect())

        # bad null value
        pxt.drop_table(tbl_name, if_not_exists='ignore')
        t = pxt.create_table(tbl_name, {'c1': pxt.String}, _is_data_versioned=is_data_versioned)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, guide='tables') as exc_info:
            t.insert(c1=None)
        assert 'expected non-None' in str(exc_info.value)
        # a value of another type
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Error in column c1: .*\nRow: \{'c1': 1\}$"):
            t.insert(c1=1)

        # The insert source validation should happen before the (potentially expensive) plan is executed.
        bad_rows = [{'c1': f'row {i}'} for i in range(2500)]
        del bad_rows[1500]['c1']
        row_count = t.count()
        if db_root.id == 'local':
            fault = ExceptionFault(RuntimeError('Insert plan ran before source validation'))
            get_runtime().fault_manager.inject_fault(FaultLocation.EXEC_ROW_DATA_BEFORE_READ, fault)
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'Missing required column\(s\) \(c1\) in row \{\}'):
            t.insert(bad_rows)
        assert t.count() == row_count
        if db_root.id == 'local':
            fault.assert_count(0)
            get_runtime().fault_manager.remove_fault(FaultLocation.EXEC_ROW_DATA_BEFORE_READ)

        # wrong array shape
        pxt.drop_table(tbl_name, if_not_exists='ignore')
        t = pxt.create_table(
            tbl_name, {'c5': pxt.Array[(2, 3), np.float32] | None}, _is_data_versioned=is_data_versioned
        )
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected numpy.ndarray\(\(2, 3\)'):
            t.insert(c5=np.ndarray((3, 2), dtype=np.float32))

        # bad array literal
        pxt.drop_table(tbl_name, if_not_exists='ignore')
        t = pxt.create_table(tbl_name, {'c5': pxt.Array[pxt.Int] | None}, _is_data_versioned=is_data_versioned)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected numpy.ndarray of dtype int64'):
            t.insert(c5=np.ndarray((3, 2), dtype=np.float32))

        # bad array literal
        pxt.drop_table(tbl_name, if_not_exists='ignore')
        t = pxt.create_table(tbl_name, {'c5': pxt.Array | None}, _is_data_versioned=is_data_versioned)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'expected numpy.ndarray, got'):
            t.insert(c5=8)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='unsupported dtype'):
            t.insert(c5=np.ndarray((3, 2), dtype=np.complex128))  # unsupported dtype

        # test that insert skips expression evaluation for
        # any columns that are not part of the current schema.
        t = pxt.create_table(p('test'), {'str_col': pxt.String | None}, _is_data_versioned=is_data_versioned)
        t.add_computed_column(bad=raises_when_evaluated(t.str_col))  # Succeeds because the table has no data
        t.drop_column('bad')
        t.insert(str_col='Hello there.')  # Succeeds because column 'bad' is dropped
        pxt.drop_table(p('test'))

    def test_insert_string_with_null(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.String | None}, _is_data_versioned=is_data_versioned)

        t.insert([{'c1': 'this is a python\x00string'}])
        assert t.count() == 1
        for tup in t.collect():
            assert tup['c1'] == 'this is a python string'

    def test_query(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        col_names = ['c1', 'c2', 'c3', 'c4', 'c5']
        t = make_tbl(p('test'), col_names, is_data_versioned=is_data_versioned)
        rows = create_table_data(t)
        t.insert(rows)
        _ = t.show(n=0)

        # test querying existing table
        reload_catalog()
        t2 = pxt.get_table(p('test'))
        _ = t2.show(n=0)

    def test_batch_update(self, test_tbl: pxt.Table, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        num_rows = t.count()
        # update existing rows
        validate_update_status(t.batch_update([{'c1': '1', 'c2': 1}, {'c1': '2', 'c2': 2}]), expected_rows=2)
        assert t.count() == num_rows  # make sure we didn't lose any rows
        assert t.where(t.c2 == 1).collect()[0]['c1'] == '1'
        assert t.where(t.c2 == 2).collect()[0]['c1'] == '2'
        # the same, but with _rowid; a data-versioned table numbers its rows sequentially from 0
        if is_data_versioned:
            validate_update_status(
                t.batch_update([{'c1': 'one', '_rowid': (1,)}, {'c1': 'two', '_rowid': (2,)}]), expected_rows=2
            )
            assert t.count() == num_rows  # make sure we didn't lose any rows
            assert t.where(t.c2 == 1).collect()[0]['c1'] == 'one'
            assert t.where(t.c2 == 2).collect()[0]['c1'] == 'two'

        # unknown primary key: raise error
        with pxt_raises(pxt.ErrorCode.ROW_NOT_FOUND) as exc_info:
            _ = t.batch_update([{'c1': 'eins', 'c2': 1}, {'c1': 'zweihundert', 'c2': 200}], if_not_exists='error')
        assert '1 row(s) not found' in str(exc_info.value).lower()

        # unknown primary key: ignore
        validate_update_status(
            t.batch_update([{'c1': 'eins', 'c2': 1}, {'c1': 'zweihundert', 'c2': 200}], if_not_exists='ignore'),
            expected_rows=1,
        )
        assert t.count() == num_rows  # make sure we didn't lose any rows
        assert t.where(t.c2 == 1).collect()[0]['c1'] == 'eins'
        assert t.where(t.c2 == 200).count() == 0

        # unknown primary key: insert
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'Missing required column\(s\) \(c3, c4, c5, c6, c7\)'):
            t.batch_update([{'c1': 'zwei', 'c2': 2}, {'c1': 'zweihundert', 'c2': 200}], if_not_exists='insert')
        assert t.count() == num_rows
        assert t.where(t.c2 == 2).collect()[0]['c1'] != 'zwei'

        vals = {'c3': 2.0, 'c4': True, 'c5': datetime.datetime(2024, 7, 1), 'c6': {}, 'c7': {}}
        validate_update_status(
            t.batch_update(
                [{'c1': 'zwei', 'c2': 2, **vals}, {'c1': 'zweihundert', 'c2': 200, **vals}], if_not_exists='insert'
            ),
            expected_row_counts=RowCountStats(inserted_rows=1, updated_rows=1),
            expected_cascade_row_counts=RowCountStats(),
        )
        assert t.count() == num_rows + 1
        assert t.where(t.c2 == 2).collect()[0]['c1'] == 'zwei'
        assert t.where(t.c2 == 200).collect()[0]['c1'] == 'zweihundert'

        # test composite primary key
        schema: dict[str, Any] = {'c1': pxt.String, 'c2': pxt.Int, 'c3': pxt.Float | None}
        t = pxt.create_table(p('composite'), schema, primary_key=['c1', 'c2'], _is_data_versioned=is_data_versioned)
        rows = [{'c1': str(i), 'c2': i, 'c3': float(i)} for i in range(10)]
        validate_update_status(t.insert(rows), expected_rows=10)

        validate_update_status(
            t.batch_update([{'c1': '1', 'c2': 1, 'c3': 2.0}, {'c1': '2', 'c2': 2, 'c3': 3.0}]), expected_rows=2
        )
        assert t.count() == len(rows)
        assert t.where(t.c2 == 1).collect()[0]['c3'] == 2.0
        assert t.where(t.c2 == 2).collect()[0]['c3'] == 3.0

        if is_data_versioned:
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
                # can't mix _rowid with primary key
                _ = t.batch_update([{'c1': '1', 'c2': 1, 'c3': 2.0, '_rowid': (1,)}])
            assert "'c1' is a primary key column" in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # bad literal
            _ = t.batch_update([{'c2': 1, 'c3': 'a'}])
        assert "Column 'c3': value is not a valid literal for this column" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            # missing primary key column
            t.batch_update([{'c1': '1', 'c3': 2.0}])
        assert "primary key column(s) 'c2' missing" in str(exc_info.value).lower()

        # table without primary key
        t2 = pxt.create_table(p('no_pk'), schema, _is_data_versioned=is_data_versioned)
        validate_update_status(t2.insert(rows), expected_rows=10)
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT) as exc_info:
            _ = t2.batch_update([{'c1': '1', 'c2': 1, 'c3': 2.0}])
        assert 'must have primary key for batch update' in str(exc_info.value).lower()

        # updating with _rowid still works on a data-versioned table
        if is_data_versioned:
            validate_update_status(
                t2.batch_update([{'c1': 'one', '_rowid': (1,)}, {'c1': 'two', '_rowid': (2,)}]), expected_rows=2
            )
            assert t2.count() == len(rows)
            assert t2.where(t2.c2 == 1).collect()[0]['c1'] == 'one'
            assert t2.where(t2.c2 == 2).collect()[0]['c1'] == 'two'
            with pxt_raises(pxt.ErrorCode.INTERNAL_ERROR, match='Malformed batch update'):
                # some rows are missing rowids
                _ = t2.batch_update([{'c1': 'one', '_rowid': (1,)}, {'c1': 'two'}])
        else:
            # an operational table's rowids are random UUIDs that callers can't obtain
            for tbl in (t, t2):
                with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='_rowid is not supported'):
                    _ = tbl.batch_update([{'c1': 'one', '_rowid': (uuid.uuid4(),)}])
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='_rowid is not supported'):
                # also when only a later row has _rowid
                _ = t.batch_update([{'c1': '1', 'c2': 1, 'c3': 5.0}, {'c1': '2', 'c2': 2, 'c3': 6.0, '_rowid': (1,)}])
            assert t.where(t.c2 == 1).collect()[0]['c3'] == 2.0

        # update with SQL-expressible computed columns
        t = pxt.create_table(
            p('cascade_test'),
            {'id': pxt.Int, 'val': pxt.String | None, 'num': pxt.Float | None},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(val_upper=t.val.upper())
        t.add_computed_column(num_x2=t.num * 2)
        t.insert([{'id': 1, 'val': 'hello', 'num': 1.0}, {'id': 2, 'val': 'world', 'num': 2.0}])
        validate_update_status(
            t.batch_update([{'id': 1, 'val': 'updated', 'num': 10.0}, {'id': 2, 'val': 'changed', 'num': 20.0}]),
            expected_rows=2,
        )
        res = t.order_by(t.id).collect()
        assert res[0].items() >= {'id': 1, 'val_upper': 'UPDATED', 'num_x2': 20.0}.items()
        assert res[1].items() >= {'id': 2, 'val_upper': 'CHANGED', 'num_x2': 40.0}.items()

    def test_update(
        self, test_tbl: pxt.Table, small_img_tbl: pxt.Table, db_root: DatabaseRoot, is_data_versioned: bool
    ) -> None:
        t = test_tbl

        def current_rows() -> list[dict[str, Any]]:
            """t's non-computed columns, in a form that can be re-inserted."""
            col_names = [name for name, md in t.get_metadata()['columns'].items() if not md['is_computed']]
            return list(t.select(*[t[name] for name in col_names]).collect())

        def restore(rows: list[dict[str, Any]]) -> None:
            """Undo the preceding update; an operational table has no history to revert to."""
            if is_data_versioned:
                t.revert()
            else:
                t.delete()
                validate_update_status(t.insert(rows), expected_rows=len(rows))

        # update every type with a literal
        test_cases = [
            ('c1', 'new string'),
            ('c1', Path('a.txt')),
            # TODO: ('c1n', None),
            ('c3', -1.0),
            ('c4', True),
            ('c5', datetime.datetime.now()),
            ('c6', [{'x': 1, 'y': 2}]),
            ('c6', {'path': Path('a.txt')}),
        ]
        count = t.count()
        for col_name, literal in test_cases:
            rows = current_rows()
            status = t.update({col_name: literal}, where=t.c3 < 10.0)
            assert status.num_rows == 10
            assert status.updated_cols == [f'{t._name()}.{col_name}']
            assert t.count() == count
            restore(rows)

        # exchange two columns
        t.add_column(float_col=pxt.Float | None)
        t.update({'float_col': 1.0})
        float_col_vals = t.order_by(t.c2).select(t.float_col).collect().to_pandas()['float_col']
        c3_vals = t.order_by(t.c2).select(t.c3).collect().to_pandas()['c3']
        assert np.all(float_col_vals == pd.Series([1.0] * t.count()))
        rows = current_rows()
        t.update({'c3': t.float_col, 'float_col': t.c3})
        assert np.all(t.order_by(t.c2).select(t.c3).collect().to_pandas()['c3'] == float_col_vals)
        assert np.all(t.order_by(t.c2).select(t.float_col).collect().to_pandas()['float_col'] == c3_vals)
        restore(rows)

        # update column that is used in computed cols
        t.add_computed_column(computed1=t.c3 + 1)
        t.add_computed_column(computed2=t.computed1 + 1)
        t.add_computed_column(computed3=t.c3 + 3)

        assert t.where(t.c3 < 10.0).count() == 10
        assert t.where(t.c3 == 10.0).count() == 1
        # update to a value that also satisfies the where clause
        status = t.update({'c3': 0.0}, where=t.c3 < 10.0)
        assert status.num_rows == 10
        assert set(status.updated_cols) == {
            'test_tbl.c3',
            'test_tbl.computed1',
            'test_tbl.computed2',
            'test_tbl.computed3',
        }
        assert t.where(t.c3 < 10.0).count() == 10
        assert t.where(t.c3 == 0.0).count() == 10
        assert np.all(t.order_by(t.computed1).collect().to_pandas()['computed1'][:10] == pd.Series([1.0] * 10))
        assert np.all(t.order_by(t.computed2).collect().to_pandas()['computed2'][:10] == pd.Series([2.0] * 10))
        assert np.all(t.order_by(t.computed3).collect().to_pandas()['computed3'][:10] == pd.Series([3.0] * 10))

        # bad update spec
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='dict key'):
            t.update({1: 1})  # type: ignore[dict-item]

        # key is a str but not a valid identifier
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='invalid column name'):
            t.update({'c 1': 1})

        # unknown column
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column: unknown'):
            t.update({'unknown': 1})

        # incompatible type
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='not compatible'):
            t.update({'c1': 1})

        # can't update primary key
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='primary key'):
            t.update({'c2': 1})

        # can't update computed column
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='is computed'):
            t.update({'computed1': 1})

        # non-expr
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not a recognized'):
            t.update({'c3': lambda c3: math.sqrt(c3)})

        # uncalled method
        c1_vals = t.order_by(t.c2).select(t.c1).collect()['c1']
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r'c1\.upper is the method upper\(\)'):
            t.update({'c1': t.c1.upper})
        assert t.order_by(t.c2).select(t.c1).collect()['c1'] == c1_vals

        # non-Predicate filter
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION, match=r'`where` argument must be a valid Pixeltable expression'
        ):
            t.update({'c3': 1.0}, where=lambda c2: c2 == 10)  # type: ignore[arg-type]

        # uncalled method in filter
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r'c1\.upper is the method upper\(\)'):
            t.update({'c3': 1.0}, where=t.c1.upper == 'a')

        img_t = small_img_tbl

        # filter not expressible in SQL
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='not expressible'):
            img_t.update({'split': 'train'}, where=img_t.img.width > 100)

        # with one primary key column, the suggested isin() selects the rows
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=re.escape('then pass `where=t.c2.isin(keys)`'), guide='tables'
        ):
            t.update({'c3': -1.0}, where=square(t.c2) > 9000)
        keys = t.where(square(t.c2) > 9000).select(t.c2).collect()['c2']
        t.update({'c3': -1.0}, where=t.c2.isin(keys))
        assert t.where(t.c3 == -1.0).order_by(t.c2).select(t.c2).collect()['c2'] == [95, 96, 97, 98, 99]

    def test_batch_update_computed_pk(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('computed_pk'),
            {'id': {'value': pxtf.uuid.uuid7(), 'primary_key': True}, 'caption': pxt.String | None},
            _is_data_versioned=is_data_versioned,
        )
        validate_update_status(t.insert([{'caption': 'first'}]), expected_rows=1)
        row_id = t.select(t.id).head(1)[0]['id']

        validate_update_status(t.batch_update([{'id': row_id, 'caption': 'second'}]), expected_rows=1)
        assert t.where(t.id == row_id).collect()[0]['caption'] == 'second'

        # writing the key itself is still refused
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='is computed'):
            t.update({'id': row_id})

    def test_batch_update_return_rows(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Coverage for the `return_rows` parameter on Table.batch_update().

        To keep this test focused on `return_rows` itself, the test table has no computed columns.
        """
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test_batch_update_return_rows'),
            {'id': pxt.Int, 'val': pxt.Int, 'name': pxt.String | None},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        initial_rows = [
            {'id': 1, 'val': 10, 'name': 'a'},
            {'id': 2, 'val': 20, 'name': 'b'},
            {'id': 3, 'val': 30, 'name': 'c'},
        ]
        t.insert(initial_rows)

        def restore() -> None:
            """Undo the preceding update; an operational table has no history to revert to."""
            if is_data_versioned:
                t.revert()
            else:
                t.delete()
                t.insert(initial_rows)

        # default: return_rows=False -> status.rows is None
        status = t.batch_update([{'id': 1, 'name': 'x'}])
        assert status.rows is None
        restore()

        # return_rows=True with two updated rows: each affected row appears in status.rows with
        # its new value, and unchanged columns are present too.
        status = t.batch_update([{'id': 1, 'val': 100}, {'id': 3, 'val': 300}], return_rows=True)
        assert status.rows is not None
        assert len(status.rows) == 2 == status.num_rows
        rows_by_id = {r['id']: r for r in status.rows}
        assert rows_by_id[1]['val'] == 100
        assert rows_by_id[1]['name'] == 'a'  # unchanged
        assert rows_by_id[3]['val'] == 300
        assert rows_by_id[3]['name'] == 'c'  # unchanged
        restore()

        # return_rows=True with if_not_exists='insert': mix of updates and inserts. The inserted
        # rows must also surface in status.rows - this is what the `to_cascade` rows-preservation
        # fix unblocks (without it, the insert fallback's rows would be dropped on the way back).
        status = t.batch_update(
            [
                {'id': 1, 'val': 1000, 'name': 'updated'},  # existing -> update
                {'id': 4, 'val': 40, 'name': 'd'},  # new -> insert
            ],
            if_not_exists='insert',
            return_rows=True,
        )
        assert status.rows is not None
        assert len(status.rows) == 2
        rows_by_id = {r['id']: r for r in status.rows}
        # the updated row
        assert rows_by_id[1]['val'] == 1000
        assert rows_by_id[1]['name'] == 'updated'
        # the inserted row
        assert rows_by_id[4]['val'] == 40
        assert rows_by_id[4]['name'] == 'd'
        restore()

        # the parameters after rows are keyword-only
        with pytest.raises(TypeError, match='takes 2 positional arguments but 3 were given'):
            t.batch_update([{'id': 1, 'name': 'pos'}], False)  # type: ignore[arg-type, misc]

    def test_insert_if_exists(self, db_root: DatabaseRoot, is_data_versioned: bool, tmp_path: Path) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test'),
            {'id': pxt.Int, 'name': pxt.String, 'img': pxt.Image | None},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(tag=random_value(t.name))
        t.add_computed_column(checked=refuse_x(t.name))
        t.insert([{'id': 1, 'name': 'a'}, {'id': 2, 'name': 'b'}])
        tags = {r['id']: r['tag'] for r in t.select(t.id, t.tag).collect()}

        # the row with an existing key is skipped without evaluating its computed columns, where refuse_x() would fail
        status = t.insert([{'id': 1, 'name': 'x'}, {'id': 3, 'name': 'c'}], if_exists='ignore', return_rows=True)
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (1, 1)
        assert status.rows is not None and [r['id'] for r in status.rows] == [3]
        assert t.where(t.id == 1).select(t.name, t.tag).collect()[0] == {'name': 'a', 'tag': tags[1]}
        # running the same call again inserts nothing
        status = t.insert([{'id': 1, 'name': 'x'}, {'id': 3, 'name': 'c'}], if_exists='ignore', return_rows=True)
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (0, 2)
        assert status.rows == []
        assert t.count() == 3

        # if several rows share a new key, the first one is inserted
        status = t.insert([{'id': 6, 'name': 'f'}, {'id': 6, 'name': 'f2'}], if_exists='ignore')
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (1, 1)
        assert t.where(t.id == 6).select(t.name).collect()['name'] == ['f']

        # the single-row form
        status = t.insert(id=7, name='g', if_exists='ignore')
        assert status.num_rows == 1
        status = t.insert(id=7, name='x', if_exists='ignore')
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (0, 1)

        # a CSV file
        csv_path = tmp_path / 'rows.csv'
        csv_path.write_text('id,name\n1,x\n8,h\n', encoding='utf-8')
        status = t.insert(str(csv_path), if_exists='ignore')
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (1, 1)
        assert t.where(t.id == 8).select(t.name).collect()['name'] == ['h']

        # a query
        src = pxt.create_table(p('src'), {'id': pxt.Int, 'name': pxt.String})
        src.insert([{'id': 2, 'name': 'x'}, {'id': 9, 'name': 'i'}])
        status = t.insert(src.select(src.id, src.name), if_exists='ignore')
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (1, 1)
        assert t.where(t.id == 2).select(t.name).collect()['name'] == ['b']

        # a deleted row no longer exists
        t.where(t.id == 3).delete()
        status = t.insert([{'id': 3, 'name': 'c2'}], if_exists='ignore')
        assert status.num_rows == 1
        assert t.where(t.id == 3).select(t.name).collect()['name'] == ['c2']

        # a new row may contain media
        img = get_image_files()[0]
        t.insert([{'id': 10, 'name': 'j', 'img': img}], if_exists='ignore')
        assert t.where(t.id == 10).select(t.img).collect()[0]['img'] is not None

        # if_exists='error' (the default) refuses an existing key
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match='Duplicate primary key value'):
            t.insert([{'id': 1, 'name': 'a'}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="if_exists must be 'error' or 'ignore'"):
            t.insert([{'id': 1, 'name': 'a'}], if_exists='update')  # type: ignore[call-overload]

        if is_data_versioned:
            # a view sees the inserted rows; views of operational tables are not supported yet (PXT-1101)
            v = pxt.create_view(p('test_view'), t)
            t.insert([{'id': 1, 'name': 'x'}, {'id': 11, 'name': 'k'}], if_exists='ignore')
            assert v.where(v.id == 11).count() == 1

        # a composite key with a timestamp
        ts = datetime.datetime(2024, 1, 1, 12, 0)
        pairs = pxt.create_table(
            p('pairs'),
            {'at': pxt.Timestamp, 'b': pxt.String, 'v': pxt.Int},
            primary_key=['at', 'b'],
            _is_data_versioned=is_data_versioned,
        )
        pairs.insert([{'at': ts, 'b': 'x', 'v': 1}])
        status = pairs.insert([{'at': ts, 'b': 'x', 'v': 9}, {'at': ts, 'b': 'y', 'v': 2}], if_exists='ignore')
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (1, 1)
        assert pairs.order_by(pairs.b).select(pairs.b, pairs.v).collect()['v'] == [1, 2]

        # string keys that are longer than the prefix in a data-versioned table's unique index
        long_keys = pxt.create_table(
            p('long_keys'), {'s': pxt.String, 'v': pxt.Int}, primary_key='s', _is_data_versioned=is_data_versioned
        )
        status1 = long_keys.insert(
            [{'s': 'a' * 256 + 'x', 'v': 1}, {'s': 'a' * 256 + 'y', 'v': 2}, {'s': 'b', 'v': 3}], if_exists='ignore'
        )
        status2 = long_keys.insert([{'s': 'a' * 256 + 'z', 'v': 4}, {'s': 'b', 'v': 5}], if_exists='ignore')
        counts = [(status.num_rows, status.row_count_stats.skipped_rows) for status in (status1, status2)]
        if is_data_versioned:
            # the index stores the first 256 characters, so the three long keys are one key
            assert counts == [(2, 1), (0, 2)]
            assert long_keys.count() == 2
        else:
            assert counts == [(3, 0), (1, 1)]
            assert long_keys.count() == 4

        # a null key from a query matches no stored key
        null_keys = pxt.create_table(p('null_keys'), {'s': pxt.String | None, 'v': pxt.Int})
        null_keys.insert([{'s': None, 'v': 6}, {'s': 'b', 'v': 7}, {'s': 'c', 'v': 8}])
        status = long_keys.insert(null_keys.select(null_keys.s, null_keys.v), if_exists='ignore')
        assert status.row_count_stats.skipped_rows == 1
        assert long_keys.where(long_keys.s == 'c').select(long_keys.v).collect()['v'] == [8]

        # a table without a primary key
        no_pk = pxt.create_table(p('no_pk'), {'id': pxt.Int}, _is_data_versioned=is_data_versioned)
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="if_exists='ignore' matches rows by primary key"):
            no_pk.insert([{'id': 1}], if_exists='ignore')

        # a Json key
        json_key = pxt.create_table(
            p('json_key'), {'k': pxt.Json, 'v': pxt.Int}, primary_key='k', _is_data_versioned=is_data_versioned
        )
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="does not support the Json primary key column 'k'"):
            json_key.insert([{'k': {'a': 1}, 'v': 1}], if_exists='ignore')

    def test_insert_if_exists_many_keys(self, db_root: DatabaseRoot) -> None:
        # 4 key columns for each of 20,000 keys exceed Postgres's limit of 65535 bind parameters per statement
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test'),
            {'a': pxt.Int, 'b': pxt.Int, 'c': pxt.Int, 'd': pxt.Int, 'name': pxt.String},
            primary_key=['a', 'b', 'c', 'd'],
        )
        rows = [{'a': i, 'b': i + 1, 'c': i + 2, 'd': i + 3, 'name': 'x'} for i in range(20_000)]
        status = t.insert(rows, if_exists='ignore')
        assert status.num_rows == 20_000
        status = t.insert(rows, if_exists='ignore')
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (0, 20_000)
        assert t.count() == 20_000

        # the same keys from a query
        copy = pxt.create_table(
            p('copy'),
            {'a': pxt.Int, 'b': pxt.Int, 'c': pxt.Int, 'd': pxt.Int, 'name': pxt.String},
            primary_key=['a', 'b', 'c', 'd'],
        )
        copy.insert([rows[0]])
        status = copy.insert(t.select(t.a, t.b, t.c, t.d, t.name), if_exists='ignore')
        assert (status.num_rows, status.row_count_stats.skipped_rows) == (19_999, 1)
        assert copy.count() == 20_000

    def test_update_return_rows(
        self, db_root: DatabaseRoot, is_data_versioned: bool, local_embed: pxt.Function
    ) -> None:
        """Coverage for the `return_rows` parameter on Table.update()."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test_update_return_rows'),
            {'id': pxt.Int, 'val': pxt.Int, 'name': pxt.String | None},
            _is_data_versioned=is_data_versioned,
        )
        initial_rows = [
            {'id': 1, 'val': 10, 'name': 'a'},
            {'id': 2, 'val': 20, 'name': 'b'},
            {'id': 3, 'val': 30, 'name': 'c'},
        ]
        t.insert(initial_rows)
        t.add_computed_column(val_plus_one=t.val + 1)
        t.add_embedding_index('name', idx_name='name_idx', string_embed=local_embed)

        def restore() -> None:
            """Undo the preceding update; an operational table has no history to revert to."""
            if is_data_versioned:
                t.revert()
            else:
                t.delete()
                t.insert(initial_rows)

        # default: return_rows=False -> status.rows is None
        status = t.update({'name': 'x'})
        assert status.rows is None
        restore()

        # return_rows=True with a literal value, no where: every row in status.rows has the new value
        status = t.update({'name': 'updated'}, return_rows=True)
        assert status.rows is not None
        assert len(status.rows) == 3 == status.num_rows
        assert all(r['name'] == 'updated' for r in status.rows)
        # the dicts also include the unchanged columns
        assert {r['id'] for r in status.rows} == {1, 2, 3}
        assert {r['val'] for r in status.rows} == {10, 20, 30}
        restore()

        # return_rows=True with a where filter: only the filtered rows are returned
        status = t.update({'name': 'filtered'}, where=t.val >= 20, return_rows=True)
        assert status.rows is not None
        assert len(status.rows) == 2 == status.num_rows
        assert all(r['name'] == 'filtered' for r in status.rows)
        assert {r['val'] for r in status.rows} == {20, 30}
        restore()

        # return_rows=True: the recomputed computed column is reflected in the dict
        status = t.update({'val': 100}, where=t.id == 1, return_rows=True)
        assert status.rows is not None
        assert len(status.rows) == 1
        assert status.rows[0]['val'] == 100
        assert status.rows[0]['val_plus_one'] == 101  # recomputed
        # the value of an index on a column that wasn't updated is also included
        assert status.rows[0]['name:name_idx'] is not None
        restore()

        # backward compatibility: positional where still works
        status = t.update({'name': 'pos'}, t.id == 3)
        assert status.rows is None  # default return_rows=False
        assert status.num_rows == 1

    def test_cascading_update(self, test_tbl: pxt.InsertableTable, is_data_versioned: bool) -> None:
        t = test_tbl
        t.add_computed_column(d1=t.c3 - 1)
        # add column that can be updated
        t.add_column(c10=pxt.Float | None)
        t.update({'c10': t.c3})
        # computed column that depends on two columns: exercise duplicate elimination during query construction
        t.add_computed_column(d2=t.c3 - t.c10)
        r1 = t.where(t.c2 < 5).select(t.c3 + 1.0, t.c10 - 1.0, t.c3, 2.0).order_by(t.c2).collect()
        t.update({'c4': True, 'c3': t.c3 + 1.0, 'c10': t.c10 - 1.0}, where=t.c2 < 5)
        r2 = t.where(t.c2 < 5).select(t.c3, t.c10, t.d1, t.d2).order_by(t.c2).collect()
        assert_resultset_eq(r1, r2)

        # batch_update of only one of d2's inputs: the other one must still be read; d3 nests a SQL-expressible
        # subexpr of the updated col inside a Python UDF, which must see the new value
        t.add_computed_column(d3=halve(t.c3 - t.c10))
        t.batch_update([{'c2': i, 'c3': 100.0 + i} for i in range(5)])
        r3 = t.where(t.c2 < 5).select(t.c3 - 1.0, t.c3 - t.c10, (t.c3 - t.c10) / 2).order_by(t.c2).collect()
        r4 = t.where(t.c2 < 5).select(t.d1, t.d2, t.d3).order_by(t.c2).collect()
        assert_resultset_eq(r3, r4)

    def test_update_edge_cases(
        self, db_root: DatabaseRoot, sample_file_server: SampleFileServer, is_data_versioned: bool
    ) -> None:
        """Update behavior around unchanged columns, nulls, empty updates and per-row errors."""
        p = db_root.make_catalog_path
        img_files = [sample_file_server.url(f, db_root) for f in get_image_files()[:4]]
        t = pxt.create_table(
            p('op_update'),
            {'id': pxt.Int, 'val': pxt.Int | None, 'j': pxt.Json | None, 'img': pxt.Image | None},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )

        t.add_computed_column(inv=reciprocal(t.val))
        t.insert({'id': i, 'val': i + 1, 'j': {'a': i}, 'img': img_files[i]} for i in range(4))

        # an update never changes the columns it wasn't asked to change, media columns included
        validate_update_status(t.update({'val': 10}, where=t.id == 0), expected_rows=1)
        assert t.where(t.img != None).count() == 4
        assert all(r['img'].size is not None for r in t.select(t.img).collect())
        validate_update_status(t.update({'img': None}, where=t.id == 1), expected_rows=1)
        assert t.where(t.img == None).count() == 1

        # a JSON None is stored as a SQL NULL, not as a JSON 'null'
        validate_update_status(t.update({'j': None}, where=t.id == 2), expected_rows=1)
        assert t.where(t.j == None).count() == 1
        validate_update_status(t.update({'j': {'b': 1}}, where=t.id == 2), expected_rows=1)
        assert t.where(t.id == 2).collect()[0]['j'] == {'b': 1}

        # an update that sets no columns still matches and returns the rows
        validate_update_status(t.update({}, where=t.id == 2), expected_rows=1)
        status = t.batch_update([{'id': 2}], return_rows=True)
        validate_update_status(status, expected_rows=1)
        assert status.rows is not None and status.rows[0]['j'] == {'b': 1}

        # an error in a recomputed column is recorded on the affected row only
        status = t.update({'val': 0}, where=t.id == 3)
        assert status.num_excs == 1
        assert status.cols_with_excs == ['op_update.inv']
        assert t.where(t.inv.errortype != None).count() == 1
        assert t.where(t.id == 0).collect()[0]['inv'] == 0.1

        # batch_update() fails on an error in a recomputed column and changes no row
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'reciprocal.* encountered exception ZeroDivisionError'
        ):
            t.batch_update([{'id': 0, 'val': 0}])
        assert t.where(t.id == 0).collect()[0]['inv'] == 0.1

        # the same error in an inserted row also undoes the update of the existing row
        num_rows = t.count()
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'reciprocal.* encountered exception ZeroDivisionError'
        ):
            t.batch_update([{'id': 0, 'val': 5}, {'id': 1000, 'val': 0}], if_not_exists='insert')
        assert t.count() == num_rows
        assert t.where(t.id == 0).collect()[0]['inv'] == 0.1

        # an error in a view's computed column is stored in the view
        if is_data_versioned:  # TODO(PXT-1101): update operational tables with views
            t.drop_column('inv')
            t.update({'val': 1}, where=t.id == 3)
            v = pxt.create_view(p('op_update_view'), t)
            v.add_computed_column(inv=reciprocal(v.val))
            status = t.batch_update([{'id': 0, 'val': 0}, {'id': 1000, 'val': 0}], if_not_exists='insert')
            assert status.num_excs == 2
            assert status.cols_with_excs == ['op_update_view.inv']
            assert t.where(t.val == 0).select(t.id).order_by(t.id).collect()['id'] == [0, 1000]
            assert v.where(v.inv.errortype != None).select(v.id).order_by(v.id).collect()['id'] == [0, 1000]

    @pytest.mark.parametrize('method', ['update', 'batch_update'])
    @pytest.mark.parametrize('media_validation', ['on_write', 'on_read'])
    def test_update_media(
        self,
        db_root: DatabaseRoot,
        sample_file_server: SampleFileServer,
        is_data_versioned: bool,
        method: Literal['update', 'batch_update'],
        media_validation: Literal['on_write', 'on_read'],
    ) -> None:
        """Updating a media column stores each kind of value and recomputes the columns computed from it."""
        p = db_root.make_catalog_path
        img_path = get_image_files()[0]
        img_size = PIL.Image.open(img_path).size
        url_img_path = next(f for f in get_image_files() if PIL.Image.open(f).size != img_size)
        url_img_size = PIL.Image.open(url_img_path).size
        img_url = sample_file_server.url(url_img_path, db_root)
        t = pxt.create_table(
            p('media_update'),
            {'id': pxt.Int, 'img': pxt.Image | None, 'n': pxt.Int},
            primary_key='id',
            media_validation=media_validation,
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(w=t.img.width)
        t.add_computed_column(wn=t.img.width * t.n)
        t.insert([{'id': 0, 'img': img_path, 'n': 1}])
        # an operational table with views can't be updated yet (PXT-1101)
        v = pxt.create_view(p('media_view'), t) if is_data_versioned else None
        if v is not None:
            v.add_computed_column(vw=v.img.width)

        def update_row(**vals: Any) -> pxt.UpdateStatus:
            if method == 'update':
                return t.update(vals, where=t.id == 0, return_rows=True)
            return t.batch_update([{'id': 0, **vals}], return_rows=True)

        png_bytes = io.BytesIO()
        PIL.Image.new('RGB', (31, 17)).save(png_bytes, format='PNG')
        # Pillow keeps the file of an animated image open after decoding the first frame
        gif_bytes = io.BytesIO()
        frames = [PIL.Image.new('RGB', (19, 13), color) for color in ('red', 'blue')]
        frames[0].save(gif_bytes, format='GIF', save_all=True, append_images=frames[1:])
        # each new value with the size of its image
        new_vals: list[tuple[Any, tuple[int, int] | None]] = [
            (img_url, url_img_size),
            (PIL.Image.new('RGB', (23, 29)), (23, 29)),
            (png_bytes.getvalue(), (31, 17)),
            (gif_bytes.getvalue(), (19, 13)),
            (None, None),
        ]
        if db_root.id == 'local' or method == 'batch_update':
            # TODO(PXT-1720): proxy and hosted update() uploads local files
            new_vals[1:1] = [(img_path, img_size), (Path(url_img_path), url_img_size)]
        prev_size: tuple[int, int] | None = img_size
        for val, size in new_vals:
            version_before = t.get_metadata()['version']
            status = update_row(img=val)
            validate_update_status(status, expected_row_counts=RowCountStats(updated_rows=1))
            width = None if size is None else size[0]
            assert status.rows is not None and status.rows[0]['w'] == width
            row = t.select(t.img, t.w, t.wn).collect()[0]
            if size is None:
                assert row == {'img': None, 'w': None, 'wn': None}
            else:
                assert row['img'].size == size
                assert row['w'] == row['wn'] == width
            if v is not None:
                assert v.select(v.vw).collect()[0]['vw'] == width
            if is_data_versioned:
                prev = pxt.get_table(p(f'media_update:{version_before}'))
                assert prev.select(prev.img).collect()[0]['img'].size == prev_size
            prev_size = size

        # the columns computed from a stored URL read the downloaded file
        t.add_computed_column(url=t.img.fileurl)
        update_row(img=img_url)
        assert t.select(t.url).collect()[0]['url'] == img_url
        validate_update_status(update_row(n=2), expected_row_counts=RowCountStats(updated_rows=1))
        assert t.select(t.wn).collect()[0]['wn'] == 2 * url_img_size[0]

        bad_img_path = get_image_files(include_bad_image=True)[0]
        bad_img_url = sample_file_server.url(bad_img_path, db_root)
        missing_url = sample_file_server.url('tests/data/missing.jpg', db_root)
        with pxt_raises(pxt.ErrorCode.PROVIDER_ERROR, match=f'Failed to download {re.escape(missing_url)}'):
            update_row(img=missing_url)
        bad_vals: list[tuple[Any, str]] = [
            (f'{bad_img_url}?token=abc', 'Not a valid image'),
            (Path(bad_img_path).read_bytes(), 'Not a valid image'),
        ]
        if media_validation == 'on_write':
            # the error message has the URL without its query, which can contain a credential
            bad_vals = [
                (f'{bad_img_url}?token=abc', f'Not a valid image: {re.escape(bad_img_url)}$'),
                (Path(bad_img_path).read_bytes(), r'Not a valid image: \d+ bytes$'),
            ]
        # Pillow opens a truncated JPEG file and fails to decode it, but can't open a truncated WebP file
        webp_bytes = io.BytesIO()
        PIL.Image.open(img_path).save(webp_bytes, format='WEBP')
        bad_vals += [
            (Path(img_path).read_bytes()[:-1000], 'Not a valid image: .*: image file is truncated'),
            (webp_bytes.getvalue()[:-1000], 'Not a valid image: .*: could not create decoder object'),
        ]
        if media_validation == 'on_write' or method == 'batch_update':
            # with on_read validation, the error is in a computed column that reads the image
            err_col = 'img' if media_validation == 'on_write' else '(w|wn|url)'
            for bad_val, msg in bad_vals:
                with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=f"Column '{err_col}': {msg}"):
                    update_row(img=bad_val)
            if media_validation == 'on_write':
                # insert() refers to the file in the same way
                bad_url, msg = bad_vals[0]
                with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=f"Column 'img': {msg}"):
                    t.insert([{'id': 1, 'img': bad_url, 'n': 1}])
            assert t.select(t.url, t.w).collect()[0] == {'url': img_url, 'w': url_img_size[0]}
            if media_validation == 'on_read':
                # a computed column that reads an invalid stored file also fails an update of another column
                t.insert([{'id': 1, 'img': bad_img_url, 'n': 1}], on_error='ignore')
                with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match="Column '(w|wn|url)': Not a valid image"):
                    t.batch_update([{'id': 1, 'n': 2}])
                assert t.where(t.id == 1).select(t.n).collect()[0] == {'n': 1}
        else:
            # update() stores the error in the columns computed from an invalid file
            for bad_val, msg in bad_vals:
                status = update_row(img=bad_val)
                assert status.num_excs > 0
                row = t.select(t.img.errormsg, t.w.errormsg).collect()[0]
                assert re.match(msg, row['img_errormsg']) is not None
                assert re.match(msg, row['w_errormsg']) is not None

    def test_update_media_old_value(
        self, db_root: DatabaseRoot, sample_file_server: SampleFileServer, is_data_versioned: bool
    ) -> None:
        """An update value computed from a media column reads that column's old value."""
        p = db_root.make_catalog_path
        img_urls = [sample_file_server.url(f, db_root) for f in get_image_files()[:3]]
        t = pxt.create_table(
            p('media_update'),
            {
                'id': pxt.Int,
                'img': pxt.Image,
                'img2': pxt.Image,
                'prev_url': pxt.String | None,
                'prev_w': pxt.Int | None,
            },
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(url=t.img.fileurl)
        t.add_computed_column(w=t.img.width)
        t.insert([{'id': 0, 'img': img_urls[0], 'img2': img_urls[2]}])

        new_vals = {'img': img_urls[1], 'prev_url': t.img.fileurl, 'prev_w': t.img.width}
        validate_update_status(t.update(new_vals), expected_rows=1)
        widths = [PIL.Image.open(f).width for f in get_image_files()[:3]]
        assert t.select(t.url, t.w, t.prev_url, t.prev_w).collect()[0] == {
            'url': img_urls[1],
            'w': widths[1],
            'prev_url': img_urls[0],
            'prev_w': widths[0],
        }

        # a value copied from another media column has that column's URL
        validate_update_status(t.update({'img': t.img2}), expected_rows=1)
        assert t.select(t.url, t.w).collect()[0] == {'url': img_urls[2], 'w': widths[2]}

        # fileurl is evaluated before the image of a function call is stored
        validate_update_status(t.update({'img': t.img2.resize((10, 20))}), expected_rows=1)
        assert t.select(t.url, t.w).collect()[0] == {'url': None, 'w': 10}

    @pytest.mark.parametrize('method', ['update', 'batch_update'])
    def test_update_video_and_document(
        self,
        db_root: DatabaseRoot,
        sample_file_server: SampleFileServer,
        is_data_versioned: bool,
        method: Literal['update', 'batch_update'],
    ) -> None:
        """Updating a video or document column stores the new file and recomputes the columns computed from it."""
        p = db_root.make_catalog_path
        video_paths = get_video_files(include_vfr=False, include_mpgs=False)[:2]
        doc_paths = [f for f in get_documents() if f.endswith('.pdf')][:2]
        t = pxt.create_table(
            p('media_update'),
            {'id': pxt.Int, 'video': pxt.Video | None, 'doc': pxt.Document | None},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(video_size=video_size(t.video))
        t.add_computed_column(doc_size=document_size(t.doc))
        t.insert([{'id': 0, 'video': video_paths[0], 'doc': doc_paths[0]}])

        def update_row(**vals: Any) -> pxt.UpdateStatus:
            if method == 'update':
                return t.update(vals, where=t.id == 0)
            return t.batch_update([{'id': 0, **vals}])

        # each pair of new values with the paths of their files
        new_vals: list[tuple[str, str, str, str]] = [
            (
                sample_file_server.url(video_paths[1], db_root),
                video_paths[1],
                sample_file_server.url(doc_paths[1], db_root),
                doc_paths[1],
            )
        ]
        if db_root.id == 'local' or method == 'batch_update':
            # TODO(PXT-1720): proxy and hosted update() uploads local files
            new_vals.append((video_paths[0], video_paths[0], doc_paths[0], doc_paths[0]))
        for video, video_path, doc, doc_path in new_vals:
            validate_update_status(update_row(video=video, doc=doc), expected_rows=1)
            row = t.select(t.video_size, t.doc_size).collect()[0]
            assert row == {'video_size': os.path.getsize(video_path), 'doc_size': os.path.getsize(doc_path)}
        validate_update_status(update_row(video=None, doc=None), expected_rows=1)
        assert t.select(t.video_size, t.doc_size).collect()[0] == {'video_size': None, 'doc_size': None}

        bad_video = next(f for f in get_video_files(include_bad_video=True) if 'bad_video' in f)
        bad_video_url = sample_file_server.url(bad_video, db_root)
        with pxt_raises(
            pxt.ErrorCode.INVALID_DATA_FORMAT, match=f"Column 'video': Not a valid video: {re.escape(bad_video_url)}"
        ):
            update_row(video=bad_video_url)
        # an image is not a document
        bad_doc_url = sample_file_server.url(get_image_files()[0], db_root)
        with pxt_raises(
            pxt.ErrorCode.INVALID_DATA_FORMAT,
            match=f"Column 'doc': Unrecognized document format: {re.escape(bad_doc_url)}",
        ):
            update_row(doc=bad_doc_url)
        assert t.select(t.video_size, t.doc_size).collect()[0] == {'video_size': None, 'doc_size': None}

    def test_media_relative_path(self, db_root: DatabaseRoot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A relative path refers to a file in the client's working directory."""
        p = db_root.make_catalog_path
        sizes = {'a.png': (31, 17), 'b.png': (23, 29)}
        for name, size in sizes.items():
            PIL.Image.new('RGB', size).save(tmp_path / name)
        t = pxt.create_table(p('relative_path'), {'id': pxt.Int, 'img': pxt.Image | None}, primary_key='id')
        t.add_computed_column(w=t.img.width)
        monkeypatch.chdir(tmp_path)
        for i, path_type in enumerate((str, Path)):
            t.insert([{'id': i, 'img': path_type('a.png')}])
            assert t.where(t.id == i).select(t.w).collect()[0] == {'w': 31}
            t.batch_update([{'id': i, 'img': path_type('b.png')}])
            assert t.where(t.id == i).select(t.w).collect()[0] == {'w': 23}
            assert t.compute([{'id': i, 'img': path_type('a.png')}])[0]['w'] == 31

    @pytest.mark.db_roots('local', reason='reads local paths')
    @pytest.mark.parametrize('method', ['update', 'batch_update'])
    def test_update_media_files(
        self,
        db_root: DatabaseRoot,
        sample_file_server: SampleFileServer,
        is_data_versioned: bool,
        method: Literal['update', 'batch_update'],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Several rows and columns can receive the same image, and computed columns read its local path."""
        # a system temp directory without the files of other processes
        monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))

        def count_tmp_files() -> int:
            return sum(path.is_file() for tmp_dir in (Env.get().tmp_dir, tmp_path) for path in tmp_dir.rglob('*'))

        img_path = get_image_files()[0]
        img_size = PIL.Image.open(img_path).size
        img_url = sample_file_server.url(img_path, db_root)
        t = pxt.create_table(
            'media_files',
            {'id': pxt.Int, 'img1': pxt.Image | None, 'img2': pxt.Image | None, 'doc': pxt.Document | None},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(size=os_path_size(t.img1.localpath))
        t.insert([{'id': i, 'img1': None, 'img2': None} for i in range(3)])

        status: pxt.UpdateStatus
        for val in (Path(img_path).read_bytes(), img_path, img_url, None):
            if method == 'update':
                status = t.update({'img1': val, 'img2': val})
            else:
                status = t.batch_update([{'id': i, 'img1': val, 'img2': val} for i in range(3)])
            validate_update_status(status, expected_rows=3)
            for row in t.select(t.img1, t.img2, t.size).collect():
                if val is None:
                    assert all(v is None for v in row.values())
                    continue
                assert row['img1'].size == row['img2'].size == img_size
                assert row['size'] == os.path.getsize(img_path)
        # a file that is valid for one column can be invalid for a column of another type
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match="Column 'doc': Unrecognized document format"):
            if method == 'update':
                t.update({'img1': img_path, 'img2': img_path, 'doc': img_path})
            else:
                t.batch_update([{'id': 0, 'img1': img_path, 'img2': img_path, 'doc': img_path}])
        missing_path = tmp_path / 'missing.jpg'
        missing_vals: list[str | Path] = [str(missing_path), missing_path.as_uri(), missing_path]
        for missing_val in missing_vals:
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=f"Column 'img1': file not found: {re.escape(str(missing_path))}",
            ):
                if method == 'update':
                    t.update({'img1': missing_val})
                else:
                    t.batch_update([{'id': 0, 'img1': missing_val}])
        num_tmp_files = count_tmp_files()

        # an operation that stores no file or fails leaves no temporary file
        good_bytes = Path(img_path).read_bytes()
        good_urls = [sample_file_server.url(f, db_root) for f in get_image_files()[1:4]]
        missing_url = sample_file_server.url('tests/data/missing.jpg', db_root)
        if method == 'update':
            validate_update_status(t.update({'img1': good_bytes}, where=t.id == 100), expected_rows=0)
        else:
            status = t.batch_update([{'id': 100, 'img1': good_bytes}], if_not_exists='ignore')
            validate_update_status(status, expected_rows=0)
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match="Column 'img2': Not a valid image: 3 bytes"):
            if method == 'update':
                t.update({'img1': good_bytes, 'img2': b'bad'})
            else:
                t.batch_update([{'id': 0, 'img1': good_bytes, 'img2': b'bad'}])
        with pxt_raises(pxt.ErrorCode.PROVIDER_ERROR, match='Failed to download'):
            if method == 'update':
                t.update({'img1': good_urls[0], 'img2': missing_url})
            else:
                t.batch_update(
                    [
                        {'id': 0, 'img1': good_urls[0], 'img2': missing_url},
                        {'id': 1, 'img1': good_urls[1], 'img2': good_urls[2]},
                    ]
                )
        assert count_tmp_files() == num_tmp_files

        # more rows than ObjectStoreSaveNode processes at a time
        num_rows = 3000
        t.insert([{'id': i, 'img1': None, 'img2': None} for i in range(3, num_rows)])
        if method == 'update':
            status = t.update({'img1': good_bytes})
        else:
            status = t.batch_update([{'id': i, 'img1': good_bytes} for i in range(num_rows)])
        validate_update_status(status, expected_rows=num_rows)
        assert t.where(t.size == len(good_bytes)).count() == num_rows
        paths = t.select(path=t.img1.localpath).collect()['path']
        assert all(Path(path).read_bytes() == good_bytes for path in set(paths))
        assert count_tmp_files() == num_tmp_files

    def test_batch_update_media_upsert(
        self, db_root: DatabaseRoot, sample_file_server: SampleFileServer, is_data_versioned: bool
    ) -> None:
        """batch_update(if_not_exists='insert') stores the media of new rows and of existing rows."""
        p = db_root.make_catalog_path
        img_paths = get_image_files()[:3]
        t = pxt.create_table(
            p('posters'),
            {'item_id': pxt.String, 'img': pxt.Image},
            primary_key='item_id',
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(w=t.img.width)

        img_bytes = Path(img_paths[0]).read_bytes()
        validate_update_status(t.batch_update([{'item_id': 'a', 'img': img_bytes}], if_not_exists='insert'))
        assert t.select(t.img).collect()[0]['img'].size == PIL.Image.open(img_paths[0]).size
        validate_update_status(
            t.batch_update(
                [{'item_id': 'a', 'img': img_paths[1]}, {'item_id': 'b', 'img': img_paths[2]}], if_not_exists='insert'
            )
        )
        rows = t.select(t.item_id, t.img, t.w).order_by(t.item_id).collect()
        assert [row['item_id'] for row in rows] == ['a', 'b']
        for row, img_path in zip(rows, img_paths[1:]):
            expected_img = PIL.Image.open(img_path)
            assert np.array_equal(np.asarray(row['img']), np.asarray(expected_img))
            assert row['w'] == expected_img.width

        # an invalid file fails the call, in an existing row and in a new row
        bad_img = sample_file_server.url(get_image_files(include_bad_image=True)[0], db_root)
        for good_id, bad_id in (('b', 'a'), ('a', 'c')):
            with pxt_raises(
                pxt.ErrorCode.INVALID_DATA_FORMAT, match=f"Column 'img': Not a valid image: {re.escape(bad_img)}"
            ):
                t.batch_update(
                    [{'item_id': good_id, 'img': img_paths[0]}, {'item_id': bad_id, 'img': bad_img}],
                    if_not_exists='insert',
                )
            assert t.select(t.w).order_by(t.item_id).collect()['w'] == rows['w']

    def test_delete(
        self, test_tbl: pxt.Table, small_img_tbl: pxt.Table, db_root: DatabaseRoot, is_data_versioned: bool
    ) -> None:
        t = test_tbl

        cnt = t.where(t.c3 < 10.0).count()
        assert cnt == 10
        cnt = t.where(t.c3 == 10.0).count()
        assert cnt == 1
        status = t.delete(where=t.c3 < 10.0)
        assert status.num_rows == 10
        cnt = t.where(t.c3 < 10.0).count()
        assert cnt == 0
        cnt = t.where(t.c3 == 10.0).count()
        assert cnt == 1

        reload_catalog()
        t = pxt.get_table(t.get_metadata()['path'])
        if is_data_versioned:
            # revert, then verify that we're back where we started
            t.revert()
            cnt = t.where(t.c3 < 10.0).count()
            assert cnt == 10
            cnt = t.where(t.c3 == 10.0).count()
            assert cnt == 1

        # non-Predicate filter
        with pxt_raises(
            pxt.ErrorCode.INVALID_EXPRESSION, match=r'`where` argument must be a valid Pixeltable expression; got'
        ):
            t.delete(where=lambda c2: c2 == 10)  # type: ignore[arg-type]

        # uncalled method in filter
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r'c1\.upper is the method upper\(\)'):
            t.delete(where=t.c1.upper == 'a')

        img_t = small_img_tbl

        # filter not expressible in SQL: without a primary key, the suggested computed column selects the rows
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=re.escape('then pass `where=t.wide == True`'), guide='tables'
        ):
            img_t.delete(where=img_t.img.width > 160)
        widths = img_t.select(w=img_t.img.width).collect()['w']
        img_t.add_computed_column(wide=img_t.img.width > 160)
        img_t.delete(where=img_t.wide == True)
        assert sorted(img_t.select(w=img_t.img.width).collect()['w']) == sorted(w for w in widths if w <= 160)

        # with a composite primary key, the suggested condition per key selects the rows
        t = pxt.create_table(
            db_root.make_catalog_path('two_keys'),
            {'sku': pxt.String, 'region': pxt.String, 'n': pxt.Int},
            primary_key=['sku', 'region'],
            _is_data_versioned=is_data_versioned,
        )
        # each sku is in two regions, so only the pairs identify the rows
        t.insert({'sku': f's{n % 3}', 'region': 'east' if n < 3 else 'west', 'n': n} for n in range(6))
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape(
                "build one `(t.sku == r['sku']) & (t.region == r['region'])` per row `r`, join them with `|`"
            ),
            guide='tables',
        ):
            t.delete(where=square(t.n) % 2 == 1)
        keys = t.where(square(t.n) % 2 == 1).select(t.sku, t.region).collect()
        t.delete(where=functools.reduce(operator.or_, [(t.sku == r['sku']) & (t.region == r['region']) for r in keys]))
        assert t.order_by(t.n).select(t.n).collect()['n'] == [0, 2, 4]

    def test_add_drop_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Add and drop columns on a populated table. Validates values, dependencies, and persistence."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('add_drop'), {'c_int': pxt.Int, 'c_str': pxt.String}, _is_data_versioned=is_data_versioned
        )
        validate_update_status(t.insert([{'c_int': i, 'c_str': f'str{i}'} for i in range(3)]), expected_rows=3)

        # a plain column starts out empty on the existing rows
        t.add_column(c_float=pxt.Float | None)
        assert t.order_by(t.c_int).collect()['c_float'] == [None] * 3

        # a computed column is backfilled over the existing rows
        t.add_computed_column(c_double=t.c_int * 2)
        assert t.order_by(t.c_int).collect()['c_double'] == [0, 2, 4]

        # both are populated on rows inserted after the schema change
        validate_update_status(t.insert([{'c_int': 3, 'c_str': 'str3', 'c_float': 1.5}]), expected_rows=1)
        rows = t.order_by(t.c_int).collect()
        assert rows['c_float'] == [None, None, None, 1.5]
        assert rows['c_double'] == [0, 2, 4, 6]

        # a column that another column depends on cannot be dropped
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Cannot drop column 'c_int' because the following columns depend on it",
        ):
            t.drop_column('c_int')

        t.drop_column('c_double')
        t.drop_column('c_float')
        assert list(t.get_metadata()['columns']) == ['c_int', 'c_str']

        # the schema change and the surviving data are both persisted
        reload_catalog()
        t = pxt.get_table(p('add_drop'))
        assert list(t.get_metadata()['columns']) == ['c_int', 'c_str']
        assert t.order_by(t.c_int).collect()['c_int'] == [0, 1, 2, 3]

        # the name of a dropped column can be reused
        t.add_column(c_double=pxt.Int | None)
        assert list(t.get_metadata()['columns']) == ['c_int', 'c_str', 'c_double']
        assert t.order_by(t.c_int).collect()['c_double'] == [None] * 4

    def test_computed_cols(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'c1': pxt.Int | None, 'c2': pxt.Float | None, 'c3': pxt.Json | None}
        t: pxt.Table = pxt.create_table(p('test'), schema, _is_data_versioned=is_data_versioned)
        status = t.add_computed_column(c4=t.c1 + 1)
        assert status.num_excs == 0
        status = t.add_computed_column(c5=t.c4 + 1)
        assert status.num_excs == 0
        status = t.add_computed_column(c6=t.c1 / t.c2)
        assert status.num_excs == 0
        status = t.add_computed_column(c7=t.c6 * t.c2)
        assert status.num_excs == 0
        status = t.add_computed_column(c8=t.c3.detections['*'].bounding_box)
        assert status.num_excs == 0

        # unstored cols that compute window functions aren't currently supported
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            t.add_computed_column(c10=pxtf.sum(t.c1, group_by=t.c1), stored=False)

        # # Column.dependent_cols are computed correctly
        # assert len(t.c1.col.dependent_cols) == 3
        # assert len(t.c2.col.dependent_cols) == 4
        # assert len(t.c3.col.dependent_cols) == 1
        # assert len(t.c4.col.dependent_cols) == 2
        # assert len(t.c5.col.dependent_cols) == 1
        # assert len(t.c6.col.dependent_cols) == 2
        # assert len(t.c7.col.dependent_cols) == 1
        # assert len(t.c8.col.dependent_cols) == 0

        rows = create_table_data(t, ['c1', 'c2', 'c3'], num_rows=10)
        t.insert(rows)
        _ = t.show()

        # not allowed to pass values for computed cols
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            rows2 = create_table_data(t, ['c1', 'c2', 'c3', 'c4'], num_rows=10)
            t.insert(rows2)

        # test loading from store: column definitions (incl. computed-column exprs) survive a reload
        cols_before = {name: c['computed_with'] for name, c in t.get_metadata()['columns'].items()}
        reload_catalog()
        t2 = pxt.get_table(p('test'))
        cols_after = {name: c['computed_with'] for name, c in t2.get_metadata()['columns'].items()}
        assert cols_after == cols_before

        # make sure we can still insert data and that computed cols are still set correctly
        status = t.insert(rows)
        assert status.num_excs == 0
        _ = t.collect()
        _ = t.collect().to_pandas()

        # can't drop c4: c5 depends on it
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            t.drop_column('c4')
        t.drop_column('c5')
        # now it works
        t.drop_column('c4')

    def test_computed_col_apply(self, db_root: DatabaseRoot) -> None:
        # apply() produces a function without a fully-qualified path, which can't be persisted into a computed column
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c2': pxt.Float | None})
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Computed column 'c9' uses `sqrt\(\)`, which has no module path that Pixeltable can import",
        ):
            t.add_computed_column(c9=t.c2.apply(math.sqrt, col_type=pxt.Float))
        # apply() still works as a query expression
        t.insert([{'c2': 4.0}, {'c2': 9.0}])
        assert sorted(t.select(r=t.c2.apply(math.sqrt, col_type=pxt.Float)).collect()['r']) == [2.0, 3.0]

    # TODO: cannot be converted because the UDF reads a client-process-local module global the daemon cannot see
    @pytest.mark.db_roots('local', reason='UDF reads a client-process-local module global the daemon cannot see')
    def test_unstored_computed_cols(self, uses_db: None) -> None:
        schema: dict[str, Any] = {'c1': pxt.Int | None, 'c2': pxt.Float | None}
        t = pxt.create_table('test', schema)

        status = t.add_computed_column(c3=add_unstored_table_base_val(t.c1), stored=True)
        assert status.num_excs == 0
        status = t.add_computed_column(c4=add_unstored_table_base_val(t.c1), stored=False)
        assert status.num_excs == 0

        rows = create_table_data(t, ['c1', 'c2'], num_rows=10)
        global test_unstored_table_base_val  # noqa: PLW0603
        test_unstored_table_base_val = 1000
        t.insert(rows)
        _ = t.show()

        test_unstored_table_base_val = 2000
        t_res = t.select(t.c3, t.c4).collect()
        print(t_res)
        for row in t_res:
            assert row['c3'] + 1000 == row['c4']

    def test_expr_udf_computed_cols(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        rows = [{'c1': i} for i in range(100)]
        status = t.insert(rows)
        assert status.num_rows == len(rows)
        status = t.add_computed_column(c2=t.c1 + 1)
        assert status.num_excs == 0
        # call with positional arg
        status = t.add_computed_column(c3=self.add1(t.c1))
        assert status.num_excs == 0
        # call with keyword arg
        status = t.add_computed_column(c4=self.add1(a=t.c1))
        assert status.num_excs == 0

        # TODO: how to verify the output?
        describe_output = repr(t)
        # 'add1' didn't get swallowed/the expr udf is still visible in the column definition
        assert 'add1' in describe_output

        def check(t: pxt.Table) -> None:
            assert_resultset_eq(t.select(t.c1 + 1).order_by(t.c1).collect(), t.select(t.c2).order_by(t.c1).collect())
            assert_resultset_eq(t.select(t.c1 + 1).order_by(t.c1).collect(), t.select(t.c3).order_by(t.c1).collect())

        check(t)
        # test loading from store
        reload_catalog()
        t = pxt.get_table(p('test'))
        check(t)

        # make sure we can still insert data and that computed cols are still set correctly
        status = t.insert(rows)
        assert status.num_excs == 0
        check(t)

    def test_computed_col_exceptions(self, test_tbl: pxt.Table, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        # exception during insert()
        schema: dict[str, Any] = {'c2': pxt.Int | None}
        rows = list(test_tbl.select(test_tbl.c2).collect())
        t = pxt.create_table(p('test_insert'), schema, _is_data_versioned=is_data_versioned)
        status = t.add_computed_column(add1=self.f2(self.f1(t.c2)))
        assert status.num_excs == 0
        # add11 fails on the same rows as add1, so add_sum gets two exceptions on each of those rows
        t.add_computed_column(add11=self.f2(self.f1(t.c2 * 11)))
        t.add_computed_column(add_sum=t.add1 + t.add11)
        status = t.insert(rows, on_error='ignore')
        assert status.num_excs >= 10
        assert 'test_insert.add1' in status.cols_with_excs
        assert t.where(t.add1.errortype != None).count() == 10
        assert t.where(t.add_sum.errortype != None).count() == 10

        # exception in an index value column, which is reported under the index name
        t = pxt.create_table(p('test_idx_exc'), {'s': pxt.String}, _is_data_versioned=is_data_versioned)
        t.add_embedding_index('s', idx_name='s_idx', string_embed=embed_or_raise)
        status = t.insert([{'s': 'ok'}, {'s': 'bad'}], on_error='ignore')
        assert status.num_excs == 1
        assert status.cols_with_excs == ['test_idx_exc.s:s_idx']
        status = t.update({'s': 'bad'}, where=t.s == 'ok')
        assert status.num_excs == 1
        assert status.cols_with_excs == ['test_idx_exc.s:s_idx']

        # exception during add_computed_column()
        t = pxt.create_table(p('test_add_column'), schema, _is_data_versioned=is_data_versioned)
        status = t.insert(rows)
        assert status.num_rows == 100
        assert status.num_excs == 0

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, guide='tables') as exc:
            t.add_computed_column(add1=self.f2(self.f1(t.c2)))
        assert 'division by zero' in str(exc.value)

        # on_error='abort' is the default
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc:
            t.add_computed_column(add1=self.f2(self.f1(t.c2)), on_error='abort')
        assert 'division by zero' in str(exc.value)

        # on_error='ignore' stores the exception in errortype/errormsg
        status = t.add_computed_column(add1=self.f2(self.f1(t.c2)), on_error='ignore')
        assert status.num_excs == 10
        assert 'test_add_column.add1' in status.cols_with_excs
        assert t.where(t.add1.errortype != None).count() == 10
        msgs = t.select(msg=t.add1.errormsg).collect()['msg']
        assert sum('division by zero' in msg for msg in msgs if msg is not None) == 10

        # an error with its own guide keeps that guide
        t = pxt.create_table(p('test_guided_exc'), {'scores': pxt.String}, _is_data_versioned=is_data_versioned)
        t.insert([{'scores': '[1.0, null]'}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='this array contains a null', guide='json') as exc:
            t.add_computed_column(best=pxtf.json.loads(t.scores).max())
        assert str(exc.value).count('See: pxt guide') == 1

    def test_computed_col_error_keeps_its_fields(self, db_root: DatabaseRoot) -> None:
        t = pxt.create_table(db_root.make_catalog_path('test'), {'x': pxt.Int})
        t.add_computed_column(y=provider_fails(t.x))
        with pxt_raises(pxt.ErrorCode.PROVIDER_ERROR, match=r'In row 0 the expression provider_fails\(x\)') as exc:
            t.insert(x=1)
        err = exc.value
        assert isinstance(err, pxt.ExternalServiceError)
        assert (err.provider, err.provider_http_status_code, err.provider_error_code) == ('gemini', 500, 'X')
        assert err.retry_after == 3

    def test_computed_col_error_truncates_values(self, db_root: DatabaseRoot) -> None:
        t = pxt.create_table(db_root.make_catalog_path('test'), {'body': pxt.String})
        t.add_computed_column(out=echo_fails(t.body))
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'In row 0 the expression echo_fails\(body\) .* RuntimeError'
        ) as exc:
            t.insert(body='x' * 10_000)
        msg = str(exc.value)
        assert len(msg) < 2_000
        assert "with 'body' = 'xxx" in msg
        assert 'more characters]' in msg

        t2 = pxt.create_table(db_root.make_catalog_path('test2'), {'body': pxt.String})
        t2.add_computed_column(out=prompt_fails(t2.body, 'p' * 10_000))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='RuntimeError') as exc:
            t2.insert(body='short')
        msg = str(exc.value)
        assert len(msg) < 2_000
        assert "with 'body' = 'short'" in msg
        assert msg.count("'pppp") == 1

    def test_unsaveable_image(self, db_root: DatabaseRoot, sample_file_server: SampleFileServer) -> None:
        """A computed image that cannot be saved aborts the operation or, with on_error='ignore', is a cell error."""
        p = db_root.make_catalog_path
        img_file = sample_file_server.url(get_image_files()[0], db_root)
        t = pxt.create_table(p('test_unsaveable'), {'id': pxt.Int, 'photo': pxt.Image, 'box': pxt.Json})
        box = [t.box[i].astype(pxt.Int) for i in range(4)]
        t.add_computed_column(hero=t.photo.crop(box))
        t.add_computed_column(hero_w=t.hero.width)
        t.add_computed_column(hero_md=t.hero.get_metadata())
        t.add_computed_column(hero_a=fill_3x4(t.hero_w))
        # a zero-area box crops to an empty image
        rows = [
            {'id': 0, 'photo': img_file, 'box': [0, 0, 0, 0]},
            {'id': 1, 'photo': img_file, 'box': [0, 0, 100, 100]},
        ]
        msg = "Error while saving column 'hero': cannot write empty image"

        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=msg):
            t.insert(rows)
        assert t.count() == 0

        status = t.insert(rows, on_error='ignore')
        assert status.num_rows == 2
        assert status.num_excs == 4
        assert set(status.cols_with_excs) == {
            'test_unsaveable.hero',
            'test_unsaveable.hero_w',
            'test_unsaveable.hero_md',
            'test_unsaveable.hero_a',
        }
        res = (
            t.select(
                t.hero,
                t.hero_w,
                t.hero_md,
                t.hero_a,
                err_type=t.hero.errortype,
                err_msg=t.hero.errormsg,
                w_msg=t.hero_w.errormsg,
                md_msg=t.hero_md.errormsg,
                a_msg=t.hero_a.errormsg,
            )
            .order_by(t.id)
            .collect()
        )
        assert res[0] == {
            'hero': None,
            'hero_w': None,
            'hero_md': None,
            'hero_a': None,
            'err_type': 'RequestError',
            'err_msg': msg,
            'w_msg': msg,
            'md_msg': msg,
            'a_msg': msg,
        }
        assert res[1]['hero'].size == (100, 100)
        assert res[1]['hero_w'] == 100
        assert res[1]['hero_md']['width'] == 100
        assert np.array_equal(res[1]['hero_a'], np.full((3, 4), 100))
        assert res[1]['err_msg'] is None
        # an empty image can't be saved, but a query returns it
        assert t.where(t.id == 0).select(img=t.photo.crop(box)).collect()[0]['img'].size == (0, 0)

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Error while saving column 'hero2': cannot write empty image"
        ):
            t.add_computed_column(hero2=t.photo.crop(box))
        status = t.add_computed_column(hero2=t.photo.crop(box), on_error='ignore')
        assert status.num_excs == 1
        assert status.cols_with_excs == ['test_unsaveable.hero2']
        assert t.where(t.hero2.errormsg != None).select(t.id).collect()['id'] == [0]

    def test_unsaveable_image_in_json(self, db_root: DatabaseRoot, sample_file_server: SampleFileServer) -> None:
        """An image in JSON that cannot be saved aborts the operation or, with on_error='ignore', is a cell error."""
        p = db_root.make_catalog_path
        img_file = sample_file_server.url(get_image_files()[0], db_root)
        t = pxt.create_table(p('test_unsaveable_json'), {'id': pxt.Int, 'photo': pxt.Image, 'box': pxt.Json})
        box = [t.box[i].astype(pxt.Int) for i in range(4)]
        t.add_computed_column(j={'hero': t.photo.crop(box), 'id': t.id})
        t.add_computed_column(j_id=t.j['id'])
        rows = [
            {'id': 0, 'photo': img_file, 'box': [0, 0, 0, 0]},
            {'id': 1, 'photo': img_file, 'box': [0, 0, 100, 100]},
        ]
        msg = "Error while saving column 'j': cannot write empty image"

        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=msg):
            t.insert(rows)
        assert t.count() == 0

        status = t.insert(rows, on_error='ignore')
        assert status.num_rows == 2
        assert status.num_excs == 2
        assert set(status.cols_with_excs) == {'test_unsaveable_json.j', 'test_unsaveable_json.j_id'}
        res = t.select(t.j, t.j_id, j_msg=t.j.errormsg, id_msg=t.j_id.errormsg).order_by(t.id).collect()
        assert res[0] == {'j': None, 'j_id': None, 'j_msg': msg, 'id_msg': msg}
        assert res[1]['j']['hero'].size == (100, 100)
        assert res[1]['j_id'] == 1
        assert res[1]['j_msg'] is None

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Error while saving column 'j2': cannot write empty image"
        ):
            t.add_computed_column(j2={'hero': t.photo.crop(box)})
        status = t.add_computed_column(j2={'hero': t.photo.crop(box)}, on_error='ignore')
        assert status.num_excs == 1
        assert status.cols_with_excs == ['test_unsaveable_json.j2']
        assert t.where(t.j2.errormsg != None).select(t.id).collect()['id'] == [0]

    def test_unsaveable_image_literal(self, db_root: DatabaseRoot) -> None:
        """An inserted image that cannot be saved aborts the insert or, with on_error='ignore', is a cell error."""
        t = pxt.create_table(db_root.make_catalog_path('test_unsaveable_literal'), {'id': pxt.Int, 'img': pxt.Image})
        t.add_computed_column(img_md=t.img.get_metadata())
        t.add_computed_column(img_a=fill_3x4(t.img.width))
        # for the HSV row this column can be saved although img cannot, and it still gets the error of img
        t.add_computed_column(img_rgb=t.img.convert('RGB'))
        rows = [
            {'id': 0, 'img': PIL.Image.new('RGB', (0, 0))},
            {'id': 1, 'img': PIL.Image.new('RGB', (8, 8))},
            {'id': 2, 'img': PIL.Image.new('HSV', (8, 8))},
            {'id': 3, 'img': PIL.Image.new('RGBA', (0, 0))},
        ]
        msg = "Error while saving column 'img': cannot write empty image"
        hsv_msg = "Error while saving column 'img': cannot write mode HSV as TIFF"
        tmp_count = get_temp_store_count(t, db_root)

        for row, row_msg in [(rows[0], msg), (rows[2], hsv_msg), (rows[3], msg)]:
            with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=row_msg):
                t.insert([row])
        # an insert that stops at the first unsaveable image also removes the files of the images it did save
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=msg):
            t.insert(rows)
        check_temp_store_count(t, tmp_count, db_root)
        status = t.insert(rows, on_error='ignore')
        assert status.num_rows == 4
        assert status.num_excs == 12
        assert t.select(t.img_rgb.errormsg).order_by(t.id).collect()['img_rgb_errormsg'] == [msg, None, hsv_msg, msg]
        res = (
            t.select(t.img, t.img_md, t.img_a, err_msg=t.img.errormsg, md_msg=t.img_md.errormsg, a_msg=t.img_a.errormsg)
            .order_by(t.id)
            .collect()
        )
        assert res[0] == {'img': None, 'img_md': None, 'img_a': None, 'err_msg': msg, 'md_msg': msg, 'a_msg': msg}
        assert res[3] == res[0]
        assert res[1]['img'].size == (8, 8)
        assert res[1]['img_md'] == {'width': 8, 'height': 8, 'mode': 'RGB', 'bits': None, 'format': None}
        assert np.array_equal(res[1]['img_a'], np.full((3, 4), 8))
        assert res[2] == {
            'img': None,
            'img_md': None,
            'img_a': None,
            'err_msg': hsv_msg,
            'md_msg': hsv_msg,
            'a_msg': hsv_msg,
        }
        # no insert leaves a partial file in the TempStore
        check_temp_store_count(t, tmp_count, db_root)

    @pytest.mark.db_roots('local', reason='monkeypatches os.fsync in-process')
    def test_temp_store_write_failure(self, db_root: DatabaseRoot, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failed TempStore write aborts the insert or, with on_error='ignore', is a cell error."""
        t = pxt.create_table(db_root.make_catalog_path('test_temp_write'), {'img': pxt.Image})
        tmp_count = get_temp_store_count(t, db_root)

        def fail_fsync(fd: int) -> None:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

        monkeypatch.setattr(os, 'fsync', fail_fsync)
        msg = "Error while saving column 'img': No space left on device"
        detail = '[Errno 28] No space left on device'
        with pxt_raises(pxt.ErrorCode.STORE_UNAVAILABLE, match=re.escape(msg)) as exc_info:
            t.insert(img=PIL.Image.new('RGB', (8, 8)))
        assert exc_info.value.message == msg
        assert exc_info.value.detail == detail
        status = t.insert(img=PIL.Image.new('RGB', (8, 8)), on_error='ignore')
        assert status.num_excs == 1
        res = t.select(t.img, err_type=t.img.errortype, err_msg=t.img.errormsg).collect()
        assert res[0] == {'img': None, 'err_type': 'ServiceUnavailableError', 'err_msg': f'{msg}\n{detail}'}
        check_temp_store_count(t, tmp_count, db_root)

    def test_image_modes(self, db_root: DatabaseRoot, sample_file_server: SampleFileServer) -> None:
        """Computed, inserted and queried images keep their mode, and their pixels when stored losslessly."""
        p = db_root.make_catalog_path
        img_file = get_image_files()[0]
        lossy_modes = {'l': 'L', 'rgb': 'RGB', 'cmyk': 'CMYK'}
        lossless_modes = {
            'bw': '1',
            'la': 'LA',
            'p': 'P',
            'pa': 'PA',
            'i': 'I',
            'f': 'F',
            'i16': 'I;16',
            'i16b': 'I;16B',
            'lab': 'LAB',
        }
        stored_modes = lossy_modes | lossless_modes
        queried_modes = stored_modes | {'hsv': 'HSV'}
        # img_file is grayscale, and Pillow 10.3 cannot convert L to LAB
        with PIL.Image.open(img_file) as src:
            rgb_src = src.convert('RGB')
        expected = {col_name: rgb_src.convert(mode) for col_name, mode in queried_modes.items()}
        transparent = {'l_t': expected['l'].copy(), 'rgb_t': expected['rgb'].copy(), 'p_t': expected['p'].copy()}
        for img in transparent.values():
            img.info['transparency'] = img.getpixel((0, 0))
        transparent['p_alpha'] = expected['p'].copy()
        transparent['p_alpha'].info['transparency'] = bytes(range(256))  # an alpha value per palette entry

        schema = (
            {'img': pxt.Image}
            | {f'{col_name}_in': pxt.Image for col_name in stored_modes}
            | dict.fromkeys(transparent, pxt.Image)
        )
        t = pxt.create_table(p('test_image_modes'), schema)
        rgb = t.img.convert('RGB')
        for col_name, mode in stored_modes.items():
            t.add_computed_column(**{col_name: rgb.convert(mode)})
        t.add_computed_column(j={'p': rgb.convert('P'), 'f': rgb.convert('F'), 'la': rgb.convert('LA')})
        values = {f'{col_name}_in': expected[col_name] for col_name in stored_modes}
        t.insert([{'img': sample_file_server.url(img_file, db_root), **values, **transparent}])

        row = t.select().collect()[0]
        for col_name, mode in stored_modes.items():
            for img in [row[col_name], row[f'{col_name}_in']]:
                assert img.mode == mode
                if col_name in lossless_modes:
                    assert np.array_equal(np.asarray(img), np.asarray(expected[col_name]))
        for key in ['p', 'f', 'la']:
            assert row['j'][key].mode == expected[key].mode
            assert np.array_equal(np.asarray(row['j'][key]), np.asarray(expected[key]))
        for col_name, img in transparent.items():
            assert row[col_name].mode == img.mode
            assert np.array_equal(np.asarray(row[col_name].convert('RGBA')), np.asarray(img.convert('RGBA')))

        # a query result is not saved, so it keeps its pixels in every mode
        row = t.select(**{col_name: rgb.convert(mode) for col_name, mode in queried_modes.items()}).collect()[0]
        for col_name, mode in queried_modes.items():
            assert row[col_name].mode == mode
            assert np.array_equal(np.asarray(row[col_name]), np.asarray(expected[col_name]))
            assert row[col_name].getpalette() == expected[col_name].getpalette()

    # TODO: cannot be converted: KeyboardInterrupt injection is client-process-local and does not reach the daemon
    @pytest.mark.db_roots(
        'local', reason='KeyboardInterrupt injection is client-process-local and does not reach the daemon'
    )
    def test_computed_col_with_interrupts(self, uses_db: None) -> None:
        schema: dict[str, Any] = {'c1': pxt.Int | None}
        t = pxt.create_table('test_interrupt', schema)
        t.insert(({'c1': i} for i in range(0, 1000)))
        with pytest.raises(KeyboardInterrupt):
            _ = t.add_computed_column(cc1=self.function_with_error(t.c1, 245), on_error='ignore')
        results = t.head(1)
        assert results[0] == {'c1': 0}
        results = t.tail(1)
        assert results[0] == {'c1': 999}
        assert len(results.schema) == 1
        assert results.schema.get('cc1') is None

        # Ctrl-C in a later batch
        if platform.system() != 'Windows':  # signal.pthread_kill() is POSIX only
            with pytest.raises(KeyboardInterrupt):
                t.add_computed_column(cc1=sigint_at_pos(t.c1, 3 * pxt.exec.ExprEvalNode.BATCH_SIZE), on_error='ignore')
            assert 'cc1' not in t.columns()
            assert t.count() == 1000

    def _test_computed_img_cols(self, t: pxt.Table, stores_img_col: bool, db_root: DatabaseRoot) -> None:
        # over the proxy, img (inserted from local file paths) is shipped and persisted in the daemon media store,
        # which the default config shares with the output dest, so each row also contributes one stored input image
        def expected(tbl: pxt.Table) -> int:
            return tbl.count() * stores_img_col + (tbl.count() if db_root.id == 'proxy' else 0)

        rows = read_data_file('imagenette2-160', 'manifest.csv', ['img'])
        rows = [{'img': r['img']} for r in rows[:20]]
        status = t.insert(rows)
        assert status.num_rows == 20
        _ = t.count()
        _ = t.show()
        check_media_store_count(t, expected(t), db_root, default_output_dest=True)

        # test loading from store
        reload_catalog()
        t2 = pxt.get_table(t.get_metadata()['path'])
        assert len(t.columns()) == len(t2.columns())
        # the computed-column expressions round-trip through the reload (compared via the public metadata)
        t_computed = {name: col['computed_with'] for name, col in t.get_metadata()['columns'].items()}
        t2_computed = {name: col['computed_with'] for name, col in t2.get_metadata()['columns'].items()}
        assert t_computed == t2_computed

        # make sure we can still insert data and that computed cols are still set correctly
        t2.insert(rows)
        check_media_store_count(t2, expected(t2), db_root, default_output_dest=True)
        _ = t2.collect()
        _ = t2.collect().to_pandas()

        # revert also removes computed images
        t2.revert()
        check_media_store_count(t2, expected(t2), db_root, default_output_dest=True)

    @staticmethod
    @pxt.udf
    def img_fn_with_exc(img: PIL.Image.Image) -> PIL.Image.Image:
        raise RuntimeError

    def test_computed_img_cols(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'img': pxt.Image | None}
        t = pxt.create_table(p('test'), schema)
        t.add_computed_column(c2=t.img.width)
        # c3 is not stored by default
        t.add_computed_column(c3=t.img.rotate(90), stored=False)
        self._test_computed_img_cols(t, stores_img_col=False, db_root=db_root)

        t = pxt.create_table(p('test2'), schema)
        # c3 is now stored
        t.add_computed_column(c3=t.img.rotate(90))
        self._test_computed_img_cols(t, stores_img_col=True, db_root=db_root)
        _ = t.select(t.c3).collect()
        self._test_computed_img_cols(t, stores_img_col=True, db_root=db_root)
        _ = t.select(t.c3.errortype).collect()

        # computed img col with exceptions
        t = pxt.create_table(p('test3'), schema)
        t.add_computed_column(c3=self.img_fn_with_exc(t.img))
        rows = read_data_file('imagenette2-160', 'manifest.csv', ['img'])
        rows = [{'img': r['img']} for r in rows[:20]]
        t.insert(rows, on_error='ignore')
        _ = t.select(t.c3.errortype).collect()

    def test_computed_window_fn(self, test_tbl: pxt.Table, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        # backfill
        t.add_computed_column(c9=pxtf.sum(t.c2, group_by=t.c4, order_by=t.c3))

        schema: dict[str, Any] = {'c2': pxt.Int | None, 'c3': pxt.Float | None, 'c4': pxt.Bool | None}
        new_t = pxt.create_table(p('insert_test'), schema, _is_data_versioned=is_data_versioned)
        new_t.add_computed_column(c5=square(new_t.c2))
        new_t.add_computed_column(c6=pxtf.sum(new_t.c5, group_by=new_t.c4, order_by=new_t.c3))
        rows = list(t.select(t.c2, t.c4, t.c3).collect())
        new_t.insert(rows)
        _ = new_t.collect()

        # an aggregate function outside a window has no value per row
        match = 'aggregate functions are not supported in computed columns'
        for value, stored in ((pxtf.sum(t.c2), True), (pxtf.sum(t.c2), False), (pxtf.sum(t.c2) + 1, True)):
            with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=match):
                t.add_computed_column(total=value, stored=stored)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=match):
            t.alter_computed_column(c9=pxtf.sum(t.c2), recompute=False)

    def test_revert(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t1 = make_tbl(p('test1'), ['c1', 'c2'])
        assert t1._get_version() == 0
        rows1 = create_table_data(t1)
        t1.insert(rows1)
        assert t1.count() == len(rows1)
        assert t1._get_version() == 1
        rows2 = create_table_data(t1)
        t1.insert(rows2)
        assert t1.count() == len(rows1) + len(rows2)
        assert t1._get_version() == 2
        t1.revert()
        assert t1.count() == len(rows1)
        assert t1._get_version() == 1
        t1.insert(rows2)
        assert t1.count() == len(rows1) + len(rows2)
        assert t1._get_version() == 2

        # can't revert past version 0
        t1.revert()
        t1.revert()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
            t1.revert()
        assert 'version 0' in str(excinfo.value)

    def test_revert_pinned_version(self, db_root: DatabaseRoot) -> None:
        """A handle pinned to a version must not keep serving rows after that version is reverted."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_revert_pinned'), {'a': pxt.Int})
        pxt.create_view(p('test_revert_pinned_view'), t)
        t.insert([{'a': 1}])
        t.insert([{'a': 2}])
        pinned = pxt.get_table(p('test_revert_pinned:2'))
        pinned_view = pxt.get_table(p('test_revert_pinned_view:2'))
        assert sorted(r['a'] for r in pinned.collect()) == [1, 2]
        assert sorted(r['a'] for r in pinned_view.collect()) == [1, 2]

        t.revert()
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match='Version 2 of table'):
            pinned.collect()
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            pxt.get_table(p('test_revert_pinned:2'))
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match='Version 2 of table'):
            pinned_view.collect()
        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            pxt.get_table(p('test_revert_pinned_view:2'))

    def test_add_column(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        t = test_tbl
        orig_cols = set(t.columns())
        t.add_column(add1=pxt.Int | None)
        assert set(t.columns()) == orig_cols | {'add1'}
        # Make sure that `name` and `id` are allowed, i.e., not reserved as system names
        t.add_column(name=pxt.String | None)
        assert set(t.columns()) == orig_cols | {'add1', 'name'}
        t.add_column(id=pxt.String | None)
        assert set(t.columns()) == orig_cols | {'add1', 'name', 'id'}

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            _ = t.add_column(add2=pxt.Int)
        assert 'cannot add non-nullable' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            _ = t.add_column(add2=pxt.Int | None, add3=pxt.String | None)
        assert 'requires exactly one keyword argument' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME) as excs_info:
            _ = t.add_column(add_column=pxt.Int | None)
        assert "'add_column' is a reserved name in pixeltable" in str(excs_info.value).lower()

        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME) as excs_info:
            _ = t.add_column(insert=pxt.Int | None)
        assert "'insert' is a reserved name in pixeltable" in str(excs_info.value).lower()

        # duplicate name
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS) as exc_info:
            _ = t.add_column(c1=pxt.Int | None)
        assert 'duplicate column name' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match=r'Invalid column name: _invalid'):
            # leading underscore
            _ = t.add_column(_invalid=pxt.Int | None)
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match=r'Invalid column name: 123'):
            # not an identifier
            _ = t.add_column(**{'123': pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match=r'Invalid column name: hyphenated-column'):
            # not an identifier (hyphenated)
            _ = t.add_column(**{'hyphenated-column': pxt.Int | None})

        # 'stored' kwarg only applies to computed image columns
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            _ = t.add_column(c5=pxt.Int | None, stored=False)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION):
            _ = t.add_column(c5=pxt.Image | None, stored=False)
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS):
            _ = t.add_computed_column(c5=(t.c2 + t.c3), stored=False)

        # make sure this is still true after reloading the metadata
        reload_catalog()
        t = pxt.get_table(t.get_metadata()['path'])
        assert set(t.columns()) == orig_cols | {'add1', 'name', 'id'}

        # revert() works
        t.revert()
        t.revert()
        t.revert()
        assert set(t.columns()) == orig_cols

        # make sure this is still true after reloading the metadata once more
        reload_catalog()
        t = pxt.get_table(t.get_metadata()['path'])
        assert set(t.columns()) == orig_cols

    def test_bool_column(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        # test adding a bool column with constant value
        t1 = pxt.create_table(p('test1'), {'c1': pxt.Int | None})
        t1.insert([{'c1': 1}, {'c1': 2}])
        assert t1.count() == 2
        t1.add_computed_column(bool_const=False)
        assert t1.where(~t1.bool_const).count() == 2
        res = t1.collect()
        assert res['bool_const'] == [False, False]
        t1.insert([{'c1': 3}, {'c1': 4}])
        assert t1.where(~t1.bool_const).count() == 4
        res = t1.collect()
        assert res['bool_const'] == [False, False, False, False]

        # test adding a bool column with constant value to a view
        t2 = pxt.create_table(p('test2'), {'c1': pxt.Int | None})
        validate_update_status(t2.insert([{'c1': 1}, {'c1': 2}]), expected_rows=2)
        v = pxt.create_view(p('test_view'), t2)
        assert v.count() == 2
        v.add_computed_column(bool_const=True)
        assert v.where(v.bool_const).count() == 2
        res = v.collect()
        assert res['bool_const'] == [True, True]
        t2.insert([{'c1': 3}, {'c1': 4}])
        assert v.where(v.bool_const).count() == 4
        res = v.collect()
        assert res['bool_const'] == [True, True, True, True]

        # test using the bool column in a conditional expression
        res = v.select((v.c1 > 1) & v.bool_const).order_by(v.c1).collect()
        assert len(res) == 4
        assert res['col_0'] == [False, True, True, True]
        # reversing the condition order should not affect the result
        res = v.select(v.bool_const & (v.c1 > 1)).order_by(v.c1).collect()
        assert len(res) == 4
        assert res['col_0'] == [False, True, True, True]

        # test adding a bool column with a computed value
        t1.add_computed_column(bool_computed=t1.c1 > 1)
        res = t1.order_by(t1.c1).collect()
        assert res['bool_computed'] == [False, True, True, True]
        res = t1.where(t1.bool_computed).order_by(t1.c1).collect()
        assert res['c1'] == [2, 3, 4]
        res = t1.where(~t1.bool_computed).order_by(t1.c1).collect()
        assert res['c1'] == [1]

        t3 = pxt.create_table(p('test3'), {'c1': pxt.Int | None, 'c2': pxt.Bool | None})
        t3.insert([{'c1': 1, 'c2': True}, {'c1': 2, 'c2': False}])
        assert t3.count() == 2

        # bool columns accept int values that can be cast to bool.
        t3.insert(c1=3, c2=3)
        res = t3.select(t3.c2).order_by(t3.c1).collect()
        assert res['c2'] == [True, False, True]
        t3.insert(c1=4, c2=0)
        res = t3.select(t3.c2).order_by(t3.c1).collect()
        assert res['c2'] == [True, False, True, False]
        t3.insert(c1=5, c2=-1)
        res = t3.select(t3.c2).order_by(t3.c1).collect()
        assert res['c2'] == [True, False, True, False, True]

        # bool columns do not accept other types.
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t3.insert(c2='T')
        assert 'error in column c2: expected bool, got str' in str(exc_info.value).lower()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t3.insert(c2=4.5)
        assert 'error in column c2: expected bool, got float' in str(exc_info.value).lower()

        # test that int columns only accept int values, not bool
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t3.insert(c1=True)
        assert 'error in column c1: expected int, got bool' in str(exc_info.value).lower()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t3.insert(c1=False)
        assert 'error in column c1: expected int, got bool' in str(exc_info.value).lower()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t3.insert(c1='T')
        assert 'error in column c1: expected int, got str' in str(exc_info.value).lower()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            t3.insert(c1=4.5)
        assert 'error in column c1: expected int, got float' in str(exc_info.value).lower()

        # sanity test persistence
        _ = reload_tester.run_query(t1.select().order_by(t1.c1))
        _ = reload_tester.run_query(t2.select().order_by(t2.c1))
        _ = reload_tester.run_query(t3.select().order_by(t3.c1))
        _ = reload_tester.run_query(v.select().order_by(v.c1))
        _ = reload_tester.run_query(v.select((v.c1 > 1) & v.bool_const).order_by(v.c1))
        _ = reload_tester.run_query(v.select(v.bool_const & (v.c1 > 1)).order_by(v.c1))
        _ = reload_tester.run_query(t1.where(t1.bool_computed).select().order_by(t1.c1))
        _ = reload_tester.run_query(t1.where(~t1.bool_computed).select().order_by(t1.c1))

        reload_tester.run_reload_test()

    def test_add_column_if_exists(self, test_tbl: pxt.Table, reload_tester: ReloadTester) -> None:
        """Test the if_exists parameter of add_column."""
        t = test_tbl
        orig_cnames = t.columns()
        orig_res = t.select(t.c1).order_by(t.c1).collect()

        # invalid if_exists is rejected
        expected_err_str = "if_exists must be one of: ['error', 'ignore', 'replace', 'replace_force']"
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape(expected_err_str)):
            t.add_column(non_existing_col1=pxt.Int | None, if_exists='invalid')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape(expected_err_str)):
            t.add_computed_column(non_existing_col1=t.c2 + t.c3, if_exists='invalid')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape(expected_err_str)):
            t.add_columns(
                {'non_existing_col1': pxt.Int | None, 'non_existing_col2': pxt.String | None},
                if_exists='invalid',  # type: ignore[arg-type]
            )
        assert orig_cnames == t.columns()

        # if_exists='error' raises an error if the column already exists
        # by default, if_exists='error'
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: c1'):
            t.add_column(c1=pxt.Int | None)
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: c1'):
            t.add_computed_column(c1=t.c2 + t.c3)
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: c1'):
            t.add_columns({'c1': pxt.Int | None, 'non_existing_col1': pxt.String | None})
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: c1'):
            t.add_column(c1=pxt.Int | None, if_exists='error')
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: c1'):
            t.add_computed_column(c1=t.c2 + t.c3, if_exists='error')
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: c1'):
            t.add_columns({'c1': pxt.Int | None, 'non_existing_col1': pxt.String | None}, if_exists='error')
        assert orig_cnames == t.columns()
        assert_resultset_eq(t.select(t.c1).order_by(t.c1).collect(), orig_res, True)

        # if_exists='ignore' does nothing if the column already exists
        t.add_column(c1=pxt.Int | None, if_exists='ignore')
        assert orig_cnames == t.columns()
        assert_resultset_eq(t.select(t.c1).order_by(t.c1).collect(), orig_res, True)

        t.add_computed_column(c1=t.c2 + 1, if_exists='ignore')
        assert orig_cnames == t.columns()
        assert_resultset_eq(t.select(t.c1).order_by(t.c1).collect(), orig_res, True)

        t.add_columns({'c1': pxt.Int | None, 'non_existing_col1': pxt.String | None}, if_exists='ignore')
        assert 'c1' in t.columns()
        assert_resultset_eq(t.select(t.c1).order_by(t.c1).collect(), orig_res, True)
        assert 'non_existing_col1' in t.columns()

        # if_exists='replace' replaces the column if it has no dependents
        t.add_columns({'c1': pxt.Int | None, 'non_existing_col2': pxt.String | None}, if_exists='replace')
        assert 'c1' in t.columns()
        assert t.select(t.c1).order_by(t.c1).collect()[0] == {'c1': None}
        assert 'non_existing_col2' in t.columns()
        before_cnames = t.columns()

        t.add_computed_column(c1=10, if_exists='replace')
        assert set(t.columns()) == set(before_cnames)
        assert 'c1' in t.columns()
        assert t.select(t.c1).order_by(t.c1).collect()[0] != orig_res[0]
        assert t.select(t.c1).order_by(t.c1).collect()[0] == {'c1': 10}

        # revert restores the state back wrt the underlying persistence.
        # so it will revert the add_column operation and drop the column
        # and not restore the original column it replaced.
        t.revert()
        assert 'c1' not in t.columns()

        t.add_computed_column(c1=10)
        assert set(t.columns()) == set(before_cnames)
        assert 'c1' in t.columns()
        assert t.select(t.c1).order_by(t.c1).collect()[0] == {'c1': 10}

        t.add_computed_column(c1=t.c2 + t.c3, if_exists='replace')
        assert set(t.columns()) == set(before_cnames)
        assert 'c1' in t.columns()
        assert t.select(t.c1).order_by(t.c1).collect()[0] != {'c1': 10}
        assert (
            t.select().order_by(t.c1).collect()[0]['c1']
            == t.select().order_by(t.c1).collect()[0]['c2'] + t.select().order_by(t.c1).collect()[0]['c3']
        )

        # replace will raise an error if the column has dependents
        t.add_computed_column(non_existing_col3=t.c1 + 10)
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS) as exc_info:
            t.add_column(c1=pxt.Int | None, if_exists='replace')
        error_msg = str(exc_info.value).lower()
        assert 'already exists' in error_msg and 'the following columns depend on it: non_existing_col3' in error_msg
        assert 'c1' in t.columns()
        assert t.select(t.c1).order_by(t.c1).collect()[0] != {'c1': 10}
        assert (
            t.select().order_by(t.c1).collect()[0]['c1']
            == t.select().order_by(t.c1).collect()[0]['c2'] + t.select().order_by(t.c1).collect()[0]['c3']
        )

        _ = reload_tester.run_query(t.select(t.c1).order_by(t.c1))

        reload_tester.run_reload_test()

    def test_add_column_replace_failure(self, db_root: DatabaseRoot) -> None:
        """A failed add_column(if_exists='replace') keeps the column it would have replaced."""
        path = db_root.make_catalog_path('tbl')
        t = pxt.create_table(path, {'a': pxt.Int | None, 'c': pxt.Int | None})
        t.insert(a=0, c=1)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Cannot add non-nullable column 'c'"):
            t.add_column(c=pxt.String, if_exists='replace')
        assert t.select(t.c).collect()['c'] == [1]

        reload_catalog()
        t = pxt.get_table(path)
        assert t.select(t.c).collect()['c'] == [1]

    @staticmethod
    @pxt.udf
    def recompute_int_udf(i: int, params: pxt.Json) -> int:
        error_val = params[0]['error_val']
        if error_val is not None and i % error_val == 0:
            raise RuntimeError(f'Error in recompute_udf for value {i}')
        return i + params[0]['incr']

    @staticmethod
    @pxt.udf
    def recompute_str_udf(s: str, params: pxt.Json) -> str:
        i = int(s)
        error_val = params[0]['error_val']
        if error_val is not None and i % error_val == 0:
            raise RuntimeError(f'Error in recompute_udf for value {i}')
        return str(i + params[0]['incr'])

    def test_recompute_keeps_input_error(self, db_root: DatabaseRoot) -> None:
        """A recompute passes on an input cell's stored error to the cells computed from it, as the insert did."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'img': pxt.Image, 'b': pxt.Int | None, 'note': pxt.String | None})
        t.add_computed_column(w=t.img.width)
        t.add_computed_column(w1=t.w + 1)  # computed in SQL
        t.add_computed_column(mode=t.img.mode)
        t.add_computed_column(upper_mode=t.mode.upper())  # computed in SQL
        t.add_computed_column(md=t.img.get_metadata())  # a Json column
        t.insert([{'img': get_image_files(include_bad_image=True)[0]}], on_error='ignore')
        col_names = ['img', 'w', 'w1', 'mode', 'upper_mode', 'md']
        errors = t.select(*(t[name].errortype for name in col_names), *(t[name].errormsg for name in col_names))
        inserted = errors.collect()[0]
        assert inserted['img_errortype'] is not None
        assert all(inserted[f'{name}_errortype'] == inserted['img_errortype'] for name in col_names)
        assert all(inserted[f'{name}_errormsg'] == inserted['img_errormsg'] for name in col_names)

        dependents = {'w': ['w1'], 'mode': ['upper_mode']}
        for name in col_names[1:]:
            for errors_only in (False, True):
                status = t.recompute_columns(name, errors_only=errors_only)
                expected_cols = [f'tbl.{c}' for c in [name, *dependents.get(name, [])]]
                assert (status.num_excs, sorted(status.cols_with_excs)) == (len(expected_cols), sorted(expected_cols))
                assert errors.collect()[0] == inserted

        # an update passes it on as well; errormsg is a value, not the error
        status = t.update({'b': t.w + 1, 'note': t.img.errormsg})
        assert (status.num_excs, status.cols_with_excs) == (1, ['tbl.b'])
        assert t.select(t.b, t.note).collect()[0] == {'b': None, 'note': inserted['img_errormsg']}

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_recompute_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        # the UDFs' state lives in a table, where a hosted catalog's server can read it
        params = pxt.create_table(p('recompute_params'), {'incr': pxt.Int, 'error_val': pxt.Int | None})
        params.insert(incr=0, error_val=None)

        @pxt.query
        def recompute_params() -> pxt.Query:
            return params.select(params.incr, params.error_val)

        t = pxt.create_table(
            p('recompute_test'),
            schema={'i': pxt.Int | None, 's': pxt.String | None},
            _is_data_versioned=is_data_versioned,
        )
        status = t.add_computed_column(i1=self.recompute_int_udf(t.i, recompute_params()))
        assert status.num_excs == 0
        t.add_btree_index('i1')
        status = t.add_computed_column(s1=self.recompute_str_udf(t.s, recompute_params()))
        assert status.num_excs == 0
        status = t.add_computed_column(i2=t.i1 * 2)
        assert status.num_excs == 0
        # TODO(PXT-1277): View support for operational tables
        v = (
            pxt.create_view(p('recompute_view'), base=t.where(t.i < 20), additional_columns={'i3': t.i2 + 1})
            if is_data_versioned
            else None
        )
        view_cols = {'recompute_view.i3'} if v is not None else set()

        def view_rows(n: int) -> int:
            return n if v is not None else 0

        validate_update_status(t.insert({'i': i, 's': str(i)} for i in range(100)), expected_rows=100 + view_rows(20))

        def validate(incr: int, t_interval: tuple[int, int] = (0, 100)) -> None:
            result = t.where((t.i >= t_interval[0]) & (t.i < t_interval[1])).select(t.i1, t.i2).order_by(t.i).collect()
            t_i_range = range(t_interval[0], t_interval[1])
            assert result['i1'] == [i + incr for i in t_i_range], 'i1'
            assert result['i2'] == [2 * (i + incr) for i in t_i_range], 'i2'
            if v is None:
                return
            result = v.where((v.i >= t_interval[0]) & (v.i < t_interval[1])).select(v.i3).order_by(v.i).collect()
            v_i_range = range(t_interval[0], min(t_interval[1], 20))
            assert result['i3'] == [2 * (i + incr) + 1 for i in v_i_range], 'i3'

        # recompute with propagation, via a ColumnRef
        params.update({'incr': 1})
        status = t.i1.recompute()
        assert status.num_rows == 100 + view_rows(20)
        assert set(status.updated_cols) == {'recompute_test.i1', 'recompute_test.i2'} | view_cols
        validate(1)

        # recompute with propagation and predicate, via a Query
        params.update({'incr': 0})
        status = t.where(t.i < 10).recompute_columns(t.i1)
        assert status.num_rows == 10 + view_rows(10)
        assert set(status.updated_cols) == {'recompute_test.i1', 'recompute_test.i2'} | view_cols
        validate(0, t_interval=(0, 10))
        validate(1, t_interval=(11, 100))

        # recompute multiple columns
        params.update({'incr': 1})
        status = t.recompute_columns('i1', t.s1)
        assert status.num_rows == 100 + view_rows(20)
        assert set(status.updated_cols) == {'recompute_test.i1', 'recompute_test.i2', 'recompute_test.s1'} | view_cols
        validate(1)

        # add some errors
        params.update({'incr': 0, 'error_val': 10})
        status = t.recompute_columns('i1')
        assert status.num_rows == 100 + view_rows(20)
        # i1 and its index value col (data-versioned only), plus i2 (i2 has no indexes)
        assert status.num_excs == (30 if is_data_versioned else 20)
        assert set(status.updated_cols) == {'recompute_test.i1', 'recompute_test.i2'} | view_cols
        _ = t.select(t.i2.errormsg).where(t.i2.errormsg != None).collect()
        assert t.where(t.i1.errortype != None).count() == 10
        assert t.where(t.i1.errormsg.startswith('Error in recompute_udf') != None).count() == 10
        assert t.where(t.i2.errortype != None).count() == 10
        assert t.where(t.i2.errormsg.startswith('Error in recompute_udf') != None).count() == 10
        assert t.where(t.i1.errortype == None).count() == 90
        assert t.where(t.i2.errortype == None).count() == 90

        # recompute errors
        params.update({'error_val': None})
        status = t.recompute_columns(t.i1, where=t.i < 10, errors_only=True)
        assert status.num_rows == 1 + view_rows(1)
        assert status.num_excs == 0
        assert set(status.updated_cols) == {'recompute_test.i1', 'recompute_test.i2'} | view_cols
        status = t.recompute_columns(t.i1, errors_only=True)
        assert status.num_rows == 9 + view_rows(1)
        assert status.num_excs == 0
        assert set(status.updated_cols) == {'recompute_test.i1', 'recompute_test.i2'} | view_cols

        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column'):
            t.recompute_columns('h')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='is not a computed column'):
            t.recompute_columns(t.i)
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match='At least one column must be specified'):
            t.recompute_columns()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot use errors_only=True with multiple columns'):
            t.recompute_columns(t.i1, t.s1, errors_only=True)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="not bound by table 'recompute_test'"):
            y = pxt.create_table(p('other_table'), {'i': pxt.Int | None})
            t.recompute_columns('i1', where=y.i == 0)
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r's\.upper is the method upper\(\)'):
            t.recompute_columns('i1', where=t.s.upper == 'a')

        if v is not None:
            s = pxt.create_snapshot(p('recompute_snap'), t, additional_columns={'i4': t.i2 + 1})
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='of a snapshot'):
                s.recompute_columns(s.i4)
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='of a snapshot'):
                s.i4.recompute()
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot recompute column of a base'):
                v.recompute_columns(v.i1)
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot recompute column of a base'):
                v.i1.recompute()

    @pytest.mark.db_roots('proxy', 'cloud', reason='a process without a local database can only use a hosted catalog')
    def test_pure_snapshot_column_in_new_process(self, db_root: DatabaseRoot, tmp_path: Path) -> None:
        """A process that loads a pure snapshot but not its base resolves the snapshot's columns in its catalog."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'i': pxt.Int})
        t.add_computed_column(i1=t.i + 1)
        # a pure snapshot (no added columns, no filter) has no columns of its own: s.i1 is a reference to t's column i1
        s = pxt.create_snapshot(p('snap'), t)

        # expected results, computed in this process, which created t and therefore knows that t is hosted:
        # repr(s.i1) describes column i1 of t, and recompute() fails because a snapshot can't be recomputed
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='of a snapshot') as exc_info:
            s.i1.recompute()
        expected = [repr(s.i1), 'UNSUPPORTED_OPERATION', str(exc_info.value)]

        # a new process loads only the snapshot, never t, and can't start a local database. The column operations
        # must resolve t in the hosted catalog: if they went to the local catalog, they would try to start the local
        # database, and the process would exit with that error.
        # The process prints its results only from the except block: if recompute() succeeds, the process prints
        # nothing and the test fails.
        code = f"""
            s = pxt.get_table({p('snap')!r})
            try:
                s.i1.recompute()
            except pxt.Error as e:
                print(json.dumps([repr(s.i1), e.error_code.name, str(e)]))
        """
        assert run_in_new_process(code, no_local_db_env('embedded', tmp_path)) == expected

    def __test_drop_column_if_not_exists(self, t: pxt.Table, non_existing_col: str | ColumnRef) -> None:
        """Test the if_not_exists parameter of drop_column API"""
        # invalid if_not_exists parameter is rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r"if_not_exists must be one of: \['error', 'ignore'\]"):
            t.drop_column(non_existing_col, if_not_exists='invalid')  # type: ignore[arg-type]

        # if_not_exists='error' raises an error if the column does not exist. The error names the column; a
        # ColumnRef of another table is reported qualified (e.g. 'dummy.dummy_col') -- match on the bare column
        # name, which is publicly available via str(), so this also works for a hosted (proxy) column.
        col_name = non_existing_col if isinstance(non_existing_col, str) else str(non_existing_col)
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match=rf'Unknown column: (\S+\.)?{re.escape(col_name)}$'):
            t.drop_column(non_existing_col, if_not_exists='error')
        # if_not_exists='ignore' does nothing if the column does not exist
        t.drop_column(non_existing_col, if_not_exists='ignore')

    def test_drop_column(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        dummy_t = pxt.create_table(p('dummy'), {'dummy_col': pxt.Int | None})
        num_orig_cols = len(t.columns())
        t.drop_column('c1')
        assert len(t.columns()) == num_orig_cols - 1
        assert 'c1' not in t.columns()
        with pytest.raises(AttributeError, match='Unknown column: c1'):
            _ = t.c1
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column: c1'):
            t.drop_column('c1')
        # non-existing column by name - column was already dropped
        self.__test_drop_column_if_not_exists(t, 'c1')
        # non-existing column by reference - valid column reference
        # but of a different table
        self.__test_drop_column_if_not_exists(t, dummy_t.dummy_col)
        assert 'unknown' not in t.columns()
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column: unknown'):
            t.drop_column('unknown')
        with pytest.raises(AttributeError, match='Unknown column: unknown'):
            t.drop_column(t.unknown)
        # non-existing column by name - column was never created
        self.__test_drop_column_if_not_exists(t, 'unknown')

        # make sure this is still true after reloading the metadata
        reload_catalog()
        t = pxt.get_table(t.get_metadata()['path'])
        assert len(t.columns()) == num_orig_cols - 1

        # revert() works
        t.revert()
        assert len(t.columns()) == num_orig_cols
        assert 'c1' in t.columns()
        _ = t.c1

        # make sure this is still true after reloading the metadata once more
        reload_catalog()
        t = pxt.get_table(t.get_metadata()['path'])
        assert len(t.columns()) == num_orig_cols
        assert 'c1' in t.columns()
        _ = t.c1

        # Test drop_column for a view
        t.drop_column('c1')
        assert len(t.columns()) == num_orig_cols - 1
        assert 'c1' not in t.columns()
        v = pxt.create_view(p('v'), base=t, additional_columns={'v1': t.c3 + 1})
        assert 'c1' not in v.columns()
        assert 'v1' in v.columns()
        # non-existing column by name - column was already dropped, base table column
        self.__test_drop_column_if_not_exists(v, 'c1')
        v.drop_column('v1')
        assert 'v1' not in v.columns()
        # non-existing column by name - column was already dropped, view column
        self.__test_drop_column_if_not_exists(v, 'v1')
        # non-existing column by name - column was never created
        self.__test_drop_column_if_not_exists(t, 'unknown')
        # non-existing column by reference - valid column reference of a different table
        self.__test_drop_column_if_not_exists(v, dummy_t.dummy_col)

        # drop_column is not allowed on a snapshot
        s1 = pxt.create_snapshot(p('s1'), t, additional_columns={'s1': t.c3 + 1})
        assert 'c1' not in s1.columns()
        snap_err = f'snapshot {p("s1")!r}: Cannot drop columns from a snapshot'
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=snap_err):
            s1.drop_column('c1')
        assert 's1' in s1.columns()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=snap_err):
            s1.drop_column('s1')
        assert 's1' in s1.columns()

    def test_drop_column_via_reference(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t1 = pxt.create_table(p('test1'), {'c1': pxt.String | None, 'c2': pxt.String | None})
        t1.insert([{'c1': 'a1', 'c2': 'b1'}, {'c1': 'a2', 'c2': 'b2'}])
        t2 = pxt.create_table(p('test2'), {'c1': pxt.String | None, 'c2': pxt.String | None})

        # cannot pass another table's column reference
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match=r'Unknown column: test2.c2'):
            t1.drop_column(t2.c2)
        assert 'c2' in t1.columns()
        assert 'c2' in t2.columns()
        _ = t1.c2
        _ = t2.c2

        t1.drop_column(t1.c2)
        assert 'c2' not in t1.columns()
        with pytest.raises(AttributeError, match='Unknown column: c2'):
            _ = t1.c2
        with pytest.raises(AttributeError, match='Unknown column: c2'):
            t1.drop_column(t1.c2)
        assert 'c2' in t2.columns()
        pxt.drop_table(t1)
        pxt.drop_table(t2)

    def test_rename_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = create_test_tbl(p('test_tbl'), is_data_versioned=is_data_versioned)
        num_orig_cols = len(t.columns())
        t.rename_column('c1', 'c1_renamed')
        assert len(t.columns()) == num_orig_cols

        def check_rename(t: pxt.Table, known: str, unknown: str) -> None:
            with pytest.raises(AttributeError) as exc_info:
                _ = t.select(t[unknown]).collect()
            assert 'unknown' in str(exc_info.value).lower()
            _ = t.select(t[known]).collect()

        check_rename(t, 'c1_renamed', 'c1')

        # unknown column
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND):
            t.rename_column('unknown', 'unknown_renamed')
        # bad name
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME):
            t.rename_column('c2', 'bad name')
        # existing name
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS):
            t.rename_column('c2', 'c3')

        # make sure this is still true after reloading the metadata
        reload_catalog()
        t = pxt.get_table(p('test_tbl'))
        check_rename(t, 'c1_renamed', 'c1')

        if is_data_versioned:
            # revert() works
            _ = t.select(t.c1_renamed).collect()
            t.revert()
            _ = t.select(t.c1).collect()

            # make sure this is still true after reloading the metadata once more
            reload_catalog()
            t = pxt.get_table(p('test_tbl'))
            check_rename(t, 'c1', 'c1_renamed')

    def test_add_computed_column(self, test_tbl: pxt.Table, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        status = t.add_computed_column(add1=t.c2 + 10)
        assert status.num_excs == 0
        _ = t.show()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='requires exactly one keyword argument'):
            _ = t.add_computed_column(add_a=t.c2 + 1, add_b=t.c2 + 2)

        # TODO(aaron-siegel): This has to be commented out. See explanation in test_exprs.py.
        # with pytest.raises(pxt.RequestError):
        #     t.add_computed_column(add2=(t.c2 - 10) / (t.c3 - 10))

        # with exception in Python for c6.f2 == 10
        status = t.add_computed_column(add2=(t.c6.f2 - 10) / (t.c6.f2 - 10), on_error='ignore')
        assert status.num_excs == 1
        result = t.where(t.add2.errortype != None).select(t.c6.f2, t.add2, t.add2.errortype, t.add2.errormsg).show()
        assert len(result) == 1

        # test case: exceptions in dependencies prevent execution of dependent exprs
        status = t.add_computed_column(add3=self.f2(self.f1(t.c2)), on_error='ignore')
        assert status.num_excs == 10
        result = t.where(t.add3.errortype != None).select(t.c2, t.add3, t.add3.errortype, t.add3.errormsg).show()
        assert len(result) == 10

        # test case: add computed column on a view that refers to a base table column
        v = pxt.create_view(p('test_view'), t)
        v.add_computed_column(add4=v.c2 + 10)
        v.add_computed_column(add5=t.c2 + 10)
        _ = v.show()

        # sanity check persistence
        _ = reload_tester.run_query(t.select().order_by(t.c2))
        _ = reload_tester.run_query(v.select().order_by(v.c2))

        reload_tester.run_reload_test()

    def test_computed_column_types(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test'), {'c1': pxt.Int | None, 'c1_r': pxt.Int, 'c2': pxt.String | None, 'c2_r': pxt.String}
        )

        # Ensure that arithmetic and (non-nullable) function call expressions inherit nullability from their arguments
        t.add_computed_column(arith=t.c1 + 1)
        t.add_computed_column(arith_r=t.c1_r + 1)
        t.add_computed_column(func=t.c2.upper())
        t.add_computed_column(func_r=t.c2_r.upper())

        expected_schema = {
            'c1': 'Int | None',
            'c1_r': 'Int',
            'c2': 'String | None',
            'c2_r': 'String',
            'arith': 'Int | None',
            'arith_r': 'Int',
            'func': 'String | None',
            'func_r': 'String',
        }
        metadata = t.get_metadata()
        actual_schema = {col: val['type_'] for col, val in metadata['columns'].items()}
        assert expected_schema == actual_schema

    def test_repr(self, db_root: DatabaseRoot, test_tbl: pxt.Table, local_embed: pxt.Function) -> None:
        p = db_root.make_catalog_path

        def loc(path: str) -> str:
            """Localized version of p(path), without the pxt://org:db/ prefix"""
            return pxt.catalog.Path.localize(p(path))

        test_tbl.add_btree_index('c2', idx_name='c2_idx')

        validate_repr(
            test_tbl,
            f"""
            table '{p('test_tbl')}'

             Column Name                  Type    Source           Computed With                      Comment
            -------------------------------------------------------------------------------------------------
                      c1                String  test_tbl                          String column with no nulls
                     c1n         String | None  test_tbl
                      c2                   Int  test_tbl
                      c3                 Float  test_tbl
                      c4                  Bool  test_tbl
                      c5             Timestamp  test_tbl
                      c6                  Json  test_tbl
                      c7                  Json  test_tbl
                      c8  Array[(2, 3), int64]  test_tbl  [[1, 2, 3], [4, 5, 6]]

             Index Name Column   Type
            -------------------------
                 c2_idx     c2  btree""",
        )

        v = pxt.create_view(p('test_view'), test_tbl)
        validate_repr(
            v,
            f"""
            view '{p('test_view')}' (of '{loc('test_tbl')}')

             Column Name                  Type    Source           Computed With                      Comment
            -------------------------------------------------------------------------------------------------
                      c1                String  test_tbl                          String column with no nulls
                     c1n         String | None  test_tbl
                      c2                   Int  test_tbl
                      c3                 Float  test_tbl
                      c4                  Bool  test_tbl
                      c5             Timestamp  test_tbl
                      c6                  Json  test_tbl
                      c7                  Json  test_tbl
                      c8  Array[(2, 3), int64]  test_tbl  [[1, 2, 3], [4, 5, 6]]""",
        )

        # test case: view with additional columns
        v2 = pxt.create_view(p('test_subview'), v.where(v.c1 != None), comment='This is an intriguing table comment.')
        v2.add_computed_column(computed1=fill_3x4(v2.c2))
        v2.add_embedding_index('c1', idx_name='idx0', string_embed=local_embed)
        validate_repr(
            v2,
            f"""
            view '{p('test_subview')}' (of '{loc('test_view')}', '{loc('test_tbl')}')
            Where: ~(c1 == None)

             Column Name                  Type        Source           Computed With                      Comment
            -----------------------------------------------------------------------------------------------------
               computed1  Array[(3, 4), int64]  test_subview            fill_3x4(c2)
            .....................................................................................................
                      c1                String      test_tbl                          String column with no nulls
                     c1n         String | None      test_tbl
                      c2                   Int      test_tbl
                      c3                 Float      test_tbl
                      c4                  Bool      test_tbl
                      c5             Timestamp      test_tbl
                      c6                  Json      test_tbl
                      c7                  Json      test_tbl
                      c8  Array[(2, 3), int64]      test_tbl  [[1, 2, 3], [4, 5, 6]]

             Index Name Column  Metric                     Embedding
            --------------------------------------------------------
                   idx0     c1  cosine  local_embedding(c1, dim=512)

            Comment: This is an intriguing table comment.""",
        )

        # test case: snapshot of view
        s1 = pxt.create_snapshot(p('test_snap1'), v2)
        validate_repr(
            s1,
            f"""
            snapshot '{p('test_snap1')}' (of '{loc('test_subview:2')}', '{loc('test_view:0')}', '{loc('test_tbl:3')}')
            Where: ~(c1 == None)

             Column Name                  Type        Source           Computed With                      Comment
            -----------------------------------------------------------------------------------------------------
               computed1  Array[(3, 4), int64]  test_subview            fill_3x4(c2)
            .....................................................................................................
                      c1                String      test_tbl                          String column with no nulls
                     c1n         String | None      test_tbl
                      c2                   Int      test_tbl
                      c3                 Float      test_tbl
                      c4                  Bool      test_tbl
                      c5             Timestamp      test_tbl
                      c6                  Json      test_tbl
                      c7                  Json      test_tbl
                      c8  Array[(2, 3), int64]      test_tbl  [[1, 2, 3], [4, 5, 6]]

            Comment: This is an intriguing table comment.""",
        )

        # test case: snapshot of base table
        s2 = pxt.create_snapshot(p('test_snap2'), test_tbl)
        validate_repr(
            s2,
            f"""
            snapshot '{p('test_snap2')}' (of '{loc('test_tbl:3')}')

             Column Name                  Type    Source           Computed With                      Comment
            -------------------------------------------------------------------------------------------------
                      c1                String  test_tbl                          String column with no nulls
                     c1n         String | None  test_tbl
                      c2                   Int  test_tbl
                      c3                 Float  test_tbl
                      c4                  Bool  test_tbl
                      c5             Timestamp  test_tbl
                      c6                  Json  test_tbl
                      c7                  Json  test_tbl
                      c8  Array[(2, 3), int64]  test_tbl  [[1, 2, 3], [4, 5, 6]]""",
        )

        # test case: snapshot with additional columns
        s3 = pxt.create_snapshot(p('test_snap3'), test_tbl, additional_columns={'computed1': test_tbl.c2 + test_tbl.c3})
        validate_repr(
            s3,
            f"""
            snapshot '{p('test_snap3')}' (of '{loc('test_tbl:3')}')

             Column Name                  Type      Source           Computed With                      Comment
            ---------------------------------------------------------------------------------------------------
               computed1                 Float  test_snap3                 c2 + c3
            ...................................................................................................
                      c1                String    test_tbl                          String column with no nulls
                     c1n         String | None    test_tbl
                      c2                   Int    test_tbl
                      c3                 Float    test_tbl
                      c4                  Bool    test_tbl
                      c5             Timestamp    test_tbl
                      c6                  Json    test_tbl
                      c7                  Json    test_tbl
                      c8  Array[(2, 3), int64]    test_tbl  [[1, 2, 3], [4, 5, 6]]""",
        )

        # test case: columns of a view, described through their owner table
        validate_repr(
            v2.c1,
            f"""
            Column
            'c1'
            (of table '{p('test_tbl')}')

             Column Name    Type    Source Computed With                      Comment
            -------------------------------------------------------------------------
                      c1  String  test_tbl                String column with no nulls""",
        )
        validate_repr(
            v2.c2,
            f"""
            Column
            'c2'
            (of table '{p('test_tbl')}')

             Column Name Type    Source Computed With Comment
            -----------------------------------------------------
                      c2  Int  test_tbl

             Index Name Column   Type
            -------------------------
                 c2_idx     c2  btree""",
        )

        # Not supported over a hosted (proxy) catalog yet: the proxy md export lacks the ancestor chain of an
        # iterator view over a snapshot of a view
        if db_root.id != 'local':
            return

        iterator_view_1 = pxt.create_view(p('iterator_view_1'), s1, iterator=DummyIterator(s1.c2))
        validate_repr(
            iterator_view_1,
            f"""
            view 'iterator_view_1' (of '{loc('test_subview:2')}', '{loc('test_view:0')}', '{loc('test_tbl:3')}')

             Column Name                  Type           Source           Computed With                      Comment
            --------------------------------------------------------------------------------------------------------
                     pos                   Int  iterator_view_1           DummyIterator
                    out1                String  iterator_view_1           DummyIterator
                    out2                   Int  iterator_view_1           DummyIterator
            ........................................................................................................
               computed1  Array[(3, 4), int64]     test_subview            fill_3x4(c2)
            ........................................................................................................
                      c1                String         test_tbl                          String column with no nulls
                     c1n         String | None         test_tbl
                      c2                   Int         test_tbl
                      c3                 Float         test_tbl
                      c4                  Bool         test_tbl
                      c5             Timestamp         test_tbl
                      c6                  Json         test_tbl
                      c7                  Json         test_tbl
                      c8  Array[(2, 3), int64]         test_tbl  [[1, 2, 3], [4, 5, 6]]""",
        )

        iterator_view_2 = pxt.create_view(
            p('iterator_view_2'),
            iterator_view_1,
            iterator=DummyIterator2(iterator_view_1.out2),
            additional_columns={'iterator_view_2_col_1': '"' + iterator_view_1.out1 + '"'},
        )
        iterator_view_2.add_computed_column(iterator_view_2_col_2=stock_price(iterator_view_2.iterator_view_2_col_1))
        validate_repr(
            iterator_view_2,
            f"""
            view 'iterator_view_2' (of '{loc('iterator_view_1')}', '{loc('test_subview:2')}', '{loc('test_view:0')}', '{loc('test_tbl:3')}')

                        Column Name                  Type           Source                       Computed With                      Comment
            -------------------------------------------------------------------------------------------------------------------------------
                                pos                   Int  iterator_view_2                      DummyIterator2
                               out1                String  iterator_view_2                      DummyIterator2
                               out3                   Int  iterator_view_2                      DummyIterator2
              iterator_view_2_col_1                String  iterator_view_2                  ('"' + out1) + '"'
              iterator_view_2_col_2                 Float  iterator_view_2  stock_price(iterator_view_2_col_1)
            ...............................................................................................................................
                               out2                   Int  iterator_view_1                       DummyIterator
            ...............................................................................................................................
                          computed1  Array[(3, 4), int64]     test_subview                        fill_3x4(c2)
            ...............................................................................................................................
                                 c1                String         test_tbl                                      String column with no nulls
                                c1n         String | None         test_tbl
                                 c2                   Int         test_tbl
                                 c3                 Float         test_tbl
                                 c4                  Bool         test_tbl
                                 c5             Timestamp         test_tbl
                                 c6                  Json         test_tbl
                                 c7                  Json         test_tbl
                                 c8  Array[(2, 3), int64]         test_tbl              [[1, 2, 3], [4, 5, 6]]""",  # noqa: E501
        )

    def test_common_col_names(self, db_root: DatabaseRoot) -> None:
        """Make sure that commonly used column names don't collide with Table member vars"""
        p = db_root.make_catalog_path
        names = ['id', 'name', 'version', 'comment']
        schema = dict.fromkeys(names, pxt.Int)
        tbl = pxt.create_table(p('test'), schema)
        status = tbl.insert(dict.fromkeys(names, id) for id in range(10))
        assert status.num_rows == 10
        assert status.num_excs == 0
        assert tbl.count() == 10
        # we can create references to those column via __getattr__
        _ = tbl.select(tbl.id, tbl.name, tbl.version, tbl.comment).collect()

    def test_table_api_on_dropped_table(self, db_root: DatabaseRoot, local_embed: pxt.Function) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int | None, 'c2': pxt.String | None})
        pxt.drop_table(p('test'))
        unknown_tbl_msg = 'Table was dropped'

        def assert_dropped_query(make_query: Callable[[], Any]) -> None:
            # Query builders (select/where/group_by/order_by/limit) make no server roundtrip, so a local catalog
            # detects the dropped table when the query is built while a proxy catalog tolerates stale metadata and
            # detects it when the query executes.
            try:
                query = make_query()
            except pxt.Error as exc:
                assert exc.error_code is pxt.ErrorCode.TABLE_NOT_FOUND
                assert unknown_tbl_msg in str(exc)
                return
            with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
                query.collect()

        # verify that queries and data changes fail with unkown_tbl_msg
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.delete(t.c1 > 3)
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.insert([{'c1': 1, 'c2': 'abc'}])
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.update({'c1': 2})
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.batch_update([{'c1': 2, 'c2': 'f'}])

        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.add_column(c2=pxt.Int | None)
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.add_columns({'c2': pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.add_computed_column(c3=t.c1 + 10)
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            t.add_embedding_index('c2', string_embed=local_embed)
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            t.drop_embedding_index(column='c2', if_not_exists='ignore')
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            t.drop_index(column='c2')
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            t.drop_column('c1')
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            t.rename_column('c1', 'c1_renamed')

        assert_dropped_query(lambda: t.group_by(t.c1))
        assert_dropped_query(lambda: t.select(t.c1))
        assert_dropped_query(lambda: t.where(t.c1 > 3))
        assert_dropped_query(lambda: t.order_by(t.c1))

        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.collect()
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.count()
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.head()
        assert_dropped_query(lambda: t.limit(1))
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.tail()
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.show()

        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            t.describe()
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.get_metadata()
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t.list_views()
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = repr(t)
        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            _ = t._repr_html_()

        # dataset exports are not implemented over proxy
        if db_root.id == 'local':
            with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
                _ = t.to_coco_dataset()
            with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
                _ = t.to_pytorch_dataset()

        with pxt_raises(pxt.ErrorCode.TABLE_NOT_FOUND, match=unknown_tbl_msg):
            t.revert()

    def test_drop_column_in_view_predicate(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None, 'c2': pxt.Int | None})
        v1 = pxt.create_view(p('view1'), t.where(t.c1 % 2 == 0), additional_columns={'vc1': pxt.Int | None})
        v2 = pxt.create_view(p('view2'), v1.where((t.c1 + v1.vc1) % 2 == 0), additional_columns={'vc2': pxt.Int | None})
        v3 = pxt.create_view(
            p('view3'),
            v2.where(((v1.vc1 + v2.vc2) - (t.c1 + t.c2)) % 5 == 0),
            additional_columns={'vc3': pxt.Int | None},
        )
        _ = pxt.create_view(p('view4'), v3.where((t.c2 / v3.vc3) < 19), additional_columns={'vc4': pxt.Int | None})

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Cannot drop column 'c1' because the following views depend on it:\n"
            r'view: .*view1, predicate: c1 % 2 == 0\n'
            r'view: .*view2, predicate: \(c1 \+ vc1\) % 2 == 0\n'
            r'view: .*view3, predicate: \(\(vc1 \+ vc2\) - \(c1 \+ c2\)\) % 5 == 0',
        ):
            t.drop_column('c1')

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Cannot drop column 'c2' because the following views depend on it:\n"
            r'view: .*view3, predicate: \(\(vc1 \+ vc2\) - \(c1 \+ c2\)\) % 5 == 0\n'
            r'view: .*view4, predicate: c2 / vc3 < 19',
        ):
            t.drop_column('c2')

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Cannot drop column 'vc1' because the following views depend on it:\n"
            r'view: .*view2, predicate: \(c1 \+ vc1\) % 2 == 0\n'
            r'view: .*view3, predicate: \(\(vc1 \+ vc2\) - \(c1 \+ c2\)\) % 5 == 0',
        ):
            v1.drop_column('vc1')

    def test_drop_last_column(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None, 'c2': pxt.Int | None})
        # drop the first column
        t.drop_column('c1')
        # drop an unknown column
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column: c3'):
            t.drop_column('c3')
        # drop the last column
        with pxt_raises(
            pxt.ErrorCode.MISSING_REQUIRED,
            match="Cannot drop column 'c2' because it is the last remaining column in this table",
        ):
            t.drop_column('c2')

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_add_column_with_metadata(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        """Combined test for t.add_column() and t.add_columns()"""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None, 'c2': pxt.String | None})

        # invalid metadata parameters are rejected
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match=r"media_validation must be one of: \['on_read', 'on_write']"
        ):
            t.add_column(non_existing_col1={'type': pxt.Image | None, 'media_validation': 'on_error'})
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match="'stored' must be a bool; got <class 'float'>"):
            t.add_column(non_existing_col1={'type': pxt.Image | None, 'stored': float})
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="invalid key 'invalid_key'"):
            t.add_column(non_existing_col1={'type': pxt.Image | None, 'invalid_key': 'value'})
        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match="'type' or 'value' must be specified"):
            t.add_column(non_existing_col1={'stored': True})

        # valid metadata parameters are accepted
        t.add_column(c3={'type': pxt.Image | None, 'stored': True, 'media_validation': 'on_write'})
        assert t.get_metadata()['columns']['c3']['is_stored']
        assert t.get_metadata()['columns']['c3']['media_validation'] == 'on_write'

        # add_columns() carries per-column metadata across a batch
        t.add_columns(
            {
                'c4': {'type': pxt.Video | None, 'media_validation': 'on_read'},
                'c5': {'type': pxt.Image | None, 'stored': True},
            }
        )
        assert t.get_metadata()['columns']['c4']['media_validation'] == 'on_read'
        assert t.get_metadata()['columns']['c5']['is_stored']

        # make sure this metadata is persisted
        reload_catalog(do_reload_catalog)

        t = pxt.get_table(p('tbl'))
        assert list(t.get_metadata()['columns']) == ['c1', 'c2', 'c3', 'c4', 'c5']
        assert t.get_metadata()['columns']['c3']['is_stored']
        assert t.get_metadata()['columns']['c3']['media_validation'] == 'on_write'
        assert t.get_metadata()['columns']['c4']['media_validation'] == 'on_read'
        assert t.get_metadata()['columns']['c5']['is_stored']

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_table_comment(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None}, comment='This is a test table.')
        assert t.get_metadata()['comment'] == 'This is a test table.'

        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('tbl'))
        assert t.get_metadata()['comment'] == 'This is a test table.'

        # check that raw object JSON comments are rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`comment` must be a string'):
            pxt.create_table(p('tbl_invalid'), {'c': pxt.Int | None}, comment={'comment': 'This is a test table.'})  # type: ignore[arg-type]

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_table_custom_metadata(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        custom_metadata = {'key1': 'value1', 'key2': 2, 'key3': [1, 2, 3]}
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None}, custom_metadata=custom_metadata)
        assert t.get_metadata()['custom_metadata'] == custom_metadata

        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('tbl'))
        assert t.get_metadata()['custom_metadata'] == custom_metadata

        # check that invalid JSON user metadata are rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`custom_metadata` must be JSON-serializable'):
            pxt.create_table(p('tbl_invalid'), {'c': pxt.Int | None}, custom_metadata={'key': set})

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_column_custom_metadata(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        custom_metadata = {'key1': 'value1', 'key2': 2, 'key3': [1, 2, 3]}
        t = pxt.create_table(p('tbl'), {'c': {'type': pxt.Int | None, 'custom_metadata': custom_metadata}})
        assert t.get_metadata()['columns']['c']['custom_metadata'] == custom_metadata

        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('tbl'))
        assert t.get_metadata()['columns']['c']['custom_metadata'] == custom_metadata

        # add_computed_column with custom_metadata
        t.add_computed_column(c2=(t.c + 1), custom_metadata=custom_metadata)

        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('tbl'))
        assert t.get_metadata()['columns']['c2']['custom_metadata'] == custom_metadata

        # check that invalid JSON user metadata are rejected for columns
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`custom_metadata` must be JSON-serializable'):
            pxt.create_table(p('tbl_invalid'), {'c': {'type': pxt.Int | None, 'custom_metadata': {'key': set}}})

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_column_comment(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c': {'type': pxt.Int | None, 'comment': 'This is a test column.'}})
        assert t.get_metadata()['columns']['c']['comment'] == 'This is a test column.'

        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('tbl'))
        assert t.get_metadata()['columns']['c']['comment'] == 'This is a test column.'

        # add_computed_column with comment
        t.add_computed_column(c2=t.c + 1, comment='This is a computed column.')

        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('tbl'))
        assert t.get_metadata()['columns']['c2']['comment'] == 'This is a computed column.'

        # check that raw object JSON comments are rejected for columns
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match="'comment' must be a string"):
            pxt.create_table(
                p('tbl_invalid'),
                {'c': {'type': pxt.Int | None, 'comment': {'comment': 'This is a test column.'}}},  # type: ignore[dict-item]
            )

    def test_case_insensitive_columns(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Column names are matched case-insensitively, and the folded spelling is what gets stored."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('T'),
            {'MyCol': pxt.Int | None, 'Other': pxt.String},
            primary_key=['OTHER'],
            _is_data_versioned=is_data_versioned,
        )

        # stored and displayed folded
        assert t.columns() == ['mycol', 'other']
        assert set(t.get_metadata()['columns'].keys()) == {'mycol', 'other'}

        # every lookup form resolves
        _ = t.mycol, t.MyCol, t['MYCOL']  # raise AttributeError if the name does not resolve

        t.insert([{'MYCOL': 1, 'other': 'a'}])
        assert t.select(t.MyCol).collect()['mycol'] == [1]
        t.update({'MyCol': 2})
        assert t.select(t.mycol).collect()['mycol'] == [2]
        t.batch_update([{'MYCOL': 3, 'OTHER': 'a'}])
        assert t.select(t.mycol).collect()['mycol'] == [3]

        t.add_computed_column(Doubled=t.MyCol * 2)
        assert 'doubled' in t.columns()
        t.recompute_columns('DOUBLED')
        t.drop_column('DOUBLED')
        assert 'doubled' not in t.columns()

        # inserted rows don't need to agree on the column spelling
        t.insert([{'MyCol': 10, 'OTHER': 'b'}, {'other': 'c'}])
        rows = t.order_by(t.OTHER).collect()
        assert [(r['mycol'], r['other']) for r in rows] == [(3, 'a'), (10, 'b'), (None, 'c')]

        # a case-only rename does nothing
        version_before = t.get_metadata()['version']
        t.rename_column('mycol', 'MYCOL')
        assert t.columns() == ['mycol', 'other']
        assert t.get_metadata()['version'] == version_before

        # the table itself resolves under any casing
        assert pxt.get_table(p('t')) == pxt.get_table(p('T'))

        # alter_column resolves its column in any casing
        t2 = pxt.create_table(p('t2'), {'Num': pxt.Int}, _is_data_versioned=is_data_versioned)
        t2.alter_column('NUM', type_=pxt.Int | None)
        validate_update_status(t2.insert([{'num': None}]), 1)

        # a pydantic model's field names are matched like a dict row's keys
        class Row(pydantic.BaseModel):
            MYCOL: int
            other: str

        validate_update_status(t.insert([Row(MYCOL=20, other='d')]), 1)
        assert t.where(t.OTHER == 'd').collect()['mycol'] == [20]

    def test_case_insensitive_column_name_resolution(self, db_root: DatabaseRoot) -> None:
        """Names that fold onto each other, or onto a reserved name, are rejected."""
        p = db_root.make_catalog_path

        with pxt_raises(pxt.ErrorCode.INVALID_SCHEMA, match=r'Column names are case-insensitive'):
            pxt.create_table(p('bad'), {'a': pxt.Int | None, 'A': pxt.String | None})

        t = pxt.create_table(p('t'), {'c': pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.INVALID_SCHEMA, match=r'Column names are case-insensitive'):
            t.add_columns({'a': pxt.Int | None, 'A': pxt.String | None})

        # a folded collision with an existing column is an error
        t.add_column(mycol=pxt.Int | None)
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: mycol'):
            t.add_column(MyCol=pxt.String | None)
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: mycol'):
            t.add_computed_column(MYCOL=t.c + 1)
        t.add_column(MyCol=pxt.String | None, if_exists='ignore')
        validate_update_status(t.insert([{'MYCOL': 7}]), 1)
        t.add_column(MYCOL=pxt.String | None, if_exists='replace')
        validate_update_status(t.insert([{'MYCOL': 'a string'}]), 1)

        # insert and update
        with pxt_raises(pxt.ErrorCode.INVALID_SCHEMA, match='Column names are case-insensitive'):
            t.insert([{'C': 1, 'c': 2}])
        with pxt_raises(pxt.ErrorCode.INVALID_SCHEMA, match='Column names are case-insensitive'):
            t.update({'C': 1, 'c': 2})

        # the reserved-name ban applies after folding
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match='is a reserved name in Pixeltable'):
            pxt.create_table(p('bad'), {'Count': pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match='is a reserved name in Pixeltable'):
            t.add_columns({'Count': pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match='is a reserved name in Pixeltable'):
            pxt.create_table(p('bad'), {'Class': pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match='is a reserved name in Pixeltable'):
            t.rename_column('c', 'Count')
        # a Python keyword is reserved in every casing, for index names as well as column names
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match='is a reserved name in Pixeltable'):
            t.rename_column('c', 'Class')
        with pxt_raises(pxt.ErrorCode.INVALID_COLUMN_NAME, match='is a reserved name in Pixeltable'):
            t.add_btree_index('c', idx_name='Class')
        assert 'c' in t.columns()

        class AmbiguousRow(pydantic.BaseModel):
            C: int
            c: int

        with pxt_raises(pxt.ErrorCode.INVALID_SCHEMA, match='Column names are case-insensitive'):
            t.insert([AmbiguousRow(C=1, c=2)])

    @pytest.mark.db_roots('local', reason="Operational table feature, doesn't need to run with proxy")
    def test_unsupported_operational_tbl_ops(self, uses_db: None) -> None:
        operational_tbl = pxt.create_table('t0', {'n': pxt.Int | None}, _is_data_versioned=False)
        data_versioned_tbl = pxt.create_table('t1', {'n': pxt.Int | None}, _is_data_versioned=True)

        # Joins between data-versioned and operational tables are not supported.
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match='join is not supported between data-versioned and operational tables',
        ):
            data_versioned_tbl.select().join(operational_tbl, on=(data_versioned_tbl.n == operational_tbl.n))
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match='join is not supported between data-versioned and operational tables',
        ):
            operational_tbl.select().join(data_versioned_tbl, on=(data_versioned_tbl.n == operational_tbl.n))

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Revert is supported on data-versioned tables only'):
            operational_tbl.revert()
