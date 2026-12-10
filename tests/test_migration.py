import glob
import logging
import os
import platform
import subprocess
import uuid
import warnings
from datetime import datetime
from typing import Any, Iterator

import numpy as np
import pixeltable_pgserver
import pytest
import sqlalchemy as sql
import toml
from sqlalchemy import orm

import pixeltable as pxt
import pixeltable.exceptions as excs
from pixeltable.env import Env
from pixeltable.exprs import FunctionCall, Literal
from pixeltable.func import CallableFunction
from pixeltable.metadata import VERSION, SystemInfo
from pixeltable.metadata.converters.convert_54 import _contains_pickled_fn
from pixeltable.metadata.converters.util import convert_table_md
from pixeltable.metadata.notes import VERSION_NOTES
from pixeltable.metadata.schema import Table, TableSchemaVersion, TableVersion

from .conftest import clean_db
from .utils import (
    SAMPLE_IMAGE_URL,
    get_audio_files,
    get_documents,
    get_video_files,
    reload_catalog,
    rerun,
    skip_test_if_not_installed,
    validate_update_status,
)

_logger = logging.getLogger('pixeltable_test')


@pytest.fixture
def fresh_db_after(init_env: None) -> Iterator[None]:
    """Leave the worker an empty database and a connected Env after the test.

    A dump whose upgrade fails in Env._init_env() leaves the process without a connected Env and the worker's
    database partly migrated; every later test on the worker would then fail in its setup. The test restores dumps
    into the embedded Postgres server, absent with an external database.
    """
    if os.environ.get('PIXELTABLE_DB_CONNECT_STR') is not None:
        pytest.skip('restores dumps into the embedded Postgres server')
    yield
    Env._init_env(reinit_db=True)


class TestMigration:
    def test_convert_53_normalize(self) -> None:
        """Unit test for the version 53->54 function-serialization normalization (no DB needed)."""
        from pixeltable.metadata.converters.convert_53 import _normalize

        # base form (Function._as_dict, non-polymorphic): singular 'signature' -> 'signatures' list, even when
        # the function dict is nested (here as a computed-column value_expr)
        md = {'cols': {'c': {'value_expr': {'_classpath': 'p.CallableFunction', 'path': 'a.f', 'signature': {'s': 1}}}}}
        _normalize(md)
        assert md['cols']['c']['value_expr'] == {
            '_classpath': 'p.CallableFunction',
            'path': 'a.f',
            'signatures': [{'s': 1}],
        }

        # by-value ExprTemplateFunction: 'expr' + 'signature' -> 'templates' list
        md = {'fn': {'_classpath': 'p.ExprTemplateFunction', 'expr': {'e': 1}, 'signature': {'s': 2}, 'name': 'g'}}
        _normalize(md)
        assert md['fn'] == {
            '_classpath': 'p.ExprTemplateFunction',
            'name': 'g',
            'templates': [{'expr': {'e': 1}, 'signature': {'s': 2}}],
        }

        # a root-level function dict is rewritten too (the substitution_fn-based walkers never visit the root)
        md = {'_classpath': 'p.CallableFunction', 'path': 'a.f', 'signature': {'s': 1}}
        _normalize(md)
        assert md == {'_classpath': 'p.CallableFunction', 'path': 'a.f', 'signatures': [{'s': 1}]}

        # non-targets are left untouched:
        # QueryTemplateFunction carries its own 'signature' (no 'path'/'expr')
        qtf = {
            '_classpath': 'p.QueryTemplateFunction',
            'name': 'q',
            'signature': {'s': 1},
            'df': {},
            'return_scalar': False,
        }
        md = {'fn': {**qtf}}
        _normalize(md)
        assert md['fn'] == qtf
        # the store_md of a pickled UDF has a 'signature' but no '_classpath'
        store = {'name': 'h', 'store_md': {'signature': {'s': 1}, 'batch_size': None}, 'binary': '=='}
        md = {'fn': {'name': 'h', 'store_md': {'signature': {'s': 1}, 'batch_size': None}, 'binary': '=='}}
        _normalize(md)
        assert md['fn'] == store
        # already-converted (list) forms are idempotent
        already = {'_classpath': 'p.CallableFunction', 'path': 'a.f', 'signatures': [{'s': 1}]}
        md = {'fn': {**already}}
        _normalize(md)
        assert md['fn'] == already

    @pytest.mark.usefixtures('fresh_db_after')
    @rerun(reruns=3, reruns_delay=8)  # Deal with occasional concurrency issues
    @pytest.mark.skipif(platform.system() == 'Windows', reason='Does not run on Windows')
    @pytest.mark.skipif('t4' in os.environ.get('PXTTEST_CI_OS', ''), reason='Too slow on t4 CI instances')
    def test_db_migration(self, init_env: None, caplog: pytest.LogCaptureFixture) -> None:
        skip_test_if_not_installed('transformers')
        # the dumps contain a sentence-mode string_splitter view, which needs spacy to compute inserted rows
        skip_test_if_not_installed('spacy')
        # pytest keeps the entire log in memory during the test, and this is a very long-running test, which results in
        # a large memory footprint. Adjust the level of captured log to reduce the memory pressure.
        caplog.set_level(logging.WARNING, logger='sqlalchemy.engine')

        env = Env.get()
        pg_package_dir = os.path.dirname(pixeltable_pgserver.__file__)
        pg_restore_binary = f'{pg_package_dir}/pginstall/bin/pg_restore'
        _logger.info(f'Using pg_restore binary at: {pg_restore_binary}')
        dump_files = glob.glob('tests/data/dbdumps/*.dump.gz')
        dump_files.sort()
        assert len(dump_files) > 0
        versions_found: list[int] = []

        for dump_file in dump_files:
            _logger.info(f'Testing migration from DB dump {dump_file}.')
            info_file = dump_file.removesuffix('.dump.gz') + '-info.toml'
            with open(info_file, 'r', encoding='utf-8') as fp:
                info = toml.load(fp)
                old_version = info['pixeltable-dump']['metadata-version']
                assert isinstance(old_version, int)

            _logger.info(f'Migrating from version: {old_version} -> {VERSION}')
            versions_found.append(old_version)

            # For this test we need the raw DB URL, without a driver qualifier. (The driver qualifier is needed by
            # SQLAlchemy, but command-line Postgres won't know how to interpret it.)
            db_url = env._db_server.get_uri(env._db_name)
            _logger.info(f'DB URL: {db_url}')
            clean_db(drop_md_tables=True)
            with open(dump_file, 'rb') as dump:
                gunzip_process = subprocess.Popen(['gunzip', '-c'], stdin=dump, stdout=subprocess.PIPE)
                subprocess.run(
                    [pg_restore_binary, '-d', db_url, '-U', 'postgres'], stdin=gunzip_process.stdout, check=True
                )

            with orm.Session(env.engine) as session:
                md = session.query(SystemInfo).one().md
                assert md['schema_version'] == old_version

            # Older database artifacts may contain references to UDFs that exist solely as part of the DB migration
            # test framework (and are not part of the Pixeltable UDF library), but have been moved or renamed. We
            # perform a manual database "migration" to alter these specific UDF names before proceeding with the
            # main part of the migration test.
            with orm.Session(env.engine) as session:
                convert_table_md(session.connection(), substitution_fn=self.__substitute_md)
                session.commit()

            # make sure we run the env db setup, migrating to the current version
            Env._init_env()
            env = Env.get()

            with orm.Session(env.engine) as session:
                md = session.query(SystemInfo).one().md
                assert md['schema_version'] == VERSION
                assert len(md['catalog_id']) == 32

            try:
                # PixeltableWarning is configured as an error in tests (see pyproject.toml). Dumps at or below
                # version 54 may contain computed columns backed by pickled functions (apply()/stored UDFs); those
                # references are left in place by the 54->55 converter and load as InvalidFunction, which warns that
                # the column is no longer valid. Tolerate only that specific warning, and only for pre-55 dumps, so
                # any other PixeltableWarning (or an invalid-column warning from a >= 55 dump) still fails the test.
                with warnings.catch_warnings():
                    if old_version < 55:
                        warnings.filterwarnings(
                            'ignore',
                            message='The computed column .* is no longer valid',
                            category=excs.PixeltableWarning,
                        )

                    reload_catalog()

                    # Drop the pickled-function columns so the insert-based verification below can run; a real user
                    # would do the same to make such a table writable again.
                    self._drop_pickled_columns()
                    # Older dumps contain a view over a ComponentIterator subclass, which is no longer supported; its
                    # iterator loads as invalid and would block inserts into the base table.
                    pxt.drop_table('custom_iterator', force=True, if_not_exists='ignore')

                    # TODO: We need many more of these sorts of checks.
                    if 12 <= old_version <= 14:
                        self._run_v12_tests()
                    if 13 <= old_version <= 14:
                        self._run_v13_tests()
                    if old_version >= 15:
                        self._run_v15_tests()
                    if old_version >= 19:
                        self._run_v19_tests(old_version)
                    if old_version >= 30:
                        self._run_v30_tests()
                    if old_version >= 33:
                        self._verify_v33()
                    if old_version >= 45:
                        self._verify_v45()
                    if old_version >= 48:
                        self._verify_v48()
                    # For version 49, the test can only be run on the exact version since creating tables with
                    # invalid primary keys fails post version 49. Therefore the dump cannot have invalid primary keys.
                    if old_version == 49:
                        self._verify_v49()
                    if old_version >= 50:
                        self._verify_v49_query_scalar()
                    if old_version >= 55:
                        self._verify_c7_null()
                        self._verify_mixed_case_names()

                    pxt.drop_table('sample_table', force=True)

            except Exception as e:
                raise RuntimeError(
                    f'Migration test failed on version {old_version} with `{e.__class__.__qualname__}`: {e}'
                ) from e

        _logger.info(f'Verified DB dumps with versions: {versions_found}')
        assert VERSION in versions_found, (
            f'No DB dump found for current schema version {VERSION}. You can generate one with:\n'
            f'`rm target/*.dump.gz target/*.toml; python -m tool.create_test_db_dump'
            f' && mv target/*.dump.gz target/*.toml tests/data/dbdumps`'
        )
        assert VERSION in VERSION_NOTES, (
            f'No version notes found for current schema version {VERSION}. '
            f'Please add them to pixeltable/metadata/notes.py.'
        )

    @classmethod
    def _drop_pickled_columns(cls) -> None:
        """Drop every computed column backed by a pickled function from all (mutable) tables in the catalog.

        A pickled function is a CallableFunction without a fully-qualified path (an apply() result or a stored UDF)
        and loads as an InvalidFunction; @pxt.query columns are a different function type and are left in place.
        Snapshots are skipped because their columns are immutable; a pickled column visible through a snapshot
        lives in the base version it pins, which no drop can rewrite.
        """
        # A pickled column may have dependents in other tables (a view's computed column referencing a base
        # table's column), and a column with dependents can't be dropped.
        # Sweeping all tables until a sweep drops nothing lets each dependent drop before the column it needs.
        while True:
            dropped_any = False
            for path in pxt.list_tables():
                t = pxt.get_table(path)
                if t._tbl_path.is_snapshot():
                    continue
                for name in [n for n in t.columns() if cls.__is_pickled_column(t, n)]:
                    try:
                        t.drop_column(name)
                        dropped_any = True
                    except excs.Error:
                        pass
            if not dropped_any:
                break

    @staticmethod
    def __is_pickled_column(t: pxt.Table, name: str) -> bool:
        # Inspect the serialized value_expr, not the loaded expr: a legacy pickled function loads as an
        # InvalidFunction, but its stored dict still carries the pickle markers _contains_pickled_fn() looks for.
        return _contains_pickled_fn(t[name].col.value_expr_dict)

    @classmethod
    def _run_v12_tests(cls) -> None:
        """Tests that apply to DB artifacts of version 12-14."""
        pxt.get_table('sample_table').describe()
        pxt.get_table('views/sample_view').describe()
        pxt.get_table('views/sample_snapshot').describe()

    @classmethod
    def _run_v13_tests(cls) -> None:
        """Tests that apply to DB artifacts of version 13-14."""
        t = pxt.get_table('views/empty_view')
        # Test that the batched function is properly loaded as batched
        expr = t['batched'].col.value_expr
        assert isinstance(expr, FunctionCall) and isinstance(expr.fn, CallableFunction) and expr.fn.is_batched

    @classmethod
    def _run_v15_tests(cls) -> None:
        """Tests that apply to DB artifacts of version 15+."""
        # Test that computed column metadata of tables and views loads properly by forcing
        # the tables to describe themselves
        pxt.get_table('base_table').describe()
        pxt.get_table('views/view').describe()
        pxt.get_table('views/snapshot').describe()
        pxt.get_table('views/view_of_views').describe()
        pxt.get_table('views/empty_view').describe()

        v = pxt.get_table('views/view')
        e = pxt.get_table('views/empty_view')

        # Test that batched functions are properly loaded as batched
        expr = e['empty_view_batched'].col.value_expr
        assert isinstance(expr, FunctionCall) and isinstance(expr.fn, CallableFunction) and expr.fn.is_batched

        # Test that timestamp literals are properly stored as aware datetimes
        expr = v['view_timestamp_const_1'].col.value_expr
        assert isinstance(expr, Literal) and isinstance(expr.val, datetime) and expr.val.tzinfo is not None

        # Test that timestamp columns are properly converted to aware columns (TIMESTAMPTZ in Postgres)
        ts1 = v.select(v.c5).head(1)[0]['c5']
        assert isinstance(ts1, datetime)
        assert ts1.tzinfo is not None  # ensure timestamps are aware

        # Test that InlineLists are properly loaded
        inline_list_exprs = (
            v.where(v.c2 == 19).select(v.base_table_inline_list_exprs).head(1)['base_table_inline_list_exprs'][0]
        )
        assert inline_list_exprs == ['test string 19', ['test string 19', 19]]
        inline_list_mixed = (
            v.where(v.c2 == 19).select(v.base_table_inline_list_mixed).head(1)['base_table_inline_list_mixed'][0]
        )
        assert inline_list_mixed == [1, 'a', 'test string 19', [1, 'a', 'test string 19'], 1, 'a']

        # Test that InlineDicts are properly loaded
        inline_dict = v.where(v.c2 == 19).select(v.base_table_inline_dict).head(1)['base_table_inline_dict'][0]
        assert inline_dict == {'int': 22, 'dict': {'key': 'val'}, 'expr': 'test string 19'}

    @classmethod
    def _run_v19_tests(cls, version: int) -> None:
        assert version >= 19
        t = pxt.get_table('base_table')
        row = {
            'c1': 'test string 21',
            'c1n': 'test string 21',
            'c2': 21,
            'c3': 21.0,
            'c4': True,
            'c5': datetime.now(),
            'c6': {
                'f1': 'test string 21',
                'f2': 21,
                'f3': float(21.0),
                'f4': True,
                'f5': [1.0, 2.0, 3.0, 4.0],
                'f6': {'f7': 'test string 2', 'f8': [1.0, 2.0, 3.0, 4.0]},
            },
            'c7': [],
            'c8': SAMPLE_IMAGE_URL,
        }
        if version >= 45:
            row['c9'] = get_audio_files()[0]
            row['c10'] = get_video_files()[0]
            row['c11'] = get_documents()[0]
            row['c12'] = np.zeros((10,), dtype=np.float64)
            row['c13'] = uuid.uuid4()
            row['c14'] = datetime.now().date()
            row['c16'] = b'\xca\xfe'
            row['c17'] = np.ones((1, 2, 3), dtype=np.bool_)
            row['c18'] = np.zeros((2, 10), dtype=np.str_)
        status = t.insert([row])
        validate_update_status(status)
        inline_list_mixed = (
            t.where(t.c2 == 21).select(t.base_table_inline_list_mixed).head(1)['base_table_inline_list_mixed'][0]
        )
        assert inline_list_mixed == [1, 'a', 'test string 21', [1, 'a', 'test string 21'], 1, 'a']
        # q2 selects one unnamed item, but a q2 stored at version 56 or earlier returns dicts rather than values
        sim_output = t.where(t.c2 == 21).select(t.base_table_sim_output).head(1)['base_table_sim_output'][0]
        row_type = dict if version <= 56 else str
        assert len(sim_output) > 0 and all(isinstance(row, row_type) for row in sim_output), sim_output

    @staticmethod
    def __substitute_md(k: str | None, v: Any) -> tuple[str | None, Any] | None:
        if k == 'path' and v == 'pixeltable.tool.embed_udf.clip_text_embed':
            return 'path', 'tool.embed_udf.clip_text_embed'
        return None

    @classmethod
    def _run_v30_tests(cls) -> None:
        with Env.get().engine.begin() as conn:
            for row in conn.execute(sql.select(Table.id, Table.md)):
                tbl_id = str(row[0])
                table_md = row[1]
                assert table_md['tbl_id'] == tbl_id
            for row in conn.execute(sql.select(TableVersion)):
                tbl_id = str(row[0])
                version = row[1]
                table_version_md = row[2]
                assert table_version_md['tbl_id'] == tbl_id
                assert table_version_md['version'] == version
            for row in conn.execute(sql.select(TableSchemaVersion)):
                tbl_id = str(row[0])
                schema_version = row[1]
                table_schema_version_md = row[2]
                assert table_schema_version_md['tbl_id'] == tbl_id
                assert table_schema_version_md['schema_version'] == schema_version

    @classmethod
    def _verify_v33(cls) -> None:
        with Env.get().engine.begin() as conn:
            for row in conn.execute(sql.select(TableSchemaVersion.md)):
                for column_md in row[0]['columns'].values():
                    assert column_md['is_pk'] is not None

    @classmethod
    def _verify_v45(cls) -> None:
        t = pxt.get_table('base_table')
        v = pxt.get_table('views.view')
        s = pxt.get_table('views.snapshot_non_pure')
        vv = pxt.get_table('views.view_of_views')
        no_comment = pxt.get_table('string_splitter')

        # Verify comment and custom_metadata for base_table
        assert t.get_metadata()['comment'] == 'This is a test table.'
        assert t.get_metadata()['custom_metadata'] == {'key': 'value'}

        # Verify column-level comment and custom_metadata
        assert t.get_metadata()['columns']['c1n']['comment'] == 'Nullable version of c1'
        assert t.get_metadata()['columns']['c8']['custom_metadata'] == {'source': 'test'}

        # Verify comment and custom_metadata for view
        assert v.get_metadata()['comment'] == 'This is a test view.'
        assert v.get_metadata()['custom_metadata'] == {'view_key': 'view_value'}

        # Verify comment and custom_metadata for snapshot_non_pure
        assert s.get_metadata()['comment'] == 'This is a test snapshot.'
        assert s.get_metadata()['custom_metadata'] == {'snapshot_key': 'snapshot_value'}
        # Verify the additional column in the non-pure snapshot
        assert 's1' in s.columns()

        # Verify comment and custom_metadata for view_of_views
        assert vv.get_metadata()['comment'] == 'This is a test view of views.'
        assert vv.get_metadata()['custom_metadata'] == {'view_of_views_key': 'view_of_views_value'}

        # TODO: Once we migrate we should have no more '' as comments
        assert no_comment.get_metadata()['comment'] in (None, '')
        assert no_comment.get_metadata()['custom_metadata'] in (None, '')

    @classmethod
    def _verify_v48(cls) -> None:
        def has_column_ref_in_similarity(value: Any) -> bool:
            if isinstance(value, dict):
                if value.get('_classname') == 'SimilarityExpr' and 'table_version_key' not in value:
                    return True
                return any(has_column_ref_in_similarity(v) for v in value.values())
            if isinstance(value, list):
                return any(has_column_ref_in_similarity(v) for v in value)
            return False

        with Env.get().engine.begin() as conn:
            for row in conn.execute(sql.select(Table.md)):
                table_md = row[0]
                assert not has_column_ref_in_similarity(table_md), (
                    'Table metadata still contains SimilarityExpr with ColumnRef after v49 migration'
                )

    @classmethod
    def _verify_v49_query_scalar(cls) -> None:
        t = pxt.get_table('base_table')
        col_names = t.columns()
        assert 'base_table_query_scalar_output' in col_names, (
            f'base_table_query_scalar_output column not found; columns: {col_names}'
        )
        # q3 selects one unnamed item: values should be lists of scalars, not lists of dicts
        rows = t.select(t.base_table_query_scalar_output).limit(3).collect()
        for row in rows:
            val = row['base_table_query_scalar_output']
            if val is not None and len(val) > 0:
                assert not isinstance(val[0], dict), f'q3 should produce scalar values, got dict: {val[0]}'

    @classmethod
    def _verify_v49(cls) -> None:
        """Verify user-visible primary-key metadata and pk_idx index presence for migrated tables."""
        pk_good = pxt.get_table('pk_test_good')
        pk_good_md = pk_good.get_metadata()
        assert pk_good_md['columns']['id']['is_primary_key'] == True

        pk_bad = pxt.get_table('pk_test_bad')
        pk_bad_md = pk_bad.get_metadata()
        assert pk_bad_md['columns']['id']['is_primary_key'] == False

        # Verify that the good table has a pk_idx index in postgres and the bad table does not
        good_tbl_id = pk_good._tbl_version_path.tbl_id
        bad_tbl_id = pk_bad._tbl_version_path.tbl_id
        good_idx_name = f'pk_idx_{good_tbl_id.hex}'
        bad_idx_name = f'pk_idx_{bad_tbl_id.hex}'
        with Env.get().engine.begin() as conn:
            result = conn.execute(sql.text('SELECT 1 FROM pg_indexes WHERE indexname = :idx'), {'idx': good_idx_name})
            assert result.fetchone() is not None, f'Expected pk index {good_idx_name} to exist for pk_test_good'
            result = conn.execute(sql.text('SELECT 1 FROM pg_indexes WHERE indexname = :idx'), {'idx': bad_idx_name})
            assert result.fetchone() is None, f'Expected pk index {bad_idx_name} to NOT exist for pk_test_bad'

    @classmethod
    def _verify_mixed_case_names(cls) -> None:
        assert 'views' in pxt.list_dirs()
        pk_good = pxt.get_table('PK_Test_Good')
        assert pk_good.columns() == ['id', 'name']
        assert pk_good.order_by(pk_good.Id).collect()['name'] == ['Alice', 'Bob', 'Charlie']

        t = pxt.get_table('base_table')
        assert 'base_table_plus' in t.columns()
        assert 'sim_idx' in t.get_metadata()['indexes']
        assert 'view_plus' in pxt.get_table('Views/view').columns()

        assert 'dropped_col' in pxt.get_table('PK_Test_Good:0').columns()

    @classmethod
    def _verify_c7_null(cls) -> None:
        """Alter column check: verify that None values in c7 can be properly selected"""
        t = pxt.get_table('base_table')
        rows = t.select(t.c7).where(t.c7 == None).limit(1).collect()
        assert len(rows) == 1
        assert rows[0]['c7'] is None
