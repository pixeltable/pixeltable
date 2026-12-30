# ruff: noqa: F821
# ruff: noqa: N806
# ruff: noqa: RUF012

import os
import pathlib
import re
import sys
import textwrap
from typing import Any, Iterator, TypedDict

import numpy as np
import pytest

import pixeltable as pxt
import pixeltable.functions as pxtf
from pixeltable import exceptions as excs, func
from pixeltable.catalog.model import BtreeIndex, Column, EmbeddingIndex
from pixeltable.catalog.model.diff import format_diff
from pixeltable.config import Config
from pixeltable_cli.types import TableDiff

from .utils import (
    LOCAL_EMBED_DIM,
    DatabaseRoot,
    assert_resultset_eq,
    assert_table_metadata_eq,
    assert_type_eq,
    btree_idxs,
    capture_console_output,
    dummy_embedding,
    get_image_files,
    local_embedding,
    pxt_raises,
    reload_catalog,
    reload_env,
    schema_from_tbl_md,
    skip_test_if_not_installed,
    validate_repr,
    validate_update_status,
)


def as_dict(diff: TableDiff) -> dict[str, Any]:
    """The diff as a dict, including the model-side and catalog-side operands serialization excludes."""
    return {
        'path': diff.path,
        'model_cls': diff.model_cls,
        'kind': diff.kind,
        'exists': diff.exists,
        'resolution': diff.resolution,
        'ops': [
            {
                'target': op.target,
                'name': op.name,
                'op': op.op,
                'severity': op.severity,
                'model': op.model,
                'existing': op.existing,
                'description': op.description,
                'details': op.details.model_dump(exclude_none=True),
            }
            for op in diff.ops
        ],
    }


class LegRow(TypedDict):
    leg: int


@pxt.udf
def strip_or_none(s: str) -> str | None:
    return s.strip()


@pxt.udf
def strip_non_nullable(s: str) -> str:
    return s.strip()


@pxt.iterator
def legs(num_legs: int) -> Iterator[LegRow]:
    for leg in range(num_legs):
        yield {'leg': leg}


@pxt.udf
def tag(s: str, label: str) -> str:
    return f'{label}: {s}'


@pxt.udf
def excerpt(text: str) -> str:
    return text[:4]


@pxt.udf
def is_long(text: str) -> bool:
    return len(text) > 4


@pxt.udf
def embed(text: str) -> pxt.Array[(4,), pxt.Float]:
    return np.zeros(4, dtype=np.float32)


@pxt.udf
def reciprocal(x: float) -> float:
    return 1 / x


class TestTableModel:
    def test_referenced_functions(self, init_env: None) -> None:
        """Every function a declaration persists is reported, whichever declaration holds it."""
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            title: pxt.String
            summary = excerpt(title)
            __indexes__ = [EmbeddingIndex(title, embedding=embed, name='title_idx')]

        class Long(TableModel, name='long', base=Docs.where(is_long(Docs.title))):
            headline = Docs.summary + '!'

        class Chunks(
            TableModel,
            name='chunks',
            base=Docs,
            iterator=pxtf.string.string_splitter(excerpt(Docs.title), separators='sentence'),
        ):
            pass

        assert {fn.name for fn in Docs.referenced_functions()} == {'excerpt', 'embed'}
        # the view names the base's column rather than its expression, so only its own predicate is here
        assert {fn.name for fn in Long.referenced_functions()} == {'is_long'}
        assert {fn.name for fn in Chunks.referenced_functions()} == {'excerpt'}
        assert Docs.defined_models() == [Docs, Long, Chunks]

    def test_table_path(self, db_root: DatabaseRoot) -> None:
        """A model describes its shape before the table exists, and the description matches what gets created."""
        p = db_root.make_catalog_path
        from pixeltable.functions.video import frame_iterator

        TableModel = pxt.model_base()

        class Base(TableModel, name='base'):
            vid: pxt.Video | None
            val: pxt.Int

        class Plain(TableModel, name='plain', base=Base):
            doubled = Base.val * 2

        class Filtered(TableModel, name='filtered', base=Base.where(Base.val > 10)):
            tripled = Base.val * 3

        class Projected(TableModel, name='projected', base=Base.select(v=Base.val)):
            plus = v + 1  # type: ignore[name-defined]  # the select() alias, referenceable in the body

        class Frames(TableModel, name='frames', base=Base, iterator=frame_iterator(video=Base.vid, fps=1)):
            pass

        models = [Base, Plain, Filtered, Projected, Frames]
        declared = {m: m.table_path() for m in models}

        assert not declared[Base].is_view()
        assert all(declared[m].is_view() for m in (Plain, Filtered, Projected, Frames))
        assert declared[Frames].has_iterator()
        assert not any(declared[m].has_iterator() for m in (Plain, Filtered, Projected))
        # a select() view projects the base rather than inheriting it
        assert [c.name for c in declared[Projected].column_md()] == ['v', 'plus']
        assert [c.name for c in declared[Plain].column_md()] == ['doubled', 'vid', 'val']

        TableModel.create_all(p(''))

        for m in models:
            actual = m.table._tbl_path
            assert [c.name for c in declared[m].column_md()] == [c.name for c in actual.column_md()], m.__name__
            assert [c.col_type for c in declared[m].column_md()] == [c.col_type for c in actual.column_md()], m.__name__
            assert declared[m].is_view() == actual.is_view(), m.__name__
            assert declared[m].has_iterator() == actual.has_iterator(), m.__name__
            # the ids are synthesized, so the description is of a shape and not of anything in the catalog
            assert declared[m].tbl_id != actual.tbl_id, m.__name__

        # inspecting a model leaves its declaration alone: the same shape is reported after the tables exist
        assert all(m.table_path() is declared[m] for m in models)

    @pytest.mark.parametrize('root', ['', 'dir/subdir'])
    def test_table_model_basic(self, root: str, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTableModel(TableModel, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            name: pxt.String | None
            value: pxt.Float | None
            img: pxt.Image | None
            incr = value + 1  # computed column
            descr = pxtf.string.format('Name: {name}', name=name)

            # Test all the custom Column properties
            column_with_special_props = Column(
                type=pxt.Video | None,
                media_validation='on_read',
                custom_metadata={'chicken': 'eggs'},
                comment='This is a column with special properties',
            )
            computed_with_special_props = pxt.Column(value=(value / 3), stored=False)
            computed_with_special_props_2 = pxt.Column(value=img.rotate(90))

            __indexes__ = [
                BtreeIndex(id),
                EmbeddingIndex(descr, embedding=dummy_embedding.using(n=512)),
                EmbeddingIndex(img, embedding=dummy_embedding.using(n=768), name='clip_idx'),
            ]

        assert ExampleTableModel.table_path().is_data_versioned() == is_data_versioned

        expected_path = f'{p(root)}/test_table'.lstrip('/')
        if root != '':
            pxt.create_dir(p(root), parents=True)

        print(expected_path)
        with capture_console_output(match=rf'Created {expected_path!r} from model `ExampleTableModel`.'):
            TableModel.create_all(p(root))

        tbl = ExampleTableModel.table
        metadata = tbl.get_metadata()
        assert str(metadata['path']) == expected_path

        # Create an analogous table using the "direct construction" method and verify that the schemas and table
        # behavior align.

        tbl2 = pxt.create_table(
            f'{expected_path}_2',
            {'id': pxt.Int, 'name': pxt.String | None, 'value': pxt.Float | None, 'img': pxt.Image | None},
            _is_data_versioned=is_data_versioned,
        )
        tbl2.add_computed_column(incr=tbl2.value + 1)
        tbl2.add_computed_column(descr=pxtf.string.format('Name: {name}', name=tbl2.name))
        tbl2.add_column(
            column_with_special_props={
                'type': pxt.Video | None,
                'media_validation': 'on_read',
                'custom_metadata': {'chicken': 'eggs'},
                'comment': 'This is a column with special properties',
            }
        )
        tbl2.add_computed_column(computed_with_special_props=(tbl2.value / 3), stored=False)
        tbl2.add_computed_column(computed_with_special_props_2=tbl2.img.rotate(90))
        tbl2.add_btree_index(tbl2.id)
        tbl2.add_embedding_index(tbl2.descr, embedding=dummy_embedding.using(n=512))
        tbl2.add_embedding_index(tbl2.img, idx_name='clip_idx', embedding=dummy_embedding.using(n=768))
        metadata2 = tbl2.get_metadata()

        assert schema_from_tbl_md(metadata) == schema_from_tbl_md(metadata2)

        tbl.insert([{'id': 1, 'name': 'Alice', 'value': 3.14}])
        tbl2.insert([{'id': 1, 'name': 'Alice', 'value': 3.14}])

        assert_resultset_eq(tbl.collect(), tbl2.collect())

        if p(root) != '':
            return  # Exact metadata comparison only applies to the '' case

        metadata_dict = dict(tbl.get_metadata())
        metadata_dict.pop('id')
        metadata_dict.pop('version_created')
        print(metadata_dict)
        assert_table_metadata_eq(
            {
                'name': 'test_table',
                'path': 'test_table',
                'columns': {
                    'id': {
                        'name': 'id',
                        'type_': 'Int',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test_table',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'name': {
                        'name': 'name',
                        'type_': 'String | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test_table',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'value': {
                        'name': 'value',
                        'type_': 'Float | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test_table',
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
                        'defined_in': 'test_table',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'incr': {
                        'name': 'incr',
                        'type_': 'Float | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'value + 1',
                        'is_builtin': True,
                        'depends_on': [('test_table', 'value')],
                        'defined_in': 'test_table',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'descr': {
                        'name': 'descr',
                        'type_': 'String',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': "format('Name: {name}', name=name)",
                        'is_builtin': True,
                        'depends_on': [('test_table', 'name')],
                        'defined_in': 'test_table',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'column_with_special_props': {
                        'name': 'column_with_special_props',
                        'type_': 'Video | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': 'on_read',
                        'is_computed': False,
                        'computed_with': None,
                        'is_builtin': None,
                        'depends_on': None,
                        'defined_in': 'test_table',
                        'comment': 'This is a column with special properties',
                        'custom_metadata': {'chicken': 'eggs'},
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'computed_with_special_props': {
                        'name': 'computed_with_special_props',
                        'type_': 'Float | None',
                        'version_added': 0,
                        'is_stored': False,
                        'is_primary_key': False,
                        'media_validation': None,
                        'is_computed': True,
                        'computed_with': 'value / 3',
                        'is_builtin': True,
                        'depends_on': [('test_table', 'value')],
                        'defined_in': 'test_table',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                    'computed_with_special_props_2': {
                        'name': 'computed_with_special_props_2',
                        'type_': 'Image | None',
                        'version_added': 0,
                        'is_stored': True,
                        'is_primary_key': False,
                        'media_validation': 'on_write',
                        'is_computed': True,
                        'computed_with': 'img.rotate(90)',
                        'is_builtin': True,
                        'depends_on': [('test_table', 'img')],
                        'defined_in': 'test_table',
                        'comment': None,
                        'custom_metadata': None,
                        'is_iterator_col': False,
                        'destination': None,
                    },
                },
                'indexes': {
                    'idx0': {'columns': ['id'], 'index_type': 'btree', 'name': 'idx0', 'parameters': None},
                    'idx1': {
                        'columns': ['descr'],
                        'index_type': 'embedding',
                        'name': 'idx1',
                        'parameters': {
                            'embedding': 'dummy_embedding(descr, n=512)',
                            'embedding_functions': ['dummy_embedding(text, n=512)', 'dummy_embedding(img, n=512)'],
                            'metric': 'cosine',
                            'precision': 'fp16',
                        },
                    },
                    'clip_idx': {
                        'name': 'clip_idx',
                        'columns': ['img'],
                        'index_type': 'embedding',
                        'parameters': {
                            'metric': 'cosine',
                            'precision': 'fp16',
                            'embedding': 'dummy_embedding(img, n=768)',
                            'embedding_functions': ['dummy_embedding(text, n=768)', 'dummy_embedding(img, n=768)'],
                        },
                    },
                },
                'is_data_versioned': is_data_versioned,
                'has_default_idxs': False,
                'is_view': False,
                'is_snapshot': False,
                # an insert advances the version on a data-versioned table only
                'version': 1 if is_data_versioned else 0,
                'schema_version': 0,
                'comment': None,
                'custom_metadata': None,
                'media_validation': 'on_write',
                'primary_key': None,
                'kind': 'table',
                'base': None,
                'view_filter': None,
                'view_sample': None,
                'iterator_call': None,
            },
            tbl.get_metadata(),
        )

    def test_btree_index_declaration(self, db_root: DatabaseRoot) -> None:
        root = db_root.make_catalog_path('')
        TableModel = pxt.model_base()

        class ExampleTableModel(TableModel, name='test_table'):
            id: pxt.Int
            name: pxt.String | None
            img: pxt.Image | None

            __indexes__ = [BtreeIndex(name), BtreeIndex(img)]

        class ExampleViewModel(TableModel, name='test_view', base=ExampleTableModel):
            vc: pxt.Int | None

        TableModel.create_all(root)
        tbl = ExampleTableModel.table
        ExampleTableModel.insert([{'id': 1, 'name': 'a', 'img': get_image_files()[0]}])

        assert btree_idxs(tbl) == {'idx0': 'name', 'idx1': 'img'}
        assert len(btree_idxs(ExampleViewModel.table)) == 0

        # Rename an index
        TM_rename = pxt.model_base()

        class RenamedTableModel(TM_rename, name='test_table'):
            id: pxt.Int
            name: pxt.String | None
            img: pxt.Image | None

            __indexes__ = [BtreeIndex(name), BtreeIndex(img)]

        class ViewOwnCol(TM_rename, name='test_view', base=RenamedTableModel):
            vc: pxt.Int | None

            __indexes__ = [BtreeIndex(vc)]

        TM_rename.update_all(root, allow_destructive=True)
        assert btree_idxs(tbl) == {'idx0': 'name', 'idx1': 'img'}
        assert btree_idxs(ExampleViewModel.table) == {'idx0': 'vc'}

    def test_default_idxs_diff(self, db_root: DatabaseRoot) -> None:
        """Verifies how model diff interacts with has_default_idxs."""
        p = db_root.make_catalog_path
        root = p('')
        TableModel = pxt.model_base()

        class WithDefaults(TableModel, name='defaults_table', has_default_idxs=True):
            id: pxt.Int
            name: pxt.String | None

        class NoDefaults(TableModel, name='no_defaults_table'):
            id: pxt.Int
            name: pxt.String | None

            __indexes__ = [BtreeIndex(name)]

        TableModel.create_all(root)
        tbl_with_defaults = WithDefaults.table

        assert set(btree_idxs(tbl_with_defaults).values()) == {'id', 'name'}
        assert tbl_with_defaults.get_metadata()['has_default_idxs'] is True

        # New column in defaults_table gets a B-tree index automatically
        TableModelV2 = pxt.model_base()

        class WithDefaultsV2(TableModelV2, name='defaults_table', has_default_idxs=True):
            id: pxt.Int
            name: pxt.String | None
            extra: pxt.Int | None

        diff = TableModelV2.get_model_diff(root)['defaults_table']
        assert diff.resolution == 'update_additive'
        TableModelV2.update_all(root)
        assert set(btree_idxs(tbl_with_defaults).values()) == {'id', 'name', 'extra'}
        assert TableModelV2.get_model_diff(root)['defaults_table'].resolution == 'up_to_date'

        # has_default_idxs can't be changed
        TableModelV3 = pxt.model_base()

        class WithDefaultsV3(TableModelV3, name='defaults_table', has_default_idxs=False):
            id: pxt.Int
            name: pxt.String | None
            extra: pxt.Int | None

            __indexes__ = [BtreeIndex(name)]

        class NoDefaultsV3(TableModelV3, name='no_defaults_table', has_default_idxs=True):
            id: pxt.Int
            name: pxt.String | None

        assert TableModelV3.get_model_diff(root)['defaults_table'].resolution == 'unsupported'
        assert TableModelV3.get_model_diff(root)['no_defaults_table'].resolution == 'unsupported'
        with capture_console_output(
            match=r'the following table properties have changed \(FATAL\):\n'
            r'\s*has_default_idxs: model=False, existing=True'
        ):
            TableModelV3.diff_all(root)

    def test_dict_key_order_diff(self, db_root: DatabaseRoot) -> None:
        """An unchanged model with a constant dict nested in a dict stays up to date after a catalog reload, and
        reordering a dict literal's keys changes the value expression (but not the column type)."""
        p = db_root.make_catalog_path
        root = p('')
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            content: pxt.String
            payload = {'type': 'text', 'text': content, 'meta': {'zzz': 1, 'aaa': 2}}

        TableModel.create_all(root)
        reload_catalog()
        assert TableModel.get_model_diff(root)['docs'].resolution == 'up_to_date'

        TableModelV2 = pxt.model_base()

        class DocsV2(TableModelV2, name='docs'):
            content: pxt.String
            payload = {'text': content, 'type': 'text', 'meta': {'zzz': 1, 'aaa': 2}}

        # the reordered literal has the same Json type but a different value expression
        diff = TableModelV2.get_model_diff(root)['docs']
        assert diff.resolution == 'update_additive'
        [op] = diff.ops
        assert (op.name, op.op, op.severity) == ('payload', 'alter', 'additive')
        assert op.model == {'value': "{'text': content, 'type': 'text', 'meta': {'zzz': 1, 'aaa': 2}}"}
        assert op.existing == {'value': "{'type': 'text', 'text': content, 'meta': {'zzz': 1, 'aaa': 2}}"}

    def test_signature_shaped_literal_diff(self, db_root: DatabaseRoot) -> None:
        """A constant dict with the keys of a UDF signature is compared as a constant."""
        p = db_root.make_catalog_path
        root = p('')
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            content: pxt.String
            payload = {'text': content, 'sig': {'return_type': {'kind': 'none'}, 'parameters': [], 'is_batched': False}}

        TableModel.create_all(root)
        assert TableModel.get_model_diff(root)['docs'].resolution == 'up_to_date'

        TableModelV2 = pxt.model_base()

        class DocsV2(TableModelV2, name='docs'):
            content: pxt.String
            payload = {'text': content, 'sig': {'return_type': {'kind': 'some'}, 'parameters': [], 'is_batched': False}}

        diff = TableModelV2.get_model_diff(root)['docs']
        assert diff.resolution == 'update_additive'
        assert [(op.name, op.op) for op in diff.ops] == [('payload', 'alter')]

    def test_json_type_key_order_diff(self, db_root: DatabaseRoot) -> None:
        """PXT-1549: reordering keys in a Json type schema is not a column type change."""
        p = db_root.make_catalog_path
        root = p('')
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            payload: pxt.Json[{'a': pxt.String, 'b': pxt.Int}]

        TableModel.create_all(root)

        TableModelV2 = pxt.model_base()

        class DocsV2(TableModelV2, name='docs'):
            payload: pxt.Json[{'b': pxt.Int, 'a': pxt.String}]

        assert TableModelV2.get_model_diff(root)['docs'].resolution == 'up_to_date'

    def test_operational_table_model_diff(self, db_root: DatabaseRoot) -> None:
        """There is no conversion between the two table kinds, so a mismatched model is unsupported."""
        p = db_root.make_catalog_path
        root = p('')
        TableModel = pxt.model_base()

        class Versioned(TableModel, name='versioned'):
            id: pxt.Int

        class Operational(TableModel, name='operational', _is_data_versioned=False):
            id: pxt.Int

        TableModel.create_all(root)
        assert Versioned.table.get_metadata()['is_data_versioned'] is True
        assert Operational.table.get_metadata()['is_data_versioned'] is False

        # flip both declarations
        TableModelV2 = pxt.model_base()

        class VersionedV2(TableModelV2, name='versioned', _is_data_versioned=False):
            id: pxt.Int

        class OperationalV2(TableModelV2, name='operational'):
            id: pxt.Int

        diff = TableModelV2.get_model_diff(root)
        assert diff['versioned'].resolution == 'unsupported'
        assert diff['operational'].resolution == 'unsupported'
        with capture_console_output(
            match=r'the following table properties have changed \(FATAL\):\n'
            r'\s*is_data_versioned: model=False, existing=True'
        ):
            TableModelV2.diff_all(root)

    def test_primary_key_model(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """A model-declared primary key is enforced, and survives the schema change that `update_all()` applies."""
        p = db_root.make_catalog_path
        root = p('')
        TableModel = pxt.model_base()

        class Notes(TableModel, name='notes', _is_data_versioned=is_data_versioned):
            note_id = Column(type=pxt.Int, primary_key=True)
            val: pxt.Int | None
            obsolete: pxt.String | None

        TableModel.create_all(root)
        t = Notes.table
        assert t.get_metadata()['columns']['note_id']['is_primary_key']
        validate_update_status(t.insert([{'note_id': 1, 'val': 1}, {'note_id': 2, 'val': 2}]), expected_rows=2)
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match='Duplicate primary key', guide='tables'):
            t.insert([{'note_id': 1, 'val': 3}])

        # one change set that both adds and drops a column
        TableModelV2 = pxt.model_base()

        class NotesV2(TableModelV2, name='notes', _is_data_versioned=is_data_versioned):
            note_id = Column(type=pxt.Int, primary_key=True)
            val: pxt.Int | None
            extra: pxt.String | None

        TableModelV2.update_all(root, allow_destructive=True)
        t = NotesV2.table
        assert list(t.get_metadata()['columns']) == ['note_id', 'val', 'extra']
        assert t.get_metadata()['columns']['note_id']['is_primary_key']

        # the key is still enforced afterwards, and the rows that were already there are intact
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match='Duplicate primary key', guide='tables'):
            t.insert([{'note_id': 1, 'extra': 'dupe'}])
        validate_update_status(t.insert([{'note_id': 3, 'extra': 'e3'}]), expected_rows=1)
        assert t.order_by(t.note_id).collect()['val'] == [1, 2, None]

        # the same holds after a catalog reload
        tbl_path = t.get_metadata()['path']
        reload_catalog()
        t = pxt.get_table(tbl_path)
        assert t.get_metadata()['columns']['note_id']['is_primary_key']
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match='Duplicate primary key', guide='tables'):
            t.insert([{'note_id': 1}])

    def test_btree_index_validation(self, db_root: DatabaseRoot) -> None:
        """`update_all()` and `create_all()` enforce the same B-tree eligibility rules as `Table.add_btree_index()`."""
        root = db_root.make_catalog_path('')
        TableModel = pxt.model_base()

        class Base(TableModel, name='base'):
            id: pxt.Int
            name: pxt.String | None
            img: pxt.Image | None
            unstored = Column(value=img.rotate(90), stored=False)

            __indexes__ = [BtreeIndex(id)]

        class V(TableModel, name='v', base=Base):
            vc: pxt.Int | None

        TableModel.create_all(root)

        # An ineligible column.
        TM_unstored = pxt.model_base()

        class BaseUnstored(TM_unstored, name='base'):
            id: pxt.Int
            name: pxt.String | None
            img: pxt.Image | None
            unstored = Column(value=img.rotate(90), stored=False)

            __indexes__ = [BtreeIndex(id), BtreeIndex(unstored)]

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="unstored column 'unstored'"):
            TM_unstored.update_all(root)

        # A view cannot index a base table's column.
        TM_base_col = pxt.model_base()

        class BaseForView(TM_base_col, name='base'):
            id: pxt.Int
            name: pxt.String | None
            img: pxt.Image | None
            unstored = Column(value=img.rotate(90), stored=False)

            __indexes__ = [BtreeIndex(id)]

        class ViewOnBaseCol(TM_base_col, name='v', base=BaseForView):
            vc: pxt.Int | None

            __indexes__ = [BtreeIndex(BaseForView.name)]

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='belongs to a base table'):
            TM_base_col.update_all(root)

        # None of the rejected changes were applied.
        assert btree_idxs(Base.table) == {'idx0': 'id'}
        assert btree_idxs(V.table) == {}

        # The same rule holds when the view declares the index up front (create_all instead update update_all)
        TM_create = pxt.model_base()

        class BaseAtCreate(TM_create, name='base_at_create'):
            id: pxt.Int
            name: pxt.String | None

        class ViewOnBaseColAtCreate(TM_create, name='v_at_create', base=BaseAtCreate):
            doubled = BaseAtCreate.id * 2

            __indexes__ = [BtreeIndex(BaseAtCreate.name)]

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='belongs to a base table'):
            TM_create.create_all(root)

    def test_index_name_collision_on_update(self, db_root: DatabaseRoot) -> None:
        """`update_all()` rejects a declared index whose name is taken by one of the table's existing indexes."""
        p = db_root.make_catalog_path
        root = p('')
        TableModel = pxt.model_base()

        class Defaults(TableModel, name='defaults', has_default_idxs=True):
            txt: pxt.String | None

        TableModel.create_all(root)

        assert btree_idxs(Defaults.table) == {'idx0': 'txt'}

        TM_collision = pxt.model_base()

        class DefaultsWithIdx0(TM_collision, name='defaults', has_default_idxs=True):
            txt: pxt.String | None

            __indexes__ = [EmbeddingIndex(txt, embedding=dummy_embedding.using(n=768), name='idx0')]

        with pxt_raises(pxt.ErrorCode.INDEX_ALREADY_EXISTS, match="Index 'idx0' already exists on column 'txt'"):
            TM_collision.update_all(root)

        assert btree_idxs(Defaults.table) == {'idx0': 'txt'}

    def test_all_table_exprs(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class AllExprsTableModel(TableModel, name='all_exprs_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int | None
            name: pxt.String | None
            value: pxt.Float | None
            arr: pxt.Array | None
            img: pxt.Image | None
            arith_add = value + 1
            arith_radd = 1 + value
            arith_mul = value * 2
            arith_rmul = 2 * value
            array_slice = arr[:, 1:3]
            column_property_ref = img.fileurl  # type: ignore[union-attr]
            column_ref = name
            comparison = value > 0.0
            compound_predicate = (value > 0.0) & (name != 'test')
            function_call = pxtf.math.floor(value)
            in_predicate = name.isin(['Alice', 'Bob', 'Charlie'])  # type: ignore[union-attr]
            inline_array = pxt.array([value, value + 1, value + 2])
            inline_dict = {'name': name, 'img': img}
            inline_list = [name, img]
            is_null = name == None
            method_ref = name.upper()
            # similarity = name.similarity('similar string')
            string_add = name + ' suffix'
            string_radd = 'prefix ' + name
            string_mul = name * 3
            string_rmul = 3 * name
            type_cast = arr.astype(pxt.Array[(2, 3), np.float32] | None)

        expected_path = p('all_exprs_table')
        TableModel.create_all(p(''))
        tbl = AllExprsTableModel.table

        # Create an analogous table using the "direct construction" method and verify that the schemas and table
        # behavior align.
        tbl2 = pxt.create_table(
            f'{expected_path}_2',
            {
                'id': pxt.Int | None,
                'name': pxt.String | None,
                'value': pxt.Float | None,
                'arr': pxt.Array | None,
                'img': pxt.Image | None,
            },
            _is_data_versioned=is_data_versioned,
        )
        tbl2.add_computed_column(arith_add=tbl2.value + 1)
        tbl2.add_computed_column(arith_radd=1 + tbl2.value)
        tbl2.add_computed_column(arith_mul=tbl2.value * 2)
        tbl2.add_computed_column(arith_rmul=2 * tbl2.value)
        tbl2.add_computed_column(array_slice=tbl2.arr[:, 1:3])
        tbl2.add_computed_column(column_property_ref=tbl2.img.fileurl)
        tbl2.add_computed_column(column_ref=tbl2.name)
        tbl2.add_computed_column(comparison=tbl2.value > 0.0)
        tbl2.add_computed_column(compound_predicate=(tbl2.value > 0.0) & (tbl2.name != 'test'))
        tbl2.add_computed_column(function_call=pxtf.math.floor(tbl2.value))
        tbl2.add_computed_column(in_predicate=tbl2.name.isin(['Alice', 'Bob', 'Charlie']))
        tbl2.add_computed_column(inline_array=pxt.array([tbl2.value, tbl2.value + 1, tbl2.value + 2]))
        tbl2.add_computed_column(inline_dict={'name': tbl2.name, 'img': tbl2.img})
        tbl2.add_computed_column(inline_list=[tbl2.name, tbl2.img])
        tbl2.add_computed_column(is_null=(tbl2.name == None))
        tbl2.add_computed_column(method_ref=tbl2.name.upper())
        tbl2.add_computed_column(string_add=(tbl2.name + ' suffix'))
        tbl2.add_computed_column(string_radd=('prefix ' + tbl2.name))
        tbl2.add_computed_column(string_mul=tbl2.name * 3)
        tbl2.add_computed_column(string_rmul=3 * tbl2.name)
        tbl2.add_computed_column(type_cast=tbl2.arr.astype(pxt.Array[(2, 3), np.float32] | None))

        assert schema_from_tbl_md(tbl.get_metadata()) == schema_from_tbl_md(tbl2.get_metadata())

        sample_arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        row = {'id': 1, 'name': 'Alice', 'value': 3.14, 'arr': sample_arr, 'img': None}
        validate_update_status(tbl.insert([row]), expected_rows=1)
        validate_update_status(tbl2.insert([row]), expected_rows=1)

        assert_resultset_eq(tbl.collect(), tbl2.collect())

    @pytest.mark.parametrize('root', ['', 'dir/subdir'])
    def test_view_model(self, root: str, db_root: DatabaseRoot) -> None:
        skip_test_if_not_installed('imagehash')

        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTableModel(TableModel, name='test_table', has_default_idxs=True):
            id: pxt.Int
            name: pxt.String | None
            value: pxt.Float | None
            img: pxt.Image | None
            incr = value + 1
            descr = pxtf.string.format('Name: {name}', name=name)

            __indexes__ = [EmbeddingIndex(img, embedding=dummy_embedding.using(n=768), name='clip_idx')]

        class ExampleViewModel(TableModel, name='test_view', base=ExampleTableModel, has_default_idxs=True):
            view_col_1: pxt.Image | None
            view_col_2 = view_col_1.rotate(90)
            view_col_3 = ExampleTableModel.img.rotate(90)  # Also try dereferencing a base table column

            __indexes__ = [
                EmbeddingIndex(view_col_2, embedding=dummy_embedding.using(n=768), name='view_idx'),
                EmbeddingIndex(
                    ExampleTableModel.img, embedding=dummy_embedding.using(n=768), name='view_idx_on_base_tbl_col'
                ),
            ]

        class ExampleSubviewModel(TableModel, name='test_subview', base=ExampleViewModel, has_default_idxs=True):
            subview_col_1 = ExampleTableModel.img.rotate(180)
            subview_col_2 = ExampleViewModel.view_col_1.rotate(270)
            subview_col_3 = subview_col_2.rotate(30)
            subview_col_4 = ExampleViewModel.img.rotate(90)  # Ensure base table columns are in scope for view

        class ExampleViewModelFromQuery(
            TableModel,
            name='test_view_from_query',
            base=ExampleTableModel.select(
                ExampleTableModel.value, ExampleTableModel.img, plusone=(ExampleTableModel.value + 1)
            ).where(ExampleTableModel.value > 0.5),
            has_default_idxs=True,
        ):
            view_col_1: pxt.Image | None
            view_col_2 = view_col_1.rotate(90)
            view_col_3 = ExampleTableModel.img.rotate(90)
            view_col_4 = plusone + 5  # type: ignore[name-defined]

            __indexes__ = [
                EmbeddingIndex(view_col_2, embedding=dummy_embedding.using(n=768), name='view_idx'),
                EmbeddingIndex(
                    ExampleTableModel.img, embedding=dummy_embedding.using(n=768), name='view_idx_on_base_tbl_col'
                ),
            ]

        class ExampleSubviewModelFromQuery(
            TableModel,
            name='test_subview_from_query',
            base=ExampleViewModelFromQuery.where(ExampleTableModel.value > 1.0),
            has_default_idxs=True,
        ):
            subview_col_1 = ExampleTableModel.img.rotate(180)
            subview_col_2 = ExampleViewModel.view_col_1.rotate(270)
            subview_col_3 = subview_col_2.rotate(30)

        prefix = '' if root == '' else f'{root}/'
        if root != '':
            pxt.create_dir(p(root), parents=True)

        with capture_console_output(
            match=rf'Created {p(f"{prefix}test_table")!r} from model `ExampleTableModel`.\n'
            rf'Created {p(f"{prefix}test_view")!r} from model `ExampleViewModel`.\n'
            rf'Created {p(f"{prefix}test_subview")!r} from model `ExampleSubviewModel`.\n'
            rf'Created {p(f"{prefix}test_view_from_query")!r} from model `ExampleViewModelFromQuery`.\n'
            rf'Created {p(f"{prefix}test_subview_from_query")!r} from model `ExampleSubviewModelFromQuery`.'
        ):
            TableModel.create_all(p(root))

        # Create analogous tables/views using the "direct construction" method and verify that the schemas (columns
        # and indices) align with the model-based ones.
        tbl2 = pxt.create_table(
            p(f'{prefix}test_table_2'),
            {'id': pxt.Int, 'name': pxt.String | None, 'value': pxt.Float | None, 'img': pxt.Image | None},
            has_default_idxs=True,
        )
        tbl2.add_computed_column(incr=tbl2.value + 1)
        tbl2.add_computed_column(descr=pxtf.string.format('Name: {name}', name=tbl2.name))
        tbl2.add_embedding_index('img', idx_name='clip_idx', embedding=dummy_embedding.using(n=768))

        view2 = pxt.create_view(
            p(f'{prefix}test_view_2'), tbl2, additional_columns={'view_col_1': pxt.Image | None}, has_default_idxs=True
        )
        view2.add_computed_column(view_col_2=view2.view_col_1.rotate(90))
        view2.add_computed_column(view_col_3=view2.img.rotate(90))
        view2.add_embedding_index('view_col_2', idx_name='view_idx', embedding=dummy_embedding.using(n=768))
        view2.add_embedding_index('img', idx_name='view_idx_on_base_tbl_col', embedding=dummy_embedding.using(n=768))

        subview2 = pxt.create_view(p(f'{prefix}test_subview_2'), view2, has_default_idxs=True)
        subview2.add_computed_column(subview_col_1=subview2.img.rotate(180))
        subview2.add_computed_column(subview_col_2=subview2.view_col_1.rotate(270))
        subview2.add_computed_column(subview_col_3=subview2.subview_col_2.rotate(30))
        subview2.add_computed_column(subview_col_4=subview2.img.rotate(90))

        view_from_query2 = pxt.create_view(
            p(f'{prefix}test_view_from_query_2'),
            tbl2.select(tbl2.value, tbl2.img, plusone=tbl2.value + 1).where(tbl2.value > 0.5),
            additional_columns={'view_col_1': pxt.Image | None},
            has_default_idxs=True,
        )
        view_from_query2.add_computed_column(view_col_2=view_from_query2.view_col_1.rotate(90))
        view_from_query2.add_computed_column(view_col_3=view_from_query2.img.rotate(90))
        view_from_query2.add_computed_column(view_col_4=view_from_query2.plusone + 5)
        view_from_query2.add_embedding_index('view_col_2', idx_name='view_idx', embedding=dummy_embedding.using(n=768))
        view_from_query2.add_embedding_index(
            'img', idx_name='view_idx_on_base_tbl_col', embedding=dummy_embedding.using(n=768)
        )

        subview_from_query2 = pxt.create_view(
            p(f'{prefix}test_subview_from_query_2'),
            view_from_query2.where(view_from_query2.value > 1.0),
            has_default_idxs=True,
        )
        subview_from_query2.add_computed_column(subview_col_1=subview_from_query2.img.rotate(180))
        subview_from_query2.add_computed_column(subview_col_2=subview_from_query2.view_col_1.rotate(270))
        subview_from_query2.add_computed_column(subview_col_3=subview_from_query2.subview_col_2.rotate(30))

        images = get_image_files()
        rows = [
            {'id': 1, 'name': 'Alice', 'value': 3.14, 'img': images[0]},
            {'id': 2, 'name': 'Bob', 'value': 2.71, 'img': images[1]},
        ]
        ExampleTableModel.insert(rows)
        tbl2.insert(rows)

        for mtbl, atbl in (
            (ExampleTableModel.table, tbl2),
            (ExampleViewModel.table, view2),
            (ExampleSubviewModel.table, subview2),
            (ExampleViewModelFromQuery.table, view_from_query2),
            (ExampleSubviewModelFromQuery.table, subview_from_query2),
        ):
            assert schema_from_tbl_md(mtbl.get_metadata()) == schema_from_tbl_md(atbl.get_metadata())
            assert_resultset_eq(mtbl.order_by(mtbl.value).collect(), atbl.order_by(atbl.value).collect())

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_view_model_index_on_iterator_column(self, db_root: DatabaseRoot) -> None:
        """An embedding index in a view model can name a column produced by the view's iterator."""
        skip_test_if_not_installed('spacy')
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTableModel(TableModel, name='test_table'):
            id: pxt.Int
            doc_text: pxt.String | None

        class ExampleViewModel(
            TableModel,
            name='test_view',
            base=ExampleTableModel,
            iterator=pxtf.string.string_splitter(ExampleTableModel.doc_text, separators='sentence'),
        ):
            # text is an output column of the iterator, not one declared by this model
            __indexes__ = [
                EmbeddingIndex(text, embedding=dummy_embedding.using(n=32), name='ix')  # type: ignore[name-defined]
            ]

        # the index is declared by the model, so a similarity query over it can be written before the table
        # that carries it exists
        model_sim = ExampleViewModel.text.similarity(string='one')
        model_search = ExampleViewModel.order_by(model_sim, asc=False).select(ExampleViewModel.text)

        @pxt.query
        def search(q: str) -> pxt.Query:
            sim = ExampleViewModel.text.similarity(string=q)
            return ExampleViewModel.order_by(sim, asc=False).select(ExampleViewModel.text)

        class Searches(TableModel, name='searches'):
            q: pxt.String
            hits = search(q)

        TableModel.create_all(p(''))
        # 'one'/'zero' make dummy_embedding deterministic, so the order these rank in is fixed
        ExampleTableModel.insert([{'id': 1, 'doc_text': 'one sentence. zero sentence.'}])

        idx_md = ExampleViewModel.get_metadata()['indexes']['ix']
        assert idx_md['columns'] == ['text']
        assert idx_md['index_type'] == 'embedding'
        view = ExampleViewModel.table
        sim = view.text.similarity(string='one')
        assert [r['text'] for r in view.order_by(sim, asc=False).collect()] == ['one sentence.', 'zero sentence.']
        # the query written against the model ranks them the same way, once it is bound to that table
        assert [r['text'] for r in model_search.bind(p('')).collect()] == [  # type: ignore[attr-defined]
            'one sentence.',
            'zero sentence.',
        ]
        Searches.insert(q='one')
        assert Searches.table.select(Searches.hits).collect()['hits'] == [['one sentence.', 'zero sentence.']]

    def test_view_model_iterator_column_shadows_base(self, db_root: DatabaseRoot) -> None:
        """An iterator output shadows a base column of the same name, so the model's text is the chunk text
        throughout: the column, the index declared on it, and queries against it."""
        skip_test_if_not_installed('spacy')
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTableModel(TableModel, name='test_table'):
            id: pxt.Int
            text: pxt.String | None  # the document text; shadowed in the view by the iterator's text output

        class ExampleViewModel(
            TableModel,
            name='test_view',
            base=ExampleTableModel,
            iterator=pxtf.string.string_splitter(ExampleTableModel.text, separators='sentence'),
        ):
            __indexes__ = [
                EmbeddingIndex(text, embedding=dummy_embedding.using(n=32), name='ix')  # type: ignore[name-defined]
            ]

        TableModel.create_all(p(''))
        ExampleTableModel.insert([{'id': 1, 'text': 'One sentence. Two sentence.'}])

        view = ExampleViewModel.table
        assert view.columns() == ['pos', 'text', 'id']
        assert [r['text'] for r in view.order_by(view.pos).collect()] == ['One sentence.', 'Two sentence.']
        idx_md = ExampleViewModel.get_metadata()['indexes']['ix']
        assert idx_md['columns'] == ['text']
        sim = view.text.similarity(string='One sentence.')
        assert len(view.order_by(sim, asc=False).limit(1).collect()) == 1

    def test_view_model_column_collides_with_iterator(self, db_root: DatabaseRoot) -> None:
        """A model column cannot reuse the name of one of the view's iterator outputs."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTableModel(TableModel, name='test_table'):
            id: pxt.Int
            doc_text: pxt.String | None

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r"'text' is already defined by the iterator; it cannot be redeclared"
        ):

            class ExampleViewModel(
                TableModel,
                name='test_view',
                base=ExampleTableModel,
                iterator=pxtf.string.string_splitter(ExampleTableModel.doc_text, separators='sentence'),
            ):
                text = ExampleTableModel.doc_text + '!'

        # the same collision through the non-model API
        TableModel.create_all(p(''))
        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r"'text' .* produced by the iterator"):
            pxt.create_view(
                p('other_view'),
                ExampleTableModel.table,
                iterator=pxtf.string.string_splitter(ExampleTableModel.table.doc_text, separators='sentence'),
                additional_columns={'text': pxt.String | None},
            )

    def test_view_model_with_iterator(self, db_root: DatabaseRoot) -> None:
        skip_test_if_not_installed('imagehash')

        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTableModel(TableModel, name='test_table'):
            id: pxt.Int
            name: pxt.String | None
            value: pxt.Float | None
            image: pxt.Image | None

        class ExampleViewModel(
            TableModel,
            name='test_view',
            base=ExampleTableModel,
            iterator=pxtf.image.tile_iterator(ExampleTableModel.image, (256, 256)),
        ):
            view_col_1 = ExampleTableModel.value + 1
            view_col_2 = tile.rotate(90)  # type: ignore[name-defined]  # tile is defined by the iterator

        class ExampleViewModelFromQuery(
            TableModel,
            name='test_view_from_query',
            base=ExampleTableModel.select(
                ExampleTableModel.id, ExampleTableModel.image, rot=ExampleTableModel.image.rotate(90)
            ),
            iterator=pxtf.image.tile_iterator(ExampleTableModel.image, (256, 256)),
        ):
            view_col_1 = tile.rotate(90)  # type: ignore[name-defined]

        TableModel.create_all(p(''))
        tbl = ExampleTableModel.table
        view = ExampleViewModel.table
        view_from_query = ExampleViewModelFromQuery.table

        # Create analogous tables/views using the "direct construction" method and verify that the schemas (columns
        # and indices) align with the model-based ones. (The models default to has_default_idxs=True, including
        # for views, whereas pxt.create_view() defaults to False; pass it explicitly to match.)
        tbl2 = pxt.create_table(
            p('test_table_2'),
            {'id': pxt.Int, 'name': pxt.String | None, 'value': pxt.Float | None, 'image': pxt.Image | None},
        )

        view2 = pxt.create_view(p('test_view_2'), tbl2, iterator=pxtf.image.tile_iterator(tbl2.image, (256, 256)))
        view2.add_computed_column(view_col_1=(tbl2.value + 1))
        view2.add_computed_column(view_col_2=view2.tile.rotate(90))

        view_from_query2 = pxt.create_view(
            p('test_view_from_query_2'),
            tbl2.select(tbl2.id, tbl2.image, rot=tbl2.image.rotate(90)),
            iterator=pxtf.image.tile_iterator(tbl2.image, (256, 256)),
        )
        view_from_query2.add_computed_column(view_col_1=view_from_query2.tile.rotate(90))

        images = get_image_files()
        rows = [
            {'id': 1, 'name': 'Alice', 'value': 3.14, 'image': images[0]},
            {'id': 2, 'name': 'Bob', 'value': 2.71, 'image': images[1]},
        ]
        ExampleTableModel.insert(rows)
        tbl2.insert(rows)

        assert schema_from_tbl_md(tbl.get_metadata()) == schema_from_tbl_md(tbl2.get_metadata())
        assert schema_from_tbl_md(view.get_metadata()) == schema_from_tbl_md(view2.get_metadata())
        assert schema_from_tbl_md(view_from_query.get_metadata()) == schema_from_tbl_md(view_from_query2.get_metadata())

        assert_resultset_eq(tbl.order_by(tbl.id).collect(), tbl2.order_by(tbl2.id).collect())
        assert_resultset_eq(view.order_by(view.id, view.pos).collect(), view2.order_by(view2.id, view2.pos).collect())
        assert_resultset_eq(
            view_from_query.order_by(view_from_query.id, view_from_query.pos).collect(),
            view_from_query2.order_by(view_from_query2.id, view_from_query2.pos).collect(),
        )

    def test_view_model_with_kwargs_iterator(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Trips(TableModel, name='trips'):
            id: pxt.Int
            codes: pxt.Json[[str]] | None

        class TripCodes(TableModel, name='trip_codes', base=Trips, iterator=pxtf.json.list_iterator(code=Trips.codes)):
            lower_code = code.lower()  # type: ignore[name-defined]

        TableModel.update_all(p(''))
        Trips.insert([{'id': 1, 'codes': ['A', 'B']}, {'id': 2, 'codes': ['C']}])
        res = TripCodes.table.order_by(TripCodes.id, TripCodes.pos).collect()
        assert res['code'] == ['A', 'B', 'C']
        assert res['lower_code'] == ['a', 'b', 'c']
        assert all(d.resolution == 'up_to_date' for d in TableModel.get_model_diff(p('')).values())

        with pxt_raises(
            pxt.ErrorCode.INVALID_CONFIGURATION,
            match=r"'count' is reserved and cannot be the name of an iterator output.",
        ):

            class TripCounts(
                TableModel, name='trip_counts', base=Trips, iterator=pxtf.json.list_iterator(count=Trips.codes)
            ):
                pass

    def test_view_model_on_iterator_view(self, db_root: DatabaseRoot) -> None:
        """A view model stacks on an iterator view model whose iterator argument is a compound expression."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Trips(TableModel, name='trips'):
            id: pxt.Int
            num_stops: pxt.Int
            meta: pxt.Json[{'codes': [str], 'fares': [int]}]

        class Legs(TableModel, name='legs', base=Trips, iterator=legs(Trips.num_stops + 1)):
            pass

        class LaterLegs(TableModel, name='later_legs', base=Legs.where(Legs.pos > 0)):
            next_leg = Legs.leg + 1

        class TripCodes(
            TableModel, name='trip_codes', base=Trips, iterator=pxtf.json.list_iterator(code=Trips.meta.codes)
        ):
            raised_fares = Trips.meta.fares.map(lambda fare: fare + 1)

        class LowerTripCodes(TableModel, name='lower_trip_codes', base=TripCodes):
            lower_code = TripCodes.code.lower()

        TableModel.update_all(p(''))
        Trips.insert([{'id': 1, 'num_stops': 2, 'meta': {'codes': ['A', 'B'], 'fares': [10, 20]}}])
        assert LaterLegs.table.order_by(LaterLegs.pos).collect()['next_leg'] == [2, 3]
        res = LowerTripCodes.table.order_by(LowerTripCodes.pos).collect()
        assert res['lower_code'] == ['a', 'b']
        assert res['raised_fares'] == [[11, 21], [11, 21]]
        assert all(d.resolution == 'up_to_date' for d in TableModel.get_model_diff(p('')).values())

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_update_all_creates_queried_table(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """The table a @pxt.query reads is created by the same update_all() that adds or alters its calling column."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Asks(TableModel, name='asks', _is_data_versioned=is_data_versioned):
            question: pxt.String

        TableModel.update_all(p(''))

        TableModel2 = pxt.model_base()

        class Docs(TableModel2, name='docs', _is_data_versioned=is_data_versioned):
            body: pxt.String

        @pxt.query
        def find(q: str) -> pxt.Query:
            return Docs.where(Docs.body.startswith(q)).select(body=Docs.body).limit(3)  # type: ignore[arg-type]

        class Asks2(TableModel2, name='asks', _is_data_versioned=is_data_versioned):
            question: pxt.String
            hits = find(question)

        TableModel2.update_all(p(''))

        Docs.insert(body='A sample doc body that has a bunch of text')
        Asks2.insert(question='A sample doc body')
        res = Asks2.table.order_by(Asks2.question).collect()  # type: ignore[arg-type]
        assert res[0] == {
            'question': 'A sample doc body',
            'hits': [{'body': 'A sample doc body that has a bunch of text'}],
        }

        # the existing column's (`asks.hits`) computed expression changes to a query UDF that references a new table
        # `archive`
        reload_catalog()
        TableModel3 = pxt.model_base()

        class Docs3(TableModel3, name='docs', _is_data_versioned=is_data_versioned):
            body: pxt.String

        class Archive(TableModel3, name='archive', _is_data_versioned=is_data_versioned):
            body: pxt.String

        @pxt.query
        def find_archived(q: str) -> pxt.Query:
            return Archive.where(Archive.body.startswith(q)).select(body=Archive.body).limit(3)  # type: ignore[arg-type]

        class Asks3(TableModel3, name='asks', _is_data_versioned=is_data_versioned):
            question: pxt.String
            hits = find_archived(question)

        diffs = TableModel3.get_model_diff(p(''))
        assert {name: d.resolution for name, d in diffs.items()} == {
            'docs': 'up_to_date',
            'archive': 'create',
            'asks': 'update_additive',
        }
        assert [(op.op, op.name) for op in diffs['asks'].ops] == [('alter', 'hits')]

        TableModel3.update_all(p(''))
        assert all(d.resolution == 'up_to_date' for d in TableModel3.get_model_diff(p('')).values())
        Archive.insert(body='A sample doc body from the archive')
        Asks3.table.recompute_columns('hits')
        assert Asks3.table.select(Asks3.hits).collect()['hits'] == [[{'body': 'A sample doc body from the archive'}]]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_update_all_migrates_queried_model(self, db_root: DatabaseRoot) -> None:
        """A @pxt.query reads a model that the same update_all() also migrates."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            body: pxt.String

        class Asks(TableModel, name='asks'):
            question: pxt.String

        TableModel.update_all(p(''))

        TableModel2 = pxt.model_base()

        class Docs2(TableModel2, name='docs'):
            body: pxt.String
            title: pxt.String | None  # added to the table that find() reads

        @pxt.query
        def find(q: str) -> pxt.Query:
            return Docs2.where(Docs2.body == q).select(body=Docs2.body).limit(3)  # type: ignore[arg-type]

        class Asks2(TableModel2, name='asks'):
            question: pxt.String
            hits = find(question)

        TableModel2.update_all(p(''))

        # binding find() must not leave Docs2 bound to the schema it had before its own column was added
        Docs2.insert(body='alpha', title='A')
        assert Docs2.table.select(Docs2.title).collect()['title'] == ['A']
        Asks2.insert(question='alpha')
        assert Asks2.table.select(Asks2.hits).collect()['hits'] == [[{'body': 'alpha'}]]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_update_all_query_reads_added_column(self, db_root: DatabaseRoot) -> None:
        """A @pxt.query reads a column that the same update_all() adds to the queried table."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            body: pxt.String

        @pxt.query
        def find(q: str) -> pxt.Query:
            return Docs.where(Docs.body == q).select(body=Docs.body)  # type: ignore[arg-type]

        class Asks(TableModel, name='asks'):
            question: pxt.String
            hits = find(question)

        TableModel.update_all(p(''))
        Docs.insert(body='alpha')
        Asks.insert(question='alpha')

        TableModel2 = pxt.model_base()

        class Docs2(TableModel2, name='docs'):
            body: pxt.String
            title = body.upper()

        @pxt.query
        def find_by_title(q: str) -> pxt.Query:
            return Docs2.where(Docs2.title == q).select(body=Docs2.body)  # type: ignore[arg-type]

        @pxt.query
        def find_title(q: str) -> pxt.Query:
            return Docs2.where(Docs2.body == q).select(title=Docs2.title)  # type: ignore[arg-type]

        @pxt.query
        def find_titles_of(q: str) -> pxt.Query:
            return Docs2.where(Docs2.body == q).select(found=find_title(Docs2.body))  # type: ignore[arg-type]

        @pxt.query
        def first_title(q: str) -> pxt.Query:
            return Docs2.where(Docs2.body == q).select(Docs2.title).limit(1)  # type: ignore[arg-type]

        class Asks2(TableModel2, name='asks'):
            question: pxt.String
            hits = find_by_title(question)  # altered
            titles = find_title(question)  # added, and backfilled
            nested_titles = find_titles_of(question)  # added, and backfilled
            hits_by_title = find_by_title(first_title(question))  # a query call as the argument of another

        TableModel2.update_all(p(''))
        res = Asks2.table.select(Asks2.titles, Asks2.nested_titles, Asks2.hits_by_title).collect()
        assert res['titles'] == [[{'title': 'ALPHA'}]]
        assert res['nested_titles'] == [[{'found': [{'title': 'ALPHA'}]}]]
        assert res['hits_by_title'] == [[{'body': 'alpha'}]]
        Asks2.insert(question='ALPHA')
        res = {row['question']: (row['hits'], row['titles'], row['nested_titles']) for row in Asks2.table.collect()}
        assert res == {
            'alpha': ([{'body': 'alpha'}], [{'title': 'ALPHA'}], [{'found': [{'title': 'ALPHA'}]}]),
            'ALPHA': ([{'body': 'alpha'}], [], []),
        }

    def test_query_reads_missing_column(self, db_root: DatabaseRoot) -> None:
        """A @pxt.query reads a column missing from the queried table."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            body: pxt.String

        class Asks(TableModel, name='asks'):
            question: pxt.String

        TableModel.update_all(p(''))

        # declares title for 'docs', but no update_all() applies it
        OtherModel = pxt.model_base()

        class OtherDocs(OtherModel, name='docs'):
            body: pxt.String
            title: pxt.String | None

        @pxt.query
        def find_title(q: str) -> pxt.Query:
            return OtherDocs.where(OtherDocs.body == q).select(title=OtherDocs.title)  # type: ignore[arg-type]

        # added to an existing table
        TableModel2 = pxt.model_base()

        class Asks2(TableModel2, name='asks'):
            question: pxt.String
            titles = find_title(question)

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"Column 'titles' in Table 'asks' calls `find_title\(\)`, whose query references columns that are "
            r"not in table 'docs': \['title'\]",
        ):
            TableModel2.update_all(p(''))

        # called from another query, whose own columns all exist
        TableModel4 = pxt.model_base()

        class Docs4(TableModel4, name='docs'):
            body: pxt.String

        @pxt.query
        def find_titles_of(q: str) -> pxt.Query:
            return Docs4.where(Docs4.body == q).select(found=find_title(Docs4.body))  # type: ignore[arg-type]

        class Asks4(TableModel4, name='asks'):
            question: pxt.String
            nested_titles = find_titles_of(question)

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"Column 'nested_titles' in Table 'asks' calls `find_title\(\)`, whose query references columns "
            r"that are not in table 'docs': \['title'\]",
        ):
            TableModel4.update_all(p(''))

        # created with a new table
        TableModel3 = pxt.model_base()

        class Notes(TableModel3, name='notes'):
            question: pxt.String
            titles = find_title(question)

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"Column 'titles' in model `Notes` calls `find_title\(\)`, whose query references columns that are "
            r"not in table 'docs': \['title'\]",
        ):
            TableModel3.update_all(p(''))
        assert pxt.get_table(p('notes'), if_not_exists='ignore') is None

    def test_bound_model_join(self, db_root: DatabaseRoot) -> None:
        """join() on a bound model accepts another bound model."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            id: pxt.Int
            body: pxt.String

        class Tags(TableModel, name='tags'):
            doc_id: pxt.Int
            tag: pxt.String

        TableModel.update_all(p(''))
        Docs.insert(id=1, body='alpha')
        Tags.insert(doc_id=1, tag='greek')
        res = Docs.join(Tags, on=Docs.id == Tags.doc_id).select(Docs.body, Tags.tag).collect()  # type: ignore[arg-type]
        assert list(res) == [{'body': 'alpha', 'tag': 'greek'}]

        TableModel2 = pxt.model_base()

        class Notes(TableModel2, name='notes'):
            doc_id: pxt.Int

        with pxt_raises(excs.ErrorCode.NOT_BOUND, match=r'`Notes` is not bound to a table', guide='tables'):
            Docs.join(Notes, on=Docs.id == Notes.doc_id)  # type: ignore[arg-type]

    @pytest.mark.skip(reason='PXT-1710: ModelQuery called in a joined Query is never bound')
    def test_joined_query_calls_model_query(self, db_root: DatabaseRoot) -> None:
        """A @pxt.query over joined tables calls a @pxt.query over an unbound model."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            id: pxt.Int
            body: pxt.String

        class Tags(TableModel, name='tags'):
            doc_id: pxt.Int
            tag: pxt.String

        TableModel.update_all(p(''))
        Docs.insert(id=1, body='alpha')
        Tags.insert(doc_id=1, tag='greek')

        TableModel2 = pxt.model_base()

        class Docs2(TableModel2, name='docs'):
            id: pxt.Int
            body: pxt.String

        @pxt.query
        def find_body(i: int) -> pxt.Query:
            return Docs2.where(Docs2.id == i).select(Docs2.body)  # type: ignore[arg-type]

        docs, tags = pxt.get_table(p('docs')), pxt.get_table(p('tags'))

        @pxt.query
        def tagged_bodies(tag: str) -> pxt.Query:
            return docs.join(tags, on=docs.id == tags.doc_id).where(tags.tag == tag).select(found=find_body(docs.id))

        class Asks(TableModel2, name='asks'):
            tag: pxt.String
            bodies = tagged_bodies(tag)

        TableModel2.update_all(p(''))
        Asks.insert(tag='greek')
        assert Asks.table.select(Asks.bodies).collect()['bodies'] == [[{'found': ['alpha']}]]

    def test_diff_all(self, db_root: DatabaseRoot) -> None:
        """diff_all() reports added/dropped columns and an iterator mismatch against already-created tables."""
        skip_test_if_not_installed('imagehash')

        p = db_root.make_catalog_path
        root = p('')

        # A base with a table model and a view model, 4 columns each. has_default_idxs=False keeps the diff
        # focused on columns and the iterator (default indexes are not part of a model's declared __indexes__).
        TableModel = pxt.model_base()

        # In V2, test_table exercises every alterable column property across a few kept columns: score (type),
        # image (media_validation), and the computed derived (value expression, stored, comment, custom_metadata).
        # It also changes table-level properties (comment, custom_metadata).
        class ExampleTable(
            TableModel, name='test_table', has_default_idxs=False, comment='before', custom_metadata={'origin': 'v1'}
        ):
            id: pxt.Int
            name: pxt.String | None
            value: pxt.Float | None
            image: pxt.Image | None
            score: pxt.Float | None
            derived = Column(value=id + 1, comment='before', custom_metadata={'v': 1})

            __indexes__ = [
                EmbeddingIndex(image, embedding=dummy_embedding.using(n=768), name='idx1'),
                EmbeddingIndex(image, embedding=dummy_embedding.using(n=512), name='idx2'),
                EmbeddingIndex(image, embedding=dummy_embedding.using(n=1024), name='idx3'),
            ]

        class ExampleView(
            TableModel,
            name='test_view',
            base=ExampleTable,
            iterator=pxtf.image.tile_iterator(ExampleTable.image, (256, 256)),
        ):
            vc1 = ExampleTable.id + 1
            vc2 = ExampleTable.id + 2
            vc3 = ExampleTable.id + 3
            vc4 = ExampleTable.id + 4

        class ExampleQueryView(
            TableModel,
            name='test_query_view',
            base=ExampleTable.select(ExampleTable.id, id_copy=ExampleTable.id, plusone=(ExampleTable.value + 1))
            .where(ExampleTable.id > 0)
            .sample(fraction=0.5, seed=1),
        ):
            fc1 = ExampleTable.id + 1

        # Created as a view; V2 redeclares it as a table, producing a kind mismatch.
        class ExampleKind(TableModel, name='test_kind', base=ExampleTable):
            kc1 = ExampleTable.value + 1
            kc2 = ExampleTable.value + 2

        TableModel.create_all(root)

        # Re-diffing the original models reports no differences (in particular, the view's iterator round-trips).
        assert all(d.resolution == 'up_to_date' for d in TableModel.get_model_diff(root).values())
        with capture_console_output() as out:
            TableModel.diff_all(root)
        assert out.getvalue().strip() == 'Catalog is up to date.'

        # A fresh base whose models correspond to the created tables (same names), but with: two columns added and
        # two dropped in the table, and a mismatched iterator (128 vs. 256) in the view.
        TableModelV2 = pxt.model_base()

        class ExampleTableV2(
            TableModelV2, name='test_table', has_default_idxs=False, comment='after', custom_metadata={'origin': 'v2'}
        ):
            id: pxt.Int
            image = Column(type=pxt.Image | None, media_validation='on_read')  # kept, media_validation changed
            score: pxt.Int | None  # kept, but its type changed (Float -> Int)
            derived = Column(value=id + 100, stored=False, comment='after', custom_metadata={'v': 2})  # 4 props changed
            extra1: pxt.Int | None  # added
            extra2: pxt.String | None  # added
            # 'name' and 'value' dropped

            __indexes__ = [
                EmbeddingIndex(image, embedding=dummy_embedding.using(n=768), name='idx1'),  # kept
                EmbeddingIndex(
                    image, embedding=dummy_embedding.using(n=1024), precision='fp32', name='idx3'
                ),  # changed
                EmbeddingIndex(image, embedding=dummy_embedding.using(n=256), name='idx4'),  # added
                # 'idx2' dropped
            ]

        class ExampleViewV2(
            TableModelV2,
            name='test_view',
            base=ExampleTableV2,
            iterator=pxtf.image.tile_iterator(ExampleTableV2.image, (128, 128)),  # mismatched tile size
        ):
            vc1 = ExampleTableV2.id + 1
            vc2 = ExampleTableV2.id + 2
            vextra1: pxt.Int | None
            vextra2: pxt.String | None

        class ExampleQueryViewV2(
            TableModelV2,
            name='test_query_view',
            base=ExampleTableV2.select(ExampleTableV2.id, ExampleTableV2.extra1, plustwo=(ExampleTableV2.id + 2))
            .where(ExampleTableV2.id > 5)
            .sample(fraction=0.25, seed=2),
        ):
            id_copy = pxt.Column(value=ExampleTableV2.id, stored=False)
            fc1 = ExampleTableV2.id + 1

        # Redeclares 'test_kind' (created above as a view) as a table, with the same columns; only the kind differs.
        class ExampleKindV2(TableModelV2, name='test_kind'):
            kc1: pxt.Float | None
            kc2: pxt.Float | None

        # A model with no corresponding table in the catalog; it would be created.
        class ExampleNewV2(TableModelV2, name='test_new'):
            id: pxt.Int
            data: pxt.String | None

        with capture_console_output() as out:
            TableModelV2.diff_all(root)
        assert (
            out.getvalue().strip()
            == textwrap.dedent("""
            Table 'test_table' (from model `ExampleTableV2`) has differences:
              the following table properties have changed (FATAL):
                comment: model='after', existing='before'
                custom_metadata: model={'origin': 'v2'}, existing={'origin': 'v1'}
              the following columns have altered properties (FATAL):
                'derived' value: model='id + 100', existing='id + 1'
                'derived' stored: model=False, existing=True
                'derived' comment: model='after', existing='before'
                'derived' custom_metadata: model={'v': 2}, existing={'v': 1}
                'image' media_validation: model='on_read', existing='on_write'
                'score' type: model='Int | None', existing='Float | None'
              the following columns are new to the model, and will be ADDED:
                'extra1' = {'type': Int | None}
                'extra2' = {'type': String | None}
              the following columns are no longer in the model, and will be DROPPED:
                'name'
                'value'
              the following indexes are new to the model, and will be ADDED:
                EmbeddingIndex(column=image, embedding=dummy_embedding(text, n=256), name='idx4')
              the following indexes have changed, and will be REPLACED:
                EmbeddingIndex(column=image, embedding=dummy_embedding(text, n=1024), precision='fp32', name='idx3')
              the following indexes are no longer in the model, and will be DROPPED:
                'idx2'
            View 'test_view' (from model `ExampleViewV2`) has differences:
              iterator mismatch (FATAL):
                model iterator   : tile_iterator(image, [128, 128])
                existing iterator: tile_iterator(image, [256, 256])
              the following columns are new to the model, and will be ADDED:
                'vextra1' = {'type': Int | None}
                'vextra2' = {'type': String | None}
              the following columns are no longer in the model, and will be DROPPED:
                'vc3'
                'vc4'
            View 'test_query_view' (from model `ExampleQueryViewV2`) has differences:
              filter mismatch (FATAL):
                model filter   : id > 5
                existing filter: id > 0
              sample mismatch (FATAL):
                model sample   : sample(n=None, n_per_stratum=None, fraction=0.25, seed=2, [])
                existing sample: sample(n=None, n_per_stratum=None, fraction=0.5, seed=1, [])
              the following computed columns have a new value expression, and will be UPDATED:
                'id_copy': id -> id
              the following columns are new to the model, and will be ADDED:
                'extra1' = {'value': extra1, 'stored': False}
                'plustwo' = {'value': id + 2, 'stored': True}
              the following columns are no longer in the model, and will be DROPPED:
                'plusone'
            Table 'test_kind' (from model `ExampleKindV2`) has differences:
              kind mismatch (FATAL): `ExampleKindV2` specifies a table, but 'test_kind' is a view
              the following columns have altered properties (FATAL):
                'kc1' value: model=None, existing='value + 1'
                'kc2' value: model=None, existing='value + 2'
            Table 'test_new' (from model `ExampleNewV2`) does not yet exist, and will be CREATED.
            """).strip()
        )

        # `get_model_diff()` returns the same information in structured form (the source of the report above).
        diffs = TableModelV2.get_model_diff(root)

        # every diff records the table it was computed against, so that an update can tell whether the catalog
        # moved underneath it; a model whose table doesn't exist yet has nothing to record
        for d in diffs.values():
            if not d.exists:
                assert d.tbl_id is None and d.schema_versions is None
                continue
            md = pxt.get_table(d.path).get_metadata()
            assert d.tbl_id == md['id']
            assert d.schema_versions is not None and d.schema_versions[md['id']] == md['schema_version']

        # those two are the catalog's ids and versions, so they are checked above instead of spelled out below
        assert {name: as_dict(d) for name, d in diffs.items()} == {
            'test_table': {
                'path': p('test_table'),
                'model_cls': 'ExampleTableV2',
                'kind': 'table',
                'exists': True,
                'resolution': 'unsupported',
                'ops': [
                    {
                        'target': 'table',
                        'name': 'comment',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': 'after',
                        'existing': 'before',
                        'description': "table property 'comment': model='after', existing='before'",
                        'details': {},
                    },
                    {
                        'target': 'table',
                        'name': 'custom_metadata',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': {'origin': 'v2'},
                        'existing': {'origin': 'v1'},
                        'description': "table property 'custom_metadata': "
                        "model={'origin': 'v2'}, existing={'origin': 'v1'}",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'derived',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': {
                            'value': 'id + 100',
                            'stored': False,
                            'comment': 'after',
                            'custom_metadata': {'v': 2},
                        },
                        'existing': {
                            'value': 'id + 1',
                            'stored': True,
                            'comment': 'before',
                            'custom_metadata': {'v': 1},
                        },
                        'description': "column 'derived' has altered properties: "
                        'value, stored, comment, custom_metadata',
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'image',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': {'media_validation': 'on_read'},
                        'existing': {'media_validation': 'on_write'},
                        'description': "column 'image' has altered properties: media_validation",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'score',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': {'type': 'Int | None'},
                        'existing': {'type': 'Float | None'},
                        'description': "column 'score' has altered properties: type",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'extra1',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'type': Int | None}",
                        'existing': None,
                        'description': "column 'extra1' will be added",
                        'details': {'type': 'Int | None'},
                    },
                    {
                        'target': 'column',
                        'name': 'extra2',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'type': String | None}",
                        'existing': None,
                        'description': "column 'extra2' will be added",
                        'details': {'type': 'String | None'},
                    },
                    {
                        'target': 'column',
                        'name': 'name',
                        'op': 'drop',
                        'severity': 'destructive',
                        'model': None,
                        'existing': None,
                        'description': "column 'name' will be dropped",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'value',
                        'op': 'drop',
                        'severity': 'destructive',
                        'model': None,
                        'existing': None,
                        'description': "column 'value' will be dropped",
                        'details': {},
                    },
                    {
                        'target': 'index',
                        'name': 'idx3',
                        'op': 'drop',
                        'severity': 'destructive',
                        'model': None,
                        'existing': None,
                        'description': "index 'idx3' on column 'image' will be dropped and re-created "
                        'from its new definition',
                        'details': {'index_ref': {'index_type': 'embedding', 'columns': ['image'], 'name': 'idx3'}},
                    },
                    {
                        'target': 'index',
                        'name': 'idx3',
                        'op': 'add',
                        'severity': 'additive',
                        'model': 'EmbeddingIndex(column=image, embedding=dummy_embedding(text, '
                        "n=1024), precision='fp32', name='idx3')",
                        'existing': None,
                        'description': "EmbeddingIndex 'idx3' will be re-created",
                        'details': {'index_ref': {'index_type': 'embedding', 'columns': ['image'], 'name': 'idx3'}},
                    },
                    {
                        'target': 'index',
                        'name': 'idx4',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "EmbeddingIndex(column=image, embedding=dummy_embedding(text, n=256), name='idx4')",
                        'existing': None,
                        'description': "EmbeddingIndex 'idx4' will be added",
                        'details': {'index_ref': {'index_type': 'embedding', 'columns': ['image'], 'name': 'idx4'}},
                    },
                    {
                        'target': 'index',
                        'name': 'idx2',
                        'op': 'drop',
                        'severity': 'destructive',
                        'model': None,
                        'existing': None,
                        'description': "index 'idx2' on column 'image' will be dropped",
                        'details': {'index_ref': {'index_type': 'embedding', 'columns': ['image'], 'name': 'idx2'}},
                    },
                ],
            },
            'test_view': {
                'path': p('test_view'),
                'model_cls': 'ExampleViewV2',
                'kind': 'view',
                'exists': True,
                'resolution': 'unsupported',
                'ops': [
                    {
                        'target': 'table',
                        'name': 'iterator',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': 'tile_iterator(image, [128, 128])',
                        'existing': 'tile_iterator(image, [256, 256])',
                        'description': "iterator mismatch: model='tile_iterator(image, [128, 128])', "
                        "existing='tile_iterator(image, [256, 256])'",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'vextra1',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'type': Int | None}",
                        'existing': None,
                        'description': "column 'vextra1' will be added",
                        'details': {'type': 'Int | None'},
                    },
                    {
                        'target': 'column',
                        'name': 'vextra2',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'type': String | None}",
                        'existing': None,
                        'description': "column 'vextra2' will be added",
                        'details': {'type': 'String | None'},
                    },
                    {
                        'target': 'column',
                        'name': 'vc3',
                        'op': 'drop',
                        'severity': 'destructive',
                        'model': None,
                        'existing': None,
                        'description': "column 'vc3' will be dropped",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'vc4',
                        'op': 'drop',
                        'severity': 'destructive',
                        'model': None,
                        'existing': None,
                        'description': "column 'vc4' will be dropped",
                        'details': {},
                    },
                ],
            },
            'test_query_view': {
                'path': p('test_query_view'),
                'model_cls': 'ExampleQueryViewV2',
                'kind': 'view',
                'exists': True,
                'resolution': 'unsupported',
                'ops': [
                    {
                        'target': 'table',
                        'name': 'view_filter',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': 'id > 5',
                        'existing': 'id > 0',
                        'description': "view_filter mismatch: model='id > 5', existing='id > 0'",
                        'details': {},
                    },
                    {
                        'target': 'table',
                        'name': 'view_sample',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': 'sample(n=None, n_per_stratum=None, fraction=0.25, seed=2, [])',
                        'existing': 'sample(n=None, n_per_stratum=None, fraction=0.5, seed=1, [])',
                        'description': 'view_sample mismatch: '
                        "model='sample(n=None, n_per_stratum=None, fraction=0.25, seed=2, [])', "
                        "existing='sample(n=None, n_per_stratum=None, fraction=0.5, seed=1, [])'",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'id_copy',
                        'op': 'alter',
                        'severity': 'additive',
                        'model': {'value': 'id'},
                        'existing': {'value': 'id'},
                        'description': "the value expression of computed column 'id_copy' will be updated",
                        'details': {'type': 'Int', 'value': 'id', 'previous_value': 'id', 'stored': False},
                    },
                    {
                        'target': 'column',
                        'name': 'extra1',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'value': extra1, 'stored': False}",
                        'existing': None,
                        'description': "column 'extra1' will be added",
                        'details': {'type': 'Int | None', 'value': 'extra1'},
                    },
                    {
                        'target': 'column',
                        'name': 'plustwo',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'value': id + 2, 'stored': True}",
                        'existing': None,
                        'description': "column 'plustwo' will be added",
                        'details': {'type': 'Int', 'value': 'id + 2'},
                    },
                    {
                        'target': 'column',
                        'name': 'plusone',
                        'op': 'drop',
                        'severity': 'destructive',
                        'model': None,
                        'existing': None,
                        'description': "column 'plusone' will be dropped",
                        'details': {},
                    },
                ],
            },
            'test_kind': {
                'path': p('test_kind'),
                'model_cls': 'ExampleKindV2',
                'kind': 'table',
                'exists': True,
                'resolution': 'unsupported',
                'ops': [
                    {
                        'target': 'table',
                        'name': 'kind',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': 'table',
                        'existing': 'view',
                        'description': "`ExampleKindV2` specifies a table, but 'test_kind' is a view",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'kc1',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': {'value': None},
                        'existing': {'value': 'value + 1'},
                        'description': "column 'kc1' has altered properties: value",
                        'details': {},
                    },
                    {
                        'target': 'column',
                        'name': 'kc2',
                        'op': 'alter',
                        'severity': 'unsupported',
                        'model': {'value': None},
                        'existing': {'value': 'value + 2'},
                        'description': "column 'kc2' has altered properties: value",
                        'details': {},
                    },
                ],
            },
            'test_new': {
                'path': p('test_new'),
                'model_cls': 'ExampleNewV2',
                'kind': 'table',
                'exists': False,
                'resolution': 'create',
                'ops': [
                    {
                        'target': 'column',
                        'name': 'data',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'type': String | None}",
                        'existing': None,
                        'description': "column 'data' will be added",
                        'details': {'type': 'String | None'},
                    },
                    {
                        'target': 'column',
                        'name': 'id',
                        'op': 'add',
                        'severity': 'additive',
                        'model': "{'type': Int}",
                        'existing': None,
                        'description': "column 'id' will be added",
                        'details': {'type': 'Int'},
                    },
                ],
            },
        }

        with pxt_raises(
            excs.ErrorCode.SCHEMA_MISMATCH,
            match=r'(?s)One or more tables cannot be updated, because their models are inconsistent with the existing.*'
            r'give the changed model a new table name\. To change such a property of a column other than `primary_key`'
            r'.*On a table with rows, the new input column must be nullable\.',
            guide='tables',
        ):
            TableModelV2.update_all(root)

    def test_update_all(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """`update_all()` applies purely additive changes (new columns and indexes) to existing tables."""
        skip_test_if_not_installed('imagehash')

        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            value: pxt.Float | None
            image: pxt.Image | None

            __indexes__ = [EmbeddingIndex(image, embedding=dummy_embedding.using(n=768), name='embed_a')]

        if is_data_versioned:

            class ExampleView(TableModel, name='test_view', base=ExampleTable):
                vc1 = ExampleTable.value + 1

            class ExampleQueryView(
                TableModel,
                name='test_query_view',
                base=ExampleTable.select(ExampleTable.id, ExampleTable.value, plusone=(ExampleTable.value + 1))
                .where(ExampleTable.value > 0.5)
                # a sample that selects every row: the view is defined by a sample clause, yet its contents
                # remain exactly the rows the where clause admits
                .sample(fraction=1.0, seed=1),
            ):
                fc1 = ExampleTable.id + 1

        TableModel.create_all(root)

        images = get_image_files()
        ExampleTable.insert([{'id': 1, 'value': 1.0, 'image': images[0]}, {'id': 2, 'value': 2.0, 'image': images[1]}])

        # A fresh base whose models match the created tables plus purely additive changes: new columns and new
        # embedding/b-tree indexes on the table, new columns on the views. No drops, no kind/iterator mismatch.
        TableModelV2 = pxt.model_base()

        class ExampleTableV2(TableModelV2, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            value: pxt.Float | None
            image: pxt.Image | None
            plus_ten = value + 10  # new computed column
            plus_fifteen = plus_ten + 5  # new computed column that depends on a new column
            plus_sixty = plus_fifteen + 45
            note: pxt.String | None  # new (plain) column
            new_image: pxt.Image | None

            __indexes__ = [
                EmbeddingIndex(image, embedding=dummy_embedding.using(n=768), name='embed_a'),  # kept
                EmbeddingIndex(image, embedding=dummy_embedding.using(n=512), name='embed_b'),  # new index
                EmbeddingIndex(new_image, embedding=dummy_embedding.using(n=256), name='embed_c'),  # new on new column
                BtreeIndex(id),  # new
            ]

        if is_data_versioned:

            class ExampleViewV2(TableModelV2, name='test_view', base=ExampleTableV2):
                vc1 = ExampleTableV2.value + 1
                vc2 = ExampleTableV2.value + 2  # new column
                plus_twenty = ExampleTableV2.plus_ten + 10  # new column depending on a new base-table column

            class ExampleQueryViewV2(
                TableModelV2,
                name='test_query_view',
                base=ExampleTableV2.select(
                    ExampleTableV2.id,
                    ExampleTableV2.value,
                    ExampleTableV2.note,
                    plusone=(ExampleTableV2.value + 1),
                    plustwo=(ExampleTableV2.value + 2),
                )
                .where(ExampleTableV2.value > 0.5)
                .sample(fraction=1.0, seed=1),
            ):
                fc1 = ExampleTableV2.id + 1

        # Purely additive, so no `allow_destructive` needed.
        TableModelV2.update_all(root)

        # The new columns and indexes are present on the table; the new column is present on the view.
        tbl_md = ExampleTableV2.get_metadata()
        assert 'plus_ten' in tbl_md['columns']
        assert 'note' in tbl_md['columns']
        assert set(tbl_md['indexes'].keys()) == {'embed_a', 'embed_b', 'embed_c', 'idx0'}
        assert tbl_md['indexes']['idx0']['index_type'] == 'btree'
        assert tbl_md['indexes']['idx0']['columns'] == ['id']
        if is_data_versioned:
            assert 'vc2' in ExampleViewV2.get_metadata()['columns']

        # The new computed column is backfilled for the existing rows.
        tbl = ExampleTableV2.table
        res = tbl.order_by(tbl.id).select(tbl.id, tbl.plus_ten).collect()
        assert res['plus_ten'] == [11.0, 12.0]

        # A third base that both drops and adds columns, on the table and the view. The dropped columns
        # (`plus_*`, `note`, `vc1`) have no dependents, so the only obstacle is that dropping is destructive.
        TableModelV3 = pxt.model_base()

        class ExampleTableV3(TableModelV3, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            value: pxt.Float | None
            image: pxt.Image | None
            doubled = value * 2  # added
            label: pxt.String | None  # added
            # 'plus_ten', 'plus_fifteen', and 'note' dropped

            __indexes__ = [EmbeddingIndex(image, embedding=dummy_embedding.using(n=512), name='embed_b')]
            # embed_a, embed_c, and idx0 are dropped

        if is_data_versioned:

            class ExampleViewV3(TableModelV3, name='test_view', base=ExampleTableV3):
                vc2 = ExampleTableV3.value + 2  # kept
                vc3 = ExampleTableV3.value + 3  # added
                # 'vc1' dropped

            class ExampleQueryViewV3(
                TableModelV3,
                name='test_query_view',
                # 'note' and 'plusone' dropped from the query
                base=ExampleTableV3.select(ExampleTableV3.id, ExampleTableV3.value, plustwo=(ExampleTableV3.value + 2))
                .where(ExampleTableV3.value > 0.5)
                .sample(fraction=1.0, seed=1),
            ):
                fc1 = ExampleTableV3.id + 1

        # Refuses without opt-in, since columns are being dropped.
        with pxt_raises(
            excs.ErrorCode.DESTRUCTIVE_SCHEMA_CHANGE,
            match=r'(?s)If you renamed a column in the model, .*test_table.*'
            r're-run `update_all\(\)` with `allow_destructive=True`\.$',
        ):
            TableModelV3.update_all(root)

        # Succeeds with the opt-in.
        TableModelV3.update_all(root, allow_destructive=True)

        tbl_md = ExampleTableV3.get_metadata()
        assert {'doubled', 'label'} <= set(tbl_md['columns'].keys())
        assert not ({'plus_ten', 'note'} & set(tbl_md['columns'].keys()))
        assert set(tbl_md['indexes'].keys()) == {'embed_b'}
        if is_data_versioned:
            view_md = ExampleViewV3.get_metadata()
            assert 'vc3' in view_md['columns'] and 'vc1' not in view_md['columns']

        # Try inserting something at the end of all the updates.
        images = get_image_files()
        rows = [
            {'id': 3, 'value': 3.0, 'image': images[2], 'label': 'three'},
            {'id': 4, 'value': 4.0, 'image': images[3], 'label': 'four'},
        ]
        ExampleTableV3.insert(rows)

        if is_data_versioned:
            # the sample view guarantees no row order, so order the query rather than the result
            v = ExampleQueryViewV3
            res = v.order_by(v.plustwo).collect()
            assert res['plustwo'] == [3.0, 4.0, 5.0, 6.0]

        tbl = ExampleTableV3.table
        res = tbl.order_by(tbl.id).select(tbl.id, tbl.doubled).collect()
        assert res['doubled'] == [2.0, 4.0, 6.0, 8.0]

        # The schema and data survive a catalog reload, and the table stays writable.
        reload_catalog()
        tbl = pxt.get_table(p('test_table'))
        assert tbl.get_metadata()['is_data_versioned'] == is_data_versioned
        assert {'doubled', 'label'} <= set(tbl.get_metadata()['columns'].keys())
        # a data-versioned insert also cascades into the two views
        expected_rows = 3 if is_data_versioned else 1
        validate_update_status(
            tbl.insert([{'id': 5, 'value': 5.0, 'image': images[0], 'label': 'five'}]), expected_rows
        )
        assert tbl.where(tbl.id == 5).collect()['doubled'] == [10.0]

    def test_update_all_replaces_index(self, db_root: DatabaseRoot) -> None:
        """A named embedding index whose definition changed is replaced."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table'):
            id: pxt.Int
            text: pxt.String | None

            __indexes__ = [EmbeddingIndex(text, embedding=dummy_embedding.using(n=32), name='ix')]

        TableModel.create_all(p(''))

        idx_md = ExampleTable.get_metadata()['indexes']
        assert set(idx_md.keys()) == {'ix'}
        assert idx_md['ix']['parameters']['embedding'] == 'dummy_embedding(text, n=32)'
        assert idx_md['ix']['parameters']['precision'] == 'fp16'

        TableModelV2 = pxt.model_base()

        class ExampleTableV2(TableModelV2, name='test_table'):
            id: pxt.Int
            text: pxt.String | None

            __indexes__ = [EmbeddingIndex(text, embedding=dummy_embedding.using(n=64), precision='fp32', name='ix')]

        diff = TableModelV2.get_model_diff(p(''))['test_table']
        assert diff.resolution == 'update_destructive'
        assert len(diff.ops) == 2, diff.ops
        assert (diff.ops[0].target, diff.ops[0].name, diff.ops[0].op) == ('index', 'ix', 'drop')
        assert (diff.ops[1].target, diff.ops[1].name, diff.ops[1].op) == ('index', 'ix', 'add')

        TableModelV2.update_all(p(''), allow_destructive=True)

        idx_md = ExampleTableV2.get_metadata()['indexes']
        assert set(idx_md.keys()) == {'ix'}
        assert idx_md['ix']['parameters']['embedding'] == 'dummy_embedding(text, n=64)'
        assert idx_md['ix']['parameters']['precision'] == 'fp32'

        assert TableModelV2.get_model_diff(p(''))['test_table'].resolution == 'up_to_date'

    def test_diff_resolves_bare_embedding_fn(self, db_root: DatabaseRoot) -> None:
        """An index stores its embedding function resolved, with defaults bound. A model that declares the same
        function bare has to resolve to that same call."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        # local_embedding carries a default `dim`, which resolution binds; the declaration leaves it implicit
        class ExampleTable(TableModel, name='test_table'):
            id: pxt.Int
            img: pxt.Image | None

            __indexes__ = [EmbeddingIndex(img, image_embed=local_embedding, name='ix')]

        TableModel.create_all(p(''))
        assert ExampleTable.get_metadata()['indexes']['ix']['parameters']['embedding'] == (
            f'local_embedding(img, dim={LOCAL_EMBED_DIM})'
        )

        TableModelV2 = pxt.model_base()

        class ExampleTableV2(TableModelV2, name='test_table'):
            id: pxt.Int
            img: pxt.Image | None

            __indexes__ = [EmbeddingIndex(img, image_embed=local_embedding, name='ix')]

        assert TableModelV2.get_model_diff(p(''))['test_table'].resolution == 'up_to_date'

    def test_update_all_replaces_index_on_query_side_embedding(self, db_root: DatabaseRoot) -> None:
        """An image index's `string_embed` serves only similarity queries, so changing it does not alter the indexed
        column's own embedding records; however, the diff must catch it."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table'):
            id: pxt.Int
            img: pxt.Image | None

            __indexes__ = [
                EmbeddingIndex(
                    img,
                    image_embed=dummy_embedding.using(n=512),
                    string_embed=local_embedding.using(dim=512),
                    name='ix',
                )
            ]

        TableModel.create_all(p(''))
        ExampleTable.insert([{'id': 1, 'img': get_image_files()[0]}])

        TableModelV2 = pxt.model_base()

        class ExampleTableV2(TableModelV2, name='test_table'):
            id: pxt.Int
            img: pxt.Image | None

            # only string_embed changes
            __indexes__ = [
                EmbeddingIndex(
                    img, image_embed=dummy_embedding.using(n=512), string_embed=dummy_embedding.using(n=512), name='ix'
                )
            ]

        diff = TableModelV2.get_model_diff(p(''))['test_table']
        assert diff.resolution == 'update_destructive'
        assert len(diff.ops) == 2, diff.ops
        assert (diff.ops[0].target, diff.ops[0].name, diff.ops[0].op) == ('index', 'ix', 'drop')
        assert (diff.ops[1].target, diff.ops[1].name, diff.ops[1].op) == ('index', 'ix', 'add')

        TableModelV2.update_all(p(''), allow_destructive=True)

        params = ExampleTableV2.get_metadata()['indexes']['ix']['parameters']
        assert params['embedding'] == 'dummy_embedding(img, n=512)'
        assert params['embedding_functions'] == ['dummy_embedding(text, n=512)', 'dummy_embedding(img, n=512)']
        assert TableModelV2.get_model_diff(p(''))['test_table'].resolution == 'up_to_date'

    def test_update_all_errors(self, db_root: DatabaseRoot) -> None:
        """`update_all()` raises an error if a model's schema is inconsistent with the existing table."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table'):
            id: pxt.Int
            value: pxt.Float | None
            img: pxt.Image | None

            __indexes__ = [EmbeddingIndex(img, embedding=dummy_embedding.using(n=768), name='idx')]

        TableModel.create_all(p(''))

        # Add a view manually, not visible to the model_base
        v = pxt.create_view(p('test_view'), ExampleTable.table)
        v.add_computed_column(vc1=(ExampleTable.value + 1))
        v.add_computed_column(vc2=(ExampleTable.img.embedding()))  # type: ignore[attr-defined]

        TableModelV2 = pxt.model_base()

        # Drop the `value` column, but without dropping the dependent column `vc1` in the manually added view
        class ExampleTableV2(TableModelV2, name='test_table'):
            id: pxt.Int
            img: pxt.Image | None

            __indexes__ = [EmbeddingIndex(img, embedding=dummy_embedding.using(n=768), name='idx')]

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape(
                "Column 'vc1' in 'test_view' would be left referencing column 'test_table.value', "
                'which no longer exists.'
            ),
        ):
            TableModelV2.update_all(p(''), allow_destructive=True)

        TableModelV3 = pxt.model_base()

        # Drop the `idx` index, but without dropping the dependent column `vc1` in the manually added view
        class ExampleTableV3(TableModelV3, name='test_table'):
            id: pxt.Int
            value: pxt.Float | None
            img: pxt.Image | None

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape(
                "Column 'vc2' in 'test_view' would be left referencing a column of 'test_table', "
                'which no longer exists.'
            ),
        ):
            TableModelV3.update_all(p(''), allow_destructive=True)

        # A new computed column whose expression raises on an existing row
        ExampleTable.insert([{'id': 1, 'value': 0.0}])
        TableModelV4 = pxt.model_base()

        class ExampleTableV4(TableModelV4, name='test_table'):
            id: pxt.Int
            value: pxt.Float | None
            img: pxt.Image | None
            inverse = reciprocal(value)

            __indexes__ = [EmbeddingIndex(img, embedding=dummy_embedding.using(n=768), name='idx')]

        with pxt_raises(excs.ErrorCode.UNSUPPORTED_OPERATION, match=r'Re-run `update_all\(\)`', guide='tables'):
            TableModelV4.update_all(p(''))
        assert 'inverse' not in ExampleTable.table.columns()

    def test_unstored_window_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Running(TableModel, name='running', _is_data_versioned=is_data_versioned):
            n: pxt.Int | None
            running = Column(value=pxtf.sum(n, order_by=n), stored=False)

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Column 'running': `stored=False` is not supported for a column computed with a window function",
            guide='queries',
        ):
            TableModel.create_all(p(''))

        TableModelV2 = pxt.model_base()

        class Unstored(TableModelV2, name='unstored', _is_data_versioned=is_data_versioned):
            n: pxt.Int | None
            x = Column(value=n + 1, stored=False)

        TableModelV2.create_all(p(''))

        TableModelV3 = pxt.model_base()

        class UnstoredV2(TableModelV3, name='unstored', _is_data_versioned=is_data_versioned):
            n: pxt.Int | None
            x = Column(value=pxtf.sum(n, order_by=n), stored=False)

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Column 'x': `stored=False` is not supported for a column computed with a window function",
            guide='queries',
        ):
            TableModelV3.update_all(p(''))

    def test_bind_all_missing_table(self, db_root: DatabaseRoot) -> None:
        """bind_all() binds only existing tables; for a missing table or directory, its error gives the
        `pxt schema update` command that creates them."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Notes(TableModel, name='notes'):
            note_id: pxt.Int

        pxt.create_dir(p('app'))
        for catalog_dir, code in (
            (p('app'), excs.ErrorCode.PATH_NOT_FOUND),
            (p('missing'), excs.ErrorCode.DIRECTORY_NOT_FOUND),
        ):
            with pxt_raises(
                code, match=rf'`pxt schema update app\.py {re.escape(catalog_dir)}` creates them', guide='tables'
            ):
                TableModel.bind_all(catalog_dir)
        if db_root.id == 'local':
            # for the CLI, the catalog root is '/'
            with pxt_raises(
                excs.ErrorCode.PATH_NOT_FOUND, match=r'`pxt schema update app\.py /` creates them', guide='tables'
            ):
                TableModel.bind_all('')

        TableModel.create_all(p('app'))
        TableModel.bind_all(p('app'))
        Notes.insert([{'note_id': 1}])
        assert Notes.count() == 1

    def test_drop_col_with_dependent_view(self, db_root: DatabaseRoot) -> None:
        """update_all() cannot drop a base column a view still reads, whether through an index or an iterator."""
        skip_test_if_not_installed('spacy')

        p = db_root.make_catalog_path
        base = pxt.create_table(p('base_t'), {'c0': pxt.String, 'c1': pxt.String | None})
        base.insert([{'c0': 'one. two.', 'c1': 'x'}])

        TableModel = pxt.model_base()

        # neither view below is part of the model, so both survive the update and keep depending on the base column
        class BaseV2(TableModel, name='base_t'):
            c1: pxt.String | None

        idx_v = pxt.create_view(p('idx_view'), base)
        idx_v.add_embedding_index('c0', idx_name='v_idx', embedding=dummy_embedding.using(n=32))
        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape(
                "Index 'v_idx' on 'idx_view' would be left referencing column 'base_t.c0', which no longer exists."
            ),
        ):
            TableModel.update_all(p(''), allow_destructive=True)
        assert 'c0' in pxt.get_table(p('base_t')).columns()
        idx_v.drop_embedding_index(idx_name='v_idx')

        # an iterator reads its arguments without going through a value expression, so it blocks the drop too
        iter_v = pxt.create_view(
            p('iter_view'), base, iterator=pxtf.string.string_splitter(text=base.c0, separators='sentence')
        )
        assert iter_v.select(iter_v.text).collect()['text'] == ['one. two.']
        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape(
                "The iterator arguments of view 'iter_view' would be left referencing column 'base_t.c0', "
                'which no longer exists.'
            ),
        ):
            TableModel.update_all(p(''), allow_destructive=True)
        # the rejected attempt left the view able to serve its rows
        assert pxt.get_table(p('iter_view')).select(iter_v.text).collect()['text'] == ['one. two.']

        # with both blockers gone, nothing is left depending on the column
        pxt.drop_table(p('iter_view'))
        TableModel.update_all(p(''), allow_destructive=True)
        assert pxt.get_table(p('base_t')).columns() == ['c1']

    def test_update_all_view_predicate(self, db_root: DatabaseRoot) -> None:
        """update_all() cannot drop a column that a view's predicate references."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table'):
            id: pxt.Int
            value: pxt.Float | None

        TableModel.create_all(p(''))
        ExampleTable.insert([{'id': 1, 'value': 5.0}])

        # Add views manually, not visible to the model_base; both filter on the same column
        t = ExampleTable.table
        pxt.create_view(p('test_view'), t.where(t.value > 1.0))
        pxt.create_view(p('other_view'), t.where(t.value > 2.0))

        TableModelV2 = pxt.model_base()

        # Drop the value column that the views' predicates filter on
        class ExampleTableV2(TableModelV2, name='test_table'):
            id: pxt.Int

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape(
                "The predicate of view 'other_view' would be left referencing column 'test_table.value', "
                'which no longer exists.'
            ),
        ):
            TableModelV2.update_all(p(''), allow_destructive=True)

        assert 'value' in ExampleTable.table.columns()

    def test_update_all_renamed_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """update_all() suggests rename_column() for a column renamed in the model, which keeps the column's data."""
        path = db_root.make_catalog_path('test_table')
        Base1 = pxt.model_base()

        class Items(Base1, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            title: pxt.String | None

        Base1.create_all(db_root.make_catalog_path(''))
        Items.insert([{'id': 1, 'title': 'a'}])

        # a column that is only dropped is not a rename
        Base2 = pxt.model_base()

        class ItemsDropped(Base2, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int

        with pxt_raises(excs.ErrorCode.DESTRUCTIVE_SCHEMA_CHANGE, match="'title'") as exc_info:
            Base2.update_all(db_root.make_catalog_path(''))
        assert 'rename_column' not in str(exc_info.value)

        Base3 = pxt.model_base()

        class ItemsRenamed(Base3, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            headline: pxt.String | None

        with pxt_raises(
            excs.ErrorCode.DESTRUCTIVE_SCHEMA_CHANGE,
            match=re.escape(f"`pxt.get_table({path!r}).rename_column('title', 'headline')`."),
        ):
            Base3.update_all(db_root.make_catalog_path(''))

        # with two added columns, the diff doesn't show which one is the renamed column
        Base4 = pxt.model_base()

        class ItemsRenamedAndAdded(Base4, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            headline: pxt.String | None
            author: pxt.String | None

        with pxt_raises(
            excs.ErrorCode.DESTRUCTIVE_SCHEMA_CHANGE, match=re.escape("rename_column('old_name', 'new_name')")
        ):
            Base4.update_all(db_root.make_catalog_path(''))

        pxt.get_table(path).rename_column('title', 'headline')
        assert Base3.update_all(db_root.make_catalog_path(''))['test_table'].resolution == 'up_to_date'
        assert list(ItemsRenamed.table.collect()) == [{'id': 1, 'headline': 'a'}]

    def test_table_model_errors(self, db_root: DatabaseRoot) -> None:
        """Reproduce each error condition raised by pixeltable.catalog.model."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        with pxt_raises(excs.ErrorCode.INVALID_ARGUMENT, match=r'`name` must be a valid Pixeltable identifier'):

            class BadTableName(TableModel, name='invalid! table@name'):
                pass

        with pxt_raises(
            excs.ErrorCode.INVALID_ARGUMENT,
            match=r'model `BadIterTable`: `iterator` can only be specified together with a `base`.',
        ):

            class BadIterTable(TableModel, name='bad_iter_table', iterator='not_allowed'):
                pass

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r'Empty table schema not allowed.'):

            class EmptyTableModel(TableModel, name='empty_table'):
                pass

        class ValidTableModel(TableModel, name='valid_table'):
            id: pxt.Int | None

        with pxt_raises(excs.ErrorCode.INVALID_ARGUMENT, match='must be a valid iterator reference'):

            class BadIterRef(TableModel, name='bad_iter_ref', base=ValidTableModel, iterator='not a valid iterator'):
                pass

        with pxt_raises(
            excs.ErrorCode.INVALID_ARGUMENT, match=r"`media_validation` must be one of: \['on_read', 'on_write'\]"
        ):

            class BadMediaValidation(TableModel, name='bad_media_validation', media_validation='on_ragnarok'):
                pass

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"Conflicting type annotation for column 'name': the annotation is `Int \| None`, but the column has "
            r'type `String \| None`\. .*`type=` sets the type',
        ):

            class TypeConflict(TableModel, name='type_conflict'):
                name: pxt.Int | None = Column(type=pxt.String | None)  # type: ignore[assignment]

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"Conflicting type annotation for column 'n': the annotation is `String`, but the column has type "
            r'`Int`\. .*a computed column takes its type from its value',
        ):

            class ComputedTypeConflict(TableModel, name='computed_type_conflict'):
                s: pxt.String
                n: pxt.String = pxtf.string.len(s)  # type: ignore[assignment]

        # the fixes: no annotation, or a cast of the value
        class ComputedType(TableModel, name='computed_type'):
            s: pxt.String
            n = pxtf.string.len(s)
            n_str: pxt.String = pxtf.string.len(s).astype(pxt.String)  # type: ignore[assignment]

        # every attribute of a model class declares a column
        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r"Invalid column name: '_cache'\."):

            class UnderscoreAttribute(TableModel, name='underscore_attribute'):
                id: pxt.Int
                _cache: dict = {}

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r"Column 'helper': invalid value"):

            class MethodAttribute(TableModel, name='method_attribute'):
                id: pxt.Int

                def helper(self) -> int:
                    return 1

        with pxt_raises(
            excs.ErrorCode.INVALID_ARGUMENT,
            match=r'model `InvalidBase`: `base` must be a valid base table reference '
            r'\(another Pixeltable model, or a query over a model\).',
        ):

            class InvalidBase(TableModel, name='invalid_base', base=42):
                pass

        with pxt_raises(
            excs.ErrorCode.INVALID_ARGUMENT,
            match=r'`base` select\(\) list may contain only direct column references or named expressions, '
            r'but contains an anonymous compound expression: id \+ 1',
        ):

            class InvalidBaseQuery(
                TableModel, name='invalid_base_query', base=ValidTableModel.select(ValidTableModel.id + 1)
            ):
                pass

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r'Pixeltable schemas must be direct subclasses of a model_base\(\).'
        ):

            class SubclassedModel(ValidTableModel, name='subclassed_model'):
                x: pxt.Int | None

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r"has name 'dup_name', but that name was previously used by `FirstDup`"
        ):

            class FirstDup(TableModel, name='dup_name'):
                id: pxt.Int | None

            class SecondDup(TableModel, name='dup_name'):
                id: pxt.Int | None

        neither = r"Column specification for 'bad' defines neither `type` nor `value`; pass `type=` to Column\(\)"
        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=neither):

            class BadColSpec(TableModel, name='bad_col_spec'):
                id: pxt.Int | None
                bad = Column()

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=neither):

            class BadPkColSpec(TableModel, name='bad_pk_col_spec'):
                bad = Column(primary_key=True)

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=neither):

            class AnnotatedPkColSpec(TableModel, name='annotated_pk_col_spec'):
                bad: pxt.UUID = Column(primary_key=True)  # type: ignore[assignment]

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"Column specification for 'both' cannot define both `type` and `value`: a computed column "
            r'takes its type from `value`; to change it, cast the value with `.astype\(\)`$',
        ):

            class BothColSpec(TableModel, name='both_col_spec'):
                id: pxt.Int | None
                both = Column(type=pxt.Int, value=1)

        class OtherModel(TableModel, name='other_model'):
            x: pxt.Int | None

        ScopeModel = pxt.model_base()

        class RefsOutOfScope(ScopeModel, name='refs_out_of_scope'):
            y: pxt.Int | None
            bad = OtherModel.x + 1

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"Column 'bad' in model `RefsOutOfScope` references columns that are not in the model's scope: "
            r"\['x'\]",
            guide='queries',
        ):
            ScopeModel.create_all(p(''))

        PkModel = pxt.model_base()

        class NullablePk(PkModel, name='nullable_pk'):
            note_id = Column(type=pxt.Int | None, primary_key=True)

        with pxt_raises(excs.ErrorCode.UNSUPPORTED_OPERATION, match=r"Primary key column 'note_id' cannot be nullable"):
            PkModel.create_all(p(''))

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r'cannot combine `has_default_idxs=True`'):

            class DefaultsPlusBtree(TableModel, name='defaults_plus_btree_table', has_default_idxs=True):
                id: pxt.Int
                name: pxt.String | None

                __indexes__ = [BtreeIndex(name)]

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r"Column 'plus': duplicate definition"):

            class DuplicateColumn(TableModel, name='duplicate_column'):
                id: pxt.Int
                plus = id + 1
                plus = id + 2

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r'model `IndexesNotSequence`: `__indexes__` must be a sequence of'
        ):

            class IndexesNotSequence(TableModel, name='indexes_not_sequence'):
                id: pxt.Int

                __indexes__ = 170

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r'model `InvalidIndex`: `__indexes__` must be a sequence of'
        ):

            class InvalidIndex(TableModel, name='invalid_index'):
                id: pxt.Int

                __indexes__ = [BtreeIndex(id), 'a string is definitely not an index']

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r'model `InvalidBtreeIndex`: Invalid BtreeIndex column reference: 42'
        ):

            class InvalidBtreeIndex(TableModel, name='invalid_btree_index'):
                id: pxt.Int

                __indexes__ = [BtreeIndex(42)]

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r'model `InvalidEmbeddingIndex`: Invalid EmbeddingIndex column reference: 42',
        ):

            class InvalidEmbeddingIndex(TableModel, name='invalid_embedding_index'):
                id: pxt.Int

                __indexes__ = [EmbeddingIndex(42, embedding=dummy_embedding.using(n=768))]

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match='not its name as a string'):

            class StringIndexColumn(TableModel, name='string_index_column'):
                body: pxt.String

                __indexes__ = [EmbeddingIndex('body', embedding=dummy_embedding.using(n=768))]

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"model `InvalidIndexName`: Invalid EmbeddingIndex name: 'not an identifier'",
        ):

            class InvalidIndexName(TableModel, name='invalid_index_name'):
                id: pxt.Int

                __indexes__ = [EmbeddingIndex(id, embedding=dummy_embedding.using(n=768), name='not an identifier')]

        with pxt_raises(
            pxt.ErrorCode.INVALID_SCHEMA, match=r"model `DuplicateBtreeIndex`: multiple B-tree indexes for column 'id'."
        ):

            class DuplicateBtreeIndex(TableModel, name='duplicate_btree_index'):
                id: pxt.Int
                name: pxt.String | None
                img: pxt.Image | None
                unstored = Column(value=img.rotate(90), stored=False)

                __indexes__ = [BtreeIndex(id), BtreeIndex(id)]

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"model `UnnamedEmbeddingIndexes`: column 'text' has multiple embedding indexes; "
            'they must be given explicit names',
        ):

            class UnnamedEmbeddingIndexes(TableModel, name='unnamed_embedding_indexes'):
                text: pxt.String | None

                __indexes__ = [
                    EmbeddingIndex(text, embedding=dummy_embedding.using(n=768)),
                    EmbeddingIndex(text, embedding=dummy_embedding.using(n=1024)),
                ]

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r'model `DuplicateNamedIndex`: index names must be unique'
        ):

            class DuplicateNamedIndex(TableModel, name='duplicate_named_index'):
                text: pxt.String | None
                img: pxt.Image | None

                __indexes__ = [
                    EmbeddingIndex(text, embedding=dummy_embedding.using(n=768), name='dup_idx_name'),
                    EmbeddingIndex(img, embedding=dummy_embedding.using(n=768), name='dup_idx_name'),
                ]

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r"Column 'bad': invalid value"):

            class InvalidValue(TableModel, name='invalid_value'):
                id: pxt.Int | None
                bad = object()

        # A model column may not redefine a name already provided by the base table ...
        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r"'id' is already defined by the base table; it cannot be redeclared."
        ):

            class TableColCollision(TableModel, name='table_col_collision', base=ValidTableModel):
                id: pxt.Int | None

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r"'id' is already defined by the base table; it cannot be redeclared."
        ):

            class TableColCollisionComputed(TableModel, name='table_col_collision_computed', base=ValidTableModel):
                id = ValidTableModel.id + 1

        # ... or by the base query ...
        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA,
            match=r"'doubled' is already defined by the base query; it cannot be redeclared.",
        ):

            class QueryColCollision(
                TableModel, name='query_col_collision', base=ValidTableModel.select(doubled=ValidTableModel.id * 2)
            ):
                doubled = ValidTableModel.id * 3

        # ... or by the iterator.
        class ImageModel(TableModel, name='image_model'):
            img: pxt.Image | None

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r"'tile' is already defined by the iterator; it cannot be redeclared."
        ):

            class IterColCollision(
                TableModel,
                name='iter_col_collision',
                base=ImageModel,
                iterator=pxtf.image.tile_iterator(ImageModel.img, (256, 256)),
            ):
                tile = 5

        # Also test shadowing by a column name that differs only in case.
        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r"'Id' is already defined by the base table; it cannot be redeclared."
        ):

            class CaseInsensitiveCollision(TableModel, name='test_view', base=ValidTableModel):
                Id: pxt.Float | None

        # a Table method that a query cannot provide raises AttributeError while the model is unbound
        with pytest.raises(AttributeError, match=r'get_metadata\(\): `ValidTableModel` is not bound to a table'):
            ValidTableModel.get_metadata()

        # every method that reads or writes rows refuses on an unbound model, naming it and how to bind it
        for method, args in (
            ('collect', ()),
            ('count', ()),
            ('cursor', ()),
            ('delete', ()),
            ('head', ()),
            ('recompute_columns', ()),
            ('show', ()),
            ('tail', ()),
            ('update', ({'id': 1},)),
        ):
            with pxt_raises(
                excs.ErrorCode.NOT_BOUND,
                match=rf'{method}\(\): `ValidTableModel` is not bound to a table',
                guide='tables',
            ):
                getattr(ValidTableModel, method)(*args)

        # describe() needs no table: it renders what the model declares, in full
        ValidTableModel.describe()
        validate_repr(
            ValidTableModel.select(ValidTableModel.id),
            """ Name        Type Expression
               ----------------------------
                 id  Int | None         id

               From  valid_table""",
        )

        # the same refusal from a declared query, rather than from the model
        declared = ValidTableModel.where(ValidTableModel.id > 0)  # type: ignore[arg-type]
        with pxt_raises(
            excs.ErrorCode.NOT_BOUND, match=r'collect\(\): `ValidTableModel` is not bound to a table', guide='tables'
        ):
            declared.collect()

        # similarity() on a column the model declares no embedding index on has nothing to resolve against
        with pxt_raises(
            excs.ErrorCode.INDEX_NOT_FOUND, match=r"No embedding index found for column 'id'", guide='indexes'
        ):
            _ = ValidTableModel.id.similarity(string='hello')  # type: ignore[attr-defined]

        # clause methods reject being specified more than once
        with pxt_raises(excs.ErrorCode.INVALID_STATE, match=r'Select list already specified'):
            ValidTableModel.select(ValidTableModel.id).select(ValidTableModel.id)

        with pxt_raises(excs.ErrorCode.INVALID_ARGUMENT, match=r'Invalid name: bad name'):
            ValidTableModel.select(**{'bad name': ValidTableModel.id})

        with pxt_raises(
            excs.ErrorCode.INVALID_EXPRESSION,
            match=r'group_by\(\) takes columns and expressions, .* not the model class `ValidTableModel`\.',
        ):
            ValidTableModel.group_by(ValidTableModel)  # type: ignore[call-overload]
        with pxt_raises(
            excs.ErrorCode.INVALID_EXPRESSION,
            match=r'select\(\) takes columns and expressions, .* not the model class `ValidTableModel`\.',
        ):
            ValidTableModel.select(ValidTableModel)

        with pxt_raises(excs.ErrorCode.INVALID_STATE, match=r'[Ww]here.*already specified'):
            ValidTableModel.where(ValidTableModel.id > 0).where(ValidTableModel.id > 0)  # type: ignore[arg-type]

        with pxt_raises(excs.ErrorCode.UNSUPPORTED_OPERATION, match=r'Multiple sample\(\) clauses not allowed'):
            ValidTableModel.sample(n=10).sample(n=5)

        # a base query cannot contain the clauses a view cannot be defined by
        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'model `GroupedBase`: `group_by` cannot be used in a view definition\.',
            guide='views',
        ):

            class GroupedBase(TableModel, name='grouped_base', base=ValidTableModel.group_by(ValidTableModel.id)):
                pass

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'model `OrderedBase`: `order_by` cannot be used in a view definition\.',
            guide='views',
        ):

            class OrderedBase(TableModel, name='ordered_base', base=ValidTableModel.order_by(ValidTableModel.id)):
                pass

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'model `LimitedBase`: `limit` cannot be used in a view definition\.',
            guide='views',
        ):

            class LimitedBase(TableModel, name='limited_base', base=ValidTableModel.limit(10)):
                pass

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION, match=r'`ValidTableModel` cannot be joined', guide='queries'
        ):
            ValidTableModel.join(OtherModel, on=ValidTableModel.id == OtherModel.x)  # type: ignore[arg-type]

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'model `DistinctBase`: `group_by` cannot be used in a view definition\.',
            guide='views',
        ):

            class DistinctBase(TableModel, name='distinct_base', base=ValidTableModel.distinct()):
                pass

        # a base query with several prohibited clauses reports the first of them
        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'model `MultiBase`: `order_by` cannot be used in a view definition\.',
            guide='views',
        ):

            class MultiBase(TableModel, name='multi_base', base=ValidTableModel.order_by(ValidTableModel.id).limit(10)):
                pass

    def test_aggregation_rejected(self, init_env: None) -> None:
        """A view is maintained one base row at a time, so nothing in a model may aggregate."""
        TableModel = pxt.model_base()

        class Base(TableModel, name='base'):
            grp: pxt.String | None
            val: pxt.Int

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION, match=r"`select\(\)` item 'total' aggregates over the base table"
        ):

            class AggBase(TableModel, name='agg_base', base=Base.select(total=pxtf.sum(Base.val))):
                pass

        with pxt_raises(
            excs.ErrorCode.INVALID_SCHEMA, match=r"Column 'total' aggregates over the table", guide='queries'
        ):

            class AggCol(TableModel, name='agg_col'):
                val: pxt.Int
                total = pxtf.sum(val)

        # the same shapes without an aggregate are unaffected
        class Projected(TableModel, name='projected', base=Base.select(v=Base.val)):
            plus = v + 1  # type: ignore[name-defined]

        assert [c.name for c in Projected.table_path().column_md()] == ['v', 'plus']

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_query_udf_over_model(self, db_root: DatabaseRoot) -> None:
        """A computed column calling a @pxt.query UDF over another model queries that model's table."""
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            doc_id: pxt.Int
            title: pxt.String

        @pxt.query
        def titles_after(cutoff: int) -> pxt.Query:
            return Docs.where(Docs.doc_id > cutoff).select(Docs.title)  # type: ignore[arg-type]

        class Probe(TableModel, name='probe'):
            cutoff: pxt.Int
            matches = titles_after(cutoff)

        target = db_root.make_catalog_path('qudf')
        pxt.create_dir(target, parents=True)
        TableModel.create_all(target)
        pxt.get_table(f'{target}/docs').insert([{'doc_id': 1, 'title': 'alpha'}, {'doc_id': 5, 'title': 'beta'}])

        # the stored column holds a query over the table Docs was created as, so it reads that table's rows
        reload_catalog()
        probe = pxt.get_table(f'{target}/probe')
        probe.insert([{'cutoff': 0}, {'cutoff': 1}])
        rows = probe.order_by(probe.cutoff).select(probe.matches).collect()['matches']
        assert rows == [['alpha', 'beta'], ['beta']]

        t = pxt.create_table(f'{target}/t', {'cutoff': pxt.Int})
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match='A query over model `Docs` can only be used in a TableModel'
        ):
            t.add_computed_column(matches=titles_after(t.cutoff))
        assert 'matches' not in t.columns()

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_query_udf_column_shapes(self, db_root: DatabaseRoot) -> None:
        """Several columns over one query udf, and one that wraps its result, each hold their own value."""
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            doc_id: pxt.Int
            title: pxt.String

        @pxt.query
        def titles_after(cutoff: int) -> pxt.Query:
            return Docs.where(Docs.doc_id > cutoff).order_by(Docs.doc_id).select(Docs.title)  # type: ignore[arg-type]

        class Probe(TableModel, name='probe'):
            cutoff: pxt.Int
            # the same udf called three ways: with the row's value, with a constant, and wrapped
            matches = titles_after(cutoff)
            from_two = titles_after(2)
            match_count = pxtf.json.len(titles_after(cutoff))

        target = db_root.make_catalog_path('qudf_shapes')
        pxt.create_dir(target, parents=True)
        TableModel.create_all(target)
        pxt.get_table(f'{target}/docs').insert(
            [{'doc_id': 1, 'title': 'alpha'}, {'doc_id': 2, 'title': 'beta'}, {'doc_id': 3, 'title': 'gamma'}]
        )

        reload_catalog()
        probe = pxt.get_table(f'{target}/probe')
        probe.insert([{'cutoff': 0}, {'cutoff': 2}])
        rows = probe.order_by(probe.cutoff).select(probe.matches, probe.from_two, probe.match_count).collect()
        assert [r['matches'] for r in rows] == [['alpha', 'beta', 'gamma'], ['gamma']]
        assert [r['from_two'] for r in rows] == [['gamma'], ['gamma']]
        assert [r['match_count'] for r in rows] == [3, 1]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_update_all_query_udf_over_model(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """`update_all()` binds query udfs over models in both altered and newly added computed columns."""
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs', _is_data_versioned=is_data_versioned):
            doc_id: pxt.Int
            title: pxt.String

        @pxt.query
        def titles_after(cutoff: int) -> pxt.Query:
            return Docs.where(Docs.doc_id > cutoff).order_by(Docs.doc_id).select(Docs.title)  # type: ignore[arg-type]

        class Probe(TableModel, name='probe', _is_data_versioned=is_data_versioned):
            cutoff: pxt.Int
            matches = titles_after(cutoff)

        target = db_root.make_catalog_path('qudf_update')
        pxt.create_dir(target, parents=True)
        TableModel.create_all(target)
        pxt.get_table(f'{target}/docs').insert([{'doc_id': 1, 'title': 'alpha'}, {'doc_id': 5, 'title': 'beta'}])
        pxt.get_table(f'{target}/probe').insert([{'cutoff': 0}, {'cutoff': 1}])

        reload_catalog()
        # Table docs is unchanged; probe.matches is altered and a new column from_zero is added
        TableModelV2 = pxt.model_base()

        class DocsV2(TableModelV2, name='docs', _is_data_versioned=is_data_versioned):
            doc_id: pxt.Int
            title: pxt.String

        @pxt.query
        def titles_after_v2(cutoff: int) -> pxt.Query:
            return DocsV2.where(DocsV2.doc_id > cutoff).order_by(DocsV2.doc_id).select(DocsV2.title)  # type: ignore[arg-type]

        class ProbeV2(TableModelV2, name='probe', _is_data_versioned=is_data_versioned):
            cutoff: pxt.Int
            matches = titles_after_v2(cutoff + 1)
            from_zero = titles_after_v2(0)

        TableModelV2.update_all(target)

        reload_catalog()
        probe = pxt.get_table(f'{target}/probe')
        rows = probe.order_by(probe.cutoff).select(probe.from_zero).collect()
        assert [r['from_zero'] for r in rows] == [['alpha', 'beta']] * 2

        probe.recompute_columns('matches')
        rows = probe.order_by(probe.cutoff).select(probe.matches).collect()
        assert [r['matches'] for r in rows] == [['beta'], ['beta']]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_view_over_query_udf_model(self, db_root: DatabaseRoot) -> None:
        """A view model can be based on a model whose computed columns call a query udf over another model."""
        from pixeltable.functions import anthropic

        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            doc_id: pxt.Int
            title: pxt.String

        @pxt.query
        def titles_after(cutoff: int) -> pxt.Query:
            return Docs.where(Docs.doc_id > cutoff).order_by(Docs.doc_id).select(Docs.title)  # type: ignore[arg-type]

        class Probe(TableModel, name='probe'):
            cutoff: pxt.Int
            response: pxt.Json
            matches = titles_after(cutoff)
            tool_matches = anthropic.invoke_tools(pxt.tools(titles_after), response)

        class ProbeView(TableModel, name='probe_view', base=Probe.where(Probe.cutoff > 0)):
            match_count = pxtf.json.len(Probe.matches)

        target = db_root.make_catalog_path('qudf_view')
        pxt.create_dir(target, parents=True)
        TableModel.create_all(target)
        pxt.get_table(f'{target}/docs').insert([{'doc_id': 1, 'title': 'alpha'}, {'doc_id': 5, 'title': 'beta'}])
        tool_use = {'type': 'tool_use', 'name': 'titles_after', 'input': {'cutoff': 1}}
        pxt.get_table(f'{target}/probe').insert(
            [{'cutoff': 0, 'response': {'content': [tool_use]}}, {'cutoff': 1, 'response': {'content': [tool_use]}}]
        )

        view = pxt.get_table(f'{target}/probe_view')
        rows = view.select(view.matches, view.tool_matches, view.match_count).collect()
        assert list(rows) == [{'matches': ['beta'], 'tool_matches': {'titles_after': [['beta']]}, 'match_count': 1}]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_nested_query_udf_over_model(self, db_root: DatabaseRoot) -> None:
        """A query udf over a model can select a query udf over another model."""
        TableModel = pxt.model_base()

        class Docs(TableModel, name='docs'):
            topic: pxt.String
            title: pxt.String

        @pxt.query
        def titles_for(topic: str) -> pxt.Query:
            return Docs.where(Docs.topic == topic).order_by(Docs.title).select(Docs.title)  # type: ignore[arg-type]

        class Topics(TableModel, name='topics'):
            topic: pxt.String

        @pxt.query
        def topics_like(prefix: str) -> pxt.Query:
            matching = Topics.where(Topics.topic.startswith(prefix))  # type: ignore[arg-type]
            return matching.order_by(Topics.topic).select(Topics.topic, titles=titles_for(Topics.topic))  # type: ignore[arg-type]

        class Probe(TableModel, name='probe'):
            prefix: pxt.String
            matches = topics_like(prefix)

        class ProbeView(TableModel, name='probe_view', base=Probe.where(Probe.prefix != '')):
            pass

        target = db_root.make_catalog_path('qudf_nested')
        pxt.create_dir(target, parents=True)
        TableModel.create_all(target)
        pxt.get_table(f'{target}/docs').insert(
            [{'topic': 'cats', 'title': 'b'}, {'topic': 'cats', 'title': 'a'}, {'topic': 'dogs', 'title': 'c'}]
        )
        pxt.get_table(f'{target}/topics').insert([{'topic': 'cats'}, {'topic': 'cows'}, {'topic': 'dogs'}])
        pxt.get_table(f'{target}/probe').insert([{'prefix': 'c'}, {'prefix': ''}])

        view = pxt.get_table(f'{target}/probe_view')
        assert view.select(view.matches).collect()['matches'] == [
            [{'topic': 'cats', 'titles': ['a', 'b']}, {'topic': 'cows', 'titles': []}]
        ]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_update_all_nested_query_udf_over_model(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """`update_all()` creates every model a new column queries, including through a nested query udf."""
        TableModel = pxt.model_base()

        class Probe(TableModel, name='probe', _is_data_versioned=is_data_versioned):
            topic: pxt.String

        target = db_root.make_catalog_path('qudf_nested_update')
        pxt.create_dir(target, parents=True)
        TableModel.create_all(target)
        pxt.get_table(f'{target}/probe').insert([{'topic': 'cats'}])

        reload_catalog()
        TableModelV2 = pxt.model_base()

        class Docs(TableModelV2, name='docs', _is_data_versioned=is_data_versioned):
            topic: pxt.String
            title: pxt.String

        @pxt.query
        def titles_for(topic: str) -> pxt.Query:
            return Docs.where(Docs.topic == topic).select(Docs.title)  # type: ignore[arg-type]

        class Topics(TableModelV2, name='topics', _is_data_versioned=is_data_versioned):
            topic: pxt.String

        @pxt.query
        def topic_titles(topic: str) -> pxt.Query:
            return Topics.where(Topics.topic == topic).select(titles=titles_for(Topics.topic))  # type: ignore[arg-type]

        class ProbeV2(TableModelV2, name='probe', _is_data_versioned=is_data_versioned):
            topic: pxt.String
            matches = topic_titles(topic)

        TableModelV2.update_all(target)
        pxt.get_table(f'{target}/docs').insert([{'topic': 'cats', 'title': 'a'}])
        pxt.get_table(f'{target}/topics').insert([{'topic': 'cats'}])
        probe = pxt.get_table(f'{target}/probe')
        probe.recompute_columns('matches')
        assert probe.select(probe.matches).collect()['matches'] == [[{'titles': ['a']}]]

    def test_table_model_validation_errors(self, db_root: DatabaseRoot) -> None:
        """Errors that arise from a schema mismatch between a model and an existing table."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        t = pxt.create_table(p('test_table'), {'id': pxt.Int, 'name': pxt.String | None, 'img': pxt.Image | None})
        _ = pxt.create_view(p('test_view'), t)
        _ = pxt.create_snapshot(p('test_snapshot'), t)

        t_ok = pxt.create_table(p('ok_table'), {'id': pxt.Int, 'name': pxt.String | None, 'img': pxt.Image | None})
        _ = pxt.create_view(p('test_view_2'), t_ok)
        _ = pxt.create_view(p('test_iter_view'), t_ok, iterator=pxtf.image.tile_iterator(t_ok.img, (256, 256)))
        _ = pxt.create_view(p('test_iter_view_2'), t_ok, iterator=pxtf.image.tile_iterator(t_ok.img, (256, 256)))
        _ = pxt.create_view(p('test_iter_view_3'), t_ok, iterator=pxtf.image.tile_iterator(t_ok.img, (256, 256)))

        class BadTableModel(TableModel, name='test_view'):
            id: pxt.Int

        class ExampleTableModel(TableModel, name='ok_table'):
            id: pxt.Int
            name: pxt.String | None
            img: pxt.Image | None

        class BadViewModel(TableModel, name='test_table', base=ExampleTableModel):
            pass

        class BadViewModel2(TableModel, name='test_snapshot', base=ExampleTableModel):
            pass

        class GoodIterViewModel(
            TableModel,
            name='test_iter_view',
            base=ExampleTableModel,
            iterator=pxtf.image.tile_iterator(ExampleTableModel.img, (256, 256)),
        ):
            pass

        class IteratorMismatch(
            TableModel,
            name='test_iter_view_2',
            base=ExampleTableModel,
            iterator=pxtf.image.tile_iterator(ExampleTableModel.img, (128, 128)),
        ):
            pass

        class MissingIterator(TableModel, name='test_iter_view_3', base=ExampleTableModel):
            pass

        class ExtraneousIterator(
            TableModel,
            name='test_view_2',
            base=ExampleTableModel,
            iterator=pxtf.image.tile_iterator(ExampleTableModel.img, (256, 256)),
        ):
            pass

        # `diff_all()` reports every mismatch between a model and its existing table at once.
        with capture_console_output() as out:
            TableModel.diff_all(p(''))
        report = out.getvalue()

        # Kind mismatches: table-vs-view, view-vs-table, view-vs-snapshot.
        assert "kind mismatch (FATAL): `BadTableModel` specifies a table, but 'test_view' is a view" in report
        assert "kind mismatch (FATAL): `BadViewModel` specifies a view, but 'test_table' is a table" in report
        assert "kind mismatch (FATAL): `BadViewModel2` specifies a view, but 'test_snapshot' is a snapshot" in report

        # Iterator mismatches: a differing iterator, a missing one, and an extraneous one.
        assert 'tile_iterator(img, [128, 128])' in report  # IteratorMismatch: model's iterator
        assert 'model iterator   : None' in report  # MissingIterator: model has no iterator
        assert 'existing iterator: None' in report  # ExtraneousIterator: existing view has no iterator

        # Models that match their existing tables produce no differences.
        assert '`ExampleTableModel`' not in report
        assert '`GoodIterViewModel`' not in report

        # `create_all()` only creates; it refuses to run when any existing table differs from its model.
        with pxt_raises(excs.ErrorCode.SCHEMA_MISMATCH, match=r'Call `update_all\(\)` instead'):
            TableModel.create_all(p(''))

    def test_ambiguous_class_name(self, db_root: DatabaseRoot) -> None:
        """Models that share a Python class name in one scope each declare their own table.

        This module omits `from __future__ import annotations`, so on Python 3.14+ the class body is
        located by its code object; a repeated class name is the case that makes that lookup ambiguous.
        """
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class Dup(TableModel, name='dup_one'):
            a: pxt.Int
            b = a + 1

        first = Dup

        class Dup(TableModel, name='dup_two'):  # type: ignore[no-redef]
            c: pxt.String
            d = c.upper()

        for i in range(3):

            class Looped(TableModel, name=f'looped_{i}'):
                e: pxt.Int
                f = e + i

        TableModel.create_all(p(''))

        one = first.table
        assert one.columns() == ['a', 'b']
        one.insert([{'a': 1}])
        assert one.collect()['b'] == [2]

        two = Dup.table
        assert two.columns() == ['c', 'd']
        two.insert([{'c': 'x'}])
        assert two.collect()['d'] == ['X']

        for i in range(3):
            looped = pxt.get_table(p(f'looped_{i}'))
            assert looped.columns() == ['e', 'f']
            looped.insert([{'e': 10 * i}])
            assert looped.collect()['f'] == [11 * i]

    def test_model_without_source(self, db_root: DatabaseRoot) -> None:
        """A schema declared where no Python source is retrievable still creates its table."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()
        src = 'class Exec(TableModel, name="from_exec"):\n a: pxt.Int\n b = a + 1\n c: pxt.String\n'
        exec(compile(src, '<no-source>', 'exec'), {'TableModel': TableModel, 'pxt': pxt})

        TableModel.create_all(p(''))

        tbl = pxt.get_table(p('from_exec'))
        assert tbl.columns() == ['a', 'b', 'c']
        tbl.insert([{'a': 1, 'c': 'x'}])
        assert tbl.collect()['b'] == [2]

    @pytest.mark.db_roots('local', reason='a local filesystem destination is rejected for a hosted table')
    def test_config_var_destination(
        self, db_root: DatabaseRoot, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A column destination is resolved when a file is written, not when the column is declared.

        A pxt.ConfigVar destination follows whatever the target binds it to, and a default destination the
        instance configures belongs to no column's schema.
        """
        p = db_root.make_catalog_path
        media_dir = tmp_path / 'media'
        media_dir.mkdir()
        other_dir = tmp_path / 'other'
        other_dir.mkdir()
        default_dir = tmp_path / 'default'
        default_dir.mkdir()
        config_file = tmp_path / 'config.toml'

        def write_config(media_dest: str) -> None:
            config_file.write_text(
                f'[pixeltable]\nfile_cache_size_g = 10\noutput_media_dest = "{default_dir.as_posix()}"\n'
                f'[pixeltable.database.vars]\nmedia_dest = "{media_dest}"\n'
            )

        write_config(media_dir.as_posix())

        MEDIA_DEST = pxt.ConfigVar('media_dest', pxt.URI)
        MISSING = pxt.ConfigVar('no_such_var', pxt.URI)

        # this test's config file needs to be the only source of a media destination, so drop any the environment sets
        monkeypatch.delenv('PIXELTABLE_OUTPUT_MEDIA_DEST', raising=False)
        monkeypatch.delenv('PIXELTABLE_INPUT_MEDIA_DEST', raising=False)
        original_config = os.environ.get('PIXELTABLE_CONFIG')
        os.environ['PIXELTABLE_CONFIG'] = str(config_file)
        # not Config.init(): output_media_dest is read when the Env is created
        reload_env()
        try:
            TableModel = pxt.model_base()

            class Docs(TableModel, name='docs'):
                img: pxt.Image | None
                thumbnail = pxt.Column(value=img.rotate(90), destination=MEDIA_DEST)
                fixed = pxt.Column(value=img.rotate(180), destination=str(other_dir))
                plain = img.rotate(270)

            TableModel.create_all(p(''))

            # metadata reports the variable, not the location it happens to point at
            md = pxt.get_table(p('docs')).get_metadata()
            assert md['columns']['thumbnail']['destination'] == '$media_dest'
            assert md['columns']['fixed']['destination'] == str(other_dir)
            # output_media_dest is configuration, so a column that declares no destination reports none
            assert md['columns']['plain']['destination'] is None

            # reading the table back from stored metadata reconstitutes the reference, and files still land
            # where it is bound
            reload_catalog()
            tbl = pxt.get_table(p('docs'))
            assert tbl.get_metadata()['columns']['thumbnail']['destination'] == '$media_dest'
            tbl.insert(img=get_image_files()[0])
            row = tbl.select(bound=tbl.thumbnail.fileurl, unbound=tbl.plain.fileurl).collect()[0]
            assert media_dir.as_uri() in row['bound']
            assert default_dir.as_uri() in row['unbound']

            # neither rebinding the variable nor the configured default is a schema change
            write_config(other_dir.as_posix())
            Config.init(reinit=True)
            reload_catalog()
            diffs = TableModel.get_model_diff(p(''))
            assert [d.resolution for d in diffs.values()] == ['up_to_date']

            # a name the target has no binding for reports itself
            with pxt_raises(excs.ErrorCode.MISSING_REQUIRED, match=r"'no_such_var' is not set"):
                MISSING.value()

            # the declared type validates the binding: a value that is not a storage address is rejected
            write_config('s4://typo/bucket')
            Config.init(reinit=True)
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='media_dest'):
                MEDIA_DEST.value()

            # an expression is evaluated per row, so a config var cannot appear in one
            with pxt_raises(excs.ErrorCode.UNSUPPORTED_OPERATION, match='ConfigVars cannot be used in an expression'):

                class Bad(TableModel, name='bad'):
                    title: pxt.String | None
                    tagged = tag(title, MEDIA_DEST)
        finally:
            if original_config is None:
                os.environ.pop('PIXELTABLE_CONFIG', None)
            else:
                os.environ['PIXELTABLE_CONFIG'] = original_config
            reload_env()
            reload_catalog()

    def test_model_case_insensitive_columns(self, db_root: DatabaseRoot) -> None:
        """A model's column names fold, while the Python spellings it declared keep resolving."""
        p = db_root.make_catalog_path
        TableModel = pxt.model_base()

        class M(TableModel, name='M'):
            MyCol: pxt.Int
            doubled = MyCol * 2

        TableModel.create_all(p(''))

        # the stored column and the table itself are folded
        assert M.table.columns() == ['mycol', 'doubled']

        # and after binding, both spellings are synonyms
        assert M.MyCol is M.mycol
        # But only the original and the folded casing resolve at the class level
        with pytest.raises(AttributeError, match="has no attribute 'MYCOL'"):
            _ = M.MYCOL

        M.insert([{'MYCOL': 3}])
        assert M.collect()['Doubled'] == [6]

        # Two declarations that Python allows, but that collide in Pixeltable
        CollisionModel = pxt.model_base()

        class TableWithCollision(CollisionModel, name='dup_annotations'):
            Foo: pxt.Int
            foo: pxt.Int

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r"'Foo', 'foo' were specified"):
            CollisionModel.create_all(p(''))
        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match=r"'Foo', 'foo' were specified"):
            CollisionModel.get_model_diff(p(''))

    def test_model_case_insensitive_declarations(self) -> None:
        """Table and index names in a model declaration fold, so two that differ only in case collide."""
        TableModel = pxt.model_base()

        class First(TableModel, name='Foo'):
            id: pxt.Int

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match='previously used by `First`'):

            class Second(TableModel, name='foo'):
                id2: pxt.Int

        with pxt_raises(excs.ErrorCode.INVALID_SCHEMA, match='index names must be unique'):

            class M(TableModel, name='m'):
                a: pxt.String
                b: pxt.String
                __indexes__ = [
                    EmbeddingIndex(a, embedding=dummy_embedding.using(n=512), name='Idx'),
                    EmbeddingIndex(b, embedding=dummy_embedding.using(n=512), name='idx'),
                ]

    def test_update_all_altered_computed_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """`update_all()` replaces a computed column's value expression without recomputing its stored values."""
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            extra: pxt.Int
            doubled = id * 2 + extra
            u = Column(value=id * 3, stored=False)

        if is_data_versioned:

            class ExampleView(TableModel, name='test_view', base=ExampleTable):
                vc1 = ExampleTable.doubled + 1

        TableModel.create_all(root)
        t = pxt.get_table(p('test_table'))
        t.insert([{'id': 1, 'extra': 0}, {'id': 2, 'extra': 0}])
        assert t.select(t.doubled).order_by(t.id).collect()['doubled'] == [2, 4]

        # test_table.doubled expression changes, but with the same dependencies
        AlteredModel = pxt.model_base()

        class AlteredTable(AlteredModel, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            extra: pxt.Int
            doubled = id * 100 + extra
            u = Column(value=id * 3, stored=False)

        if is_data_versioned:

            class AlteredView(AlteredModel, name='test_view', base=AlteredTable):
                vc1 = AlteredTable.doubled + 1

        diffs = AlteredModel.get_model_diff(root)
        assert diffs['test_table'].resolution == 'update_additive'
        (op,) = diffs['test_table'].ops
        assert (op.target, op.op, op.severity, op.name) == ('column', 'alter', 'additive', 'doubled')
        assert 'existing values will not be recomputed' in '\n'.join(format_diff('test_table', diffs['test_table']))

        # applies without allow_destructive, since no stored value is overwritten
        AlteredModel.update_all(root)
        t = pxt.get_table(p('test_table'))
        assert all(d.resolution == 'up_to_date' for d in AlteredModel.get_model_diff(root).values())

        # update_all does not recompute
        assert t.select(t.doubled).order_by(t.id).collect()['doubled'] == [2, 4]

        t.recompute_columns('doubled')
        assert t.select(t.doubled).order_by(t.id).collect()['doubled'] == [100, 200]
        if is_data_versioned:
            v = pxt.get_table(p('test_view'))
            assert v.select(v.vc1).order_by(v.id).collect()['vc1'] == [101, 201]

        # one change set that
        # 1. adds bonus = id * 1000
        # 2. alters doubled and unstored u to depend on bonus
        # 3. adds s = u + 1, which has to be populated from u's new expression
        WidenedModel = pxt.model_base()

        class WidenedTable(WidenedModel, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            extra: pxt.Int
            bonus = id * 1000
            doubled = id * 100 + extra + bonus
            u = Column(value=bonus * 7, stored=False)
            s = u + 1  # type: ignore[operator]

        if is_data_versioned:

            class WidenedView(WidenedModel, name='test_view', base=WidenedTable):
                vc1 = WidenedTable.doubled + 1

        diff = WidenedModel.get_model_diff(root)['test_table']
        assert diff.resolution == 'update_additive'
        assert {(op.op, op.name) for op in diff.ops} == {
            ('alter', 'doubled'),
            ('add', 'bonus'),
            ('alter', 'u'),
            ('add', 's'),
        }

        WidenedModel.update_all(root)
        t = pxt.get_table(p('test_table'))
        assert all(d.resolution == 'up_to_date' for d in WidenedModel.get_model_diff(root).values())
        # s must be populated using u's new expression, and after bonus
        assert t.select(t.u, t.s).order_by(t.id).collect()[0] == {'u': 7000, 's': 7001}
        t.recompute_columns('doubled')
        assert t.select(t.doubled).order_by(t.id).collect()['doubled'] == [1100, 2200]

        # one change set that
        # 1. alters doubled to no longer depend on extra and bonus
        # 2. drops extra and bonus
        # 3. drops u and s
        NarrowedModel = pxt.model_base()

        class NarrowedTable(NarrowedModel, name='test_table', _is_data_versioned=is_data_versioned):
            id: pxt.Int
            doubled = id * 100

        if is_data_versioned:

            class NarrowedView(NarrowedModel, name='test_view', base=NarrowedTable):
                vc1 = NarrowedTable.doubled + 1

        diff = NarrowedModel.get_model_diff(root)['test_table']
        assert diff.resolution == 'update_destructive'
        assert {(op.target, op.op, op.name) for op in diff.ops} == {
            ('column', 'alter', 'doubled'),
            ('column', 'drop', 'bonus'),
            ('column', 'drop', 'extra'),
            ('column', 'drop', 's'),
            ('column', 'drop', 'u'),
        }

        NarrowedModel.update_all(root, allow_destructive=True)
        t = pxt.get_table(p('test_table'))
        assert t.columns() == ['id', 'doubled']
        assert all(d.resolution == 'up_to_date' for d in NarrowedModel.get_model_diff(root).values())
        t.recompute_columns('doubled')
        assert t.select(t.doubled).order_by(t.id).collect()['doubled'] == [100, 200]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_update_all_altered_query_udf_body(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """`update_all()` alters a computed column whose query UDF keeps its name and arguments but changes its body."""
        p = db_root.make_catalog_path
        QueryModel = pxt.model_base()

        class Docs(QueryModel, name='docs', _is_data_versioned=is_data_versioned):
            doc_id: pxt.Int
            title: pxt.String

        @pxt.query
        def titles_after(cutoff: int) -> pxt.Query:
            return Docs.where(Docs.doc_id > cutoff).order_by(Docs.doc_id).select(Docs.title)  # type: ignore[arg-type]

        class Probe(QueryModel, name='probe', _is_data_versioned=is_data_versioned):
            cutoff: pxt.Int
            matches = titles_after(cutoff)

        query_root = p('query_udf')
        pxt.create_dir(query_root, parents=True)
        QueryModel.create_all(query_root)
        pxt.get_table(f'{query_root}/docs').insert([{'doc_id': 1, 'title': 'alpha'}, {'doc_id': 5, 'title': 'beta'}])
        probe = pxt.get_table(f'{query_root}/probe')
        probe.insert([{'cutoff': 0}])
        assert probe.select(probe.matches).collect()['matches'] == [['alpha', 'beta']]

        reload_catalog()
        AlteredQueryModel = pxt.model_base()

        class AlteredDocs(AlteredQueryModel, name='docs', _is_data_versioned=is_data_versioned):
            doc_id: pxt.Int
            title: pxt.String

        # redefine the query
        @pxt.query  # type: ignore[no-redef]
        def titles_after(cutoff: int) -> pxt.Query:
            return AlteredDocs.where(AlteredDocs.doc_id < cutoff).select(AlteredDocs.title)  # type: ignore[arg-type]

        # Updated model. The only difference is matches' underlying query
        class AlteredProbe(AlteredQueryModel, name='probe', _is_data_versioned=is_data_versioned):
            cutoff: pxt.Int
            matches = titles_after(cutoff)

        diff = AlteredQueryModel.get_model_diff(query_root)['probe']
        assert diff.resolution == 'update_additive'
        assert [(op.op, op.name) for op in diff.ops] == [('alter', 'matches')]

        AlteredQueryModel.update_all(query_root)
        assert AlteredQueryModel.get_model_diff(query_root)['probe'].resolution == 'up_to_date'
        probe = pxt.get_table(f'{query_root}/probe')
        probe.recompute_columns('matches')
        assert probe.select(probe.matches).collect()['matches'] == [[]]

    def test_update_all_altered_column_unsupported(self, db_root: DatabaseRoot) -> None:
        """Unsupported column changes"""
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table'):
            id: pxt.Int
            other: pxt.Int
            derived = id * 2
            derived2 = id > 0

        class UnrelatedTable(TableModel, name='unrelated_table'):
            v: pxt.Int

        TableModel.create_all(root)
        pxt.get_table(p('test_table')).insert([{'id': 1, 'other': 5}])

        # derived changes from id * 2 to id / 2, which is a different column type
        NewTypeModel = pxt.model_base()

        class NewTypeTable(NewTypeModel, name='test_table'):
            id: pxt.Int
            other: pxt.Int
            derived = id / 2
            derived2 = id > 0

        diff = NewTypeModel.get_model_diff(root)['test_table']
        assert diff.resolution == 'unsupported'
        assert sorted(diff.ops[0].model.keys()) == ['type', 'value']

        # derived2 is altered to reference a cell metadata property
        CellMdModel = pxt.model_base()

        class CellMdTable(CellMdModel, name='test_table'):
            id: pxt.Int
            other: pxt.Int
            derived = id * 2
            derived2 = derived.errortype != None  # type: ignore[attr-defined]

        with pxt_raises(excs.ErrorCode.UNSUPPORTED_OPERATION, match=re.escape("'errortype' property"), guide='tables'):
            CellMdModel.update_all(root)

        # the same prohibited reference in a newly added column
        AddCellMdModel = pxt.model_base()

        class AddCellMdTable(AddCellMdModel, name='test_table'):
            id: pxt.Int
            other: pxt.Int
            derived = id * 2
            derived2 = id > 0
            derived3 = derived.errortype != None  # type: ignore[attr-defined]

        with pxt_raises(excs.ErrorCode.UNSUPPORTED_OPERATION, match=re.escape("'errortype' property"), guide='tables'):
            AddCellMdModel.update_all(root)

        # referencing a column of a snapshot, which pins it to a version the live table has moved past
        snap = pxt.create_snapshot(p('test_snap'), pxt.get_table(p('test_table')))
        SnapshotModel = pxt.model_base()

        class SnapshotTable(SnapshotModel, name='test_table'):
            id: pxt.Int
            other: pxt.Int
            derived = snap.id * 3
            derived2 = id > 0

        with pxt_raises(excs.ErrorCode.UNSUPPORTED_OPERATION, match='snapshot, which it cannot reference'):
            SnapshotModel.update_all(root)

        # derived changes to be referencing a column from outside of the table's ancestry
        OutOfScopeModel = pxt.model_base()

        class OutOfScopeTable(OutOfScopeModel, name='test_table'):
            id: pxt.Int
            other: pxt.Int
            derived = UnrelatedTable.v + 1
            derived2 = id > 0

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape("a column of a table that 'test_table' cannot reference."),
        ):
            OutOfScopeModel.update_all(root)

        # none of the rejected attempts changed the catalog
        t = pxt.get_table(p('test_table'))
        assert t.select(t.derived, t.derived2).collect()[0] == {'derived': 2, 'derived2': True}
        assert all(d.resolution == 'up_to_date' for d in TableModel.get_model_diff(root).values())

    def test_update_all_narrowed_udf_return_type(
        self, db_root: DatabaseRoot, is_data_versioned: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`update_all()` rejects a value expression that is nullable only because it references a computed column
        created before its UDF's return type became non-nullable."""
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class OriginalTable(TableModel, name='test_table', _is_data_versioned=is_data_versioned):
            s: pxt.String
            n: pxt.Int
            stripped = strip_or_none(s)
            size = n + 1

        TableModel.create_all(root)
        t = pxt.get_table(p('test_table'))
        t.insert([{'s': ' abc ', 'n': 1}])

        # the return type of strip_or_none() changes to str
        assert isinstance(strip_non_nullable, func.CallableFunction)
        monkeypatch.setattr(
            sys.modules[__name__],
            'strip_or_none',
            func.CallableFunction(
                strip_non_nullable.signatures, strip_non_nullable.py_fns, f'{__name__}.strip_or_none'
            ),
        )

        AlteredModel = pxt.model_base()

        class AlteredTable(AlteredModel, name='test_table', _is_data_versioned=is_data_versioned):
            s: pxt.String
            n: pxt.Int
            stripped = strip_or_none(s)
            size = stripped.len()

        with pxt_raises(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            match=re.escape(
                "Column 'size': the new value expression has type `Int | None`, but the column has type `Int`."
            ),
            guide='tables',
        ):
            AlteredModel.update_all(root)
        assert list(t.select(t.stripped, t.size).collect()) == [{'stripped': 'abc', 'size': 2}]

        # the suggested fix: a column under another name replaces the old one
        RenamedModel = pxt.model_base()

        class RenamedTable(RenamedModel, name='test_table', _is_data_versioned=is_data_versioned):
            s: pxt.String
            n: pxt.Int
            stripped = strip_or_none(s)
            stripped_size = stripped.len()

        RenamedModel.update_all(root, allow_destructive=True)
        t = pxt.get_table(p('test_table'))
        assert list(t.select(t.stripped, t.stripped_size).collect()) == [{'stripped': 'abc', 'stripped_size': 3}]
        assert 'size' not in t.columns()

    def test_update_all_widened_column(self, db_root: DatabaseRoot) -> None:
        """`update_all()` makes a data column nullable in place."""
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class Notes(TableModel, name='notes'):
            id = Column(type=pxt.Int, primary_key=True)
            note: pxt.String
            label: pxt.String
            extra: pxt.String
            meta: pxt.Json
            shout = pxtf.string.upper(label)
            kind = meta.kind

        TableModel.create_all(root)
        t = pxt.get_table(p('notes'))
        t.insert([{'id': 1, 'note': 'a', 'label': 'x', 'extra': 'e', 'meta': {'kind': 'k1'}}])

        WidenedModel = pxt.model_base()

        class WidenedNotes(WidenedModel, name='notes'):
            id = Column(type=pxt.Int, primary_key=True)
            note: pxt.String | None
            label: pxt.String
            extra: pxt.String
            meta: pxt.Json | None
            shout = pxtf.string.upper(label)
            kind = meta.kind
            loud = pxtf.string.upper(note)

        diff = WidenedModel.get_model_diff(root)['notes']
        assert diff.resolution == 'update_additive'
        assert {(op.op, op.name, op.severity) for op in diff.ops} == {
            ('alter', 'note', 'additive'),
            ('alter', 'meta', 'additive'),
            ('add', 'loud', 'additive'),
        }
        assert "'note': String -> String | None" in '\n'.join(format_diff('notes', diff))
        WidenedModel.update_all(root)
        assert all(d.resolution == 'up_to_date' for d in WidenedModel.get_model_diff(root).values())
        t = pxt.get_table(p('notes'))
        assert_type_eq(t.note.col_type, pxt.String | None)
        assert_type_eq(t.loud.col_type, pxt.String | None)
        t.insert(
            [
                {'id': 2, 'note': None, 'label': 'y', 'extra': 'f', 'meta': {'kind': 'k2'}},
                {'id': 3, 'note': 'c', 'label': 'z', 'extra': 'g', 'meta': None},
            ]
        )
        res = t.order_by(t.id).select(t.loud, t.kind).collect()
        assert res['loud'] == ['A', None, 'C']
        # kind existed before meta became nullable, and is still computed for new rows
        assert res['kind'] == ['k1', 'k2', None]

        # a non-nullable column of the table depends on label: unsupported, and the diff lists that column
        BlockedModel = pxt.model_base()

        class BlockedNotes(BlockedModel, name='notes'):
            id = Column(type=pxt.Int, primary_key=True)
            note: pxt.String | None
            label: pxt.String | None
            extra: pxt.String
            meta: pxt.Json | None
            shout = pxtf.string.upper(label)
            kind = meta.kind
            loud = pxtf.string.upper(note)

        diff = BlockedModel.get_model_diff(root)['notes']
        assert diff.resolution == 'unsupported'
        (label_op,) = [op for op in diff.ops if op.name == 'label']
        assert (
            label_op.description
            == "column 'label' cannot become nullable: non-nullable columns depend on it: notes.shout"
        )

        # a non-nullable column of a view outside the models depends on extra: unsupported, and the update changes
        # nothing
        v = pxt.create_view(p('notes_view'), t)
        v.add_computed_column(extra_len=pxtf.string.len(v.extra))

        ViewBlockedModel = pxt.model_base()

        class ViewBlockedNotes(ViewBlockedModel, name='notes'):
            id = Column(type=pxt.Int, primary_key=True)
            note: pxt.String | None
            label: pxt.String
            extra: pxt.String | None
            meta: pxt.Json | None
            shout = pxtf.string.upper(label)
            kind = meta.kind
            loud = pxtf.string.upper(note)

        diff = ViewBlockedModel.get_model_diff(root)['notes']
        assert diff.resolution == 'unsupported'
        (extra_op,) = [op for op in diff.ops if op.name == 'extra']
        assert extra_op.description == (
            "column 'extra' cannot become nullable: non-nullable columns depend on it: notes_view.extra_len"
        )
        with pxt_raises(excs.ErrorCode.SCHEMA_MISMATCH, match='cannot be updated', guide='tables'):
            ViewBlockedModel.update_all(root)
        assert_type_eq(pxt.get_table(p('notes')).extra.col_type, pxt.String)

    def test_update_all_refused_column_changes(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """`update_all()` refuses to add a primary key or a non-nullable column, to drop the primary key, or to change
        the type of a computed column, and leaves the table unchanged."""
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class Orders(TableModel, name='orders', _is_data_versioned=is_data_versioned):
            id = Column(type=pxt.Int, primary_key=True)
            qty: pxt.Int
            doubled = qty * 2

        TableModel.create_all(root)
        pxt.get_table(p('orders')).insert([{'id': 1, 'qty': 1}])

        KeyModel = pxt.model_base()

        class KeyOrders(KeyModel, name='orders', _is_data_versioned=is_data_versioned):
            id = Column(type=pxt.Int, primary_key=True)
            qty: pxt.Int
            doubled = qty * 2
            sku = Column(type=pxt.String, primary_key=True)

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Cannot add primary key column 'sku' after table creation",
            guide='tables',
        ):
            KeyModel.update_all(root)

        RequiredModel = pxt.model_base()

        class RequiredOrders(RequiredModel, name='orders', _is_data_versioned=is_data_versioned):
            id = Column(type=pxt.Int, primary_key=True)
            qty: pxt.Int
            doubled = qty * 2
            note: pxt.String

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Cannot add non-nullable column 'note' to table 'orders' with existing rows",
            guide='tables',
        ):
            RequiredModel.update_all(root)

        UnkeyedModel = pxt.model_base()

        class UnkeyedOrders(UnkeyedModel, name='orders', _is_data_versioned=is_data_versioned):
            qty: pxt.Int
            doubled = qty * 2

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Cannot drop primary key column 'id'"):
            UnkeyedModel.update_all(root, allow_destructive=True)

        # the diff, not the table, refuses a new type for a computed column
        RetypedModel = pxt.model_base()

        class RetypedOrders(RetypedModel, name='orders', _is_data_versioned=is_data_versioned):
            id = Column(type=pxt.Int, primary_key=True)
            qty: pxt.Int
            doubled = qty * 2.5

        assert RetypedModel.get_model_diff(root)['orders'].resolution == 'unsupported'
        with pxt_raises(
            pxt.ErrorCode.SCHEMA_MISMATCH, match="'doubled' type: model='Float', existing='Int'", guide='tables'
        ):
            RetypedModel.update_all(root)

        assert TableModel.get_model_diff(root)['orders'].resolution == 'up_to_date'
        rows = pxt.get_table(p('orders')).collect()
        assert len(rows) == 1 and rows[0] == {'id': 1, 'qty': 1, 'doubled': 2}

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_update_all_aggregate_query_column(self, db_root: DatabaseRoot) -> None:
        """A column of one model that aggregates over another model's rows, via an ungrouped `@pxt.query`."""
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class Orders(TableModel, name='orders'):
            order_id = Column(type=pxt.Int, primary_key=True)
            customer: pxt.String
            amount: pxt.Float

        @pxt.query
        def customer_total(customer: str) -> pxt.Query:
            return Orders.where(Orders.customer == customer).select(pxtf.sum(Orders.amount))  # type: ignore[arg-type]

        class Customers(TableModel, name='customers'):
            customer = Column(type=pxt.String, primary_key=True)
            total = customer_total(customer)

        TableModel.create_all(root)
        orders = pxt.get_table(p('orders'))
        customers = pxt.get_table(p('customers'))
        orders.insert(
            [{'order_id': 1, 'customer': 'a', 'amount': 2.5}, {'order_id': 2, 'customer': 'a', 'amount': 1.0}]
        )
        customers.insert([{'customer': 'a'}, {'customer': 'b'}])
        assert_type_eq(customers.total.col_type, pxt.Float | None)
        assert customers.order_by(customers.customer).select(customers.total).collect()['total'] == [3.5, None]

    def test_eval_udf_model_query(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class Notes(TableModel, name='notes'):
            id = Column(type=pxt.Int, primary_key=True)
            label: pxt.String

        @pxt.query
        def labels_after(id: int) -> pxt.Query:
            return Notes.where(Notes.id > id).order_by(Notes.id).select(Notes.label)  # type: ignore[arg-type, operator]

        with pxt_raises(
            pxt.ErrorCode.NOT_BOUND,
            match=r'eval_udf\(\) of labels_after\(\): `Notes` is not bound to a table',
            guide='tables',
        ):
            pxt.eval_udf(labels_after, 0)

        first_two = Notes.where(Notes.id <= 2)  # type: ignore[arg-type, operator]
        TableModel.create_all(root)
        pxt.get_table(p('notes')).insert([{'id': 1, 'label': 'a'}, {'id': 2, 'label': 'b'}, {'id': 3, 'label': 'c'}])
        assert pxt.eval_udf(labels_after, 1) == ['b', 'c']

        # a query built before the model was bound runs over the model's table
        assert sorted(row['label'] for row in first_two.collect()) == ['a', 'b']

    def test_update_all_altered_columns_reversed_dependency(
        self, db_root: DatabaseRoot, is_data_versioned: bool
    ) -> None:
        p = db_root.make_catalog_path
        root = p('')

        TableModel = pxt.model_base()

        class ExampleTable(TableModel, name='test_table', _is_data_versioned=is_data_versioned):
            x: pxt.Int
            c1 = x * 2
            c2 = c1 + 1
            c3 = x * 3

        TableModel.create_all(root)
        pxt.get_table(p('test_table')).insert([{'x': 1}])

        # one change set that
        # 1. alters c2 from c1 + 1 to x * 5
        # 2. alters c1 from x * 2 to c2 + 1
        # (2) without (1) would create a cycle, but together they should work
        SwapModel = pxt.model_base()

        class SwapTable(SwapModel, name='test_table', _is_data_versioned=is_data_versioned):
            x: pxt.Int
            c2 = x * 5
            c1 = c2 + 1
            c3 = x * 3

        SwapModel.update_all(root)
        t = pxt.get_table(p('test_table'))
        assert all(d.resolution == 'up_to_date' for d in SwapModel.get_model_diff(root).values())
        # recomputing the head of the chain cascades to c1
        t.recompute_columns('c2')
        assert t.select(t.c1, t.c2, t.c3).collect()[0] == {'c1': 6, 'c2': 5, 'c3': 3}
