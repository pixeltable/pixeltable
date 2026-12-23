import datetime
import logging
import re
from typing import Any, Callable

import PIL
import pytest

import pixeltable as pxt
from pixeltable import functions as pxtf
from pixeltable.catalog import RowCountStats
from pixeltable.func import Batch
from pixeltable.types import ColumnSpec

from .test_iterator import simple_iterator
from .utils import (
    DatabaseRoot,
    ReloadTester,
    assert_resultset_eq,
    assert_table_metadata_eq,
    create_test_tbl,
    pxt_raises,
    reload_catalog,
    validate_update_status,
)

logger = logging.getLogger('pixeltable_test')

test_unstored_base_val: int = 0


@pxt.udf(batch_size=20)
def add_unstored_base_val(vals: Batch[int]) -> Batch[int]:
    results = []
    for val in vals:
        results.append(val + test_unstored_base_val)
    return results


tracked_calls: list[int] = []


@pxt.udf
def above_five(n: int) -> bool:
    """A view filter that can't run in SQL."""
    return n > 5


@pxt.udf
def is_below(x: int, limit: int) -> bool:
    """A view filter that can't run in SQL."""
    return x < limit


@pxt.udf
def tracked(x: int) -> int:
    """Records each invocation in tracked_calls, so a test can tell computation from carry-over."""
    tracked_calls.append(x)
    return x * 10


class TestView:
    """
    TODO:
    - test tree of views
    - test consecutive component views

    """

    def create_tbl(self, p: Callable[[str], str] = lambda name: name, is_data_versioned: bool = True) -> pxt.Table:
        """Create table with computed columns"""
        t = create_test_tbl(p('test_tbl'), is_data_versioned=is_data_versioned)
        t.add_computed_column(d1=t.c3 - 1)
        # add column that can be updated
        t.add_column(c10=pxt.Float | None)
        t.update({'c10': t.c3})
        # computed column that depends on two columns: exercise duplicate elimination during query construction
        t.add_computed_column(d2=t.c3 - t.c10)
        return t

    def test_errors(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = self.create_tbl(p)
        v = pxt.create_view(p('test_view'), t)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Cannot insert into a view\.', guide='views'):
            _ = v.insert([{'bad_col': 1}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Cannot insert into a view\.', guide='views'):
            _ = v.insert(bad_col=1)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Cannot delete from a view\.', guide='views'):
            _ = v.delete()

        # base-query clauses that create_view() rejects
        u = pxt.create_table(p('joined_tbl'), {'c1': pxt.String | None})
        rejected_clauses = [
            (t.group_by(t.c2), 'group_by'),
            (v.group_by(t), 'group_by'),
            (t.distinct(), 'group_by'),
            (t.select(t.c2).distinct(), 'group_by'),
            (t.order_by(t.c2), 'order_by'),
            (t.limit(10), 'limit'),
            (t.limit(10, offset=5), 'limit'),
            (t.join(u, on=t.c1 == u.c1), 'join'),
        ]
        for query, clause in rejected_clauses:
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION, match=rf'`{clause}` cannot be used in a view definition\.'
            ):
                _ = pxt.create_view(p('bad_view'), query)

        # an aggregate makes a row's value depend on which other rows are present, wherever it appears
        for query in [t.select(total=pxtf.sum(t.c2)), t.select(pxtf.sum(t.c2)), t.where(pxtf.sum(t.c2) > 0)]:
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'aggregates over the base table'):
                _ = pxt.create_view(p('bad_view'), query)

        # a non-snapshot view requires repeatable sampling: fractional and unstratified
        for query in [
            t.sample(n=10),
            t.sample(fraction=0.5, stratify_by=t.c2),
            t.sample(n_per_stratum=2, stratify_by=t.c2),
        ]:
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=r'A view that is not a snapshot can only be defined by fractional, unstratified sampling\.',
            ):
                _ = pxt.create_view(p('bad_view'), query)
        # a snapshot is not maintained, so it admits sampling that a view cannot reproduce
        _ = pxt.create_view(p('sampled_snapshot'), t.sample(n=10), is_snapshot=True)

    def test_list_views(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path

        def loc(path: str) -> str:
            """Localized version of p(path), without the pxt://org:db/ prefix"""
            return pxt.catalog.Path.localize(p(path))

        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None})
        # a hierarchy that both branches and nests: a subtree that gets traversed more than once shows up
        # as a repeated path
        v1 = pxt.create_view(p('v1'), t)
        _ = pxt.create_view(p('v2'), t)
        v1a = pxt.create_view(p('v1a'), v1)
        v1b = pxt.create_view(p('v1b'), v1)
        _ = pxt.create_view(p('v1a_i'), v1a)

        assert sorted(t.list_views(recursive=False)) == [loc(path) for path in ('v1', 'v2')]
        all_views = t.list_views()
        assert sorted(all_views) == [loc(path) for path in ('v1', 'v1a', 'v1a_i', 'v1b', 'v2')]
        # every view is listed exactly once, at every level of the hierarchy
        assert len(all_views) == len(set(all_views))

        assert sorted(v1.list_views(recursive=False)) == [loc(path) for path in ('v1a', 'v1b')]
        assert sorted(v1.list_views()) == [loc(path) for path in ('v1a', 'v1a_i', 'v1b')]
        assert v1a.list_views() == [loc('v1a_i')]
        assert v1b.list_views() == []

    @pytest.mark.parametrize('do_reload_catalog', [False, True])
    def test_basic(self, do_reload_catalog: bool, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path

        def loc(path: str) -> str:
            """Localized version of p(path), without the pxt://org:db/ prefix"""
            return pxt.catalog.Path.localize(p(path))

        t = self.create_tbl(p, is_data_versioned)

        # create view with filter and computed columns
        schema: dict[str, Any] = {'v1': t.c3 * 2.0, 'v2': t.c6.f5}
        v = pxt.create_view(p('test_view'), t.where(t.c2 < 10), additional_columns=schema)
        assert t.list_views() == [loc('test_view')]
        # TODO: test repr more thoroughly
        _ = repr(v)
        assert_resultset_eq(
            v.select(v.v1).order_by(v.c2).collect(), t.select(t.c3 * 2.0).where(t.c2 < 10).order_by(t.c2).collect()
        )
        # view-only query; returns the same result
        assert_resultset_eq(
            v.select(v.v1).order_by(v.v1).collect(), t.select(t.c3 * 2.0).where(t.c2 < 10).order_by(t.c2).collect()
        )
        # computed columns that don't reference the base table
        v.add_computed_column(v3=v.v1 * 2.0)
        v.add_computed_column(v4=v.v2[0])

        def check_view(t: pxt.Table, v: pxt.Table) -> None:
            assert v.get_metadata()['base'] == t.get_metadata()['path']
            assert v.count() == t.where(t.c2 < 10).count()
            assert_resultset_eq(
                v.select(v.v1).order_by(v.c2).collect(), t.select(t.c3 * 2.0).where(t.c2 < 10).order_by(t.c2).collect()
            )
            assert_resultset_eq(
                v.select(v.v3).order_by(v.c2).collect(), t.select(t.c3 * 4.0).where(t.c2 < 10).order_by(t.c2).collect()
            )
            assert_resultset_eq(
                v.select(v.v4).order_by(v.c2).collect(), t.select(t.c6.f5[0]).where(t.c2 < 10).order_by(t.c2).collect()
            )

        check_view(t, v)

        # check view md after reload
        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('test_tbl'))
        v = pxt.get_table(p('test_view'))
        check_view(t, v)

        _ = v.select(v.v1).order_by(v.c2)
        _ = t.select(t.c3 * 2.0).where(t.c2 < 10).order_by(t.c2)

        # insert data: new rows with unique c2 values (none match view filter c2 < 10)
        rows = list(t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c10).where(t.c2 < 20).collect())
        for row in rows:
            row['c2'] += 100
        status = t.insert(rows)
        assert status.num_rows == 20
        assert t.count() == 120
        check_view(t, v)

        # update data: cascade to view
        status = t.update({'c4': True, 'c3': t.c3 + 1.0, 'c10': t.c10 - 1.0}, where=t.c2 < 5)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(updated_rows=5),
            expected_cascade_row_counts=RowCountStats(updated_rows=5),
        )
        assert t.count() == 120
        check_view(t, v)

        # base table delete is reflected in view
        status = t.delete(where=t.c2 < 5)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(deleted_rows=5),
            expected_cascade_row_counts=RowCountStats(deleted_rows=5),
        )
        assert t.count() == 115
        check_view(t, v)

        # check alternate view creation syntax (via a Query)
        v2 = pxt.create_view(p('test_view_alt'), t.where(t.c2 < 10), additional_columns=schema)
        validate_update_status(v2.add_computed_column(v3=v2.v1 * 2.0), expected_rows=5)
        validate_update_status(v2.add_computed_column(v4=v2.v2[0]), expected_rows=5)
        check_view(t, v2)

        # test delete view
        pxt.drop_table(p('test_view'))
        reload_catalog(do_reload_catalog)

        with pxt_raises(pxt.ErrorCode.PATH_NOT_FOUND, match='does not exist'):
            _ = pxt.get_table(p('test_view'))

        # make sure the base table doesn't see the dropped view anymore
        t = pxt.get_table(p('test_tbl'))
        rows2 = list(
            t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c10)
            .where((t.c2 >= 80) & (t.c2 < 100))
            .collect()
        )
        for row in rows2:
            row['c2'] += 200
        status = t.insert(rows2)
        assert status.num_rows == 20  # 20 in the base table, 0 match test_view_alt (c2 < 10)

        # the remaining view still receives updates and deletes
        v2 = pxt.get_table(p('test_view_alt'))
        check_view(t, v2)
        status = t.update({'c3': t.c3 + 1.0, 'c6': {'f5': [7, 8]}}, where=t.c2 < 8)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(updated_rows=3),
            expected_cascade_row_counts=RowCountStats(updated_rows=3),
        )
        check_view(t, v2)
        status = t.delete(where=t.c2 == 9)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(deleted_rows=1),
            expected_cascade_row_counts=RowCountStats(deleted_rows=1),
        )
        check_view(t, v2)

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match="Invalid spec for column 'v1'"):
            _ = pxt.create_view(p('lambda_view'), t, additional_columns={'v1': lambda c3: c3 * 2.0})  # type: ignore[dict-item]

    def test_create_if_exists(
        self, db_root: DatabaseRoot, reload_tester: ReloadTester, is_data_versioned: bool
    ) -> None:
        """Test if_exists parameter of create_view API"""
        p = db_root.make_catalog_path
        t = self.create_tbl(p, is_data_versioned=is_data_versioned)
        v = pxt.create_view(p('test_view'), t)
        id_before = v._id

        def check_base_write(v: pxt.Table) -> None:
            """A base write succeeds after a view was replaced, and the new view sees it."""
            t.update({'c10': t.c10 + 1})
            assert v.select(v.c10).order_by(v.c2).collect()['c10'] == t.select(t.c10).order_by(t.c2).collect()['c10']

        # invalid if_exists value is rejected
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=r"if_exists must be one of: \['error', 'ignore', 'replace', 'replace_force'\]",
        ):
            _ = pxt.create_view(p('test_view'), t, if_exists='invalid')  # type: ignore[arg-type]

        # scenario 1: a view exists at the path already
        with pxt_raises(
            pxt.ErrorCode.PATH_ALREADY_EXISTS, match=r"is an existing view\. Pass `if_exists='ignore'`", guide='tables'
        ):
            pxt.create_view(p('test_view'), t)
        # if_exists='ignore' should return the existing view
        v2 = pxt.create_view(p('test_view'), t, if_exists='ignore')
        assert v2 == v
        assert v2._id == id_before
        # if_exists='replace' should drop the existing view and create a new one
        v2 = pxt.create_view(p('test_view'), t, if_exists='replace')
        assert v2 != v
        assert v2._id != id_before
        id_before = v2._id
        check_base_write(v2)

        # scenario 2: a view exists at the path, but has dependency
        _v_on_v = pxt.create_view(p('test_view_on_view'), v2)
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing view'):
            pxt.create_view(p('test_view'), t)
        # if_exists='ignore' should return the existing view
        v3 = pxt.create_view(p('test_view'), t, if_exists='ignore')
        assert v3 == v2
        assert v3._id == id_before
        assert p('test_view_on_view') in pxt.list_tables(p(''))
        # if_exists='replace' cannot drop a view with a dependent view.
        # it should raise an error and recommend using 'replace_force'
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match=r"the following depend on it: '.*test_view_on_view'"):
            v3 = pxt.create_view(p('test_view'), t, if_exists='replace')
        assert p('test_view_on_view') in pxt.list_tables(p(''))
        # past a handful of dependents the message lists the first few in sorted order and counts the rest;
        # 'test_view_on_view' sorts last, so it is the one summarized
        for i in range(5):
            pxt.create_view(p(f'test_view_dep{i}'), v2)
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match=r"dep4' and 1 more"):
            pxt.create_view(p('test_view'), t, if_exists='replace')
        # if_exists='replace_force' should drop the existing view and
        # its dependent views and create a new one
        v3 = pxt.create_view(p('test_view'), t, if_exists='replace_force')
        assert v3 != v2
        assert v3._id != id_before
        assert p('test_view_on_view') not in pxt.list_tables(p(''))
        check_base_write(v3)

        # scenario 3: path exists but is not a view
        _ = pxt.create_table(p('not_view'), {'c1': pxt.String | None})
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing table'):
            pxt.create_view(p('not_view'), t)
        # if_exists='ignore' should fail because existing object is not a view
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='already exists'):
            _ = pxt.create_view(p('not_view'), t, if_exists='ignore')
        assert p('not_view') in pxt.list_tables(p(''))
        # if_exists='replace' and 'replace_force' should drop the existing table and create a view
        for if_exists in ('replace', 'replace_force'):
            _ = pxt.create_view(p('not_view'), t, if_exists=if_exists)
            assert p('not_view') in pxt.list_tables(p(''))
            # setup for next iteration: drop view and recreate table
            pxt.drop_table(p('not_view'))
            _ = pxt.create_table(p('not_view'), {'c1': pxt.String | None})

        # scenario 4: view exists but with a different base table
        pxt.drop_table(p('not_view'))
        other_base = pxt.create_table(p('other_base'), {'c1': pxt.String | None})
        _ = pxt.create_view(p('view_with_base'), t)
        with pxt_raises(
            pxt.ErrorCode.PATH_ALREADY_EXISTS,
            match=r"is an existing view\. It has a different base table; pass `if_exists='replace'`",
            guide='tables',
        ):
            _ = pxt.create_view(p('view_with_base'), other_base)
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='already exists'):
            _ = pxt.create_view(p('view_with_base'), other_base, if_exists='ignore')

        # sanity check persistence
        _ = reload_tester.run_query(t.select().order_by(t.c2))
        _ = reload_tester.run_query(v3.select().order_by(v3.c2))
        reload_tester.run_reload_test()

    def test_add_column_to_view(
        self, test_tbl: pxt.Table, db_root: DatabaseRoot, reload_tester: ReloadTester, is_data_versioned: bool
    ) -> None:
        """Test add_column* methods for views"""
        p = db_root.make_catalog_path
        t = test_tbl
        t_c1_val0 = t.order_by(t.c1).collect()[0]['c1']

        # adding column with same name as a base table column at
        # the time of creating a view will raise an error now.
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match=r"Column 'c1' already exists in the base table"):
            pxt.create_view(p('test_view'), t, additional_columns={'c1': pxt.Int | None})

        # create a view and add a column with default value
        v = pxt.create_view(p('test_view'), t, additional_columns={'v1': pxt.Int | None})
        v.add_computed_column(vcol='xxx')
        assert 'vcol' in v.columns()
        assert v.order_by(v.c1).collect()[0]['vcol'] == 'xxx'

        # add column with same name as an existing column.
        # the result will depend on the if_exists parameter.
        # test with the existing column specific to the view, or a base table column.
        self._test_add_column_if_exists(v, t, 'vcol', 'xxx', is_base_column=False)
        _ = reload_tester.run_query(v.select().order_by(v.c1))
        reload_tester.run_reload_test()

        self._test_add_column_if_exists(v, t, 'c1', t_c1_val0, is_base_column=True)
        _ = reload_tester.run_query(v.select().order_by(v.c1))
        reload_tester.run_reload_test()

    def _test_add_column_if_exists(
        self, v: pxt.Table, t: pxt.Table, col_name: str, orig_val: str, is_base_column: bool
    ) -> None:
        """Test if_exists parameter of the add column methods for views"""
        non_existing_col1 = 'non_existing1_' + col_name
        non_existing_col2 = 'non_existing2_' + col_name
        non_existing_col3 = 'non_existing3_' + col_name
        non_existing_col4 = 'non_existing4_' + col_name
        non_existing_col5 = 'non_existing5_' + col_name

        # invalid if_exists value is rejected
        expected_err = "if_exists must be one of: ['error', 'ignore', 'replace', 'replace_force']"
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape(expected_err)):
            v.add_column(**{col_name: pxt.Int | None}, if_exists='invalid')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape(expected_err)):
            v.add_computed_column(**{col_name: t.c2 + t.c3}, if_exists='invalid')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape(expected_err)):
            v.add_columns({col_name: pxt.Int | None, non_existing_col1: pxt.String | None}, if_exists='invalid')  # type: ignore[arg-type]
        assert col_name in v.columns()
        assert v.order_by(v.c1).collect()[0][col_name] == orig_val

        # by default, raises an error if the column already exists
        expected_err = f'Duplicate column name: {col_name}'
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match=expected_err):
            v.add_column(**{col_name: pxt.Int | None})
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match=expected_err):
            v.add_computed_column(**{col_name: t.c2 + t.c3})
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match=expected_err):
            v.add_columns({col_name: pxt.Int | None, non_existing_col2: pxt.String | None})
        assert col_name in v.columns()
        assert v.order_by(v.c1).collect()[0][col_name] == orig_val
        assert non_existing_col2 not in v.columns()

        # if_exists='ignore' will not add the column if it already exists
        v.add_column(**{col_name: pxt.Int | None}, if_exists='ignore')
        assert col_name in v.columns()
        assert v.order_by(v.c1).collect()[0][col_name] == orig_val
        v.add_computed_column(**{col_name: t.c2 + t.c3}, if_exists='ignore')
        assert col_name in v.columns()
        assert v.order_by(v.c1).collect()[0][col_name] == orig_val
        v.add_columns({col_name: pxt.Int | None, non_existing_col2: pxt.String | None}, if_exists='ignore')
        assert col_name in v.columns()
        assert v.order_by(v.c1).collect()[0][col_name] == orig_val
        assert non_existing_col2 in v.columns()

        # if_exists='replace' will replace the column if it already exists.
        # for a column specific to view. For a base table column, it will raise an error.
        if is_base_column:
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
                v.add_column(**{col_name: pxt.String | None}, if_exists='replace')
            error_msg = str(exc_info.value).lower()
            assert 'is a base table column' in error_msg and 'cannot replace' in error_msg
            assert col_name in v.columns()
            assert v.order_by(v.c1).collect()[0][col_name] == orig_val
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
                v.add_computed_column(**{col_name: t.c2 + t.c3}, if_exists='replace')
            error_msg = str(exc_info.value).lower()
            assert 'is a base table column' in error_msg and 'cannot replace' in error_msg
            assert col_name in v.columns()
            assert v.order_by(v.c1).collect()[0][col_name] == orig_val
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
                v.add_columns({col_name: pxt.String | None, non_existing_col3: pxt.String | None}, if_exists='replace')
            error_msg = str(exc_info.value).lower()
            assert 'is a base table column' in error_msg and 'cannot replace' in error_msg
            assert col_name in v.columns()
            assert v.order_by(v.c1).collect()[0][col_name] == orig_val
            assert non_existing_col3 not in v.columns()
        else:
            v.add_columns({col_name: pxt.Int | None, non_existing_col4: pxt.String | None}, if_exists='replace')
            assert col_name in v.columns()
            assert v.order_by(v.c1).collect()[0][col_name] is None
            assert non_existing_col4 in v.columns()
            v.add_computed_column(**{col_name: 'aaa'}, if_exists='replace')
            assert col_name in v.columns()
            assert v.order_by(v.c1).collect()[0][col_name] == 'aaa'
            v.add_computed_column(**{col_name: t.c2 + t.c3}, if_exists='replace')
            assert col_name in v.columns()
            row0 = v.order_by(v.c1).collect()[0]
            assert row0[col_name] == row0['c2'] + row0['c3']

            # if_exists='replace' will raise an error and not replace if the column has a dependency.
            col_ref = getattr(v, col_name)
            v.add_computed_column(**{non_existing_col5: col_ref + 12.3})
            assert v.order_by(v.c1).collect()[0][non_existing_col5] == row0[col_name] + 12.3
            expected_err = (
                f'Column {col_name!r} already exists and the following columns depend on it: {non_existing_col5}'
            )
            with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match=expected_err):
                v.add_computed_column(**{col_name: 'bbb'}, if_exists='replace')

    def test_case_insensitive_view_columns(self, test_tbl: pxt.Table, db_root: DatabaseRoot) -> None:
        """A view's own column names fold, and shadowing of a base column is decided on the folded name."""
        p = db_root.make_catalog_path
        t = test_tbl

        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match=r"Column 'c1' already exists in the base table"):
            pxt.create_view(p('v1'), t, additional_columns={'C1': pxt.Int | None})

        v = pxt.create_view(p('V1'), t, additional_columns={'MyCol': pxt.Int | None})
        assert 'mycol' in v.columns()
        v.add_computed_column(Derived=v.C1 + '!')
        assert 'derived' in v.columns()

        # a view column that shadows a base column is rejected in any casing
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match='Duplicate column name: c1'):
            v.add_column(C1=pxt.Int | None)

        row = v.order_by(v.C1).select(v.C1, v.DERIVED).collect()[0]
        assert row['derived'] == row['c1'] + '!'

    def test_parallel_views(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Two views over the same base table, with non-overlapping filters"""
        p = db_root.make_catalog_path
        t = self.create_tbl(p, is_data_versioned)

        # create view with filter and computed columns
        v1 = pxt.create_view(p('v1'), t.where(t.c2 < 10), additional_columns={'v1': t.c3 * 2})
        # create another view with a non-overlapping filter and computed columns
        v2 = pxt.create_view(p('v2'), t.where((t.c2 < 20) & (t.c2 >= 10)), additional_columns={'v1': t.c3 * 3})

        # sanity checks
        v1_query = v1.select(v1.v1).order_by(v1.c2)
        v2_query = v2.select(v2.v1).order_by(v2.c2)
        b1_query = t.select(t.c3 * 2).where(t.c2 < 10).order_by(t.c2)
        b2_query = t.select(t.c3 * 3).where((t.c2 >= 10) & (t.c2 < 20)).order_by(t.c2)
        assert_resultset_eq(v1_query.collect(), b1_query.collect())
        assert_resultset_eq(v2_query.collect(), b2_query.collect())

        # insert data: new rows with unique c2 values (none match either view filter)
        rows = list(t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c10).where(t.c2 < 20).collect())
        for row in rows:
            row['c2'] += 100
        status = t.insert(rows)
        assert status.num_rows == 20
        assert t.count() == 120
        assert v1.count() == 10
        assert v2.count() == 10
        assert_resultset_eq(v1_query.collect(), b1_query.collect())
        assert_resultset_eq(v2_query.collect(), b2_query.collect())

        # update data: cascade to views
        status = t.update({'c4': True, 'c3': t.c3 + 1, 'c10': t.c10 - 1.0}, where=(t.c2 >= 5) & (t.c2 < 15))
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(updated_rows=10),
            expected_cascade_row_counts=RowCountStats(updated_rows=10),
        )
        assert t.count() == 120
        assert v1.count() == 10
        assert v2.count() == 10
        assert_resultset_eq(v1_query.collect(), b1_query.collect())
        assert_resultset_eq(v2_query.collect(), b2_query.collect())

        # base table delete is reflected in view
        status = t.delete(where=(t.c2 >= 5) & (t.c2 < 15))
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(deleted_rows=10),
            expected_cascade_row_counts=RowCountStats(deleted_rows=10),
        )
        assert t.count() == 110
        assert v1.count() == 5
        assert v2.count() == 5
        assert_resultset_eq(v1_query.collect(), b1_query.collect())
        assert_resultset_eq(v2_query.collect(), b2_query.collect())

    def test_chained_views(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Two views, the second one is a view over the first one"""
        p = db_root.make_catalog_path
        t = self.create_tbl(p, is_data_versioned)

        def version(tbl: pxt.Table) -> int:
            v = tbl.get_metadata()['version']
            assert v is not None
            return v

        def check_versions(expected_increments: tuple[int, int, int]) -> None:
            # the version of an operational table doesn't change with its data
            if is_data_versioned:
                actual = (version(t), version(v1), version(v2))
                expected = tuple(v + inc for v, inc in zip(prev_versions, expected_increments))
                assert actual == expected, (actual, expected)

        # create view with filter and computed columns
        v1 = pxt.create_view(p('v1'), t.where(t.c2 < 10), additional_columns={'col1': t.c3 * 2})
        # create a view on top of v1
        v2_schema = {
            'col2': t.c3 * 3,  # only base
            'col3': v1.col1 / 2,  # only v1
            'col4': t.c10 + v1.col1,  # both base and v1
        }
        v2 = pxt.create_view(p('v2'), v1.where(t.c2 < 5), additional_columns=v2_schema)

        def check_views() -> None:
            assert_resultset_eq(
                v1.select(v1.col1).order_by(v1.c2).collect(),
                t.select(t.c3 * 2).where(t.c2 < 10).order_by(t.c2).collect(),
            )
            assert_resultset_eq(
                v2.select(v2.col1).order_by(v2.c2).collect(),
                v1.select(v1.col1).where(v1.c2 < 5).order_by(v1.c2).collect(),
            )
            assert_resultset_eq(
                v2.select(v2.col2).order_by(v2.c2).collect(),
                t.select(t.c3 * 3).where(t.c2 < 5).order_by(t.c2).collect(),
            )
            assert_resultset_eq(
                v2.select(v2.col3).order_by(v2.c2).collect(),
                v1.select(v1.col1 / 2).where(v1.c2 < 5).order_by(v2.c2).collect(),
            )
            assert_resultset_eq(
                v2.select(v2.col4).order_by(v2.c2).collect(),
                v1.select(v1.c10 + v1.col1).where(v1.c2 < 5).order_by(v1.c2).collect(),
            )
            # t.select(t.c10 * 2).where(t.c2 < 5).order_by(t.c2).collect())

        check_views()

        # insert data: new rows with unique c2 values (none match either view filter)
        prev_versions = (version(t), version(v1), version(v2))
        rows = list(t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c10).where(t.c2 < 20).collect())
        for row in rows:
            row['c2'] += 100
        status = t.insert(rows)
        assert status.num_rows == 20
        assert t.count() == 120
        assert v1.count() == 10
        assert v2.count() == 5
        check_versions((1, 1, 1))
        check_views()

        # update data: cascade to both views
        prev_versions = (version(t), version(v1), version(v2))
        status = t.update({'c4': True, 'c3': t.c3 + 1}, where=t.c2 < 15)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(updated_rows=15),
            expected_cascade_row_counts=RowCountStats(updated_rows=15),
        )
        assert t.count() == 120
        check_versions((1, 1, 1))
        check_views()

        # update data: cascade only to v2
        prev_versions = (version(t), version(v1), version(v2))
        status = t.update({'c10': t.c10 - 1.0}, where=t.c2 < 15)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(updated_rows=15),
            expected_cascade_row_counts=RowCountStats(updated_rows=5),
        )
        assert t.count() == 120
        # v1 did not get updated
        check_versions((1, 0, 1))
        check_views()

        # base table delete is reflected in both views
        prev_versions = (version(t), version(v1), version(v2))
        status = t.delete(where=t.c2 == 0)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(deleted_rows=1),
            expected_cascade_row_counts=RowCountStats(deleted_rows=2),
        )
        assert t.count() == 119
        assert v1.count() == 9
        assert v2.count() == 4
        check_versions((1, 1, 1))
        check_views()

        # base table delete is reflected only in v1
        prev_versions = (version(t), version(v1), version(v2))
        status = t.delete(where=t.c2 == 5)
        validate_update_status(
            status,
            expected_row_counts=RowCountStats(deleted_rows=1),
            expected_cascade_row_counts=RowCountStats(deleted_rows=1),
        )
        assert t.count() == 118
        assert v1.count() == 8
        assert v2.count() == 4
        # v2 was not updated
        check_versions((1, 1, 0))
        check_views()

    def test_unstored_columns_non_image(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = self.create_tbl(p)
        print(t)

        t_res = t.select(t.c1, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c8, t.d1, t.c10, t.d2).head(5)
        print(t_res)

        add_schema1: dict[str, ColumnSpec] = {
            'uc1': {'value': t.c1, 'stored': False},
            'uc1n': {'value': t.c1n, 'stored': False},
            'uc2': {'value': t.c2, 'stored': False},
            'uc3': {'value': t.c3, 'stored': False},
            'uc4': {'value': t.c4, 'stored': False},
            'uc5': {'value': t.c5, 'stored': False},
            'uc6': {'value': t.c6, 'stored': False},
            'uc7': {'value': t.c7, 'stored': False},
            'uc8': {'value': t.c8, 'stored': False},
            'ud1': {'value': t.d1, 'stored': False},
            'uc10': {'value': t.c10, 'stored': False},
            'ud2': {'value': t.d2, 'stored': False},
        }

        v1 = pxt.create_view(p('v1'), t, additional_columns=add_schema1)
        v1_res = v1.select(
            v1.uc1, v1.uc2, v1.uc3, v1.uc4, v1.uc5, v1.uc6, v1.uc7, v1.uc8, v1.ud1, v1.uc10, v1.ud2
        ).head(5)
        print(v1_res)

        assert_resultset_eq(v1_res, t_res, compare_col_names=False)

        add_schema2: dict[str, ColumnSpec] = {
            'vc1': {'value': v1.uc1, 'stored': False},
            'vc1n': {'value': v1.uc1n, 'stored': False},
            'vc2': {'value': v1.uc2, 'stored': False},
            'vc3': {'value': v1.uc3, 'stored': False},
            'vc4': {'value': v1.uc4, 'stored': False},
            'vc5': {'value': v1.uc5, 'stored': False},
            'vc6': {'value': v1.uc6, 'stored': False},
            'vc7': {'value': v1.uc7, 'stored': False},
            'vc8': {'value': v1.uc8, 'stored': False},
            'vd1': {'value': v1.ud1, 'stored': False},
            'vc10': {'value': v1.uc10, 'stored': False},
            'vd2': {'value': v1.ud2, 'stored': False},
        }

        v2 = pxt.create_view(p('v2'), v1, additional_columns=add_schema2)
        v2_res = v2.select(
            v2.vc1, v2.vc2, v2.vc3, v2.vc4, v2.vc5, v2.vc6, v2.vc7, v2.vc8, v2.vd1, v2.vc10, v2.vd2
        ).head(5)
        print(v2_res)
        assert_resultset_eq(v2_res, t_res, compare_col_names=False)

        # the next test scenario uses in-process state, which doesn't work for TableProxy
        # TODO: test this differently
        if p('').startswith('pxt:'):
            return

        add_schema3: dict[str, ColumnSpec] = {
            'wc2a': {'value': add_unstored_base_val(v2.vc2), 'stored': True},
            'wc2b': {'value': add_unstored_base_val(v2.vc2), 'stored': False},
        }

        global test_unstored_base_val  # noqa: PLW0603
        test_unstored_base_val = 1000
        v3 = pxt.create_view(p('v3'), v2, additional_columns=add_schema3)

        test_unstored_base_val = 2000
        v3_res = v3.select(v3.wc2a, v3.wc2b).head(5)
        print(v3_res)
        for row in v3_res:
            assert row['wc2a'] + 1000 == row['wc2b']

    def test_unstored_columns(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Test chained views with unstored columns"""
        p = db_root.make_catalog_path
        # create table with image column and two updateable int columns
        schema: dict[str, Any] = {'img': pxt.Image | None, 'int1': pxt.Int | None, 'int2': pxt.Int | None}
        t = pxt.create_table(p('test_tbl'), schema, _is_data_versioned=is_data_versioned)
        # populate table with images of a defined size
        width, height = 100, 100
        rows = [
            {'img': PIL.Image.new('RGB', (width, height), color=(0, 0, 0)).tobytes('jpeg', 'RGB'), 'int1': i, 'int2': i}
            for i in range(100)
        ]
        t.insert(rows)

        # view with unstored column that depends on int1 and a manually updated column (int4)
        v1_schema: dict[str, Any] = {
            'img2': {'value': t.img.crop([t.int1, t.int1, width, height]), 'stored': False},
            'int3': t.int1 * 2,
            'int4': pxt.Int | None,  # TODO: add default
        }
        logger.debug('******************* CREATE V1')
        v1 = pxt.create_view(p('v1'), t, additional_columns=v1_schema)
        v1.update({'int4': 1})
        _ = v1.select(v1.img2.width, v1.img2.height).collect()

        # view with stored column that depends on t and view1
        v2_schema: dict[str, ColumnSpec] = {
            'img3': {
                # use the actual width and height of the image (not 100, which will pad the image)
                'value': v1.img2.crop([t.int1 + t.int2, v1.int3 + v1.int4, v1.img2.width, v1.img2.height]),
                'stored': True,
            }
        }
        logger.debug('******************* CREATE V2')
        v2 = pxt.create_view(p('v2'), v1.where(v1.int1 < 10), additional_columns=v2_schema)

        def check_views() -> None:
            assert_resultset_eq(
                v1.select(v1.img2.width, v1.img2.height).order_by(v1.int1).collect(),
                t.select(t.img.width - t.int1, t.img.height - t.int1).order_by(t.int1).collect(),
            )
            assert_resultset_eq(
                v2.select(v2.img3.width, v2.img3.height).order_by(v2.int1).collect(),
                v1.select(v1.img2.width - v1.int1 - v1.int2, v1.img2.height - v1.int3 - v1.int4)
                .where(v1.int1 < 10)
                .order_by(v1.int1)
                .collect(),
            )

        check_views()

        logger.debug('******************* INSERT')
        t.insert(rows, on_error='ignore')
        v1.update({'int4': 1}, where=v1.int4 == None)
        logger.debug('******************* POST INSERT')
        check_views()

        # update int1:
        # - cascades to v1 and v2
        # - removes a row from v2 (only 9 rows in t now qualify)
        logger.debug('******************* UPDATE INT1')
        t.update({'int1': t.int1 + 1})
        logger.debug('******************* POST UPDATE INT1')
        check_views()

        # update int2:
        # - cascades only to v2
        # - but requires join against v1 to access int4
        # TODO: but requires join against v1 to access int3 and int4
        logger.debug('******************* UPDATE INT2')
        t.update({'int2': t.int2 + 1})
        logger.debug('******************* POST UPDATE INT2')
        check_views()

    def test_selected_cols(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = self.create_tbl(p)

        # Note that v1.c3 overrides t.c3, but both are accessible
        schema: dict[str, Any] = {'v1': {'value': t.c2, 'stored': True}}
        v1 = pxt.create_view(
            p('test_view1'), t.select(t.c2, t.c2 + 99, foo=t.c2, bar=t.c2 + 27, c3=t.c3 * 2), additional_columns=schema
        )
        res = v1.select().limit(5).collect()
        assert res._col_names == ['c2', 'col_1', 'foo', 'bar', 'c3', 'v1']

        v1.add_computed_column(bar2=t.c3, stored=False)
        res = reload_tester.run_query(v1.select().order_by(v1.c2).limit(5))
        assert res._col_names == ['c2', 'col_1', 'foo', 'bar', 'c3', 'v1', 'bar2']

        res2a = v1.select(t.c2, t.c3 * 2).order_by(t.c2)
        res2b = v1.select(v1.c2, v1.c3).order_by(v1.c2)
        assert_resultset_eq(res2a.collect(), res2b.collect())

        res1 = reload_tester.run_query(v1.select(t.c2 == v1.c2, t.c3 * 2 == v1.c3))
        assert all(all(row) for row in res1)

        with pytest.raises(AttributeError, match='Unknown column: c1'):
            _ = v1.select(v1.c1).head(5)

        res = reload_tester.run_query(v1.select(t.c4).order_by(v1.c2).limit(5))
        assert res._col_names == ['c4']

        v2 = pxt.create_view(p('test_view2'), v1.select(v1.foo, c2=v1.c2, foo2=t.c2))
        res = reload_tester.run_query(v2.select().order_by(v2.c2).limit(5))
        assert res._col_names == ['foo', 'c2', 'foo2']

        v3 = pxt.create_view(p('test_view3'), v2.where(v2.c2 % 2 == 0))
        res = reload_tester.run_query(v3.select(v3.foo2).order_by(v2.c2).limit(5))
        assert res._col_names == ['foo2']

        # Test a snapshot over views with selected columns
        snap = pxt.create_snapshot(p('test_snap'), v3)
        reload_tester.run_query(snap.order_by(v2.c2).limit(5))

        res = reload_tester.run_query(v1.select().order_by(v1.c2).limit(5))
        assert res._col_names == ['c2', 'col_1', 'foo', 'bar', 'c3', 'v1', 'bar2']

        reload_tester.run_reload_test()

        # Rerun after reload
        res2a = v1.select(t.c2, t.c3 * 2).order_by(t.c2)
        res2b = v1.select(v1.c2, v1.c3).order_by(v1.c2)
        assert_resultset_eq(res2a.collect(), res2b.collect())

        with pytest.raises(AttributeError, match='Unknown column: c1'):
            _ = v1.select(v1.c1).head(5)

    def test_query_base_col(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        # A view's own column and an inherited base column can share the same internal column id (each table
        # numbers its columns from 0). Selecting both through the view must keep them distinct rather than
        # collapsing them into a single result column.
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('base_t'), {'c0': pxt.Int | None, 'c1': pxt.Int | None}, _is_data_versioned=is_data_versioned
        )
        t.insert([{'c0': i, 'c1': i * 10} for i in range(5)])
        v = pxt.create_view(p('v'), t, additional_columns={'v0': t.c0 + 100})

        res = v.select(v.v0, v.c0).order_by(v.c0).collect()
        assert list(res.schema.keys()) == ['v0', 'c0']
        assert all(row['v0'] == row['c0'] + 100 for row in res)

    @pytest.mark.parametrize('do_reload_catalog', [False, True])
    def test_computed_cols(self, do_reload_catalog: bool, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = self.create_tbl(p, is_data_versioned)

        # create view with computed columns
        schema: dict[str, Any] = {'v1': t.c3 * 2.0, 'v2': t.c6.f5}
        v = pxt.create_view(p('test_view'), t, additional_columns=schema)
        assert_resultset_eq(v.select(v.v1).order_by(v.c2).collect(), t.select(t.c3 * 2.0).order_by(t.c2).collect())
        # computed columns that don't reference the base table
        v.add_computed_column(v3=v.v1 * 2.0)
        v.add_computed_column(v4=v.v2[0])

        # use view md after reload
        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('test_tbl'))
        v = pxt.get_table(p('test_view'))

        # insert data: new rows with unique c2 values
        rows = list(t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c10).collect())
        for row in rows:
            row['c2'] += 100
        t.insert(rows)
        assert t.count() == 200
        assert_resultset_eq(v.select(v.v1).order_by(v.c2).collect(), t.select(t.c3 * 2.0).order_by(t.c2).collect())

        # update data: cascade to view
        t.update({'c4': True, 'c3': t.c3 + 1.0, 'c10': t.c10 - 1.0}, where=t.c2 < 5)
        assert t.count() == 200
        assert_resultset_eq(v.select(v.v1).order_by(v.c2).collect(), t.select(t.c3 * 2.0).order_by(t.c2).collect())

        # base table delete is reflected in view
        t.delete(where=t.c2 < 5)
        assert t.count() == 195
        assert_resultset_eq(v.select(v.v1).order_by(v.c2).collect(), t.select(t.c3 * 2.0).order_by(t.c2).collect())

    @pytest.mark.parametrize('do_reload_catalog', [False, True])
    def test_filter(self, do_reload_catalog: bool, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = create_test_tbl(p('test_tbl'), is_data_versioned=is_data_versioned)

        # create view with filter
        v = pxt.create_view(p('test_view'), t.where(t.c2 < 10))
        assert_resultset_eq(v.order_by(v.c2).collect(), t.where(t.c2 < 10).order_by(t.c2).collect())

        # use view md after reload
        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('test_tbl'))
        v = pxt.get_table(p('test_view'))

        # insert data: new rows with unique c2 values (none match view filter c2 < 10)
        rows = list(t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7).where(t.c2 < 20).collect())
        for row in rows:
            row['c2'] += 100
        t.insert(rows)
        assert t.count() == 120
        assert_resultset_eq(v.order_by(v.c2).collect(), t.where(t.c2 < 10).order_by(t.c2).collect())

        # update data
        t.update({'c4': True, 'c3': t.c3 + 1.0}, where=t.c2 < 5)
        assert t.count() == 120
        assert_resultset_eq(v.order_by(v.c2).collect(), t.where(t.c2 < 10).order_by(t.c2).collect())

        # base table delete is reflected in view
        t.delete(where=t.c2 < 5)
        assert t.count() == 115
        assert_resultset_eq(v.order_by(v.c2).collect(), t.where(t.c2 < 10).order_by(t.c2).collect())

        # create view with filter containing datetime
        _ = pxt.create_view(p('test_view_2'), t.where(t.c5 < datetime.datetime.now()))

    @pytest.mark.parametrize('do_reload_catalog', [False, True])
    def test_view_of_snapshot(self, do_reload_catalog: bool, db_root: DatabaseRoot) -> None:
        """Test view over a snapshot"""
        p = db_root.make_catalog_path
        t = self.create_tbl(p)
        snap = pxt.create_snapshot(p('test_snap'), t)

        # create view with filter and computed columns
        schema: dict[str, Any] = {'v1': snap.c3 * 2.0, 'v2': snap.c6.f5}
        v = pxt.create_view(p('test_view'), snap.where(snap.c2 < 10), additional_columns=schema)

        def check_view(s: pxt.Table, v: pxt.Table) -> None:
            assert v.count() == s.where(s.c2 < 10).count()
            assert_resultset_eq(
                v.select(v.v1).order_by(v.c2).collect(), s.select(s.c3 * 2.0).where(s.c2 < 10).order_by(s.c2).collect()
            )
            assert_resultset_eq(
                v.select(v.v2).order_by(v.c2).collect(), s.select(s.c6.f5).where(s.c2 < 10).order_by(s.c2).collect()
            )

        check_view(snap, v)
        # computed columns that don't reference the base table
        v.add_computed_column(v3=v.v1 * 2.0)
        v.add_computed_column(v4=v.v2[0])
        assert v.count() == t.where(t.c2 < 10).count()

        # use view md after reload
        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('test_tbl'))
        snap = pxt.get_table(p('test_snap'))
        v = pxt.get_table(p('test_view'))

        # insert data: no changes to view
        rows = list(t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c10).where(t.c2 < 20).collect())
        for row in rows:
            row['c2'] += 100
        t.insert(rows)
        assert t.count() == 120
        check_view(snap, v)

        # update data: no changes to view
        t.update({'c4': True, 'c3': t.c3 + 1.0, 'c10': t.c10 - 1.0}, where=t.c2 < 5)
        assert t.count() == 120
        check_view(snap, v)

        # base table delete: no change to view
        t.delete(where=t.c2 < 5)
        assert t.count() == 115
        check_view(snap, v)

    @pytest.mark.parametrize('do_reload_catalog', [False, True])
    def test_snapshots(self, do_reload_catalog: bool, db_root: DatabaseRoot) -> None:
        """Test snapshot of a view of a snapshot"""
        p = db_root.make_catalog_path
        t = self.create_tbl(p)
        s = pxt.create_snapshot(p('test_snap'), t)
        assert s.select(s.c2).order_by(s.c2).collect()['c2'] == t.select(t.c2).order_by(t.c2).collect()['c2']

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            v = pxt.create_view(p('test_view'), s, additional_columns={'v1': t.c3 * 2.0})
        assert "Column 'v1': Value expression cannot be computed in the context of the base table 'test_tbl'" in str(
            exc_info.value
        )

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            v = pxt.create_view(p('test_view'), s.where(t.c2 < 10))
        assert "View filter cannot be computed in the context of the base table 'test_tbl'" in str(exc_info.value)

        # create view with filter and computed columns
        schema: dict[str, Any] = {'v1': s.c3 * 2.0, 'v2': s.c6.f5}
        v = pxt.create_view(p('test_view'), s.where(s.c2 < 10), additional_columns=schema)
        orig_view_cols = v.get_metadata()['columns'].keys()
        view_s = pxt.create_snapshot(p('test_view_snap'), v)
        assert set(view_s.get_metadata()['columns'].keys()) == set(orig_view_cols)

        def check(s1: pxt.Table, v: pxt.Table, s2: pxt.Table) -> None:
            assert s1.where(s1.c2 < 10).count() == v.count()
            assert v.count() == s2.count()
            assert_resultset_eq(
                s1.select(s1.c3 * 2.0, s1.c6.f5).where(s1.c2 < 10).order_by(s1.c2).collect(),
                v.select(v.v1, v.v2).order_by(v.c2).collect(),
            )
            assert_resultset_eq(
                v.select(v.c3, v.c6, v.v1, v.v2).order_by(v.c2).collect(),
                s2.select(s2.c3, s2.c6, s2.v1, s2.v2).order_by(s2.c2).collect(),
            )

        check(s, v, view_s)

        # add more columns
        v.add_computed_column(v3=v.v1 * 2.0)
        v.add_computed_column(v4=v.v2[0])
        check(s, v, view_s)
        assert set(view_s.get_metadata()['columns'].keys()) == set(orig_view_cols)

        # check md after reload
        reload_catalog(do_reload_catalog)
        t = pxt.get_table(p('test_tbl'))
        view_s = pxt.get_table(p('test_view_snap'))
        check(s, v, view_s)
        assert set(view_s.get_metadata()['columns'].keys()) == set(orig_view_cols)

        # insert data: no changes to snapshot
        rows = list(t.select(t.c1, t.c1n, t.c2, t.c3, t.c4, t.c5, t.c6, t.c7, t.c10).where(t.c2 < 20).collect())
        for row in rows:
            row['c2'] += 100
        t.insert(rows)
        assert t.count() == 120
        check(s, v, view_s)

        # update data: no changes to snapshot
        t.update({'c4': True, 'c3': t.c3 + 1.0, 'c10': t.c10 - 1.0}, where=t.c2 < 5)
        assert t.count() == 120
        check(s, v, view_s)

        # base table delete: no changes to snapshot
        t.delete(where=t.c2 < 5)
        assert t.count() == 115
        check(s, v, view_s)

    def test_table_time_travel(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pxt.create_dir(p('dir'))
        t = pxt.create_table(p('dir/test_tbl'), {'c1': pxt.Int | None})
        assert t.get_metadata()['version'] == 0
        t.insert(c1=1)
        t.insert(c1=2)
        t.add_column(c2=pxt.String | None)
        t.insert({'c1': i, 'c2': f'str{i}'} for i in range(3, 10))
        assert t.get_metadata()['version'] == 4
        t.drop_column('c1')
        t.rename_column('c2', 'balloon')
        t.insert({'balloon': f'str{i}'} for i in range(10, 20))
        assert t.get_metadata()['version'] == 7

        # Check metadata
        ver = [pxt.get_table(p(f'dir/test_tbl:{version}')) for version in range(0, 8)]
        for i in range(len(ver)):
            assert ver[i].get_metadata()['is_snapshot']
            vmd = ver[i].get_metadata()
            expected_schema: dict[str, tuple[str, int]]
            if i < 3:
                expected_schema = {'c1': ('Int | None', 0)}
                expected_schema_version = 0
            elif i < 5:
                expected_schema = {'c1': ('Int | None', 0), 'c2': ('String | None', 3)}
                expected_schema_version = 3
            elif i < 6:
                expected_schema = {'c2': ('String | None', 3)}
                expected_schema_version = 5
            else:
                expected_schema = {'balloon': ('String | None', 3)}
                expected_schema_version = 6
            assert_table_metadata_eq(
                {
                    'base': None,
                    'columns': {
                        name: {
                            'computed_with': None,
                            'defined_in': 'test_tbl',
                            'is_computed': False,
                            'is_iterator_col': False,
                            'is_primary_key': False,
                            'is_stored': True,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': None,
                            'depends_on': None,
                            'name': name,
                            'type_': type_,
                            'version_added': version_added,
                            'custom_metadata': None,
                            'comment': None,
                        }
                        for name, (type_, version_added) in expected_schema.items()
                    },
                    'comment': None,
                    'indexes': {},
                    'is_snapshot': True,
                    'is_view': True,
                    'is_data_versioned': True,
                    'has_default_idxs': False,
                    'kind': 'snapshot',
                    'media_validation': 'on_write',
                    'name': f'test_tbl:{i}',
                    'path': p(f'dir/test_tbl:{i}'),
                    'primary_key': None,
                    'view_filter': None,
                    'view_sample': None,
                    'iterator_call': None,
                    'schema_version': expected_schema_version,
                    'custom_metadata': None,
                    'version': i,
                },
                vmd,
            )

        res = [list(ver[i].head(100)) for i in range(len(ver))]
        assert res[0] == []
        assert res[1] == [{'c1': 1}]
        assert res[2] == [{'c1': 1}, {'c1': 2}]
        assert res[3] == [{'c1': 1, 'c2': None}, {'c1': 2, 'c2': None}]
        assert res[4] == res[3] + [{'c1': i, 'c2': f'str{i}'} for i in range(3, 10)]
        assert res[5] == [{'c2': r['c2']} for r in res[4]]
        assert res[6] == [{'balloon': r['c2']} for r in res[5]]
        assert res[7] == res[6] + [{'balloon': f'str{i}'} for i in range(10, 20)]

    def test_view_time_travel(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pxt.create_dir(p('dir'))
        t = pxt.create_table(p('dir/test_tbl'), {'c1': pxt.Int | None})
        assert t.get_metadata()['version'] == 0
        t.insert(c1=1)
        t.insert(c1=2)
        t.add_column(c2=pxt.String | None)
        t.insert({'c1': i, 'c2': f'str{i}'} for i in range(3, 10))
        assert t.get_metadata()['version'] == 4
        v = pxt.create_view(p('dir/test_view'), t.where(t.c1 % 2 == 0))
        assert v.get_metadata()['version'] == 0
        v.add_computed_column(c3=(v.c1 // 2))
        vv = pxt.create_view(p('dir/test_subview'), v.where(v.c1 % 3 == 0))
        assert vv.get_metadata()['version'] == 0
        v.add_column(c4=pxt.Int | None)
        assert v.get_metadata()['version'] == 2
        assert vv.get_metadata()['version'] == 0
        t.drop_column('c2')
        vv.add_column(c5=pxt.Float | None)
        assert vv.get_metadata()['version'] == 1
        t.rename_column('c1', 'balloon')
        t.insert({'balloon': i} for i in range(10, 20))
        assert v.get_metadata()['version'] == 3
        assert vv.get_metadata()['version'] == 2
        v.rename_column('c3', 'hamburger')
        v.update({'c4': v.hamburger + 91})
        assert t.get_metadata()['version'] == 7
        assert v.get_metadata()['version'] == 5
        assert vv.get_metadata()['version'] == 2
        vv.update({'c5': vv.c4 / 5.0})
        assert vv.get_metadata()['version'] == 3

        # Check view metadata
        ver = [pxt.get_table(p(f'dir/test_view:{version}')) for version in range(6)]
        for i in range(len(ver)):
            assert ver[i].get_metadata()['is_snapshot']
            vmd = ver[i].get_metadata()
            expected_schema: dict[str, tuple[str, int, str | None, list[tuple[str, str]] | None]]
            if i == 0:
                expected_schema = {'c1': ('Int | None', 0, None, None), 'c2': ('String | None', 3, None, None)}
                expected_schema_version = 0
                expected_base_version = 4
            elif i == 1:
                expected_schema = {
                    'c1': ('Int | None', 0, None, None),
                    'c2': ('String | None', 3, None, None),
                    'c3': ('Int | None', 1, 'c1 // 2', [('test_tbl', 'c1')]),
                }
                expected_schema_version = 1
                expected_base_version = 4
            elif i == 2:
                expected_schema = {
                    'c1': ('Int | None', 0, None, None),
                    'c2': ('String | None', 3, None, None),
                    'c3': ('Int | None', 1, 'c1 // 2', [('test_tbl', 'c1')]),
                    'c4': ('Int | None', 2, None, None),
                }
                expected_schema_version = 2
                expected_base_version = 4
            elif i == 3:
                expected_schema = {
                    'balloon': ('Int | None', 0, None, None),
                    'c3': ('Int | None', 1, 'balloon // 2', [('test_tbl', 'balloon')]),
                    'c4': ('Int | None', 2, None, None),
                }
                expected_schema_version = 2
                expected_base_version = 7
            else:
                expected_schema = {
                    'balloon': ('Int | None', 0, None, None),
                    'c4': ('Int | None', 2, None, None),
                    'hamburger': ('Int | None', 1, 'balloon // 2', [('test_tbl', 'balloon')]),
                }
                expected_schema_version = 4
                expected_base_version = 7

            assert_table_metadata_eq(
                {
                    'base': p(f'dir/test_tbl:{expected_base_version}'),
                    'columns': {
                        name: {
                            'computed_with': computed_with,
                            'defined_in': 'test_tbl' if name in ('c1', 'c2', 'balloon') else 'test_view',
                            'is_computed': computed_with is not None,
                            'is_iterator_col': False,
                            'is_primary_key': False,
                            'is_stored': True,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': True if computed_with is not None else None,
                            'depends_on': depends_on,
                            'name': name,
                            'type_': type_,
                            'version_added': version_added,
                            'custom_metadata': None,
                            'comment': None,
                        }
                        for name, (type_, version_added, computed_with, depends_on) in expected_schema.items()
                    },
                    'comment': None,
                    'indexes': {},
                    'is_snapshot': True,
                    'is_view': True,
                    'is_data_versioned': True,
                    'has_default_idxs': False,
                    'kind': 'snapshot',
                    'media_validation': 'on_write',
                    'name': f'test_view:{i}',
                    'path': p(f'dir/test_view:{i}'),
                    'primary_key': None,
                    'view_filter': 'balloon % 2 == 0',
                    'view_sample': None,
                    'iterator_call': None,
                    'schema_version': expected_schema_version,
                    'custom_metadata': None,
                    'version': i,
                },
                vmd,
            )

        # Check view data
        res = [list(ver[i].head(100)) for i in range(len(ver))]
        assert res[0] == [{'c1': 2, 'c2': None}] + [{'c1': i, 'c2': f'str{i}'} for i in range(4, 10, 2)]
        assert res[1] == [d | {'c3': d['c1'] // 2} for d in res[0]]
        assert res[2] == [d | {'c4': None} for d in res[1]]
        assert res[3] == [{'balloon': i, 'c3': i // 2, 'c4': None} for i in range(2, 20, 2)]
        assert res[4] == [{'balloon': i, 'hamburger': i // 2, 'c4': None} for i in range(2, 20, 2)]
        assert res[5] == [{'balloon': i, 'hamburger': i // 2, 'c4': i // 2 + 91} for i in range(2, 20, 2)]

        # Check subview metadata
        ver = [pxt.get_table(p(f'dir/test_subview:{version}')) for version in range(4)]
        for i in range(len(ver)):
            assert ver[i].get_metadata()['is_snapshot']
            vmd = ver[i].get_metadata()
            if i == 0:
                expected_schema = {
                    'c1': ('Int | None', 0, None, None),
                    'c2': ('String | None', 3, None, None),
                    'c3': ('Int | None', 1, 'c1 // 2', [('test_tbl', 'c1')]),
                }
                expected_schema_version = 0
                expected_base_version = 1
            elif i == 1:
                expected_schema = {
                    'c1': ('Int | None', 0, None, None),
                    'c3': ('Int | None', 1, 'c1 // 2', [('test_tbl', 'c1')]),
                    'c4': ('Int | None', 2, None, None),
                    'c5': ('Float | None', 1, None, None),
                }
                expected_schema_version = 1
                expected_base_version = 2
            elif i == 2:
                expected_schema = {
                    'balloon': ('Int | None', 0, None, None),
                    'c3': ('Int | None', 1, 'balloon // 2', [('test_tbl', 'balloon')]),
                    'c4': ('Int | None', 2, None, None),
                    'c5': ('Float | None', 1, None, None),
                }
                expected_schema_version = 1
                expected_base_version = 3
            elif i == 3:
                expected_schema = {
                    'balloon': ('Int | None', 0, None, None),
                    'c4': ('Int | None', 2, None, None),
                    'hamburger': ('Int | None', 1, 'balloon // 2', [('test_tbl', 'balloon')]),
                    'c5': ('Float | None', 1, None, None),
                }
                expected_schema_version = 1
                expected_base_version = 5
            assert_table_metadata_eq(
                {
                    'base': p(f'dir/test_view:{expected_base_version}'),
                    'columns': {
                        name: {
                            'computed_with': computed_with,
                            'defined_in': 'test_tbl'
                            if name in ('c1', 'c2', 'balloon')
                            else 'test_view'
                            if name in ('c3', 'hamburger', 'c4')
                            else 'test_subview',
                            'is_computed': computed_with is not None,
                            'is_iterator_col': False,
                            'is_primary_key': False,
                            'is_stored': True,
                            'destination': None,
                            'media_validation': None,
                            'is_builtin': True if computed_with is not None else None,
                            'depends_on': depends_on,
                            'name': name,
                            'type_': type_,
                            'version_added': version_added,
                            'custom_metadata': None,
                            'comment': None,
                        }
                        for name, (type_, version_added, computed_with, depends_on) in expected_schema.items()
                    },
                    'comment': None,
                    'indexes': {},
                    'is_snapshot': True,
                    'is_view': True,
                    'is_data_versioned': True,
                    'has_default_idxs': False,
                    'kind': 'snapshot',
                    'media_validation': 'on_write',
                    'name': f'test_subview:{i}',
                    'path': p(f'dir/test_subview:{i}'),
                    'primary_key': None,
                    'view_filter': 'balloon % 3 == 0',
                    'view_sample': None,
                    'iterator_call': None,
                    'schema_version': expected_schema_version,
                    'custom_metadata': None,
                    'version': i,
                },
                vmd,
            )

    def test_time_travel_over_snapshot(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pxt.create_dir(p('dir'))
        t = pxt.create_table(p('dir/test_tbl'), {'c1': pxt.Int | None})
        assert t.get_metadata()['version'] == 0

        views: list[pxt.Table] = []
        view_results: list[pxt.ResultSet] = []

        # Create 5 snapshots with views on top of them, modifying the base table in between.
        for i in range(5):
            t.insert(c1=i)
            t.add_computed_column(**{f'x{i}': t.c1 + i * 10})
            assert t.get_metadata()['version'] == (i + 1) * 2
            snap = pxt.create_snapshot(p(f'dir/test_snap_{i}'), t)
            view = pxt.create_view(p(f'dir/test_view_{i}'), snap)
            views.append(view)
            view_results.append(view.order_by(view.c1).collect())

        # Now modify each of the views. The view modifications are more recent than any modifications of the
        # underlying table, but the views should continue to point to the snapshot versions on which they were created.
        for i in range(5):
            assert_resultset_eq(views[i].order_by(views[i].c1).collect(), view_results[i])
            views[i].add_computed_column(**{f'y{i}': views[i].c1 + i * 100})
            assert views[i].get_metadata()['version'] == 1
            updated_rs = views[i].order_by(views[i].c1).collect()
            assert len(updated_rs) == len(view_results[i])  # same number of rows as original snapshot
            specific_version_0 = pxt.get_table(p(f'dir/test_view_{i}:0'))
            assert_resultset_eq(specific_version_0.order_by(specific_version_0.c1).collect(), view_results[i])

            # Now the main point of the test: when we get a *time travel handle* to the updated view, it should
            # still reflect the original snapshot data, not more recent data from the table.
            specific_version_1 = pxt.get_table(p(f'dir/test_view_{i}:1'))
            assert_resultset_eq(specific_version_1.order_by(specific_version_1.c1).collect(), updated_rs)

    def test_column_defaults(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """
        Test that during insert() manually-supplied columns are materialized with their defaults and can be referenced
        in computed columns.
        """
        p = db_root.make_catalog_path
        # TODO: use non-None default values once we have them
        t = pxt.create_table(
            p('table_1'), {'id': pxt.Int | None, 'json_0': pxt.Json | None}, _is_data_versioned=is_data_versioned
        )
        # computed column depends on nullable non-computed column json_0
        t.add_computed_column(computed_0=t.json_0.a)
        validate_update_status(t.insert(id=0, json_0={'a': 'b'}), expected_rows=1)
        assert t.where(t.computed_0 == None).count() == 0

        v = pxt.create_view(p('view_1'), t.where(t.id >= 0), additional_columns={'json_1': pxt.Json | None})
        # computed column depends on nullable non-computed column json_1
        validate_update_status(v.add_computed_column(computed_1=v.json_1.a))
        assert v.where(v.computed_1 == None).count() == 1
        validate_update_status(v.update({'json_1': {'a': 'b'}}), expected_rows=1)
        assert v.where(v.computed_1 == None).count() == 0

        # insert a new row with nulls in json_0/1
        validate_update_status(t.insert(id=1))
        # computed base table column for new row is null
        assert t.where(t.computed_0 == None).count() == 1
        # computed view column for new row is null
        assert v.where(v.computed_1 == None).count() == 1

    def test_drop_base_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = self.create_tbl(p, is_data_versioned)
        # create view with computed columns
        schema: dict[str, Any] = {'v1': t.c3 * 2.0, 'v2': t.c6.f5}
        v1 = pxt.create_view(p('test_view1'), t, additional_columns=schema)
        v2 = pxt.create_view(p('test_view2'), v1)

        # Drop base table column using column ref
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Cannot drop base table column 'c3'"):
            v1.drop_column(v1.c3)
        # Drop using column name
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Cannot drop base table column 'c6'"):
            v2.drop_column('c6')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Cannot drop base table column 'v1'"):
            v2.drop_column(v2.v1)
        # drop view's own column - allowed
        v1.drop_column(v1.v2)

    def test_rename_base_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = self.create_tbl(p, is_data_versioned)
        schema: dict[str, Any] = {'v1': t.c3 * 2.0, 'v2': t.c6.f5}
        v1 = pxt.create_view(p('test_view1'), t, additional_columns=schema)
        v2 = pxt.create_view(p('test_view2'), v1)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Cannot rename base table column 'c3'"):
            v1.rename_column('c3', 'new_c3')

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Cannot rename base table column 'v1'"):
            v2.rename_column('v1', 'new_v1')

        # should work
        v1.rename_column('v1', 'new_v1')

    def test_update_base_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = self.create_tbl(p, is_data_versioned)
        v1 = pxt.create_view(p('test_view1'), t, additional_columns={'v1': pxt.Int | None})
        v2 = pxt.create_view(p('test_view2'), v1, additional_columns={'v2': pxt.Int | None})

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Column 'c3' is a base table column and cannot be updated"
        ):
            v1.update({'c3': 100, 'v1': 100})

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Column 'v1' is a base table column and cannot be updated"
        ):
            v2.update({'v1': 100, 'v2': 100})

        # Should work
        v1.update({'v1': 101})
        v2.update({'v2': 102})

    @pytest.mark.parametrize('with_computed_col', [False, True], ids=['plain', 'computed'])
    def test_update_changes_view_membership(
        self, with_computed_col: bool, db_root: DatabaseRoot, is_data_versioned: bool
    ) -> None:
        """A base update that changes whether a row satisfies a view's filter adds it to / removes it from the view."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'n': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        t.insert([{'n': 1}, {'n': 2}, {'n': 3}])
        if with_computed_col:
            v = pxt.create_view(p('view'), t.where(t.n > 1), additional_columns={'doubled': t.n * 2})
        else:
            v = pxt.create_view(p('view'), t.where(t.n > 1))
        assert sorted(r['n'] for r in v.collect()) == [2, 3]

        # a row that stops satisfying the filter leaves the view
        t.update({'n': 0}, where=t.n == 3)
        assert sorted(r['n'] for r in v.collect()) == [2]

        # a row that starts satisfying the filter enters the view
        t.update({'n': 9}, where=t.n == 1)
        assert sorted(r['n'] for r in v.collect()) == [2, 9]
        if with_computed_col:
            assert sorted(r['doubled'] for r in v.collect()) == [4, 18]

    def test_update_preserves_unaffected_view_columns(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """A row that stays in a filtered view keeps the stored columns whose inputs didn't change, without
        recomputing them."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('tbl'), {'n': pxt.Int | None, 'other': pxt.Int | None}, _is_data_versioned=is_data_versioned
        )
        t.insert([{'n': 2, 'other': 1}, {'n': 3, 'other': 2}])
        v = pxt.create_view(p('view'), t.where(t.n > 1), additional_columns={'exp': tracked(t.other)})
        assert sorted(r['exp'] for r in v.collect()) == [10, 20]

        tracked_calls.clear()
        # exp is computed from other, which this update leaves alone
        t.update({'n': 5}, where=t.n == 2)
        assert len(tracked_calls) == 0
        assert sorted(r['exp'] for r in v.collect()) == [10, 20]

    def test_update_changes_view_membership_cascades(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """A row entering or leaving a filtered view reaches the views on top of it, which have no filter of
        their own to detect the change."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'n': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        t.insert([{'n': 1}, {'n': 2}, {'n': 3}])
        v1 = pxt.create_view(p('view1'), t.where(t.n > 1))
        v2 = pxt.create_view(p('view2'), v1, additional_columns={'own': v1.n * 10})
        assert len(v2.collect()) == 2

        t.update({'n': 0}, where=t.n == 3)
        assert len(v2.collect()) == 1
        assert [r['own'] for r in v2.select(v2.own).collect()] == [20]

        # the same in reverse: a row that starts satisfying the filter is added at both levels
        t.update({'n': 5}, where=t.n == 0)
        assert sorted(r['n'] for r in v1.collect()) == [2, 5]
        assert sorted(r['own'] for r in v2.select(v2.own).collect()) == [20, 50]

        # multi-level cascade
        t = pxt.create_table(p('tbl2'), {'n': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        t.insert([{'n': 1}, {'n': 9}])
        v1 = pxt.create_view(p('view3'), t.where(t.n > 2))
        v2 = pxt.create_view(p('view4'), v1, additional_columns={'own': v1.n * 10})
        v3 = pxt.create_view(p('view5'), v2, additional_columns={'own3': v2.own + 1})
        assert [r['n'] for r in v1.collect()] == [9]
        assert [r['own'] for r in v2.collect()] == [90]
        assert [r['own3'] for r in v3.collect()] == [91]

        # an insert that qualifies reaches every level
        t.insert([{'n': 5}])
        assert sorted(r['n'] for r in v1.collect()) == [5, 9]
        assert sorted(r['own'] for r in v2.collect()) == [50, 90]
        assert sorted(r['own3'] for r in v3.collect()) == [51, 91]

        # an update that makes a row qualify must reach every level too
        t.update({'n': 7}, where=t.n == 1)
        assert sorted(r['n'] for r in v1.collect()) == [5, 7, 9]
        assert sorted(r['own'] for r in v2.collect()) == [50, 70, 90]
        assert sorted(r['own3'] for r in v3.collect()) == [51, 71, 91]

        # and so must one that makes it stop qualifying
        t.update({'n': 0}, where=t.n == 7)
        assert sorted(r['n'] for r in v1.collect()) == [5, 9]
        assert sorted(r['own'] for r in v2.collect()) == [50, 90]
        assert sorted(r['own3'] for r in v3.collect()) == [51, 91]

    def test_view_filter_on_unstored_column(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """update() and batch_update() move rows in and out of a view whose filter reads an unstored computed column."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('tbl'), {'id': pxt.Int, 'n': pxt.Int}, primary_key='id', _is_data_versioned=is_data_versioned
        )
        t.add_computed_column(n1=t.n + 1, stored=False)
        t.insert([{'id': 1, 'n': 1}, {'id': 2, 'n': 10}])
        v = pxt.create_view(p('view'), t.where(t.n1 > 5))
        assert [r['id'] for r in v.select(v.id).collect()] == [2]

        t.update({'n': 10}, where=t.id == 1)
        assert sorted(r['id'] for r in v.select(v.id).collect()) == [1, 2]
        t.update({'n': 0}, where=t.id == 2)
        assert [r['id'] for r in v.select(v.id).collect()] == [1]

        t.batch_update([{'id': 1, 'n': 0}, {'id': 2, 'n': 10}, {'id': 3, 'n': 10}], if_not_exists='insert')
        assert sorted(r['id'] for r in v.select(v.id).collect()) == [2, 3]

    def test_upsert_propagation(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """An upsert propagates updates and inserts together. On data-versioned tables, it creates one new
        version of the table and each affected view."""
        p = db_root.make_catalog_path
        view_cols = {
            'v': ['id', 'x2'],
            'vv': ['id', 'x3'],
            'fv': ['id'],
            'fvv': ['id', 'xn'],
            'cv': ['id', 'pos', 'icol'],
            'cvv': ['id', 'pos', 'icol10'],
        }

        def create_tbl_and_views(prefix: str, rows: list[dict[str, Any]]) -> pxt.Table:
            t = pxt.create_table(
                p(f'{prefix}tbl'),
                {'id': pxt.Int, 'x': pxt.Int, 'n': pxt.Int},
                primary_key='id',
                _is_data_versioned=is_data_versioned,
            )
            t.insert(rows)
            v = pxt.create_view(p(f'{prefix}v'), t, additional_columns={'x2': t.x * 2})
            pxt.create_view(p(f'{prefix}vv'), v, additional_columns={'x3': v.x2 + 1})
            fv = pxt.create_view(p(f'{prefix}fv'), t.where(t.x > 5))
            pxt.create_view(p(f'{prefix}fvv'), fv.where(fv.n == 2), additional_columns={'xn': fv.x + fv.n})
            cv = pxt.create_view(p(f'{prefix}cv'), t, iterator=simple_iterator(t.n))
            pxt.create_view(p(f'{prefix}cvv'), cv, additional_columns={'icol10': cv.icol * 10})
            return t

        def contents(prefix: str = '') -> dict[str, list[tuple]]:
            result: dict[str, list[tuple]] = {}
            for name, cols in view_cols.items():
                view = pxt.get_table(p(f'{prefix}{name}'))
                rows = view.select(*(getattr(view, col) for col in cols)).collect()
                result[name] = sorted(tuple(row.values()) for row in rows)
            return result

        def num_versions() -> list[int]:
            return [len(pxt.get_table(p(name)).get_versions()) for name in ['tbl', *view_cols]]

        def assert_views_match_new_views(t: pxt.Table, prefix: str) -> None:
            # new views of a new table with the same rows load their contents from scratch
            create_tbl_and_views(prefix, list(t.select(t.id, t.x, t.n).collect()))
            assert contents() == contents(prefix)

        t = create_tbl_and_views('', [{'id': 1, 'x': 1, 'n': 1}, {'id': 2, 'x': 2, 'n': 2}, {'id': 3, 'x': 8, 'n': 1}])
        contents_before = contents()
        num_versions_before = num_versions()
        if is_data_versioned:
            # (inserted, updated) per view: v (1, 2), vv (1, 2), fv (1, 1), fvv (1, 0), cv (2, 2), cvv (2, 2)
            expected_cascade_row_counts = RowCountStats(inserted_rows=8, updated_rows=9)
        else:
            # An operational view deletes the rows that leave it, and replaces the components of updated base rows.
            # (inserted, updated, deleted) per view: v (1, 2, 0), vv (1, 2, 0), fv (2, 0, 1), fvv (1, 0, 0),
            # cv (4, 0, 2), cvv (4, 0, 2)
            expected_cascade_row_counts = RowCountStats(inserted_rows=13, updated_rows=4, deleted_rows=5)
        validate_update_status(
            t.batch_update(
                [{'id': 1, 'x': 10, 'n': 1}, {'id': 3, 'x': 3, 'n': 1}, {'id': 4, 'x': 40, 'n': 2}],
                if_not_exists='insert',
            ),
            expected_row_counts=RowCountStats(inserted_rows=1, updated_rows=2),
            expected_cascade_row_counts=expected_cascade_row_counts,
        )
        assert_views_match_new_views(t, 'upsert_')
        if is_data_versioned:
            assert num_versions() == [n + 1 for n in num_versions_before]
            t.revert()
            assert contents() == contents_before
            assert num_versions() == num_versions_before

        # an upsert that matches no existing row and only inserts
        validate_update_status(
            t.batch_update([{'id': 5, 'x': 50, 'n': 2}, {'id': 6, 'x': 6, 'n': 1}], if_not_exists='insert'),
            expected_row_counts=RowCountStats(inserted_rows=2),
            # inserted per view: v 2, vv 2, fv 2, fvv 1, cv 3, cvv 3
            expected_cascade_row_counts=RowCountStats(inserted_rows=13),
        )
        if is_data_versioned:
            assert num_versions() == [n + 1 for n in num_versions_before]
        assert_views_match_new_views(t, 'insert_')

        nv = pxt.create_view(p('nv'), t, additional_columns={'note': pxt.String | None})
        match = (
            r"batch_update\(\): cannot insert into View 'nv'"
            if is_data_versioned
            else r'batch_update\(\): _rowid is not supported for operational tables'
        )
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=match):
            nv.batch_update([{'_rowid': (999,), 'note': 'x'}], if_not_exists='insert')

    def test_upsert_of_column_without_view_dependents(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """batch_update with insert that updates only the column that no view depends on. Only the new rows should be
        propagated to the views."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('tbl'),
            {'id': pxt.Int, 'x': pxt.Int | None, 'note': pxt.String | None},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        t.insert([{'id': i, 'x': i} for i in range(10)])
        v = pxt.create_view(p('v'), t, additional_columns={'y': t.x + 1})
        vv = pxt.create_view(p('vv'), v, additional_columns={'z': v.y + 1})

        validate_update_status(
            t.batch_update(
                [{'id': 1, 'note': 'a'}, {'id': 2, 'note': 'b'}, {'id': 10, 'note': 'c'}], if_not_exists='insert'
            ),
            expected_row_counts=RowCountStats(inserted_rows=1, updated_rows=2),
            expected_cascade_row_counts=RowCountStats(inserted_rows=2),
        )
        if is_data_versioned:
            for view, inserts in ((v, 2), (vv, 1)):
                version = view.get_versions()[0]
                assert (version['inserts'], version['updates']) == (inserts, 0)
        assert sorted((r['id'], r['z']) for r in vv.select(vv.id, vv.z).collect()) == [
            *((i, i + 2) for i in range(10)),
            (10, None),
        ]

    def test_upsert_error_if_not_exists(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """if_not_exists='error' leaves the table and its views unchanged."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('tbl'), {'id': pxt.Int, 'x': pxt.Int}, primary_key='id', _is_data_versioned=is_data_versioned
        )
        t.insert([{'id': 1, 'x': 1}])
        v = pxt.create_view(p('v'), t, additional_columns={'x2': t.x * 2})
        num_versions = (len(t.get_versions()), len(v.get_versions()))

        with pxt_raises(pxt.ErrorCode.ROW_NOT_FOUND, match=r'batch_update\(\): 1 row\(s\) not found'):
            t.batch_update([{'id': 1, 'x': 5}, {'id': 2, 'x': 2}], if_not_exists='error')
        assert (len(t.get_versions()), len(v.get_versions())) == num_versions
        assert list(v.select(v.id, v.x2).collect()) == [{'id': 1, 'x2': 2}]

        t.batch_update([{'id': 1, 'x': 5}, {'id': 2, 'x': 2}], if_not_exists='insert')
        assert list(v.select(v.id, v.x2).order_by(v.id).collect()) == [{'id': 1, 'x2': 10}, {'id': 2, 'x2': 4}]

    def test_recompute_column(self, test_tbl: pxt.Table, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = test_tbl
        v = pxt.create_view(p('test_view'), t, additional_columns={'v1': t.c2 + 1})
        validate_update_status(v.recompute_columns(v.v1, where=v.c2 < 10), expected_rows=10)

    def test_recompute_unstored_column_propagates_to_view(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'n': pxt.Int}, _is_data_versioned=is_data_versioned)
        t.add_computed_column(u=add_unstored_base_val(t.n), stored=False)
        v = pxt.create_view(p('view'), t, additional_columns={'w': t.u + 1})
        if p('').startswith('pxt:'):
            pytest.skip('the UDF reads in-process state, which TableProxy does not share')
        global test_unstored_base_val  # noqa: PLW0603
        try:
            test_unstored_base_val = 0
            t.insert([{'n': 1}, {'n': 2}])
            assert v.select(v.w).order_by(v.n).collect()['w'] == [2, 3]
            test_unstored_base_val = 100
            t.recompute_columns(t.u)
            assert v.select(v.w).order_by(v.n).collect()['w'] == [102, 103]
        finally:
            test_unstored_base_val = 0

    def test_circular_view_def(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        # tests for a specific scenario in which:
        # - A view `my_view` is created
        # - A subview of `my_view` is created with the identical name `my_view`, using if_exists='replace'
        # If this situation not detected, it will lead to permanent catalog corruption.
        p = db_root.make_catalog_path
        t = pxt.create_table(p('my_tbl'), {'col': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        v1 = pxt.create_view(p('my_view'), t)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Cannot use if_exists='replace' with the same name as one of the view's own ancestors.",
        ):
            _ = pxt.create_view(p('my_view'), v1, if_exists='replace')
        v1.collect()
        pxt.drop_table(p('my_view'))
        pxt.drop_table(p('my_tbl'))

        # The same problem also exists if there are additional tables in between: if creating a view with
        # if_exists='replace', the name of the view cannot match any existing name in its ancestor chain.
        t = pxt.create_table(p('my_tbl'), {'col': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        v1 = pxt.create_view(p('my_view_1'), t)
        v2 = pxt.create_view(p('my_view_2'), v1)
        v3 = pxt.create_view(p('my_view_3'), v2)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Cannot use if_exists='replace' with the same name as one of the view's own ancestors.",
        ):
            _ = pxt.create_view(p('my_view_1'), v3, if_exists='replace')
        v1.collect()
        v2.collect()
        v3.collect()
        pxt.drop_table(p('my_view_3'))
        pxt.drop_table(p('my_view_2'))
        pxt.drop_table(p('my_view_1'))
        pxt.drop_table(p('my_tbl'))

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_view_comment(self, db_root: DatabaseRoot, do_reload_catalog: bool, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        v1 = pxt.create_view(p('tbl_view'), t, comment='This is a test view.')
        assert v1.get_metadata()['comment'] == 'This is a test view.'

        reload_catalog(do_reload_catalog)
        v1 = pxt.get_table(p('tbl_view'))
        assert v1.get_metadata()['comment'] == 'This is a test view.'

        # check that raw object JSON comments are rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`comment` must be a string'):
            pxt.create_view(p('tbl_view_invalid'), t, comment={'comment': 'This is a test view.'})  # type: ignore[arg-type]

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_view_custom_metadata(
        self, db_root: DatabaseRoot, do_reload_catalog: bool, is_data_versioned: bool
    ) -> None:
        p = db_root.make_catalog_path
        custom_metadata = {'key1': 'value1', 'key2': 2, 'key3': [1, 2, 3]}
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        v1 = pxt.create_view(p('tbl_view'), t, custom_metadata=custom_metadata)
        assert v1.get_metadata()['custom_metadata'] == custom_metadata

        reload_catalog(do_reload_catalog)
        v1 = pxt.get_table(p('tbl_view'))
        assert v1.get_metadata()['custom_metadata'] == custom_metadata

        # check that invalid JSON user metadata are rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT):
            pxt.create_view(p('tbl_view_invalid'), t, custom_metadata={'key': set})

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_view_column_custom_metadata(
        self, db_root: DatabaseRoot, do_reload_catalog: bool, is_data_versioned: bool
    ) -> None:
        p = db_root.make_catalog_path
        custom_metadata = {'key1': 'value1', 'key2': 2, 'key3': [1, 2, 3]}
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        v = pxt.create_view(
            p('tbl_view'), t, additional_columns={'v1': {'type': pxt.Int | None, 'custom_metadata': custom_metadata}}
        )
        assert v.get_metadata()['columns']['v1']['custom_metadata'] == custom_metadata

        reload_catalog(do_reload_catalog)
        v = pxt.get_table(p('tbl_view'))
        assert v.get_metadata()['columns']['v1']['custom_metadata'] == custom_metadata

        # check that invalid JSON user metadata are rejected for columns
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`custom_metadata` must be JSON-serializable'):
            pxt.create_view(
                p('tbl_view_invalid'),
                t,
                additional_columns={'v1': {'type': pxt.Int | None, 'custom_metadata': {'key': set}}},
            )

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_view_column_comment(self, db_root: DatabaseRoot, do_reload_catalog: bool, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None}, _is_data_versioned=is_data_versioned)
        v = pxt.create_view(
            p('tbl_view'), t, additional_columns={'v1': {'type': pxt.Int | None, 'comment': 'This is a test column.'}}
        )
        assert v.get_metadata()['columns']['v1']['comment'] == 'This is a test column.'

        reload_catalog(do_reload_catalog)
        v = pxt.get_table(p('tbl_view'))
        assert v.get_metadata()['columns']['v1']['comment'] == 'This is a test column.'

        # check that raw object JSON comments are rejected for columns
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match="'comment' must be a string"):
            pxt.create_view(
                p('tbl_view_invalid'),
                t,
                additional_columns={'v1': {'type': pxt.Int | None, 'comment': {'comment': 'This is a test column.'}}},  # type: ignore[dict-item]
            )

    def test_noop_delete_of_base(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """A base delete that matches no rows leaves the views on top of it alone."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'n': pxt.Int}, _is_data_versioned=is_data_versioned)
        t.insert([{'n': 1}])
        # no columns and no filter of its own: an update of t leaves v untouched, so it stays at its old version
        v = pxt.create_view(p('v'), t)

        t.update({'n': 2})
        t.delete(where=t.n == 999)
        assert v.select(v.n).collect()['n'] == [2]

        # a delete that does match still propagates
        t.delete(where=t.n == 2)
        assert v.select(v.n).collect()['n'] == []

    def test_base_update_propagation(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Updating a base column reaches every view two levels below it, even when the view in between is
        unchanged."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'n': pxt.Int, 'm': pxt.Int, 'k': pxt.Int}, _is_data_versioned=is_data_versioned)
        t.insert([{'n': 1, 'm': 1, 'k': 1}, {'n': 2, 'm': 2, 'k': 2}, {'n': 3, 'm': 3, 'k': 3}])
        # an update of m leaves v1 untouched
        v1 = pxt.create_view(p('v1'), t, additional_columns={'k2': t.k * 2})
        v2 = pxt.create_view(p('v2'), v1, additional_columns={'m2': v1.m * 3})
        fv = pxt.create_view(p('fv'), v1.where(v1.m > 10), additional_columns={'m2': v1.m * 3})
        cv = pxt.create_view(p('cv'), v1, iterator=simple_iterator(v1.m))
        assert len(fv.collect()) == 0

        # Update v1 before changing a column that only its descendants depend on.
        t.update({'k': 100}, where=t.n == 2)

        t.update({'m': 50}, where=t.n == 3)
        assert list(v2.select(v2.n, v2.k2, v2.m2).order_by(v2.n).collect()) == [
            {'n': 1, 'k2': 2, 'm2': 3},
            {'n': 2, 'k2': 200, 'm2': 6},
            {'n': 3, 'k2': 6, 'm2': 150},
        ]
        assert list(fv.select(fv.n, fv.m2).collect()) == [{'n': 3, 'm2': 150}]
        assert cv.select(cv.n).order_by(cv.n).collect()['n'] == [1] + [2] * 2 + [3] * 50

        # and out of fv again
        t.update({'m': 0}, where=t.n == 3)
        assert len(fv.collect()) == 0

    def test_view_update_propagation(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """An update of a view's own column reaches the views on top of it."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'n': pxt.Int}, _is_data_versioned=is_data_versioned)
        t.insert([{'n': i} for i in (1, 2, 3)])
        # Insert row 4 separately so the update below targets rows from an earlier insert.
        t.insert([{'n': 4}])
        v1 = pxt.create_view(p('v1'), t, additional_columns={'x': pxt.Int | None})
        v2 = pxt.create_view(p('v2'), v1.where(v1.x > 0), additional_columns={'x2': v1.x * 10})
        v3 = pxt.create_view(p('v3'), v1, additional_columns={'x3': v1.x * 10})
        cv = pxt.create_view(p('cv'), v1, iterator=simple_iterator(v1.x))

        v1.where(v1.n <= 2).update({'x': 7})
        assert v2.select(v2.x2).order_by(v2.n).collect()['x2'] == [70, 70]
        assert v3.select(v3.x3).order_by(v3.n).collect()['x3'] == [70, 70, None, None]
        assert cv.select(cv.n).order_by(cv.n).collect()['n'] == [1] * 7 + [2] * 7

    @pytest.mark.parametrize('use_udf', [False, True], ids=['sql_filter', 'udf_filter'])
    def test_update_changes_view_membership_in_place(
        self, db_root: DatabaseRoot, is_data_versioned: bool, use_udf: bool
    ) -> None:
        """Test SQL and Python filters. Rows that stay keep their manually assigned notes.
        Rows that leave the view also disappear from its descendants."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('tbl'), {'id': pxt.Int, 'n': pxt.Int | None}, primary_key='id', _is_data_versioned=is_data_versioned
        )
        t.insert([{'id': i, 'n': i} for i in range(10)])
        pred = above_five(t.n) if use_udf else t.n > 5
        v = pxt.create_view(p('view'), t.where(pred), additional_columns={'n2': t.n * 2, 'note': pxt.String | None})
        vv = pxt.create_view(p('view_view'), v, additional_columns={'n3': v.n2 + 1, 'note2': pxt.String | None})
        v.update({'note': 'v'})
        vv.update({'note2': 'vv'})

        def check(expected_ids: list[int], new_ids: list[int]) -> None:
            """new_ids: the expected rows that entered the views after the notes were set"""
            res = v.select(v.id, v.n, v.n2, v.note).order_by(v.id).collect()
            assert res['id'] == expected_ids
            assert res['n2'] == [n * 2 for n in res['n']]
            assert res['note'] == [None if id in new_ids else 'v' for id in expected_ids]
            res = vv.select(vv.id, vv.n, vv.n3, vv.note2).order_by(vv.id).collect()
            assert res['id'] == expected_ids
            assert res['n3'] == [n * 2 + 1 for n in res['n']]
            assert res['note2'] == [None if id in new_ids else 'vv' for id in expected_ids]

        check([6, 7, 8, 9], [])
        # 6 and 7 leave the views, 8 stays and changes, 1 and 2 enter them; a null doesn't satisfy the filter
        t.update({'n': t.n - 5}, where=(t.id == 6) | (t.id == 7))
        t.update({'n': None}, where=t.id == 9)
        t.update({'n': t.n + 10}, where=(t.id == 1) | (t.id == 2) | (t.id == 8))
        check([1, 2, 8], [1, 2])
        # an upsert that moves rows in both directions and inserts rows on both sides of the filter
        t.batch_update(
            [{'id': 1, 'n': 0}, {'id': 3, 'n': 30}, {'id': 20, 'n': 20}, {'id': 21, 'n': 1}], if_not_exists='insert'
        )
        check([2, 3, 8, 20], [1, 2, 3, 20])
        validate_update_status(
            t.delete(where=t.id >= 8),
            expected_row_counts=RowCountStats(deleted_rows=4),
            expected_cascade_row_counts=RowCountStats(deleted_rows=4),
        )
        check([2, 3], [1, 2, 3])

    def test_batch_update_pk_only_upsert(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """batch_update(if_not_exists='insert') with only primary key values loads only the new rows into a view."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('tbl'), {'id': pxt.Int, 'n': pxt.Int | None}, primary_key='id', _is_data_versioned=is_data_versioned
        )
        t.insert([{'id': 1, 'n': 10}])
        v = pxt.create_view(p('view'), t, additional_columns={'n2': t.n * 2})
        t.batch_update([{'id': 1}, {'id': 2}], if_not_exists='insert')
        res = v.select(v.id, v.n2).order_by(v.id).collect()
        assert list(zip(res['id'], res['n2'])) == [(1, 20), (2, None)]

    @pytest.mark.parametrize('base_is_view', [False, True])
    def test_operational_last_view_dropped(self, db_root: DatabaseRoot, base_is_view: bool) -> None:
        """Writes to an operational table propagate correctly to a view created after its last view was dropped.

        With base_is_view, the base of the dropped and recreated view is itself a view.
        """
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'n': pxt.Int}, _is_data_versioned=False)
        t.insert([{'n': 1}])
        base = pxt.create_view(p('base'), t, additional_columns={'m': pxt.Int | None}) if base_is_view else t

        def create_view() -> pxt.Table:
            cols = {'n2': base.n * 2}
            if base_is_view:
                cols['m2'] = base.m * 2
            return pxt.create_view(p('view'), base, additional_columns=cols)

        v = create_view()
        t.insert([{'n': 2}])
        assert v.select(v.n2).order_by(v.n).collect()['n2'] == [2, 4]

        pxt.drop_table(p('view'))
        t.insert([{'n': 3}])
        t.update({'n': 10}, where=t.n == 1)
        if base_is_view:
            base.update({'m': 1}, where=base.n == 3)

        v = create_view()
        assert v.select(v.n2).order_by(v.n).collect()['n2'] == [4, 6, 20]
        t.insert([{'n': 4}])
        t.update({'n': 30}, where=t.n == 3)
        t.delete(where=t.n == 2)
        res = v.select(v.n, v.n2).order_by(v.n).collect()
        assert list(zip(res['n'], res['n2'])) == [(4, 8), (10, 20), (30, 60)]
        if base_is_view:
            base.update({'m': 2}, where=base.n == 10)
            res = v.select(v.n, v.m2).order_by(v.n).collect()
            assert list(zip(res['n'], res['m2'])) == [(4, None), (10, 4), (30, 2)]

    def test_python_filter_on_component_view(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Components leave and re-enter a Python-filtered view of a component view, whose rowids include the iterator
        position, while other components of the same base row stay; the filtered view's own view follows.
        """
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('tbl'),
            {'id': pxt.Int, 'n': pxt.Int, 'max_icol': pxt.Int},
            primary_key='id',
            _is_data_versioned=is_data_versioned,
        )
        t.insert([{'id': i, 'n': 6, 'max_icol': 6} for i in range(4)])
        cv = pxt.create_view(p('cv'), t, iterator=simple_iterator(t.n))
        fv = pxt.create_view(p('fv'), cv.where(is_below(cv.icol, cv.max_icol)), additional_columns={'k': cv.icol * 10})
        fvv = pxt.create_view(p('fvv'), fv, additional_columns={'k2': fv.k + 1})

        def check(max_icols: dict[int, int]) -> None:
            expected = [(id, icol) for id in range(4) for icol in range(min(6, max_icols.get(id, 6)))]
            res = fv.select(fv.id, fv.icol, fv.k).order_by(fv.id, fv.icol).collect()
            assert list(zip(res['id'], res['icol'])) == expected
            assert res['k'] == [icol * 10 for _, icol in expected]
            res = fvv.select(fvv.id, fvv.icol, fvv.k2).order_by(fvv.id, fvv.icol).collect()
            assert list(zip(res['id'], res['icol'])) == expected
            assert res['k2'] == [icol * 10 + 1 for _, icol in expected]

        check({})
        # components 2-5 of base rows 0-2 leave the views; components 0 and 1 stay, as does all of base row 3
        t.update({'max_icol': 2}, where=t.id < 3)
        check({0: 2, 1: 2, 2: 2})
        # components 2 and 3 of base row 0 re-enter, and base row 1 loses component 1
        t.update({'max_icol': 4}, where=t.id == 0)
        t.update({'max_icol': 1}, where=t.id == 1)
        check({0: 4, 1: 1, 2: 2})
        assert cv.count() == 24
