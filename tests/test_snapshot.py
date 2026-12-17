from typing import Any, Callable

import numpy as np
import pytest

import pixeltable as pxt
from pixeltable.catalog import RowCountStats

from .utils import (
    DatabaseRoot,
    ReloadTester,
    assert_resultset_eq,
    create_img_tbl,
    create_test_tbl,
    pxt_raises,
    reload_catalog,
    validate_update_status,
)


@pxt.udf
def double(x: float) -> float:
    return x * 2.0


class TestSnapshot:
    def run_basic_test(
        self,
        tbl: pxt.Table,
        orig_query: pxt.Table | pxt.Query,
        snap: pxt.Table,
        extra_items: dict[str, Any],
        reload_md: bool,
    ) -> None:
        tbl_path, snap_path = str(tbl._path()), str(snap._path())
        # run the initial query against the base table here, before reloading, otherwise the filter breaks
        tbl_select_list = [tbl[col_name] for col_name in tbl.columns()]
        tbl_select_list.extend([value_expr for _, value_expr in extra_items.items()])
        orig_resultset = orig_query.select(*tbl_select_list).order_by(tbl.c2).collect()

        if reload_md:
            # reload md
            reload_catalog()
            tbl = pxt.get_table(tbl_path)
            snap = pxt.get_table(snap_path)

        # view select list: base cols followed by view cols
        column_names = snap.columns()
        snap_select_list = [snap[col_name] for col_name in column_names[len(extra_items) :]]
        snap_select_list.extend(snap[col_name] for col_name in extra_items)
        snap_query = snap.select(*snap_select_list).order_by(snap.c2)
        assert_resultset_eq(snap_query.collect(), orig_resultset)

        # verify head()
        snap_head = snap.select(*snap_select_list).head()
        assert_resultset_eq(snap_head, tbl.select(*tbl_select_list).head())

        # adding data to a base table doesn't change the snapshot
        rows = list(tbl.select(tbl.c1, tbl.c1n, tbl.c2, tbl.c3, tbl.c4, tbl.c5, tbl.c6, tbl.c7).collect())
        for row in rows:
            row['c2'] += 100
        status = tbl.insert(rows)
        assert status.num_rows == len(rows)
        assert_resultset_eq(snap_query.collect(), orig_resultset)
        # head() sorts by the snapshot's rowids, so the base's new rows cannot appear in it
        assert_resultset_eq(snap.select(*snap_select_list).head(), snap_head)

        # update() doesn't affect the view
        status = tbl.update({'c3': tbl.c3 + 1.0})
        assert status.num_rows == tbl.count()
        assert_resultset_eq(snap_query.collect(), orig_resultset)

        # delete() doesn't affect the view
        num_tbl_rows = tbl.count()
        status = tbl.delete()
        assert status.num_rows == num_tbl_rows
        assert_resultset_eq(snap_query.collect(), orig_resultset)

        tbl.revert()  # undo delete()
        tbl.revert()  # undo update()
        tbl.revert()  # undo insert()
        # can't revert a version referenced by a snapshot
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as excinfo:
            tbl.revert()
        assert 'version is needed' in str(excinfo.value)

        # can't drop a table with snapshots
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match=r"the following depend on it: '.*snap/snap1'"):
            pxt.drop_table(tbl_path)

        pxt.drop_table(snap_path)
        pxt.drop_table(tbl_path)

    def test_basic(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pxt.create_dir(p('main'))
        pxt.create_dir(p('snap'))
        tbl_path = p('main/tbl1')
        snap_path = p('snap/snap1')

        for reload_md in [False, True]:
            for has_filter in [False, True]:
                for has_cols in [False, True]:
                    reload_catalog()
                    tbl = create_test_tbl(name=tbl_path)
                    schema = (
                        {
                            'v1': tbl.c3 * 2.0,
                            # include a udf call to make sure that is handled correctly
                            'v2': double(tbl.c3),
                        }
                        if has_cols
                        else {}
                    )
                    extra_items = {'v1': tbl.c3 * 2.0, 'v2': tbl.c3 * 2.0} if has_cols else {}
                    query: pxt.Table | pxt.Query = tbl.where(tbl.c2 < 10) if has_filter else tbl
                    snap = pxt.create_snapshot(snap_path, query, additional_columns=schema)
                    self.run_basic_test(tbl, query, snap, extra_items=extra_items, reload_md=reload_md)

        # adding column with same name as a base table column at
        # the time of creating a snapshot will raise an error now.
        tbl = create_test_tbl(name=tbl_path)
        assert 'c1' in tbl.columns()
        with pxt_raises(pxt.ErrorCode.COLUMN_ALREADY_EXISTS, match="Column 'c1' already exists in the base table"):
            pxt.create_snapshot(p('snap2'), tbl, additional_columns={'c1': pxt.Int | None})

    def __test_create_if_exists(self, p: Callable[[str], str], sname: str, t: pxt.Table, s: pxt.Table) -> None:
        """Helper function for testing if_exists parameter while creating a snaphot.

        Args:
            p: catalog path-builder (identity for local, pxt:// prefix for proxy)
            sname: path of an existing snapshot
            t: base table or view of the snapshot
            s: handle to the existing snapshot
        """
        id_before = s._id
        # invalid if_exists value is rejected
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=r"if_exists must be one of: \['error', 'ignore', 'replace', 'replace_force'\]",
        ):
            pxt.create_snapshot(sname, t, if_exists='invalid')  # type: ignore[arg-type]
        # scenario 1: a snapshot exists at the path already
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing'):
            pxt.create_snapshot(sname, t)
        # if_exists='ignore' should return the existing snapshot
        s12 = pxt.create_snapshot(sname, t, if_exists='ignore')
        assert s12 == s
        assert s12._id == id_before
        # if_exists='replace' should drop the existing snapshot and create a new one
        s12 = pxt.create_snapshot(sname, t, additional_columns={'s1': pxt.Int | None}, if_exists='replace')
        assert s12 != s
        assert s12._id != id_before
        id_before = s12._id

        # scenario 2: a snapshot exists at the path, but has dependency
        # Note that when a view is created on a snapshot, the view is
        # dependent of the snapshot iff the snapshot has additional columns
        # not present in the base table/view of that snapshot.
        _v_on_s1 = pxt.create_view(p('test_view_on_snapshot1'), s12)
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing'):
            pxt.create_snapshot(sname, t)
        # if_exists='ignore' should return the existing snapshot
        s13 = pxt.create_snapshot(sname, t, if_exists='ignore')
        assert s13 == s12
        assert s13._id == id_before
        assert p('test_view_on_snapshot1') in pxt.list_tables(p(''))
        # if_exists='replace' cannot drop a snapshot with a dependent view.
        # it should raise an error and recommend using 'replace_force'
        with pxt_raises(pxt.ErrorCode.CONSTRAINT_VIOLATION, match='already exists'):
            pxt.create_snapshot(sname, t, if_exists='replace')
        assert p('test_view_on_snapshot1') in pxt.list_tables(p(''))
        # if_exists='replace_force' should drop the existing snapshot and
        # its dependent views and create a new one
        s13 = pxt.create_snapshot(sname, t, if_exists='replace_force')
        assert s13 != s12
        assert s13._id != id_before
        assert p('test_view_on_snapshot1') not in pxt.list_tables(p(''))

        # scenario 3: path exists but is not a snapshot
        _ = pxt.create_table(p('not_snapshot'), {'c1': pxt.String | None}, if_exists='replace')
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='is an existing'):
            pxt.create_snapshot(p('not_snapshot'), t)
        # if_exists='ignore' should error when existing object is not a snapshot
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='already exists'):
            pxt.create_snapshot(p('not_snapshot'), t, if_exists='ignore')
        assert p('not_snapshot') in pxt.list_tables(p(''))
        # if_exists='replace' and 'replace_force' should replace the table with a snapshot
        snap = pxt.create_snapshot(p('not_snapshot'), t, if_exists='replace')
        assert p('not_snapshot') in pxt.list_tables(p(''))
        assert snap._tbl_path.is_snapshot()

        # scenario 4: snapshot exists but with a different base table
        other_base = pxt.create_table(p('other_base'), {'c1': pxt.String | None}, if_exists='replace_force')
        _ = pxt.create_snapshot(p('snap_with_base'), t, if_exists='replace')
        with pxt_raises(pxt.ErrorCode.PATH_ALREADY_EXISTS, match='different base table'):
            _ = pxt.create_snapshot(p('snap_with_base'), other_base, if_exists='ignore')

    def test_mixed_version_join(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        # A single query plan can reference the same physical column at two different versions: a table joined
        # with a snapshot of itself. Each version must resolve to its own value; if the two versions of a column
        # collapse into one, the snapshot columns return the live values and the join predicate t.id == snap.id
        # degenerates into a cross product.
        t = pxt.create_table(p('mixed_version'), {'id': pxt.Int | None, 'v': pxt.Int | None})
        validate_update_status(t.insert([{'id': i, 'v': i} for i in range(5)]), expected_rows=5)
        snap = pxt.create_snapshot(p('mixed_version_snap'), t)
        # diverge the live table from the snapshot so the two versions of `v` hold different values
        validate_update_status(t.update({'v': t.v + 100}), expected_rows=5)

        res = t.join(snap, on=t.id == snap.id).select(live_v=t.v, snap_v=snap.v).order_by(t.id).collect()
        assert res['live_v'] == [100, 101, 102, 103, 104]
        assert res['snap_v'] == [0, 1, 2, 3, 4]

    def test_create_if_exists(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        """Test the if_exists parameter while creating a snapshot."""
        p = db_root.make_catalog_path
        t = create_test_tbl(p('test_tbl'))
        v = pxt.create_view(p('test_view'), t)
        s1 = pxt.create_snapshot(p('test_snap_t'), t)
        s2 = pxt.create_snapshot(p('test_snap_v'), v)
        id_before = {'test_snap_t': s1._id, 'test_snap_v': s2._id}
        self.__test_create_if_exists(p, p('test_snap_t'), t, s1)
        self.__test_create_if_exists(p, p('test_snap_v'), v, s2)
        # sanity check persistence
        _ = reload_tester.run_query(t.select().order_by(t.c2))
        _ = reload_tester.run_query(v.select().order_by(v.c2))
        # get the snapshot handles again, they would be replaced at the end of __test_create_if_exists
        s1 = pxt.get_table(p('test_snap_t'))
        s2 = pxt.get_table(p('test_snap_v'))
        id_before = {'test_snap_t': s1._id, 'test_snap_v': s2._id}
        _ = reload_tester.run_query(s1.select().order_by(s1.c2))
        _ = reload_tester.run_query(s2.select().order_by(s2.c2))
        reload_tester.run_reload_test()
        # get the snapshot handles again after reload
        s1 = pxt.get_table(p('test_snap_t'))
        s2 = pxt.get_table(p('test_snap_v'))
        assert s1._id == id_before['test_snap_t']
        assert s2._id == id_before['test_snap_v']

    def test_errors(self, test_tbl: pxt.Table, local_embed: pxt.Function, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        tbl = test_tbl
        snap_name = p('snap')
        snap = pxt.create_snapshot(snap_name, tbl)
        display_str = f'snapshot {snap_name!r}'

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot insert into a snapshot.', guide='views'
        ):
            _ = snap.insert([{'c3': 1.0}])

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot insert into a snapshot.', guide='views'
        ):
            _ = snap.insert(c3=1.0)

        # adding column is not supported for snapshots
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot add columns to a snapshot.'):
            snap.add_column(non_existing_col1=pxt.String | None)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot add columns to a snapshot.'):
            snap.add_computed_column(on_existing_col1=tbl.c2 + tbl.c3)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot add columns to a snapshot.'):
            snap.add_columns({'non_existing_col1': pxt.String | None, 'non_existing_col2': pxt.String | None})
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot delete from a snapshot.', guide='views'
        ):
            _ = snap.delete()
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot update a snapshot.'):
            _ = snap.update({'c3': snap.c3 + 1.0})
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot update a snapshot.'):
            _ = snap.batch_update([{'c3': 1.0, 'c2': 1}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'{display_str}: Cannot revert a snapshot.'):
            snap.revert()

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=f'snapshot {p("img_snap")!r}: Cannot add an index to a snapshot.'
        ):
            img_tbl = create_img_tbl(p('img_tbl'))
            snap = pxt.create_snapshot(p('img_snap'), img_tbl)
            snap.add_embedding_index('img', image_embed=local_embed)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot create default indexes on a snapshot'):
            _ = pxt.create_view(p('default_snap'), tbl, is_snapshot=True, has_default_idxs=True)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Cannot add an index to a snapshot.'):
            snap.add_btree_index('c2')

        op_tbl = pxt.create_table(p('op_tbl'), {'n': pxt.Int}, _is_data_versioned=False)
        op_view = pxt.create_view(p('op_view'), op_tbl)
        for base in (op_tbl, op_view, op_tbl.where(op_tbl.n > 0)):
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=r"Cannot create a snapshot of '.+': operational tables do not support snapshots\.",
            ):
                pxt.create_snapshot(p('op_snap'), base)

    @pytest.mark.parametrize('anonymous', [True, False])
    def test_views_of_snapshots(self, anonymous: bool, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'a': pxt.Int | None})
        rows = [{'a': 1}, {'a': 2}, {'a': 3}]
        validate_update_status(t.insert(rows), expected_rows=len(rows))
        assert t._get_version() == 1
        s1 = pxt.get_table(p('tbl:1')) if anonymous else pxt.create_snapshot(p('s1'), t)
        v1 = pxt.create_view(p('v1'), s1)
        s2 = pxt.get_table(p('v1:0')) if anonymous else pxt.create_snapshot(p('s2'), v1)
        v2 = pxt.create_view(p('v2'), s2)

        def verify(s1: pxt.Table, s2: pxt.Table, v1: pxt.Table, v2: pxt.Table) -> None:
            assert s1.count() == len(rows)
            assert v1.count() == len(rows)
            assert s2.count() == len(rows)
            assert v2.count() == len(rows)

        verify(s1, s2, v1, v2)

        validate_update_status(t.insert(rows), expected_rows=len(rows))
        verify(s1, s2, v1, v2)

        reload_catalog()
        s1 = pxt.get_table(p('tbl:1')) if anonymous else pxt.get_table(p('s1'))
        s2 = pxt.get_table(p('v1:0')) if anonymous else pxt.get_table(p('s2'))
        v1 = pxt.get_table(p('v1'))
        v2 = pxt.get_table(p('v2'))
        verify(s1, s2, v1, v2)

    def test_view_of_snapshot_with_columns(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'a': pxt.Int | None})
        rows = [{'a': 1}, {'a': 2}, {'a': 3}]
        validate_update_status(t.insert(rows), expected_rows=len(rows))
        s = pxt.create_snapshot(p('s'), t, additional_columns={'b': pxt.Int | None})
        v = pxt.create_view(p('v'), s)

        def verify(t: pxt.Table, s: pxt.Table, v: pxt.Table) -> None:
            assert s.count() == len(rows)
            res = v.select(v.a, v.b).order_by(v.a).collect()
            assert res['a'] == [1, 2, 3]
            assert res['b'] == [None, None, None]
            if db_root.id == 'local':  # ViewProxy.get_base_table() is unimplemented
                v_base = v.get_base_table()
                assert v_base.columns() == s.columns()
                assert v_base.count() == len(rows)
                s_base = s.get_base_table()
                assert s_base.columns() == ['a']
                assert s_base.count() == t.count()

        verify(t, s, v)

        # move the base past the version the snapshot pins
        validate_update_status(t.insert(rows), expected_rows=len(rows))
        assert t.count() == 2 * len(rows)
        verify(t, s, v)

        reload_catalog()
        verify(pxt.get_table(p('tbl')), pxt.get_table(p('s')), pxt.get_table(p('v')))

    def test_snapshot_of_view_chain(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'a': pxt.Int | None})
        rows = [{'a': 1}, {'a': 2}, {'a': 3}]
        validate_update_status(t.insert(rows), expected_rows=len(rows))
        v1 = pxt.create_view(p('v1'), t)
        v2 = pxt.create_view(p('v2'), v1)
        s = pxt.create_snapshot(p('s'), v2)

        def verify(v1: pxt.Table, v2: pxt.Table, s: pxt.Table) -> None:
            assert v1.count() == t.count()
            assert v2.count() == t.count()
            assert s.count() == len(rows)

        verify(v1, v2, s)

        validate_update_status(
            t.insert(rows),
            expected_row_counts=RowCountStats(inserted_rows=len(rows)),
            expected_cascade_row_counts=RowCountStats(inserted_rows=len(rows) * 2),
        )
        verify(v1, v2, s)

        reload_catalog()
        v1 = pxt.get_table(p('v1'))
        v2 = pxt.get_table(p('v2'))
        s = pxt.get_table(p('s'))
        verify(v1, v2, s)

    def test_snapshot_of_live_view(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        # A snapshot of a live view of a live base table pins both the view and its base table: inserts, updates,
        # and deletes on the base table flow through to the live view but leave the snapshot's rows and its
        # view-computed column unchanged.
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'id': pxt.Int | None, 'v': pxt.Int | None})
        validate_update_status(t.insert({'id': i, 'v': i} for i in range(5)), expected_rows=5)
        v = pxt.create_view(p('v'), t, additional_columns={'doubled': t.v * 2})
        snap = pxt.create_snapshot(p('snap'), v)

        def verify_snap(snap: pxt.Table) -> None:
            assert snap.count() == 5
            res = snap.select(snap.id, snap.v, snap.doubled).order_by(snap.id).collect()
            assert res['id'] == [0, 1, 2, 3, 4]
            assert res['v'] == [0, 1, 2, 3, 4]
            assert res['doubled'] == [0, 2, 4, 6, 8]

        verify_snap(snap)

        # insert into the base table
        validate_update_status(
            t.insert({'id': i, 'v': i} for i in range(5, 8)),
            expected_row_counts=RowCountStats(inserted_rows=3),
            expected_cascade_row_counts=RowCountStats(inserted_rows=3),
        )
        assert t.count() == 8
        assert v.count() == 8
        verify_snap(snap)

        # update the base column the view's computed column depends on
        validate_update_status(
            t.update({'v': t.v + 100}),
            expected_row_counts=RowCountStats(updated_rows=8),
            expected_cascade_row_counts=RowCountStats(updated_rows=8),
        )
        assert v.select(v.doubled).order_by(v.id).collect()['doubled'] == [(i + 100) * 2 for i in range(8)]
        verify_snap(snap)

        # delete from the base table
        validate_update_status(
            t.where(t.id >= 5).delete(),
            expected_row_counts=RowCountStats(deleted_rows=3),
            expected_cascade_row_counts=RowCountStats(deleted_rows=3),
        )
        assert v.count() == 5
        verify_snap(snap)

        # the snapshot survives a metadata reload unchanged
        _ = reload_tester.run_query(snap.select(snap.id, snap.v, snap.doubled).order_by(snap.id))
        reload_tester.run_reload_test()
        verify_snap(pxt.get_table(p('snap')))

    def test_base_column_access_via_snapshot(self, db_root: DatabaseRoot) -> None:
        # A base-table column reached through a snapshot of a (mutable) view must resolve to the snapshot's base version
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'id': pxt.Int | None, 'val': pxt.Int | None})
        validate_update_status(t.insert({'id': i, 'val': i} for i in range(5)), expected_rows=5)
        v = pxt.create_view(p('v'), t)  # mutable view; `val` is inherited from the base table
        snap = pxt.create_snapshot(p('snap'), v)

        validate_update_status(t.update({'val': t.val + 100}))
        assert sorted(v.select(v.val).collect()['val']) == [100, 101, 102, 103, 104]  # live view tracks the base

        snap_result = [0, 1, 2, 3, 4]
        assert sorted(snap.select(snap.val).collect()['val']) == snap_result
        assert sorted(row['val'] for row in snap.select(snap.val).head(n=100)) == snap_result
        assert snap.count() == 5

    def test_multiple_snapshot_paths(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = create_test_tbl(p('test_tbl'))
        c4 = t.select(t.c4).order_by(t.c2).collect().to_pandas()['c4']
        orig_c3 = t.select(t.c3).order_by(t.c2).collect().to_pandas()['c3']
        v = pxt.create_view(p('v'), base=t, additional_columns={'v1': t.c3 + 1})
        s1 = pxt.create_snapshot(p('s1'), v)
        t.drop_column('c4')
        # s2 references the same view version as s1, but a different version of t (due to a schema change)
        s2 = pxt.create_view(p('s2'), v, is_snapshot=True)  # Test alternate syntax; equiv. pxt.create_snapshot('s2', v)
        t.update({'c6': {'a': 17}})
        # s3 references the same view version as s2, but a different version of t (due to a data change)
        s3 = pxt.create_snapshot(p('s3'), v)
        t.update({'c3': t.c3 + 1})
        # s4 references different versions of t and v
        s4 = pxt.create_snapshot(p('s4'), v)

        def assert_c4_inaccessible(tbl: pxt.Table) -> None:
            # c4 was dropped from the base after this snapshot/view path was created. A local catalog detects this
            # at attribute-access time; a proxy catalog tolerates stale metadata between operations and detects it
            # at the next operation boundary (here, collect()). Either is acceptable.
            try:
                query = tbl.select(tbl.c4)
            except AttributeError:
                return
            with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Column was dropped'):
                query.collect()

        def validate(t: pxt.Table, v: pxt.Table, s1: pxt.Table, s2: pxt.Table, s3: pxt.Table, s4: pxt.Table) -> None:
            # c4 is only visible in s1
            _ = s1.c4
            assert np.all(s1.select(s1.c4).order_by(s1.c2).collect().to_pandas()['c4'] == c4)
            assert_c4_inaccessible(t)
            assert_c4_inaccessible(v)
            assert_c4_inaccessible(s2)
            assert_c4_inaccessible(s3)
            assert_c4_inaccessible(s4)

            # c3
            assert np.all(t.select(t.c3).order_by(t.c2).collect().to_pandas()['c3'] == orig_c3 + 1)
            assert np.all(s1.select(s1.c3).order_by(s1.c2).collect().to_pandas()['c3'] == orig_c3)
            assert np.all(s2.select(s2.c3).order_by(s2.c2).collect().to_pandas()['c3'] == orig_c3)
            assert np.all(s3.select(s3.c3).order_by(s3.c2).collect().to_pandas()['c3'] == orig_c3)
            assert np.all(s4.select(s4.c3).order_by(s4.c2).collect().to_pandas()['c3'] == orig_c3 + 1)

            # v1
            assert np.all(
                v.select(v.v1).order_by(v.c2).collect().to_pandas()['v1']
                == t.select(t.c3).order_by(t.c2).collect().to_pandas()['c3'] + 1
            )
            assert np.all(s1.select(s1.v1).order_by(s1.c2).collect().to_pandas()['v1'] == orig_c3 + 1)
            assert np.all(s2.select(s2.v1).order_by(s2.c2).collect().to_pandas()['v1'] == orig_c3 + 1)
            assert np.all(s3.select(s3.v1).order_by(s3.c2).collect().to_pandas()['v1'] == orig_c3 + 1)
            assert np.all(
                s4.select(s4.v1).order_by(s4.c2).collect().to_pandas()['v1']
                == t.select(t.c3).order_by(t.c2).collect().to_pandas()['c3'] + 1
            )

        validate(t, v, s1, s2, s3, s4)

        # make sure it works after metadata reload
        reload_catalog()
        t, v = pxt.get_table(p('test_tbl')), pxt.get_table(p('v'))
        s1, s2, s3, s4 = pxt.get_table(p('s1')), pxt.get_table(p('s2')), pxt.get_table(p('s3')), pxt.get_table(p('s4'))
        validate(t, v, s1, s2, s3, s4)

    def test_drop_column_in_view_predicate(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None, 'c2': pxt.Int | None})
        _ = pxt.create_snapshot(p('base_snap'), t, additional_columns={'s1': pxt.Int | None})
        v1 = pxt.create_view(p('view1'), t.where(t.c1 % 2 == 0), additional_columns={'vc1': pxt.Int | None})  # uses c1
        v1s = pxt.create_snapshot(p('v1_snap'), v1, additional_columns={'v1s1': v1.c2 + v1.vc1})  # snapshot uses c2
        v2 = pxt.create_view(
            p('view2'), v1.where((v1.c2 + v1.vc1) % 2 == 0), additional_columns={'vc2': pxt.Int | None}
        )  # uses c2
        v2s = pxt.create_snapshot(p('v2_snap'), v2, additional_columns={'v2s1': v2.c1 + v2.vc2})  # snapshot uses c1

        # Create view on snapshot
        _ = pxt.create_view(p('view_snap1'), v1s.where(v1s.c1 % 4 == 0))
        _ = pxt.create_view(p('view_snap2'), v2s.where(v2s.c2 % 4 == 0))

        # Delete first column, only mutable tables will show up in error
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Cannot drop column 'c1' because the following views depend on it",
        ) as e:
            t.drop_column('c1')
        assert 'view1, predicate: c1 % 2 == 0' in str(e.value).lower()
        assert 'v2_snap' not in str(e.value).lower()  # v2_snap uses c1
        assert 'view_snap1' not in str(e.value).lower()

        # Delete 2nd column
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Cannot drop column 'c2' because the following views depend on it",
        ) as e:
            t.drop_column('c2')
        assert 'view2, predicate: (c2 + vc1) % 2 == 0' in str(e.value).lower()
        assert 'v1_snap' not in str(e.value).lower()  # v1_snap uses c2
        assert 'view_snap2' not in str(e.value).lower()

        # Delete view's column
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Cannot drop column 'vc1' because the following views depend on it",
        ) as e:
            v1.drop_column('vc1')
        assert 'view2, predicate: (c2 + vc1) % 2 == 0' in str(e.value).lower()
        assert 'v2_snap' not in str(e.value).lower()
        assert 'view_snap1' not in str(e.value).lower()
        assert 'view_snap2' not in str(e.value).lower()

    def test_unstored_snapshot(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        """Tests that a snapshot of a table with unstored columns is queryable."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None})
        t.add_computed_column(c2=(t.c1 + 1), stored=False)
        t.insert({'c1': i} for i in range(100))
        snap = pxt.create_snapshot(p('snap'), t)
        reload_tester.run_query(snap.order_by(t.c1))
        reload_tester.run_reload_test()

    def test_rename_column(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None, 'c2': pxt.Int | None})

        s1 = pxt.create_snapshot(p('base_snap'), t, additional_columns={'s1': pxt.Int | None})
        v1 = pxt.create_view(p('view_snap'), s1, additional_columns={'v1': pxt.Int | None})

        v2 = pxt.create_view(p('view'), t, additional_columns={'v2': pxt.Int | None})
        s2 = pxt.create_snapshot(p('snap_view'), v2, additional_columns={'s2': pxt.Int | None})

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Cannot rename columns of a snapshot\.'):
            s1.rename_column('s1', 'new_s1')

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Cannot rename columns of a snapshot\.'):
            s2.rename_column('v2', 'new_v2')

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Cannot rename base table column 'c1'"):
            v1.rename_column('c1', 'new_c1')

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r"Cannot rename base table column 's1'"):
            v1.rename_column('s1', 'new_s1')

        # should work
        v1.rename_column('v1', 'new_v1')

    # TODO: Currently, comments and custom_metadata are not persisted for pure snapshots.
    # Should we consider snapshots as non-pure when these are provided?
    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_snapshot_comment(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None})
        s1 = pxt.create_snapshot(
            p('tbl_snapshot'), t, additional_columns={'d': pxt.Int | None}, comment='This is a test snapshot.'
        )
        assert s1.get_metadata()['comment'] == 'This is a test snapshot.'

        reload_catalog(do_reload_catalog)
        s1 = pxt.get_table(p('tbl_snapshot'))
        assert s1.get_metadata()['comment'] == 'This is a test snapshot.'

        # check that raw object JSON comments are rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`comment` must be a string'):
            pxt.create_snapshot(
                p('tbl_snapshot_invalid'),
                t,
                additional_columns={'d': pxt.Int | None},
                comment={'comment': 'This is a test snapshot.'},  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_snapshot_custom_metadata(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        custom_metadata = {'key1': 'value1', 'key2': 2, 'key3': [1, 2, 3]}
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None})
        s1 = pxt.create_snapshot(
            p('tbl_snapshot'), t, additional_columns={'d': pxt.Int | None}, custom_metadata=custom_metadata
        )
        assert s1.get_metadata()['custom_metadata'] == custom_metadata

        reload_catalog(do_reload_catalog)
        s1 = pxt.get_table(p('tbl_snapshot'))
        assert s1.get_metadata()['custom_metadata'] == custom_metadata

        # check that invalid JSON user metadata are rejected
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT):
            pxt.create_snapshot(
                p('tbl_snapshot_invalid'), t, additional_columns={'d': pxt.Int | None}, custom_metadata={'key': set}
            )

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_snapshot_column_custom_metadata(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        custom_metadata = {'key1': 'value1', 'key2': 2, 'key3': [1, 2, 3]}
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None})
        s = pxt.create_snapshot(
            p('tbl_snapshot'), t, additional_columns={'d': {'type': pxt.Int | None, 'custom_metadata': custom_metadata}}
        )
        assert s.get_metadata()['columns']['d']['custom_metadata'] == custom_metadata

        reload_catalog(do_reload_catalog)
        s = pxt.get_table(p('tbl_snapshot'))
        assert s.get_metadata()['columns']['d']['custom_metadata'] == custom_metadata

        # check that invalid JSON user metadata are rejected for columns
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='`custom_metadata` must be JSON-serializable'):
            pxt.create_snapshot(
                p('tbl_snapshot_invalid'),
                t,
                additional_columns={'d': {'type': pxt.Int | None, 'custom_metadata': {'key': set}}},
            )

    @pytest.mark.parametrize('do_reload_catalog', [False, True], ids=['no_reload_catalog', 'reload_catalog'])
    def test_snapshot_column_comment(self, db_root: DatabaseRoot, do_reload_catalog: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c': pxt.Int | None})
        s = pxt.create_snapshot(
            p('tbl_snapshot'),
            t,
            additional_columns={'d': {'type': pxt.Int | None, 'comment': 'This is a test column.'}},
        )
        assert s.get_metadata()['columns']['d']['comment'] == 'This is a test column.'

        reload_catalog(do_reload_catalog)
        s = pxt.get_table(p('tbl_snapshot'))
        assert s.get_metadata()['columns']['d']['comment'] == 'This is a test column.'

        # check that raw object JSON comments are rejected for columns
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match="'comment' must be a string"):
            pxt.create_snapshot(
                p('tbl_snapshot_invalid'),
                t,
                additional_columns={'d': {'type': pxt.Int | None, 'comment': {'comment': 'This is a test column.'}}},  # type: ignore[dict-item]
            )

    @pytest.mark.parametrize('load_order', ['base_first', 'snapshot_first'])
    def test_load_snapshot_with_dropped_cols(self, db_root: DatabaseRoot, load_order: str) -> None:
        """
        Create a table and take a snapshot. Then drop some columns.
        Validate that after loading both (in either order) everything works as intended.
        """
        p = db_root.make_catalog_path
        tbl = create_test_tbl(p('test'))
        pxt.create_snapshot(p('snap'), tbl)

        tbl.drop_column(tbl.c1)
        tbl.drop_column(tbl.c1n)
        tbl.drop_column(tbl.c8)

        reload_catalog()

        if load_order == 'base_first':
            tbl = pxt.get_table(p('test'))
            snap = pxt.get_table(p('snap'))
        else:
            assert load_order == 'snapshot_first'
            snap = pxt.get_table(p('snap'))
            tbl = pxt.get_table(p('test'))

        with pytest.raises(AttributeError, match='Unknown column'):
            _ = tbl.select(tbl.c1).limit(1).collect()
        _ = tbl.select(tbl.c2).limit(1).collect()
        _ = snap.select(snap.c1, snap.c1n, snap.c2, snap.c8).limit(1).collect()
