import sys
import threading
import time
import traceback
from typing import Callable, Sequence

import pytest

import pixeltable as pxt
from pixeltable.catalog import RowCountStats
from pixeltable.utils.fault_injection import FaultLocation

from .coordinator import MultiThreadedScenario
from .fault_injection import BlockFault
from .utils import DatabaseRoot, DummyIterator, pxt_raises, run_workers, validate_update_status


@pxt.udf
def _make_label(s: str) -> str:
    return f'lbl_{s}'


@pxt.udf
def _combine(n: int, double: int, s: str) -> str:
    return f'{s}:{n}:{double}'


class TestConcurrentOps:
    def _assert_no_errors(self, errors: Sequence[tuple[int, BaseException] | BaseException]) -> None:
        for error in errors:
            if isinstance(error, tuple):
                thread, exc = error
                threadmsg = f' from thread {thread}'
            else:
                exc = error
                threadmsg = ''
            print(f'======= Exception {threadmsg} ======')
            traceback.print_exception(exc, file=sys.stdout)
        assert len(errors) == 0, (
            f'There were {len(errors)} exception(s) on concurrent threads; stack traces printed above.'
        )

    @pytest.mark.parametrize('num_threads,rows_per_thread', [(4, 100)])
    def test_concurrent_insert_and_select(
        self, db_root: DatabaseRoot, is_data_versioned: bool, num_threads: int, rows_per_thread: int
    ) -> None:
        """Verify that concurrent inserts and selects from multiple threads work correctly."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test_concurrent'),
            {'thread_id': pxt.Int, 'row_idx': pxt.Int, 'value': pxt.Int},
            _is_data_versioned=is_data_versioned,
        )
        t.add_computed_column(doubled=t.value * 2)
        t.add_computed_column(offset=t.value + 100)

        errors: list[Exception] = []
        select_counts: list[int] = []
        lock = threading.Lock()

        def worker(tid: int) -> None:
            try:
                for i in range(rows_per_thread):
                    status = t.insert([{'thread_id': tid, 'row_idx': i, 'value': tid * 1000 + i}])
                    validate_update_status(status, expected_rows=1)
                    if (i + 1) % 5 == 0:
                        rows = t.select().collect()
                        with lock:
                            select_counts.append(len(rows))
            except Exception as e:
                with lock:
                    errors.append(e)

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self._assert_no_errors(errors)

        result = t.select(t.thread_id, t.row_idx, t.value, t.doubled, t.offset).collect()
        assert len(result) == num_threads * rows_per_thread

        for row in result:
            assert row['doubled'] == row['value'] * 2
            assert row['offset'] == row['value'] + 100

        assert all(c >= 0 for c in select_counts)

    def test_concurrent_writes_with_views(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Each concurrent writer propagates only its own changes to the views."""
        p = db_root.make_catalog_path
        num_threads, rows_per_thread = 4, 20
        t = pxt.create_table(
            p('t_writes'), {'id': pxt.Int, 'value': pxt.Int}, primary_key='id', _is_data_versioned=is_data_versioned
        )
        v = pxt.create_view(p('t_writes_view'), t.where(t.value % 2 == 0), additional_columns={'doubled': t.value * 2})
        vv = pxt.create_view(p('t_writes_view_view'), v, additional_columns={'tripled': v.value * 3})
        errors: list[Exception] = []
        lock = threading.Lock()

        def worker(tid: int) -> None:
            try:
                ids = range(tid * rows_per_thread, (tid + 1) * rows_per_thread)
                for i in ids:
                    status = t.insert([{'id': i, 'value': i}])
                    validate_update_status(status, expected_row_counts=RowCountStats(inserted_rows=1))
                # moves every row of this thread in or out of the views
                status = t.update({'value': t.value + 1}, where=(t.id >= ids.start) & (t.id < ids.stop))
                validate_update_status(status, expected_row_counts=RowCountStats(updated_rows=rows_per_thread))
                status = t.delete(where=t.id == ids.start)
                validate_update_status(status, expected_row_counts=RowCountStats(deleted_rows=1))
            except Exception as e:
                with lock:
                    errors.append(e)

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self._assert_no_errors(errors)

        expected = sorted(
            (i, i + 1)
            for tid in range(num_threads)
            for i in range(tid * rows_per_thread + 1, (tid + 1) * rows_per_thread)
            if (i + 1) % 2 == 0
        )
        assert sorted((r['id'], r['value']) for r in v.select(v.id, v.value).collect()) == expected
        assert sorted(r['doubled'] for r in v.select(v.doubled).collect()) == sorted(val * 2 for _, val in expected)
        assert sorted(r['tripled'] for r in vv.select(vv.tripled).collect()) == sorted(val * 3 for _, val in expected)

    # TODO(PXT-1947): Handle concurrent updates to different inputs of the same view predicate.
    @pytest.mark.skip(reason='Known problem with operational tables PXT-1947')
    @pytest.mark.db_roots('local', reason='fault injection, thread coordination')
    def test_concurrent_writes_to_filter_inputs_of_view(self, uses_db: None, fault_injection: None) -> None:
        """Concurrent writes to a base table and to its view each change one input of a child view's filter.

        Each write propagates under its own REPEATABLE READ snapshot, which doesn't see the other's write, so neither
        loads the row that satisfies the filter after both commit.
        """
        t = pxt.create_table('t', {'x': pxt.Int}, _is_data_versioned=False)
        t.insert([{'x': 0}])
        v = pxt.create_view('v', t, additional_columns={'y': pxt.Int | None})
        v.update({'y': 0})
        w = pxt.create_view('w', v.where((v.x > 0) & (v.y > 0)))

        # pause each write after its own row writes, before it propagates and commits
        block_t = BlockFault(filter=lambda kwargs: kwargs['tbl_id'] == t._id)
        block_v = BlockFault(filter=lambda kwargs: kwargs['tbl_id'] == v._id)
        loc = FaultLocation.TABLE_VERSION_BEFORE_PROPAGATE_TO_VIEWS
        (
            MultiThreadedScenario()
            .then_inject_fault(thread_id=0, loc=loc, fault=block_t)
            .then_run_until(thread_id=0, name='update t.x', event=block_t.reached, fn=lambda: t.update({'x': 1}))
            .then_inject_fault(thread_id=1, loc=loc, fault=block_v)
            .then_run_until(thread_id=1, name='update v.y', event=block_v.reached, fn=lambda: v.update({'y': 1}))
            .then_unblock(thread_id=2, fault=block_t)
            .then_unblock(thread_id=2, fault=block_v)
            .execute()
        )

        res = v.select(v.x, v.y).collect()
        assert (res['x'], res['y']) == ([1], [1])
        assert w.count() == 1

    NUM_THREADS = 4
    ITERATIONS = 20

    def test_shared_query(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t1'), {'a': pxt.Int, 'b': pxt.Int})
        validate_update_status(t.insert([{'a': i, 'b': i * 10} for i in range(100)]), expected_rows=100)

        q = t.where(t.a >= 50).select(t.a, t.b)

        def worker1(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                rows = q.collect()
                assert len(rows) == 50
                assert all(row['a'] >= 50 for row in rows)
                assert all(row['b'] == row['a'] * 10 for row in rows)

        errors = run_workers(worker1, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

        q = t.where(t.a > 50).select(sum_ab=t.a + t.b, double_a=t.a * 2).order_by(t.a)

        def worker2(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                rows = q.collect()
                assert len(rows) == 49
                # rows are ordered by a; first row has a=51, b=510
                assert rows[0]['double_a'] == 102
                assert rows[0]['sum_ab'] == 51 + 510

        errors = run_workers(worker2, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_shared_query_extended(self, db_root: DatabaseRoot) -> None:
        """A Query built on the main thread can be extended on a worker thread via builder methods."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t_ext'), {'a': pxt.Int, 'b': pxt.Int})
        validate_update_status(t.insert([{'a': i, 'b': i * 10} for i in range(100)]), expected_rows=100)
        base = t.where(t.a >= 50).select(t.a, t.b)
        a_ref = t.a

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                rows = base.order_by(a_ref).limit(10).collect()
                assert len(rows) == 10
                assert rows[0]['a'] == 50

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_shared_colrefs(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t4'), {'a': pxt.Int, 'b': pxt.Int})
        validate_update_status(t.insert([{'a': i, 'b': i * 10} for i in range(100)]), expected_rows=100)
        a_ref = t.a
        b_ref = t.b

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                rows = t.select(a_ref, b_ref).collect()
                assert len(rows) == 100

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_shared_view_query1(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t5_base'), {'a': pxt.Int})
        validate_update_status(t.insert([{'a': i} for i in range(100)]), expected_rows=100)
        v = pxt.create_view(p('t5_view'), t.where(t.a >= 50))

        q = v.select(v.a)

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                rows = q.collect()
                assert len(rows) == 50

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_shared_view_query2(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t6_base'), {'n': pxt.Int})
        validate_update_status(t.insert([{'n': 3}, {'n': 5}]), expected_rows=2)
        iv = pxt.create_view(p('t6_iter_view'), t, iterator=DummyIterator(t.n))

        q = iv.select(iv.out1, iv.out2)

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                rows = q.collect()
                assert len(rows) == 3 + 5

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_non_collect_queries(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t10'), {'a': pxt.Int})
        validate_update_status(t.insert([{'a': i} for i in range(20)]), expected_rows=20)
        q = t.where(t.a >= 5).select(t.a)

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                assert q.count() == 15
                assert len(q.head(5)) == 5
                assert len(q.show(5)) == 5
                assert len(q.tail(5)) == 5

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_shared_query_udf(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t15'), {'a': pxt.Int})
        validate_update_status(t.insert([{'a': i} for i in range(50)]), expected_rows=50)

        @pxt.query
        def find_range(lower: int, upper: int) -> pxt.Query:
            return t.where((t.a >= lower) & (t.a <= upper)).select(t.a)

        # driver with varying centers; each [center-5, center+5] stays inside [0, 49] and contains
        # exactly 11 values so every per-row inner invocation has a deterministic length
        driver = pxt.create_table(p('t15_driver'), {'center': pxt.Int})
        n_rows = 10
        validate_update_status(driver.insert([{'center': i % 40 + 5} for i in range(n_rows)]), expected_rows=n_rows)

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                result = driver.select(rows=find_range(driver.center - 5, driver.center + 5)).collect()
                assert len(result) == n_rows
                assert all(len(result[i, 'rows']) == 11 for i in range(n_rows))

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_shared_query_udf_cross_table(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t15x'), {'a': pxt.Int})
        validate_update_status(t.insert([{'a': i} for i in range(50)]), expected_rows=50)

        @pxt.query
        def find_range(lower: int, upper: int) -> pxt.Query:
            return t.where((t.a >= lower) & (t.a <= upper)).select(t.a)

        driver = pxt.create_table(p('t15x_driver'), {'center': pxt.Int})
        n_rows = 10
        validate_update_status(driver.insert([{'center': i % 40 + 5} for i in range(n_rows)]), expected_rows=n_rows)

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                result = driver.select(rows=find_range(driver.center - 5, driver.center + 5)).collect()
                assert len(result) == n_rows
                assert all(len(result[i, 'rows']) == 11 for i in range(n_rows))

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_concurrent_insert_if_exists(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Concurrent insert(if_exists='ignore') calls with the same keys insert each key once."""
        p = db_root.make_catalog_path
        t = pxt.create_table(
            p('test'), {'id': pxt.Int, 'name': pxt.String}, primary_key='id', _is_data_versioned=is_data_versioned
        )
        rows = [{'id': i, 'name': str(i)} for i in range(500)]
        statuses: list[pxt.UpdateStatus] = []
        lock = threading.Lock()

        def worker(_tid: int) -> None:
            for start in range(0, len(rows), 50):
                status = t.insert(rows[start : start + 50], if_exists='ignore')
                with lock:
                    statuses.append(status)

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)
        assert t.count() == len(rows)
        assert sum(status.num_rows for status in statuses) == len(rows)
        assert sum(status.row_count_stats.skipped_rows for status in statuses) == (self.NUM_THREADS - 1) * len(rows)

    def test_concurrent_select_insert(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """
        Concurrent threads doing select and insert operations on the same table.

        Also exercises limit/offset under plan caching: a literal-limit/offset SqlNode path,
        and a query-template-with-Variable-limit path that flows through an SQL bindparam in
        LIMIT. Each reader iteration runs both shapes so plan invalidation across writer
        commits is exercised on plans that include limit/offset. On an operational table, inserts
        don't create a new version, so the cached plans are reused across writer commits instead.

        TODO: programmatic validation of plan reuse (cache-hit count)
        """
        p = db_root.make_catalog_path
        n0 = 20
        t = pxt.create_table(
            p('t_reader_writer'), {'id': pxt.Int, 'val': pxt.String, 'n': pxt.Int}, _is_data_versioned=is_data_versioned
        )
        t.add_computed_column(s_double=t.n * 2)
        t.add_computed_column(s_label=_make_label(t.val))
        t.add_computed_column(u_sum=t.n + t.s_double, stored=False)
        t.add_computed_column(u_check=_combine(t.n, t.s_double, t.val), stored=False)

        validate_update_status(t.insert([{'id': i, 'val': f'v{i}', 'n': i} for i in range(n0)]), expected_rows=n0)

        @pxt.query
        def top_ids(k: int) -> pxt.Query:
            return t.order_by(t.id).select(t.id).limit(k)

        # The writer sleeps longer than the reader between operations so the reader hits stretches where
        # the table version is unchanged and the cached plan is reused.

        n_writers = 2
        writes_per_writer = self.ITERATIONS
        reader_iterations = self.ITERATIONS * 4
        limit_k = 5
        offset_j = 3

        def writer(tid: int) -> None:
            for i in range(writes_per_writer):
                row_id = n0 + tid * writes_per_writer + i
                status = t.insert([{'id': row_id, 'val': f'v{row_id}', 'n': row_id}])
                validate_update_status(status, expected_rows=1)
                time.sleep(0.05)

        def reader(_tid: int) -> None:
            prev_len = 0
            prev_ids: set[int] = set()
            for _ in range(reader_iterations):
                rows = t.select(t.id, t.val, t.n, t.s_double, t.s_label, t.u_sum, t.u_check).collect()
                cur_len = len(rows)
                cur_ids = {row['id'] for row in rows}
                assert cur_len >= prev_len
                assert prev_ids.issubset(cur_ids)
                assert all(row['s_double'] == row['n'] * 2 for row in rows)
                assert all(row['s_label'] == f'lbl_{row["val"]}' for row in rows)
                assert all(row['u_sum'] == row['n'] + row['s_double'] for row in rows)
                assert all(row['u_check'] == f'{row["val"]}:{row["n"]}:{row["s_double"]}' for row in rows)
                prev_len = cur_len
                prev_ids = cur_ids

                # Literal limit/offset
                limited_rows = t.order_by(t.id).select(t.id, t.s_double).limit(limit_k, offset=offset_j).collect()
                assert len(limited_rows) <= limit_k
                expected_ids = sorted(cur_ids)[offset_j : offset_j + limit_k]
                assert [row['id'] for row in limited_rows] == expected_ids
                assert all(row['s_double'] == row['id'] * 2 for row in limited_rows)

                # Variable limit via query template
                template_rows = t.select(top_k=top_ids(limit_k)).limit(1).collect()
                assert len(template_rows) == 1
                top_k_result = template_rows[0]['top_k']
                assert len(top_k_result) == min(limit_k, cur_len)
                assert top_k_result == sorted(cur_ids)[:limit_k]

                time.sleep(0.005)

        errors: list[tuple[int, BaseException]] = []
        lock = threading.Lock()

        def runner(role: str, tid: int, fn: Callable[[int], None]) -> None:
            try:
                fn(tid)
            except BaseException as e:
                with lock:
                    errors.append((tid, e))

        threads = [threading.Thread(target=runner, args=('w', i, writer)) for i in range(n_writers)]
        threads += [threading.Thread(target=runner, args=('r', i, reader)) for i in range(self.NUM_THREADS)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self._assert_no_errors(errors)
        assert t.count() == n0 + n_writers * writes_per_writer

    def test_shared_join(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t1 = pxt.create_table(p('t17_a'), {'id': pxt.Int, 'i': pxt.Int}, _is_data_versioned=is_data_versioned)
        t2 = pxt.create_table(p('t17_b'), {'id': pxt.Int, 'f': pxt.Float}, _is_data_versioned=is_data_versioned)
        validate_update_status(t1.insert([{'id': i, 'i': i} for i in range(20)]), expected_rows=20)
        validate_update_status(t2.insert([{'id': i, 'f': i * 1.5} for i in range(20)]), expected_rows=20)

        q = t1.join(t2, on=t1.id == t2.id, how='inner').select(t1.i, t2.f, out=t1.i + t2.f).order_by(t1.i)

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                rows = q.collect()
                assert len(rows) == 20
                assert all(row['out'] == row['i'] + row['f'] for row in rows)

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_shared_join2(self, db_root: DatabaseRoot) -> None:
        """Table instances from the main thread can be reused in worker threads to create join queries."""
        p = db_root.make_catalog_path
        t1 = pxt.create_table(p('j1'), {'id': pxt.Int})
        t2 = pxt.create_table(p('j2'), {'id': pxt.Int})
        validate_update_status(t1.insert([{'id': i} for i in range(5)]), expected_rows=5)
        validate_update_status(t2.insert([{'id': i} for i in range(5)]), expected_rows=5)

        def worker(_tid: int) -> None:
            assert len(t1.join(t2, on=t1.id == t2.id).collect()) == 5
            assert len(t1.select().join(t2, on=t1.id == t2.id).collect()) == 5

        errors = run_workers(worker, n_threads=1)
        self._assert_no_errors(errors)

    def test_shared_snapshot_query(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t19_base'), {'a': pxt.Int})
        validate_update_status(t.insert([{'a': i} for i in range(20)]), expected_rows=20)
        s = pxt.create_snapshot(p('t19_snap'), t)

        q = s.where(s.a >= 10).select(s.a)

        def worker(_tid: int) -> None:
            for _ in range(self.ITERATIONS):
                assert len(q.collect()) == 10

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

    def test_table_methods(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        """Table read methods and at least one mutating op are usable from a thread other
        than the one that created the handle, concurrently across multiple threads."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('t_xthread'), {'a': pxt.Int, 'keep': pxt.Int}, _is_data_versioned=is_data_versioned)
        validate_update_status(t.insert([{'a': 1, 'keep': 1}]), expected_rows=1)

        def reader(_tid: int) -> None:
            # Read / introspection
            t.get_metadata()
            t.list_views()
            t.columns()
            t.describe()
            t.get_versions()
            t.history()
            t.get_base_table()

            # Query-builder + terminals
            assert len(t.select(t.a).collect()) >= 1
            assert len(t.where(t.a > 0).collect()) >= 1
            assert len(t.order_by(t.a).collect()) >= 1
            assert len(t.limit(10).collect()) >= 1
            assert len(t.distinct().collect()) >= 1
            assert len(t.group_by(t.a).select(t.a).collect()) >= 1
            t.sample(n=1).collect()
            t.head(1)
            t.tail(1)
            t.show(1)
            # ColumnRef via attribute access
            assert t.a is not None

        n_inserts_per_writer = 5

        def writer(tid: int) -> None:
            for i in range(n_inserts_per_writer):
                validate_update_status(t.insert([{'a': tid * 1000 + i, 'keep': 1}]), expected_rows=1)

        def worker(tid: int) -> None:
            # tid 0 mutates; everyone else reads
            (writer if tid == 0 else reader)(tid)

        errors = run_workers(worker, n_threads=self.NUM_THREADS)
        self._assert_no_errors(errors)

        # Final count: initial row + writer's inserts.
        assert t.count() == 1 + n_inserts_per_writer

    def test_insert_after_rename_on_another_thread(self, db_root: DatabaseRoot) -> None:
        """Insert checks rows against the stored schema, not the copy this thread cached before another thread
        renamed a column."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'c1': pxt.Int | None})

        def rename_on_another_thread(old: str, new: str) -> None:
            assert t.columns() == [old]  # this thread now holds the table's metadata
            self._assert_no_errors(run_workers(lambda _tid: t.rename_column(old, new), n_threads=1))

        rename_on_another_thread('c1', 'balloon')
        validate_update_status(t.insert({'balloon': i} for i in range(2)), expected_rows=2)

        rename_on_another_thread('balloon', 'zeppelin')
        with pxt_raises(pxt.ErrorCode.COLUMN_NOT_FOUND, match='Unknown column name balloon'):
            t.insert(balloon=2)
        assert sorted(t.select(t.zeppelin).collect()['zeppelin']) == [0, 1]

    @pytest.mark.parametrize('select', [False, True])
    def test_insert_query_on_another_thread(self, db_root: DatabaseRoot, select: bool) -> None:
        """Inserting another table's rows works on a thread that has not read that table."""
        p = db_root.make_catalog_path
        src = pxt.create_table(p('src'), {'c': pxt.Int | None})
        validate_update_status(src.insert({'c': i} for i in range(3)), expected_rows=3)
        dst = pxt.create_table(p('dst'), {'c': pxt.Int | None})

        source = src.select() if select else src
        errors = run_workers(lambda _tid: validate_update_status(dst.insert(source), expected_rows=3), n_threads=1)
        self._assert_no_errors(errors)
        assert dst.count() == 3
