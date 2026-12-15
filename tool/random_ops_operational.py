"""Random operations on operational tables with a primary key, which grow to millions of rows over a long run.

Usage is the same as for random_ops.py: python -m tool.random_ops_operational <workers> <duration> [-D param=value ...]
"""

import dataclasses
import random
import shutil
import time
from typing import Any

import pixeltable as pxt
from pixeltable.config import Config
from tool.random_ops import INITIAL_ROWS, OpResult, RandomOps, RandomOpsConfig, TableOps, main, success
from tool.random_ops_udfs import slow_scale

# See random_ops.READ_OPS and random_ops.WRITE_OPS
READ_OPS: TableOps = (
    # a point read by primary key, on a few hot keys that all workers write to
    ('query_hot_row', 30),
    # reads that scan the whole table
    ('query', 5),
    ('count_rows', 5),
    # a query that uses the embedding index, if the table has one
    ('similarity_query', 10),
)

WRITE_OPS: TableOps = (
    # point writes by primary key, on a few hot keys that all workers write to
    ('update_hot_row', 15),
    ('reinsert_hot_row', 5),
    ('insert_hot_rows', 10),
    ('upsert_hot_rows', 10),
    # inserts of new keys, which make the tables grow
    ('insert_rows', 30),
    # writes that scan the whole table
    ('update_rows', 10),
    ('delete_rows', 10),
    # schema changes, which take longer as the tables grow
    ('add_data_column', 3),
    ('add_computed_column', 0.5),
    ('drop_column', 2),
    ('add_embedding_index', 0.25),
    ('drop_embedding_index', 0.25),
    ('alter_column_nullable', 0.5),
    ('drop_table', 0.005),
)

KEY_COL = 'id'


@dataclasses.dataclass
class OperationalTableOpsConfig(RandomOpsConfig):
    num_tables: int = 4  # number of tables to maintain (they will be occasionally dropped and recreated)
    num_hot_keys: int = 5  # number of keys (0 ... n-1) that the hot-row ops read and write
    large_insert_freq: float = 0.02  # probability that insert_rows inserts large_insert_rows rows instead of 20 to 49
    large_insert_rows: int = 50_000
    computed_column_delay_us: int = 0  # per-row delay of the columns that add_computed_column adds

    def validate(self) -> str | None:
        if self.num_tables < 1:
            return 'num_tables must be positive'
        if not 1 <= self.num_hot_keys <= len(INITIAL_ROWS):
            return f'num_hot_keys must be between 1 and {len(INITIAL_ROWS)}'
        return None


class OperationalTableOps(RandomOps):
    """
    Runs random operations on operational tables with the primary key `id`.

    The tables use a fixed pool of names, 'op_tbl_0' ... 'op_tbl_{n-1}'. An operation picks one at random, and creates
    it with INITIAL_ROWS (keys 0 ... 49) if it doesn't exist. The tables start small and grow through insert_rows, which
    now and then inserts a large batch of rows, so that a long run reaches millions of rows per table. Since a table
    has to survive long enough to grow, drop_table is rare.

    The operations mix:
    - point reads and writes by key on a few hot keys, which race with each other on the same rows;
    - reads and writes that filter on a non-key column and scan the whole table, which run longer as the table grows;
    - schema changes, which fill every row and block the table for longer as it grows.
    """

    CONFIG_CLS = OperationalTableOpsConfig

    config: OperationalTableOpsConfig
    table_names: tuple[str, ...]

    def __init__(
        self,
        worker_id: int,
        ops: TableOps,
        include_only_ops: list[str],
        exclude_ops: list[str],
        config: RandomOpsConfig,
        *,
        stats_file: str | None = None,
    ) -> None:
        assert isinstance(config, OperationalTableOpsConfig)
        self.table_names = tuple(f'op_tbl_{i}' for i in range(config.num_tables))
        super().__init__(worker_id, ops, include_only_ops, exclude_ops, config, stats_file=stats_file)

    @classmethod
    def table_ops(cls, config: RandomOpsConfig, read_only: bool) -> TableOps:
        return READ_OPS if read_only else READ_OPS + WRITE_OPS

    def make_schema(self) -> dict[str, Any]:
        # a primary key column must be non-nullable
        return {**super().make_schema(), KEY_COL: pxt.Int}

    def get_random_tbl(self, allow_view: bool = True) -> pxt.Table:
        return pxt.create_table(
            random.choice(self.table_names),
            source=[{**row, KEY_COL: row['bc_int']} for row in INITIAL_ROWS],
            schema_overrides=self.make_schema(),
            primary_key=KEY_COL,
            if_exists='ignore',
            _is_data_versioned=False,
        )

    def make_row(self, i: int) -> dict[str, Any]:
        return {**super().make_row(i), KEY_COL: i}

    def hot_keys(self) -> list[int]:
        """Returns a random non-empty subset of the hot keys."""
        return random.sample(range(self.config.num_hot_keys), random.randint(1, self.config.num_hot_keys))

    def query_hot_row(self) -> OpResult:
        t = self.get_random_tbl()
        key = random.randrange(self.config.num_hot_keys)
        rows = t.where(t.id == key).collect()
        return success(f'Collected {len(rows)} rows from {self.tbl_descr(t)} where id == {key}.')

    def update_hot_row(self) -> OpResult:
        t = self.get_random_tbl()
        key = random.randrange(self.config.num_hot_keys)
        status = t.where(t.id == key).update(self.update_params(t))
        return success(f'Updated {status.row_count_stats.updated_rows} rows in {self.tbl_descr(t)} where id == {key}.')

    def reinsert_hot_row(self) -> OpResult:
        t = self.get_random_tbl()
        key = random.randrange(self.config.num_hot_keys)
        status = t.where(t.id == key).delete()
        num_deleted = status.row_count_stats.deleted_rows
        try:
            t.insert([self.make_row(key)])
        except pxt.RequestError as e:
            if e.error_code != pxt.ErrorCode.CONSTRAINT_VIOLATION:
                raise
            # the delete and the insert are separate operations, and another worker inserted the key in between
            return success(
                f'Deleted {num_deleted} rows from {self.tbl_descr(t)} where id == {key}; '
                'another worker re-inserted it first.'
            )
        return success(f'Deleted {num_deleted} rows from {self.tbl_descr(t)} where id == {key}, and re-inserted it.')

    def insert_hot_rows(self) -> OpResult:
        t = self.get_random_tbl()
        keys = self.hot_keys()
        status = t.insert([self.make_row(key) for key in keys], if_exists='ignore')
        return success(
            f'Inserted {status.row_count_stats.inserted_rows} rows into {self.tbl_descr(t)} '
            f'for ids {keys}, skipping the existing ones.'
        )

    def upsert_hot_rows(self) -> OpResult:
        t = self.get_random_tbl()
        keys = self.hot_keys()
        # batch_update() can't update media columns
        rows = [{k: v for k, v in self.make_row(key).items() if k != 'bc_image'} for key in keys]
        try:
            status = t.batch_update(rows, if_not_exists='insert')
        except pxt.RequestError as e:
            if e.error_code != pxt.ErrorCode.CONSTRAINT_VIOLATION:
                raise
            # TODO(PXT-1930): remove once batch_update() handles a key that another worker inserts concurrently
            return success(f'Could not upsert ids {keys} in {self.tbl_descr(t)}: another worker inserted one first.')
        stats = status.row_count_stats
        return success(
            f'Updated {stats.updated_rows} and inserted {stats.inserted_rows} rows in {self.tbl_descr(t)} '
            f'for ids {keys}.'
        )

    def insert_rows(self) -> OpResult:
        t = self.get_random_tbl()
        if random.uniform(0, 1) < self.config.large_insert_freq:
            num_rows = self.config.large_insert_rows
        else:
            num_rows = int(random.uniform(20, 50))
        # a wide range of keys, so that the key ranges of two inserts practically never overlap
        i_start = random.randint(1_000, 2**62)
        rows = [self.make_row(i) for i in range(i_start, i_start + num_rows)]
        start = time.monotonic()
        status = t.insert(rows)
        return success(
            f'Inserted {status.row_count_stats.inserted_rows} rows into {self.tbl_descr(t)} '
            f'in {time.monotonic() - start:.1f}s.'
        )

    def count_rows(self) -> OpResult:
        t = self.get_random_tbl()
        num_rows = t.count()
        free_gib = shutil.disk_usage(Config.get().home).free / 2**30
        return success(f'{self.tbl_descr(t)} has {num_rows} rows; {free_gib:.1f} GiB of disk space is free.')

    def computed_column_expr(self, t: pxt.Table) -> Any:
        return slow_scale(t.bc_int, random.uniform(1.0, 5.0), self.config.computed_column_delay_us)

    def drop_table(self) -> OpResult:
        t = self.get_random_tbl()
        descr = self.tbl_descr(t)  # a dropped handle can't describe itself
        num_rows = t.count()
        pxt.drop_table(t, force=True, if_not_exists='ignore')
        return success(f'Dropped table {descr} with {num_rows} rows.')


if __name__ == '__main__':
    main(OperationalTableOps)
