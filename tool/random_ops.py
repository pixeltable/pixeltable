import dataclasses
import enum
import json
import logging
import os
import random
import re
import shutil
import signal
import sys
import tempfile
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, ClassVar

import numpy as np
import PIL.Image

import pixeltable as pxt
from pixeltable.config import Config
from tool.worker_harness import run_workers


class OpStatus(enum.Enum):
    SUCCESS = 'success'
    EXPECTED_ERROR = 'expected_error'
    UNEXPECTED_ERROR = 'unexpected_error'


@dataclasses.dataclass(frozen=True)
class OpResult:
    status: OpStatus
    msg: str


def success(msg: str) -> OpResult:
    return OpResult(OpStatus.SUCCESS, msg)


# Errors that are expected under concurrent operation; any other exception indicates a failed run.
_EXPECTED_ERROR_PATTERNS = (
    re.compile(r'That Pixeltable operation could not be completed.+'),
    re.compile(r'Table was dropped'),
    re.compile(r'Column was dropped'),
    re.compile(r"Cannot use if_exists=.+ with the same name as one of the view's own ancestors"),
    re.compile(r'Column .+ cannot become nullable: non-nullable columns depend on it.+'),
    re.compile(r'Cannot drop base table column .+'),
    re.compile(r'A schema change is in progress.+'),
)


def is_expected(e: Exception) -> tuple[bool, str]:
    """Returns whether the error is expected, and a sanitized (with variable parts removed) message for stats
    collection."""
    sanitized = str(e).replace('\n', ' ')
    if not isinstance(e, pxt.Error):
        return False, sanitized

    for pattern in _EXPECTED_ERROR_PATTERNS:
        if pattern.match(sanitized):
            return True, pattern.pattern

    return False, sanitized


# (operation_name, weight)
TableOps = tuple[tuple[str, float], ...]

# Table operations that can be performed by RandomTableOps. The probability of selecting an operation is proportional
# to its weight. Read-only workers run only READ_OPS; the other workers run READ_OPS and WRITE_OPS.
READ_OPS: TableOps = (('query', 100),)

WRITE_OPS: TableOps = (
    ('insert_rows', 30),
    ('update_rows', 15),
    ('update_hot_row', 15),
    ('delete_rows', 15),
    ('reinsert_hot_row', 5),
    ('add_data_column', 5),
    ('add_computed_column', 5),
    ('drop_column', 3),
    ('create_view', 5),
    ('rename_view', 5),
    ('alter_column_nullable', 0.5),
    ('drop_view', 1),
    ('drop_table', 0.25),
)

# Table operations that can be performed by OperationalTableOps, in the same way as READ_OPS and WRITE_OPS.
OPERATIONAL_READ_OPS: TableOps = (
    # a point read by primary key, on a few hot keys shared by all workers
    ('query_hot_row', 30),
    # reads that scan the whole table
    ('query', 5),
    ('count_rows', 5),
)

OPERATIONAL_WRITE_OPS: TableOps = (
    # point writes by primary key, on a few hot keys shared by all workers
    ('update_hot_row', 15),
    ('reinsert_hot_row', 5),
    ('insert_hot_rows', 10),
    ('upsert_hot_rows', 10),
    # inserts of new keys, which make the tables grow
    ('insert_rows', 30),
    # writes that scan the whole table
    ('update_rows', 10),
    ('delete_rows', 10),
    # schema changes; add_computed_column fills every row, which takes minutes on a large table
    ('add_data_column', 3),
    ('add_computed_column', 0.01),
    ('drop_column', 2),
    ('alter_column_nullable', 0.5),
    ('drop_table', 0.005),
)

# Basic schema for all tables created by the random ops workloads. Additional columns may be added or removed as the
# script progresses, but the basic columns (bc_*) will always be present.
# For each non-nullable column, the script randomly decides whether to make it nullable.
BASIC_SCHEMA: dict[str, Any] = {
    'bc_string': pxt.String,
    'bc_int': pxt.Int,
    'bc_float': pxt.Float,
    'bc_bool': pxt.Bool,
    'bc_timestamp': pxt.Timestamp,
    'bc_date': pxt.Date,
    'bc_array': pxt.Array | None,
    'bc_json': pxt.Json | None,
    'bc_image': pxt.Image | None,
}


def make_basic_row(i: int) -> dict[str, Any]:
    """Returns a row of BASIC_SCHEMA whose values derive from i, without an array, JSON or image."""
    return {
        'bc_string': f'str_{i}',
        'bc_int': i,
        'bc_float': float(i) * 1.1,
        'bc_bool': i % 3 == 0,
        'bc_timestamp': datetime.now(),
        'bc_date': f'2025-10-{i % 30 + 1:02d}',
        'bc_array': None,
        'bc_json': None,
        'bc_image': None,
    }


# Initial rows to populate a newly created table. These will be augmented by additional rows as the script runs.
INITIAL_ROWS: list[dict[str, Any]] = [make_basic_row(i) for i in range(50)]

# Primes used for selecting rows to update or delete; by filtering on rows modulo a prime, we ensure a distribution
# of filters that are overlapping but not nested.
PRIMES = (23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)


# Configuration options with reasonable default values; they can be tuned via -D commandline parameters.
@dataclasses.dataclass
class RandomOpsConfig:
    num_column_names: int = 100  # number of possible column names (c0 ... c{n-1})
    random_array_freq: float = 0.1  # probability of including an array when inserting a row
    random_json_freq: float = 0.1  # probability of including a JSON object when inserting a row
    random_img_freq: float = 0.1  # probability of including an image when inserting a row
    num_hot_keys: int = 5  # number of keys (0 ... n-1) that the hot-row ops read and write

    def validate(self) -> str | None:
        """Returns an error message if the configuration is invalid."""
        if not 1 <= self.num_hot_keys <= len(INITIAL_ROWS):
            return f'num_hot_keys must be between 1 and {len(INITIAL_ROWS)}'
        return None


@dataclasses.dataclass
class RandomTableOpsConfig(RandomOpsConfig):
    # number of data-versioned and operational base tables to maintain (they will be occasionally dropped and recreated)
    num_versioned_base_tables: int = 4
    num_operational_base_tables: int = 4
    num_view_names: int = 100  # number of possible view names (view_0 ... view_{n-1})

    def validate(self) -> str | None:
        if self.num_versioned_base_tables < 0 or self.num_operational_base_tables < 0:
            return 'num_versioned_base_tables and num_operational_base_tables must be non-negative'
        if self.num_versioned_base_tables + self.num_operational_base_tables == 0:
            return 'at least one of num_versioned_base_tables and num_operational_base_tables must be positive'
        return super().validate()


@dataclasses.dataclass
class OperationalTableOpsConfig(RandomOpsConfig):
    num_tables: int = 4  # number of tables to maintain (they will be occasionally dropped and recreated)
    large_insert_freq: float = 0.02  # probability that insert_rows inserts a batch of large_insert_rows rows
    large_insert_rows: int = 50_000

    def validate(self) -> str | None:
        if self.num_tables < 1:
            return 'num_tables must be positive'
        return super().validate()


class RandomOps:
    """
    Runs random operations of a workload on a single worker.

    A workload subclass defines its operations and their weights in `table_ops()`, its configuration in `CONFIG_CLS`,
    and how an operation picks its table in `get_random_base_tbl()` and, if the workload has views, `get_random_tbl()`.
    This class provides the operations that are common to all workloads, and the machinery to select and run them.

    Optionally, the worker can be read-only, in which case `table_ops()` limits it to running queries (no operations
    that modify table data or schemas).

    At each iteration, the following steps take place:
    - Select a random operation. The operations will occur with varying frequencies as defined in `table_ops()`.
    - Run the operation on a table picked by `get_random_base_tbl()` or `get_random_tbl()`.
    - Capture the outcome of the operation in $PIXELTABLE_HOME/logs/random-ops.log and on the console.
    - Sleep for a short random time (0.1 to 0.5 seconds) before starting the next iteration.
    """

    CONFIG_CLS: ClassVar[type[RandomOpsConfig]]
    # the column that identifies a row in the hot-row ops; its value is the i passed to make_row()
    KEY_COL: ClassVar[str] = 'bc_int'

    logger = logging.getLogger('pixeltable.random_ops')

    config: RandomOpsConfig
    random_ops: list[tuple[float, Callable]]

    worker_id: int
    stats_file: str | None
    _op_counts: dict[str, int]
    _err_counts: dict[str, dict[str, int]]  # op_name -> {sanitized_msg -> count}
    _last_flush_ts: float
    _last_disk_log_ts: float

    def __init__(
        self, worker_id: int, ops: TableOps, config: RandomOpsConfig, *, stats_file: str | None = None
    ) -> None:
        self.worker_id = worker_id
        self.config = config
        self.stats_file = stats_file
        self._op_counts = {name: 0 for name, _ in ops}
        self._err_counts = {}
        self._last_flush_ts = 0.0
        self._last_disk_log_ts = 0.0

        # Initialize random_ops.
        self.random_ops = []
        total_weight = sum(float(weight) for _, weight in ops)
        cumulative_weight = 0.0
        for op_name, weight in ops:
            cumulative_weight += float(weight)
            self.random_ops.append((cumulative_weight / total_weight, getattr(self, op_name)))

        # This is necessary to include worker_id in all (including pixeltable) log records
        class WorkerIdFilter(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                record.worker_id = worker_id
                return True

        log_path = Config.get().home / 'logs' / 'random-ops.log'
        os.makedirs(log_path.parent, exist_ok=True)
        random_ops_log_handler = logging.FileHandler(log_path)
        random_ops_log_handler.setLevel(logging.DEBUG)
        random_ops_log_handler.addFilter(WorkerIdFilter())
        formatter = logging.Formatter(
            '%(asctime)s %(process)d [Worker %(worker_id)02d] %(threadName)s '
            '%(levelname)s %(name)s %(filename)s:%(lineno)d: %(message)s'
        )
        random_ops_log_handler.setFormatter(formatter)

        self.logger.setLevel(logging.DEBUG)
        self.logger.addHandler(random_ops_log_handler)
        self.logger.propagate = False  # prevents double logging to stdout

        logging.getLogger('pixeltable').setLevel(logging.DEBUG)
        logging.getLogger('pixeltable').addHandler(random_ops_log_handler)

        logging.getLogger('sqlalchemy.engine').setLevel(logging.INFO)

    @classmethod
    def table_ops(cls, config: RandomOpsConfig, read_only: bool) -> TableOps:
        """Returns the operations, and their weights, of a worker with the given configuration."""
        raise NotImplementedError

    def get_random_base_tbl(self) -> pxt.Table:
        """Returns a random base table for an operation, creating it if it doesn't exist."""
        raise NotImplementedError

    def get_random_tbl(self) -> pxt.Table:
        """Returns a random base table or view for an operation; the default returns only base tables."""
        return self.get_random_base_tbl()

    def _flush_stats(self, *, force: bool = False) -> None:
        if self.stats_file is None:
            return
        if not force and time.monotonic() - self._last_flush_ts < 5.0:
            return
        with open(self.stats_file, 'w', encoding='utf-8') as f:
            json.dump({'op_counts': self._op_counts, 'err_counts': self._err_counts}, f, indent=2)
        self._last_flush_ts = time.monotonic()

    def _log_free_disk_space(self) -> None:
        """Logs the free disk space every 60 seconds. Only worker 0 logs it, since all workers share the disk."""
        if self.worker_id != 0 or time.monotonic() - self._last_disk_log_ts < 60.0:
            return
        free_gib = shutil.disk_usage(Config.get().home).free / 2**30
        self.logger.info(f'{free_gib:.1f} GiB of disk space is free.')
        self._last_disk_log_ts = time.monotonic()

    def emit(self, op: Callable, result: OpResult) -> None:
        status = result.status.value
        line = f'[{datetime.now()}] [Worker {self.worker_id:02d}] [{op.__name__:19s}] [{status}]: {result.msg}'
        print(line)
        self.logger.info(f'[{op.__name__}] [{result.status.value}]: {result.msg}')

    @classmethod
    def tbl_descr(cls, t: pxt.Table) -> str:
        return f'{t._name()!r} ({t._id.hex[:6]}...)'

    def make_schema(self) -> dict[str, Any]:
        """Generates a schema for the new table based on BASIC_SCHEMA."""
        schema: dict[str, Any] = {}
        for col_name, col_type in BASIC_SCHEMA.items():
            # Randomly make a column nullable; `| None` is idempotent, so this is a no-op for the columns
            # that BASIC_SCHEMA already declares nullable
            schema[col_name] = col_type | None if random.random() < 0.2 else col_type
        return schema

    def query(self) -> OpResult:
        t = self.get_random_tbl()
        num_rows = int(random.uniform(50, 100))
        res = t.sample(n=num_rows).collect()
        return success(f'Collected {len(res)} rows from {self.tbl_descr(t)}.')

    def make_row(self, i: int) -> dict[str, Any]:
        """Returns a new row whose values derive from i."""
        return {
            **make_basic_row(i),
            'bc_array': self.random_array(self.config.random_array_freq),
            'bc_json': self.random_json(self.config.random_json_freq),
            'bc_image': self.random_img(self.config.random_img_freq),
        }

    def insert_batch_size(self) -> int:
        """Returns the number of rows for an insert_rows operation."""
        return int(random.uniform(20, 50))

    def insert_rows(self) -> OpResult:
        t = self.get_random_base_tbl()
        num_rows = self.insert_batch_size()
        # a wide range, so that two inserts practically never make rows with the same i
        i_start = random.randint(1_000, 2**62)
        rows = [self.make_row(i) for i in range(i_start, i_start + num_rows)]

        start = time.monotonic()
        status = t.insert(rows)
        arrays = sum(1 for row in rows if row['bc_array'] is not None)
        jsons = sum(1 for row in rows if row['bc_json'] is not None)
        imgs = sum(1 for row in rows if row['bc_image'] is not None)
        return success(
            f'Inserted {status.row_count_stats.inserted_rows} rows into {self.tbl_descr(t)} '
            f'(with {arrays} arrays, {jsons} jsons, {imgs} images) in {time.monotonic() - start:.1f}s.'
        )

    def random_array(self, freq: float) -> np.ndarray | None:
        r = random.uniform(0, 1)
        if r >= freq:
            return None

        shape = (random.randint(1, 50), random.randint(1, 50))
        dtype = random.choice((np.int64, np.float32, np.bool, np.str_))
        return np.array(np.ones(shape, dtype))

    def random_json(self, freq: float) -> Any:
        r = random.uniform(0, 1)
        if r >= freq:
            return None

        match random.randint(0, 3):
            case 0:
                return {'this': 'is', 'a': 'simple', 'json': 'dict'}
            case 1:
                return ['this', 'is', 'a', 'simple', 'json', 'list']
            case 2:
                return {'json': 'dict', 'with': 'image', 'img': self.random_img(freq=1.0)}
            case 3:
                return {'json': 'dict', 'with': 'array', 'array': self.random_array(freq=1.0)}

    def random_img(self, freq: float) -> pxt.Image | None:
        """Return an image with probability `freq`. 50% of the time it will be an RGB image, 50% RGBA."""
        r = random.uniform(0, 1)
        if r >= freq:
            return None

        if r < freq / 2:
            random_data = np.random.randint(0, 16, size=(128, 128, 3), dtype=np.uint8)
            return PIL.Image.fromarray(random_data, 'RGB')
        else:
            random_data = np.random.randint(0, 16, size=(128, 128, 4), dtype=np.uint8)
            return PIL.Image.fromarray(random_data, 'RGBA')

    def update_params(self, t: pxt.Table) -> dict[str, Any]:
        return {'bc_string': t.bc_string + '_u', 'bc_float': t.bc_float + 1.9, 'bc_bool': ~t.bc_bool}

    def update_rows(self) -> OpResult:
        t = self.get_random_base_tbl()
        p = random.choice(PRIMES)
        # TODO: We should also do updates/deletes that can be carried out without a full table scan.
        status = t.where(t.bc_int % p == 0).update(self.update_params(t))
        return success(
            f'Updated {status.row_count_stats.updated_rows} rows in {self.tbl_descr(t)} where bc_int % {p} == 0.'
        )

    def delete_rows(self) -> OpResult:
        t = self.get_random_base_tbl()
        p = random.choice(PRIMES)
        status = t.where(t.bc_int % p == 0).delete()
        n_del = status.row_count_stats.deleted_rows
        tbl = self.tbl_descr(t)
        return success(f'Deleted {n_del} rows from {tbl} where bc_int % {p} == 0.')

    def update_hot_row(self) -> OpResult:
        t = self.get_random_base_tbl()
        key = random.randrange(self.config.num_hot_keys)
        status = t.where(t[self.KEY_COL] == key).update(self.update_params(t))
        return success(
            f'Updated {status.row_count_stats.updated_rows} rows in {self.tbl_descr(t)} where {self.KEY_COL} == {key}.'
        )

    def reinsert_hot_row(self) -> OpResult:
        t = self.get_random_base_tbl()
        key = random.randrange(self.config.num_hot_keys)
        status = t.where(t[self.KEY_COL] == key).delete()
        num_deleted = status.row_count_stats.deleted_rows
        descr = f'{num_deleted} rows from {self.tbl_descr(t)} where {self.KEY_COL} == {key}'
        try:
            t.insert([self.make_row(key)])
        except pxt.RequestError as e:
            if e.error_code != pxt.ErrorCode.CONSTRAINT_VIOLATION:
                raise
            # the delete and the insert are separate operations, and another worker inserted the key in between
            return success(f'Deleted {descr}; another worker re-inserted it first.')
        return success(f'Deleted {descr}, and re-inserted it.')

    def add_data_column(self) -> OpResult:
        t = self.get_random_tbl()
        n = int(random.uniform(0, self.config.num_column_names))
        cname = f'c{n}'
        try:
            t.add_column(**{cname: pxt.String | None})
        except pxt.AlreadyExistsError as e:
            if e.error_code != pxt.ErrorCode.COLUMN_ALREADY_EXISTS:
                raise
            return success(f'Column {cname!r} already exists in {self.tbl_descr(t)}.')
        return success(f'Added data column {cname!r} to {self.tbl_descr(t)}.')

    def add_computed_column(self) -> OpResult:
        t = self.get_random_tbl()
        n = int(random.uniform(0, self.config.num_column_names))
        cname = f'c{n}'
        start = time.monotonic()
        try:
            t.add_computed_column(**{cname: t.bc_int * random.uniform(1.0, 5.0)})
        except pxt.AlreadyExistsError as e:
            if e.error_code != pxt.ErrorCode.COLUMN_ALREADY_EXISTS:
                raise
            return success(f'Column {cname!r} already exists in {self.tbl_descr(t)}.')
        return success(f'Added computed column {cname!r} to {self.tbl_descr(t)} in {time.monotonic() - start:.1f}s.')

    def drop_column(self) -> OpResult:
        t = self.get_random_tbl()
        cnames = [
            col_name
            for col_name, col in t.get_metadata()['columns'].items()
            if col['defined_in'] == t._name() and col_name not in BASIC_SCHEMA and not col['is_primary_key']
        ]
        if len(cnames) == 0:
            return success(f'No droppable columns in {self.tbl_descr(t)}.')
        cname = random.choice(cnames)
        t.drop_column(cname, if_not_exists='ignore')
        return success(f'Dropped column {cname!r} from {self.tbl_descr(t)}.')

    def drop_table(self) -> OpResult:
        t = self.get_random_base_tbl()
        descr = self.tbl_descr(t)  # a dropped handle can't describe itself
        pxt.drop_table(t, force=True, if_not_exists='ignore')
        return success(f'Dropped table {descr}.')

    def alter_column_nullable(self) -> OpResult:
        t = self.get_random_base_tbl()
        non_nullable_cols = [col_name for col_name in BASIC_SCHEMA if not getattr(t, col_name).col_type.nullable]
        if not non_nullable_cols:
            return success(f'No non-nullable columns to alter in {self.tbl_descr(t)}.')
        col_name = random.choice(non_nullable_cols)
        col_ref = getattr(t, col_name)
        t.alter_column(col_name, type_=col_ref.col_type.copy(nullable=True))
        return success(f'Altered column {col_name!r} to nullable in {self.tbl_descr(t)}.')

    def run_op(self, op: Callable) -> None:
        """Run the given operation once. Capture any "expected" errors and fail fatally on unexpected ones."""
        fatal: Exception | None = None
        try:
            result = op()
        except Exception as e:
            expected, sanitized = is_expected(e)
            if expected:
                result = OpResult(OpStatus.EXPECTED_ERROR, sanitized)
            else:
                result = OpResult(OpStatus.UNEXPECTED_ERROR, sanitized)
                fatal = e

        self._op_counts[op.__name__] += 1
        if result.status != OpStatus.SUCCESS:
            by_msg = self._err_counts.setdefault(op.__name__, {})
            by_msg[result.msg] = by_msg.get(result.msg, 0) + 1
        self._flush_stats()

        self.emit(op, result)
        if fatal is not None:
            raise fatal

    def random_op(self) -> None:
        """Select a random operation and run it once."""
        r = random.uniform(0, 1)
        for cumulative_weight, op in self.random_ops:
            if r < cumulative_weight:
                self.run_op(op)
                return

    def run(self) -> None:
        """Run random table operations indefinitely."""
        while True:
            self.random_op()
            self._log_free_disk_space()
            time.sleep(random.uniform(0.1, 0.5))

    @classmethod
    def run_worker(
        cls,
        worker_id: int,
        read_only: bool,
        include_only_ops: list[str] | None,
        exclude_ops: list[str] | None,
        config_str: str,
        *,
        stats_file: str | None = None,
    ) -> None:
        """Entrypoint for a worker process."""
        os.environ['PIXELTABLE_VERBOSITY'] = '0'
        os.environ['PXTTEST_RANDOM_TBL_OPS'] = str(worker_id)
        config = cls.CONFIG_CLS(**json.loads(config_str))

        ops = tuple(
            (name, weight)
            for name, weight in cls.table_ops(config, read_only)
            if (include_only_ops is None or name in include_only_ops)
            and (exclude_ops is None or name not in exclude_ops)
        )
        worker = cls(worker_id, ops, config, stats_file=stats_file)

        def _handle_sigterm(*_: object) -> None:
            raise SystemExit(0)

        # When the worker process receives SIGTERM from the coordinator, this handler will be executed in the current
        # (main) thread. The finally block below makes sure we flush latest stats before exiting.
        signal.signal(signal.SIGTERM, _handle_sigterm)

        try:
            worker.run()
        except KeyboardInterrupt:
            pass
        finally:
            worker._flush_stats(force=True)


class RandomTableOps(RandomOps):
    """
    Runs random operations on a mix of data-versioned and operational tables, and on views of the data-versioned
    tables.

    The operations will run over a configurable number of base table names. The base tables will be created and dropped
    from time to time, but always using the same fixed pool of names: 'tbl_0' ... 'tbl_{n-1}' for data-versioned
    tables and 'op_tbl_0' ... 'op_tbl_{m-1}' for operational tables. Operational tables have no views, since views of
    operational tables are not supported yet.

    To pick the table for an operation:
    - Select a random base table. If the table does not exist (either because it is the first time it has been
        selected, or because it was recently dropped), it will first be created and populated with some initial data.
    - If the operation supports only base tables, carry out the operation on the selected table.
    - If the operation supports views and the table has at least one view, then: 50% of the time, carry out the
        operation on the selected base table; 50% of the time, carry it out on a random view of the selected table.
    """

    CONFIG_CLS = RandomTableOpsConfig

    config: RandomTableOpsConfig

    @classmethod
    def table_ops(cls, config: RandomOpsConfig, read_only: bool) -> TableOps:
        assert isinstance(config, RandomTableOpsConfig)
        if read_only:
            return READ_OPS
        write_ops = WRITE_OPS
        if config.num_versioned_base_tables == 0:
            # TODO(PXT-1277): keep the view ops once views of operational tables are supported
            write_ops = tuple((name, weight) for name, weight in WRITE_OPS if '_view' not in name)
        return READ_OPS + write_ops

    def get_random_base_tbl(self, allow_operational: bool = True) -> pxt.Table:
        versioned_names = [f'tbl_{i}' for i in range(self.config.num_versioned_base_tables)]
        operational_names = (
            [f'op_tbl_{i}' for i in range(self.config.num_operational_base_tables)] if allow_operational else []
        )
        name = random.choice(versioned_names + operational_names)
        # If the table does not already exist, create it and populate with some initial data
        return pxt.create_table(
            name,
            source=INITIAL_ROWS,
            schema_overrides=self.make_schema(),
            if_exists='ignore',
            _is_data_versioned=name in versioned_names,
        )

    def get_random_tbl(self, allow_operational: bool = True) -> pxt.Table:
        t = self.get_random_base_tbl(allow_operational)
        if random.uniform(0, 1) < 0.5:
            return t  # Return base table 50% of the time
        view = self.get_random_view_of(t)
        return t if view is None else view

    def get_random_view(self) -> pxt.Table | None:
        """Returns a random view of a random data-versioned table, or None if that table has no views."""
        return self.get_random_view_of(self.get_random_base_tbl(allow_operational=False))

    def get_random_view_of(self, t: pxt.Table) -> pxt.Table | None:
        """Returns a random view of t, or None if t has no views."""
        # Occasionally it happens that we get a list of views, but by the time we try to get one of them, it has been
        # dropped by another process. So we keep trying until it succeeds.
        # (At least 99% of the time it succeeds on the first try.)
        while True:
            view_names = t.list_views()
            if len(view_names) == 0:
                return None
            view = pxt.get_table(random.choice(view_names), if_not_exists='ignore')
            if view is not None:
                return view

    def create_view(self) -> OpResult:
        # TODO(PXT-1277): create views of operational tables once they are supported
        t = self.get_random_tbl(allow_operational=False)  # Allows views on views
        n = int(random.uniform(0, self.config.num_view_names))
        vname = f'view_{n}'  # This will occasionally lead to name collisions, which is intended
        p = random.choice(PRIMES)
        pxt.create_view(vname, t.where(t.bc_int % p == 0), if_exists='replace_force')
        return success(f'Created view {vname!r} on {self.tbl_descr(t)}.')

    def rename_view(self) -> OpResult:
        t = self.get_random_view()
        if t is None:
            return success('No views to rename.')
        n = int(random.uniform(0, self.config.num_view_names))
        if f'view_{n}' == t._name():
            n = (n + 1) % self.config.num_view_names  # Ensure new name is different
        new_name = f'view_{n}'  # This will occasionally lead to name collisions, which is intended
        old_descr = self.tbl_descr(t)
        try:
            pxt.move(t._name(), new_name)
        except pxt.AlreadyExistsError as e:
            if e.error_code != pxt.ErrorCode.PATH_ALREADY_EXISTS:
                raise
            return success(f'Cannot rename view {old_descr}: {new_name!r} already exists.')
        except pxt.NotFoundError as e:
            if e.error_code != pxt.ErrorCode.PATH_NOT_FOUND:
                raise
            return success(f'Cannot rename view {old_descr}: it no longer exists.')
        return success(f'Renamed view {old_descr} to {new_name!r}.')

    def drop_view(self) -> OpResult:
        t = self.get_random_view()
        if t is None:
            return success('No views to drop.')
        descr = self.tbl_descr(t)  # a dropped handle can't describe itself
        pxt.drop_table(t, force=True, if_not_exists='ignore')
        return success(f'Dropped view {descr}.')


class OperationalTableOps(RandomOps):
    """
    Runs random operations on operational tables with the primary key `id`.

    The tables use a fixed pool of names, 'op_tbl_0' ... 'op_tbl_{n-1}'. An operation picks one at random, and if it
    doesn't exist, creates it empty and then inserts INITIAL_ROWS (keys 0 ... 49), skipping the keys that other workers
    have inserted since the table was created. The tables start small and grow through insert_rows, which
    now and then inserts a large batch of rows, so that a long run reaches millions of rows per table. Since a table
    has to survive long enough to grow, drop_table is rare.

    The operations mix:
    - point reads and writes by key on a few hot keys, which race with each other on the same rows;
    - reads and writes that filter on a non-key column and scan the whole table, which run longer as the table grows;
    - schema changes, of which add_computed_column fills every row and blocks the table for longer as it grows.
    """

    # TODO: measure and report the latency of each operation at several percentiles
    # TODO: add short reads and writes that don't touch the hot rows, such as lookups by key instead of full scans

    CONFIG_CLS = OperationalTableOpsConfig
    KEY_COL = 'id'

    config: OperationalTableOpsConfig

    @classmethod
    def table_ops(cls, config: RandomOpsConfig, read_only: bool) -> TableOps:
        return OPERATIONAL_READ_OPS if read_only else OPERATIONAL_READ_OPS + OPERATIONAL_WRITE_OPS

    def make_schema(self) -> dict[str, Any]:
        # a primary key column must be non-nullable
        return {**super().make_schema(), self.KEY_COL: pxt.Int}

    def get_random_base_tbl(self) -> pxt.Table:
        name = f'op_tbl_{random.randrange(self.config.num_tables)}'
        t = pxt.get_table(name, if_not_exists='ignore')
        if t is None:
            t = pxt.create_table(
                name, self.make_schema(), primary_key=self.KEY_COL, if_exists='ignore', _is_data_versioned=False
            )
            t.insert([{**row, self.KEY_COL: row['bc_int']} for row in INITIAL_ROWS], if_exists='ignore')
        return t

    def make_row(self, i: int) -> dict[str, Any]:
        return {**super().make_row(i), self.KEY_COL: i}

    def random_hot_keys(self) -> list[int]:
        """Returns a random non-empty subset of the hot keys."""
        return random.sample(range(self.config.num_hot_keys), random.randint(1, self.config.num_hot_keys))

    def query_hot_row(self) -> OpResult:
        t = self.get_random_tbl()
        key = random.randrange(self.config.num_hot_keys)
        rows = t.where(t.id == key).collect()
        return success(f'Collected {len(rows)} rows from {self.tbl_descr(t)} where id == {key}.')

    def insert_hot_rows(self) -> OpResult:
        t = self.get_random_base_tbl()
        keys = self.random_hot_keys()
        status = t.insert([self.make_row(key) for key in keys], if_exists='ignore')
        return success(
            f'Inserted {status.row_count_stats.inserted_rows} rows into {self.tbl_descr(t)} '
            f'for ids {keys}, skipping the existing ones.'
        )

    def upsert_hot_rows(self) -> OpResult:
        t = self.get_random_base_tbl()
        keys = self.random_hot_keys()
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

    def insert_batch_size(self) -> int:
        if random.uniform(0, 1) < self.config.large_insert_freq:
            return self.config.large_insert_rows
        return super().insert_batch_size()

    def count_rows(self) -> OpResult:
        t = self.get_random_tbl()
        num_rows = t.count()
        return success(f'{self.tbl_descr(t)} has {num_rows} rows.')


def _print_op_stats_row(name: str, n_ops: int, n_errs: int) -> None:
    err_pct = (100.0 * n_errs / n_ops) if n_ops > 0 else 0.0
    print(f'{name:<22} {n_ops:>8} {n_errs:>8} {err_pct:>5.0f}%')


def _print_stats(stats_files: list[Path], table_ops: TableOps) -> None:
    total_ops: dict[str, int] = {name: 0 for name, _ in table_ops}
    # op_name -> {sanitized_msg -> count}
    total_err_detail: dict[str, dict[str, int]] = {}
    for path in stats_files:
        if not path.exists():
            raise FileNotFoundError(f'Stats file not found: {path}')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        for op, count in data['op_counts'].items():
            total_ops[op] = total_ops.get(op, 0) + count
        for op, by_msg in data['err_counts'].items():
            dest = total_err_detail.setdefault(op, {})
            for msg, count in by_msg.items():
                dest[msg] = dest.get(msg, 0) + count

    # Table 1: success/error counts per operation
    print('\n==== Per-operation stats ====\n')
    total_errs = {op: sum(by_msg.values()) for op, by_msg in total_err_detail.items()}
    print(f'{"Operation":<22} {"Ops":>8} {"Errors":>8} {"Err%":>6}\n')
    print('-' * 48)
    for name, n_ops in sorted(total_ops.items(), key=lambda item: item[1], reverse=True):
        _print_op_stats_row(name, n_ops, total_errs.get(name, 0))
    print('-' * 48)
    _print_op_stats_row('Total', sum(total_ops.values()), sum(total_errs.values()))
    print()

    print('==== Error stats ====\n')
    # Table 2: error counts by operation and sanitized error message
    rows: list[tuple[str, str, int]] = [
        (op, msg, count) for op, by_msg in total_err_detail.items() for msg, count in by_msg.items()
    ]
    if not rows:
        print('No errors recorded\n')
        return
    rows.sort(key=lambda r: (-r[2], r[0], r[1]))
    msg_width = min(80, max(len(r[1]) for r in rows))
    print(f'{"Operation":<22} {"Count":>8}  {"Error"}\n')
    print('-' * (34 + msg_width))
    for op, msg, count in rows:
        print(f'{op:<22} {count:>8}  {msg}')


def make_parser() -> ArgumentParser:
    parser = ArgumentParser(description='Run random table operations.')
    parser.add_argument('workers', type=int, help='Number of worker processes to start')
    parser.add_argument('duration', type=float, help='Duration to run (in seconds)')
    parser.add_argument(
        '-r', '--read-only-workers', type=int, default=0, help='Number of read-only workers (default: 0)'
    )
    parser.add_argument('--include-only', nargs='+', type=str, help='List of operations to include')
    parser.add_argument('--exclude', nargs='+', type=str, help='List of operations to exclude')
    parser.add_argument(
        '--operational',
        action='store_true',
        help='Run the workload on operational tables with a primary key, which grow to millions of rows in a long run, '
        'instead of the workload on a mix of table types',
    )
    parser.add_argument('-D', action='append', type=str, help='Override config parameter, e.g., -D random_img_freq=1.0')
    return parser


def main() -> None:
    """Runs the workload selected by the commandline on worker processes."""
    # TODO: Also provide a way to adjust the relative weights via commandline.
    parser = make_parser()
    args = parser.parse_args()
    ops_cls: type[RandomOps] = OperationalTableOps if args.operational else RandomTableOps

    if args.workers < 1:
        print('`workers` must be at least 1')
        sys.exit(1)

    if args.read_only_workers < 0 or args.read_only_workers > args.workers:
        print('--read-only-workers must be between 0 and `workers`')
        sys.exit(1)

    if args.include_only is not None and args.exclude is not None:
        print('Cannot use both --include-only and --exclude')
        sys.exit(1)

    config = ops_cls.CONFIG_CLS()
    if args.D is not None:
        for kv in args.D:
            assert isinstance(kv, str)
            if '=' not in kv:
                print(f'-D: expected param=value format; got: {kv}')
                sys.exit(1)
            name, value = kv.split('=', 1)
            if not hasattr(config, name):
                print(f'-D: unrecognized config parameter: {name}')
                sys.exit(1)
            field = getattr(config, name)
            try:
                setattr(config, name, type(field)(value))
            except Exception as e:
                print(
                    f'-D: error setting config parameter {name!r} '
                    f'(of type `{type(field).__name__}`) to value {value!r}: {e}'
                )
                sys.exit(1)

    config_error = config.validate()
    if config_error is not None:
        print(f'-D: {config_error}')
        sys.exit(1)

    table_ops = ops_cls.table_ops(config, read_only=False)
    op_names = {name for name, _ in table_ops}
    if args.exclude is not None:
        for op_name in args.exclude:
            if op_name not in op_names:
                print(f'--exclude: unrecognized op name: {op_name}')
                sys.exit(1)

    if args.include_only is not None:
        for op_name in args.include_only:
            if op_name not in op_names:
                print(f'--include-only: unrecognized op name: {op_name}')
                sys.exit(1)

    config_dict = dataclasses.asdict(config)
    print(json.dumps(config_dict, indent=4))
    config_str = repr(json.dumps(config_dict))

    # Initialize Pixeltable before the actual test
    print('Running pxt.init()...')
    pxt.init()

    # the module that defines ops_cls is __main__ when it runs with `python -m`; its spec has the importable name
    module_spec = sys.modules[ops_cls.__module__].__spec__
    assert module_spec is not None
    with tempfile.TemporaryDirectory() as tmp_dir:
        stats_files = [Path(tmp_dir) / f'random_ops_stats_{i}.json' for i in range(args.workers)]

        worker_args = [
            [
                '-u',  # run workers with unbuffered stdio to reduce buffering-related log reordering
                '-c',
                f'from {module_spec.name} import {ops_cls.__name__}; '
                f'{ops_cls.__name__}.run_worker({i}, {i >= args.workers - args.read_only_workers}, '
                f'{args.include_only}, {args.exclude}, {config_str}, stats_file={str(stats_files[i])!r})',
            ]
            for i in range(args.workers)
        ]

        run_workers(args.workers, args.duration, worker_args=worker_args)
        _print_stats(stats_files, table_ops)


if __name__ == '__main__':
    main()
