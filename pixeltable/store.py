from __future__ import annotations

import abc
import logging
import re
from typing import Any, Iterator
from uuid import UUID

import psycopg
import sqlalchemy as sql
from sqlalchemy.dialects import postgresql

from pixeltable import catalog, exceptions as excs, telemetry, telemetry_schemas
from pixeltable.catalog.update_status import RowCountStats
from pixeltable.env import Env
from pixeltable.exec import ExecNode
from pixeltable.index.btree import BtreeIndex
from pixeltable.metadata import schema
from pixeltable.runtime import get_runtime
from pixeltable.type_system import sa_type_from_dict
from pixeltable.utils.exception_handler import run_cleanup
from pixeltable.utils.sql import log_explain, log_stmt
from pixeltable.utils.uuid import uuid7

_logger = logging.getLogger(__name__)


class StoreBase:
    """Base class for the store (physical) tables that back Pixeltable tables and views.

    Each Pixeltable table or view is stored as a single store table whose name is derived from the
    table's UUID: ``tbl_<uuid_hex>`` for tables and ``view_<uuid_hex>`` for views.

    **Physical column layout**

    Columns always appear in this order:

    * rowid: identifies a logical row
    * pos_0, pos_1, ..., pos_N (component views only): the position of a component within its parent row
    * v_min (data-versioned tables only): the table version at which the row was inserted
    * v_max (data-versioned tables only): the table version at which the row was deleted. A row is live at version V
      when v_min <= V < v_max.
    * col_0, ..., col_N: user columns, i.e. all stored catalog columns, including cellmd columns, index value and undo
      columns.
    * xact_id (operational tables with mutable views only): the id of the transaction that last inserted or updated
      the row. It is added when the first view is created and dropped with the last one, and comes after the columns
      that existed at that point. See docs/design/view-propagation.md.

    The following column groups are recognized and exposed by this class:

    * rowid columns: rowid, pos_0, ..., pos_N
    * pk columns:

      * data-versioned tables: rowid, pos_0, ..., pos_N, v_min
      * operational tables: rowid, pos_0, ..., pos_N
      * note: at present, the actual primary key constraint is created on operational tables only.

    * system columns:

      * data-versioned tables: rowid, pos_0, ..., pos_N, v_min, v_max
      * operational tables: rowid, pos_0, ..., pos_N
    """

    tbl_version: catalog.TableVersionHandle
    sa_md: sql.MetaData
    sa_tbl: sql.Table | None
    _pk_cols: list[sql.Column]
    # v_min_col and v_max_col exist only on data-versioned tables
    v_min_col: sql.Column | None
    v_max_col: sql.Column | None
    # exists only on operational tables with mutable views
    xact_id_col: sql.Column | None

    # We need to declare a `base` variable here, even though it's only defined for instances of `StoreView`,
    # since it's referenced by various methods of `StoreBase`
    _base: StoreBase | None

    # In my cursory experiments this was the optimal batch size: it was an improvement over 5_000 and there was no real
    # benefit to going higher.
    # TODO: Perform more rigorous experiments with different table structures and OS environments to refine this.
    __INSERT_BATCH_SIZE = 10_000

    _XACT_ID_COL_NAME = 'xact_id'

    def __init__(self, tbl_version: catalog.TableVersion):
        self.tbl_version = tbl_version.handle
        self.sa_md = sql.MetaData()
        self.sa_tbl = None
        self._pk_cols = []
        self.xact_id_col = None

        # we initialize _base lazily, because the base may not exist anymore at this point
        # (but we might still need sa_table to access our store table); do this before create_sa_tbl()
        self._base = None

        # we're passing in tbl_version to avoid a circular call to TableVersionHandle.get()
        self.create_sa_tbl(tbl_version)

    @property
    def base(self) -> StoreBase | None:
        if self._base is None:
            tv = self.tbl_version.get()
            self._base = tv.base.get().store_tbl if tv.base is not None else None
        return self._base

    @classmethod
    def storage_name(cls, tbl_id: UUID, is_view: bool) -> str:
        return f'{"view" if is_view else "tbl"}_{tbl_id.hex}'

    def system_columns(self) -> list[sql.Column]:
        if self.tbl_version.get().is_data_versioned:
            return [*self._pk_cols, self.v_max_col]
        return self._pk_cols

    def pk_columns(self) -> list[sql.Column]:
        return self._pk_cols

    def rowid_columns(self) -> list[sql.Column]:
        if self.tbl_version.get().is_data_versioned:
            return self._pk_cols[:-1]  # exclude v_min
        return self._pk_cols

    def _rowid_col_type(self) -> sql.types.TypeEngine[Any]:
        if self.tbl_version.get().is_data_versioned:
            return sql.BigInteger()
        return sql.UUID()

    @abc.abstractmethod
    def _create_rowid_columns(self) -> list[sql.Column]:
        """Create and return rowid columns"""

    def _create_system_columns(self) -> list[sql.Column]:
        """Create and return system columns"""
        rowid_cols: list[sql.Column]
        if self._store_tbl_exists():
            # derive our rowid Columns from the existing table, without having to access self.base.store_tbl:
            # self.base may not exist anymore (both this table and our base got dropped in the same transaction, and
            # the base was finalized before this table)
            with get_runtime().begin_xact(for_write=False) as conn:
                q = (
                    f'SELECT column_name FROM information_schema.columns WHERE table_name = {self._storage_name()!r} '
                    'ORDER BY ordinal_position'
                )
                # System columns on a data-versioned table: rowid, [pos_0, pos_1, ...], v_min, v_max
                # System columns on an operational table: rowid, [pos_0, pos_1, ...]
                col_names = [row[0] for row in conn.execute(sql.text(q)).fetchall()]
                if len(col_names) == 0:
                    # We can get here if another process dropped this table between the existence
                    # check above and the select from info schema.
                    raise excs.table_was_dropped(self.tbl_version.id)
                # an operational view without stored columns has only rowid columns
                if self.tbl_version.get().is_data_versioned:
                    assert len(col_names) > 1, col_names
                    assert not col_names[-1].startswith('pos_'), col_names

                rowid_cols = []
                for i, col_name in enumerate(col_names):
                    if i == 0:
                        assert col_name == 'rowid', col_names
                        col_type = self._rowid_col_type()
                    elif col_name.startswith('pos_'):
                        col_type = sql.BigInteger()
                    else:
                        # reached user columns
                        break
                    rowid_cols.append(sql.Column(col_name, col_type, nullable=False, autoincrement=False))
        else:
            rowid_cols = self._create_rowid_columns()

        if self.tbl_version.get().is_data_versioned:
            self.v_min_col = sql.Column('v_min', sql.BigInteger, nullable=False)
            self.v_max_col = sql.Column(
                'v_max', sql.BigInteger, nullable=False, server_default=str(schema.Table.MAX_VERSION)
            )
            self._pk_cols = [*rowid_cols, self.v_min_col]
            return [*self._pk_cols, self.v_max_col]
        else:
            self._pk_cols = rowid_cols
            return rowid_cols

    def pk_constraint_name(self, tbl_version: catalog.TableVersion) -> str:
        """Name of the Postgres object enforcing the Pixeltable primary key."""
        return f'pk_idx_{tbl_version.id.hex}'

    @telemetry.spanned('pixeltable.store.create_sa_tbl', level=telemetry.DEBUG)
    def create_sa_tbl(self, tbl_version: catalog.TableVersion | None = None) -> None:
        """Create self.sa_tbl from self.tbl_version."""
        if tbl_version is None:
            tbl_version = self.tbl_version.get()
        system_cols = self._create_system_columns()
        all_cols = system_cols.copy()
        # we captured all columns, including dropped ones: they're still part of the physical table
        for col_md in tbl_version.tbl_md.column_md.values():
            if not col_md.stored:
                continue
            # re-create sql.Column for each stored column, regardless of whether it already has sa_col set:
            # it was bound to the last sql.Table version we created and cannot be reused
            assert col_md.sa_col_type is not None
            store_name = catalog.Column.store_name_from_id(col_md.id)
            # all storage columns are nullable (we deal with null errors in Pixeltable directly)
            sa_col = sql.Column(store_name, sa_type_from_dict(col_md.sa_col_type), nullable=True)
            all_cols.append(sa_col)
            sa_cellmd_col: sql.Column | None = None
            if col_md.stores_cellmd:
                sa_cellmd_col = sql.Column(
                    catalog.Column.cellmd_store_name_from_id(col_md.id), catalog.Column.sa_cellmd_type(), nullable=True
                )
                all_cols.append(sa_cellmd_col)
            if col_md.id in tbl_version.cols_by_id:
                tbl_version.cols_by_id[col_md.id].set_sa_cols(sa_col, sa_cellmd_col)

        self.xact_id_col = None
        if not tbl_version.is_data_versioned and len(tbl_version.mutable_views) > 0:
            self.xact_id_col = sql.Column(
                self._XACT_ID_COL_NAME, sql.BigInteger, nullable=True, server_default=self._current_xact_id_sql()
            )
            all_cols.append(self.xact_id_col)

        if self.sa_tbl is not None:
            # if we're called in response to a schema change, we need to remove the old table first
            self.sa_md.remove(self.sa_tbl)

        idxs: list[sql.Index] = []
        # index for all system columns:
        # - base x view joins can be executed as merge joins
        # - speeds up ORDER BY rowid DESC
        # - allows filtering for a particular table version in index scan
        idx_name = f'sys_cols_idx_{tbl_version.id.hex}'
        idxs.append(sql.Index(idx_name, *system_cols))

        if tbl_version.is_data_versioned:
            # v_min/v_max indices: speeds up base table scans needed to propagate a base table insert or delete
            idx_name = f'vmin_idx_{tbl_version.id.hex}'
            idxs.append(sql.Index(idx_name, self.v_min_col, postgresql_using=Env.get().dbms.version_index_type))
            idx_name = f'vmax_idx_{tbl_version.id.hex}'
            idxs.append(sql.Index(idx_name, self.v_max_col, postgresql_using=Env.get().dbms.version_index_type))

        extra_constraints: list[sql.Constraint] = []
        primary_index = [col for col in tbl_version.cols_by_id.values() if col.is_pk]
        if len(primary_index) > 0:
            pk_name = self.pk_constraint_name(tbl_version)
            if tbl_version.is_data_versioned:
                # partial unique btree on PK columns where v_max = MAX_VERSION (live rows only), with long strings
                # truncated
                pk_idx_exprs: list[sql.ColumnElement] = []
                for col in primary_index:
                    if col.col_type.is_string_type():
                        pk_idx_exprs.append(sql.func.left(col.sa_col, BtreeIndex.MAX_STRING_LEN))
                    else:
                        pk_idx_exprs.append(col.sa_col)
                idxs.append(
                    sql.Index(
                        pk_name,
                        *pk_idx_exprs,
                        unique=True,
                        postgresql_using='btree',
                        postgresql_where=(self.v_max_col == schema.Table.MAX_VERSION),
                    )
                )
            else:
                # On an operational table, PK is represented by a Unique Constraint directly on PK columns.
                extra_constraints.append(
                    sql.UniqueConstraint(*[col.sa_col.name for col in primary_index], name=pk_name)
                )

        if not tbl_version.is_data_versioned:
            # Add a PK constraint for an operational table
            extra_constraints.append(sql.PrimaryKeyConstraint(*[col.name for col in self._pk_cols]))

        self.sa_tbl = sql.Table(self._storage_name(), self.sa_md, *all_cols, *idxs, *extra_constraints)

    @classmethod
    def drop(cls, tbl_id: UUID, is_view: bool) -> None:
        """Drop the store table of the given table id in the current transaction."""
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_store_schema_write_locked(tbl_id)
        conn.execute(sql.text(f'DROP TABLE {cls.storage_name(tbl_id, is_view)}'))

    @classmethod
    def _current_xact_id_sql(cls) -> sql.TextClause:
        # pg_current_xact_id() returns xid8, which has no BRIN operator class and no direct cast to bigint
        return sql.text('(pg_current_xact_id()::text::bigint)')

    def current_xact_id_clause(self) -> sql.ColumnElement[bool]:
        """Return an xact_id predicate that matches the rows inserted or updated in the current transaction."""
        assert self.xact_id_col is not None
        return self.xact_id_col == self._current_xact_id_sql()

    @classmethod
    def add_xact_id_col(cls, tbl_id: UUID, is_view: bool) -> None:
        """Add the xact_id column and its index to the store table, if they don't exist."""
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_store_schema_write_locked(tbl_id)
        store_name = cls.storage_name(tbl_id, is_view)
        col_name = cls._XACT_ID_COL_NAME
        conn.execute(sql.text(f'ALTER TABLE {store_name} ADD COLUMN IF NOT EXISTS {col_name} BIGINT'))
        # set default in a separate statement, in order to avoid filling the new column
        conn.execute(
            sql.text(f'ALTER TABLE {store_name} ALTER COLUMN {col_name} SET DEFAULT {cls._current_xact_id_sql().text}')
        )
        # BRIN rather than B-tree: setting xact_id on every update would otherwise rule out HOT updates, which would
        # make every update write a new entry into every index of the table, including embedding indexes; Postgres 16
        # allows HOT updates of columns that only have BRIN indexes. Transaction ids only grow, so the summary of a
        # page range matches the current transaction only if the range has rows written by it, or is not summarized.
        conn.execute(
            sql.text(f'CREATE INDEX IF NOT EXISTS xact_id_idx_{tbl_id.hex} ON {store_name} USING brin ({col_name})')
        )
        _logger.info(f'Added {col_name} to storage table {store_name}')

    @classmethod
    def drop_xact_id_col(cls, tbl_id: UUID, is_view: bool) -> None:
        """Drop the xact_id column (along with its index) from the store table, if it exists."""
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_store_schema_write_locked(tbl_id)
        store_name = cls.storage_name(tbl_id, is_view)
        conn.execute(sql.text(f'ALTER TABLE {store_name} DROP COLUMN IF EXISTS {cls._XACT_ID_COL_NAME}'))
        _logger.info(f'Dropped {cls._XACT_ID_COL_NAME} from storage table {store_name}')

    @abc.abstractmethod
    def _rowid_join_predicate(self) -> sql.ColumnElement[bool]:
        """Return predicate for rowid joins to all bases"""

    @abc.abstractmethod
    def _storage_name(self) -> str:
        """Return the name of the data store table"""

    @telemetry.spanned('pixeltable.store.count', level=telemetry.DEBUG)
    def count(self) -> int:
        """Return the number of rows visible in self.tbl_version"""
        stmt = sql.select(sql.func.count('*')).select_from(self.sa_tbl)
        if self.tbl_version.get().is_data_versioned:
            stmt = stmt.where(self.v_min_col <= self.tbl_version.get().version)
            stmt = stmt.where(self.v_max_col > self.tbl_version.get().version)
        conn = get_runtime().conn
        result = conn.execute(stmt).scalar_one()
        assert isinstance(result, int)
        return result

    def _store_tbl_exists(self) -> bool:
        """Returns True if the store table exists, False otherwise."""
        with get_runtime().begin_xact(for_write=False) as conn:
            q = (
                'SELECT COUNT(*) FROM pg_catalog.pg_tables '
                f"WHERE schemaname = 'public' AND tablename = {self._storage_name()!r}"
            )
            res = conn.execute(sql.text(q)).scalar_one()
            return res == 1

    def create(self) -> None:
        """Create the store table and its system and user indexes in the current transaction.

        Call once, in the same transaction that inserts the table's metadata.
        """
        conn = get_runtime().conn
        assert conn is not None
        postgres_dialect = sql.dialects.postgresql.dialect()
        create_stmt = sql.schema.CreateTable(self.sa_tbl).compile(dialect=postgres_dialect)
        conn.execute(sql.text(str(create_stmt)))
        for idx in self.sa_tbl.indexes:
            create_idx_stmt = sql.schema.CreateIndex(idx).compile(dialect=postgres_dialect)
            conn.execute(sql.text(str(create_idx_stmt)))
        for idx_id in self.tbl_version.get().idxs:
            _, idx_stmt = self._create_idx_stmt(idx_id)
            conn.execute(sql.text(idx_stmt))

        # Index statement generation attaches Index objects to sa_tbl. Discard them so a transaction retry
        # does not issue duplicate CREATE INDEX statements.
        # TODO(PXT-1271): stop sa_create_stmt() from mutating the store table. That will make this rebuild unnecessary.
        self.create_sa_tbl()

    def _create_idx_stmt(self, idx_id: int) -> tuple[catalog.TableVersion.IndexInfo, str]:
        """Return the index metadata and its CREATE INDEX statement."""
        tv = self.tbl_version.get()
        idx_info = tv.idxs[idx_id]
        assert idx_info.indexed_sa_col.table is self.sa_tbl, idx_info
        return idx_info, str(idx_info.idx.sa_create_stmt(tv._store_idx_name(idx_id), idx_info.indexed_sa_col))

    @classmethod
    def _index_row_size_error(cls, idx_info: catalog.TableVersion.IndexInfo) -> excs.RequestError:
        """Construct the user-facing error for a Postgres 'index row size exceeds maximum' error on idx_info."""
        return excs.RequestError(
            excs.ErrorCode.CONSTRAINT_VIOLATION,
            f'Value too large for the {idx_info.idx.display_name()} index on column {idx_info.col.name!r}',
        )

    @telemetry.spanned('pixeltable.store.create_index', level=telemetry.DEBUG)
    def create_index(self, idx_id: int) -> None:
        """Create the index (if not exists) in the current transaction."""
        idx_info, stmt = self._create_idx_stmt(idx_id)
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.StoreAttrs(index=idx_info.name))
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_store_schema_write_locked(self.tbl_version.id)
        try:
            conn.execute(sql.text(stmt))
        except sql.exc.OperationalError as e:
            if (
                isinstance(idx_info.idx, BtreeIndex)
                and not idx_info.idx.uses_value_col
                and isinstance(e.orig, psycopg.errors.ProgramLimitExceeded)
            ):
                # An existing value in the table is too long for the new b-tree index
                raise self._index_row_size_error(idx_info) from e
            raise

    def drop_index(self, idx_id: int) -> None:
        """Drop the index (if exists) in the current transaction."""
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_store_schema_write_locked(self.tbl_version.id)
        idx_info = self.tbl_version.get().idxs[idx_id]
        store_index_name = self.tbl_version.get()._store_idx_name(idx_id)
        conn.execute(idx_info.idx.sa_drop_stmt(store_index_name))

        # Rebuild the sqlalchemy schema to discard any stray sql.Indexes still linked to it.
        # TODO(PXT-1271): stop sa_create_stmt() from mutating the store table. That will make this rebuild unnecessary.
        self.create_sa_tbl()

    @telemetry.spanned('pixeltable.store.add_column', level=telemetry.DEBUG)
    def add_column(self, col: catalog.Column, if_not_exists: bool) -> None:
        """Add column(s) to the store-resident table based on a catalog column"""
        assert col.is_stored
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.StoreAttrs(column=col.name))
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_store_schema_write_locked(self.tbl_version.id)
        col_type_str = col.sa_col_type.compile(dialect=conn.dialect)
        if_not_exists_clause = 'IF NOT EXISTS' if if_not_exists else ''
        s_txt = (
            f'ALTER TABLE {self._storage_name()} '
            f'ADD COLUMN {if_not_exists_clause} {col.store_name()} {col_type_str} NULL'
        )
        added_storage_cols = [col.store_name()]
        if col.stores_cellmd:
            cellmd_type_str = col.sa_cellmd_type().compile(dialect=conn.dialect)
            s_txt += f' , ADD COLUMN {if_not_exists_clause} {col.cellmd_store_name()} {cellmd_type_str} DEFAULT NULL'
            added_storage_cols.append(col.cellmd_store_name())

        stmt = sql.text(s_txt)
        log_stmt(_logger, stmt)
        conn.execute(stmt)
        self.create_sa_tbl()
        _logger.info(f'Added columns {added_storage_cols} to storage table {self._storage_name()}')

    def drop_column(self, col: catalog.Column, if_exists: bool) -> None:
        """Execute Alter Table Drop Column statement"""
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_store_schema_write_locked(self.tbl_version.id)
        if_exists_clause = 'IF EXISTS' if if_exists else ''
        s_txt = f'ALTER TABLE {self._storage_name()} DROP COLUMN {if_exists_clause} {col.store_name()}'
        if col.stores_cellmd:
            s_txt += f' , DROP COLUMN {if_exists_clause} {col.cellmd_store_name()}'
        stmt = sql.text(s_txt)
        log_stmt(_logger, stmt)
        conn.execute(stmt)

    @telemetry.spanned('pixeltable.store.write_column', nest_children=True)
    def write_column(self, col: catalog.Column, exec_plan: ExecNode, abort_on_exc: bool, fix_hint: str) -> int:
        """Populate store column of a computed column with values produced by an execution plan

        With abort_on_exc, the error for a row that raises ends with fix_hint, the user's next action.

        Returns:
            number of rows with exceptions
        Raises:
            sql.exc.DBAPIError if there was a SQL error during execution
            excs.Error if on_error='abort' and there was an exception during row evaluation
        """
        assert col.get_tbl().id == self.tbl_version.id
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.StoreAttrs(column=col.name))
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_rows_write_locked(self.tbl_version.get())
        num_excs = 0
        num_rows = 0
        # create temp table to store output of exec_plan, with the same primary key as the store table
        tmp_name = f'temp_{self._storage_name()}'
        tmp_pk_cols = tuple(sql.Column(col.name, col.type, primary_key=True) for col in self.pk_columns())
        tmp_val_col = sql.Column(col.sa_col.name, col.sa_col.type)
        tmp_cols = [*tmp_pk_cols, tmp_val_col]
        # add error columns if the store column records errors
        if col.stores_cellmd:
            tmp_cellmd_col = sql.Column(col.sa_cellmd_col.name, col.sa_cellmd_col.type)
            tmp_cols.append(tmp_cellmd_col)
        tmp_col_names = [col.name for col in tmp_cols]

        tmp_tbl = sql.Table(tmp_name, self.sa_md, *tmp_cols, prefixes=['TEMPORARY'])
        tmp_tbl.create(bind=conn)

        row_builder = exec_plan.row_builder

        try:
            table_rows: list[list[Any]] = []
            with exec_plan:
                progress_reporter = exec_plan.ctx.add_progress_reporter(
                    f'Column values written (table {self.tbl_version.get().name!r})', 'rows'
                )

                # insert rows from exec_plan into temp table
                for row_batch in exec_plan:
                    num_rows += len(row_batch)
                    batch_table_rows: list[list[Any]] = []

                    with telemetry.span(
                        'pixeltable.store.build_rows',
                        level=telemetry.DEBUG,
                        **telemetry_schemas.StoreAttrs(rows=len(row_batch)),
                    ):
                        for row in row_batch:
                            if abort_on_exc and row.has_exc():
                                exc = row.get_first_exc()
                                exc_msg = str(exc)
                                guide: excs.GuideTopic = 'tables'
                                if isinstance(exc, excs.Error):
                                    exc_msg = exc.message
                                    if exc.guide is not None:
                                        guide = exc.guide
                                raise excs.RequestError(
                                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                                    f'Error while evaluating computed column {col.name!r} for an existing row:\n'
                                    f'{exc_msg}\n{fix_hint}',
                                    guide=guide,
                                ) from exc
                            table_row, num_row_exc = row_builder.create_store_table_row(row, None, row.pk)
                            num_excs += num_row_exc
                            batch_table_rows.append(table_row)

                    table_rows.extend(batch_table_rows)

                    if len(table_rows) >= self.__INSERT_BATCH_SIZE:
                        self.sql_insert(tmp_tbl, tmp_col_names, table_rows)
                        if progress_reporter is not None:
                            progress_reporter.update(len(table_rows))
                        table_rows.clear()

                if len(table_rows) > 0:
                    self.sql_insert(tmp_tbl, tmp_col_names, table_rows)
                    if progress_reporter is not None:
                        progress_reporter.update(len(table_rows))

                # update store table with values from temp table
                update_stmt = sql.update(self.sa_tbl)
                for pk_col, tmp_pk_col in zip(self.pk_columns(), tmp_pk_cols):
                    update_stmt = update_stmt.where(pk_col == tmp_pk_col)
                update_stmt = update_stmt.values({col.sa_col: tmp_val_col})
                if col.stores_cellmd:
                    update_stmt = update_stmt.values({col.sa_cellmd_col: tmp_cellmd_col})
                log_explain(_logger, update_stmt, conn)
                conn.execute(update_stmt)

        finally:

            def remove_tmp_tbl() -> None:
                self.sa_md.remove(tmp_tbl)
                tmp_tbl.drop(bind=conn)

            run_cleanup(remove_tmp_tbl, raise_error=False)

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.StoreAttrs(rows=num_rows))
        return num_excs

    @telemetry.spanned('pixeltable.store.insert_rows', nest_children=True)
    def insert_rows(
        self,
        exec_plan: ExecNode,
        rowids: Iterator[int] | None = None,
        abort_on_exc: bool = False,
        return_rows: bool = False,
        skip_existing_keys: bool = False,
    ) -> tuple[set[int], RowCountStats, list[dict[str, Any]] | None]:
        """Insert rows into the store table and update the catalog table's md.

        On a data-versioned table the new rows get the table's current version as their v_min.

        With skip_existing_keys, a row of an operational table whose primary key is already in the table is not
        inserted and counts as skipped.

        Returns:
            set of column ids that have exceptions, row count stats, newly inserted rows (if return_rows)
        """
        assert get_runtime().in_xact
        get_runtime().catalog.assert_rows_write_locked(self.tbl_version.get())
        tbl_version = self.tbl_version.get()
        is_data_versioned = tbl_version.is_data_versioned
        v_min = tbl_version.version if is_data_versioned else None
        assert is_data_versioned or rowids is None
        # TODO: total?
        num_excs = 0
        num_rows = 0
        num_conflicts = 0
        cols_with_excs: set[int] = set()
        # a concurrent writer of an operational table can insert a key after the plan looked it up
        on_conflict_skip = skip_existing_keys and not is_data_versioned
        row_builder = exec_plan.row_builder

        store_col_names = row_builder.store_column_names()

        table_rows: list[list[Any]] = []
        inserted_rows: list[dict[str, Any]] = []  # column name -> stored value

        with exec_plan:
            progress_reporter = exec_plan.ctx.add_progress_reporter(
                f'Rows written (table {self.tbl_version.get().name!r})', 'rows'
            )

            for row_batch in exec_plan:
                num_rows += len(row_batch)
                batch_table_rows: list[list[Any]] = []

                # compute batch of rows and convert them into table rows
                with telemetry.span(
                    'pixeltable.store.build_rows',
                    level=telemetry.DEBUG,
                    **telemetry_schemas.StoreAttrs(rows=len(row_batch)),
                ):
                    for row in row_batch:
                        # if abort_on_exc == True, we need to check for media validation exceptions
                        if abort_on_exc and row.has_exc():
                            exc = row.get_first_exc()
                            raise exc

                        pk: tuple[int | UUID, ...]
                        if is_data_versioned:
                            rowid = (next(rowids),) if rowids is not None else row.pk[:-1]
                            pk = (*rowid, v_min)
                        elif tbl_version.is_view:
                            # an operational view inherits rowid from the base row
                            pk = row.pk
                        else:
                            pk = (uuid7(),)
                        assert len(pk) == len(self._pk_cols)
                        table_row, num_row_exc = row_builder.create_store_table_row(row, cols_with_excs, pk)
                        num_excs += num_row_exc

                        batch_table_rows.append(table_row)

                table_rows.extend(batch_table_rows)

                # if a batch is ready for insertion into the database, insert it
                if len(table_rows) >= self.__INSERT_BATCH_SIZE:
                    stored_rows = self.sql_insert(
                        self.sa_tbl, store_col_names, table_rows, skip_existing_keys=on_conflict_skip
                    )
                    num_conflicts += len(table_rows) - len(stored_rows)
                    if progress_reporter is not None:
                        progress_reporter.update(len(stored_rows))
                    if return_rows:
                        inserted_rows.extend(row_builder.create_output_rows(table_rows=stored_rows, has_pk=True))
                    table_rows.clear()

            # insert any remaining rows
            if len(table_rows) > 0:
                stored_rows = self.sql_insert(
                    self.sa_tbl, store_col_names, table_rows, skip_existing_keys=on_conflict_skip
                )
                num_conflicts += len(table_rows) - len(stored_rows)
                if progress_reporter is not None:
                    progress_reporter.update(len(stored_rows))
                if return_rows:
                    inserted_rows.extend(row_builder.create_output_rows(table_rows=stored_rows, has_pk=True))

            num_rows -= num_conflicts
            telemetry_schemas.rows_written.add(
                num_rows, table=self.tbl_version.get().name, table_id=str(self.tbl_version.id)
            )
            row_counts = RowCountStats(
                inserted_rows=num_rows, num_excs=num_excs, skipped_rows=exec_plan.ctx.num_skipped_rows + num_conflicts
            )

            return cols_with_excs, row_counts, (inserted_rows if return_rows else None)

    def sql_insert(
        self,
        sa_tbl: sql.Table,
        store_col_names: list[str],
        table_rows: list[list[Any]],
        *,
        skip_existing_keys: bool = False,
    ) -> list[list[Any]]:
        """Insert table_rows into sa_tbl.

        With skip_existing_keys, a row whose primary key is already in the operational table sa_tbl is not inserted.

        Returns:
            The elements of table_rows that were inserted: all of them, or with skip_existing_keys, those with a new
            primary key.
        """
        assert len(table_rows) > 0
        conn = get_runtime().conn
        params = [dict(zip(store_col_names, table_row)) for table_row in table_rows]
        try:
            with telemetry.span('pixeltable.sa.insert_rows', **telemetry_schemas.StoreAttrs(rows=len(table_rows))):
                if not skip_existing_keys:
                    conn.execute(sql.insert(sa_tbl), params)
                    return table_rows

                assert not self.tbl_version.get().is_data_versioned
                # an operational table's primary key is a unique constraint, and its rowid is a single column
                rowid_cols = self.rowid_columns()
                assert len(rowid_cols) == 1, rowid_cols
                rowid_col = rowid_cols[0]
                stmt = (
                    postgresql.insert(sa_tbl)
                    .on_conflict_do_nothing(constraint=self.pk_constraint_name(self.tbl_version.get()))
                    .returning(sa_tbl.c[rowid_col.name])
                )
                inserted_rowids = {row[0] for row in conn.execute(stmt, params)}
                rowid_idx = store_col_names.index(rowid_col.name)
                return [table_row for table_row in table_rows if table_row[rowid_idx] in inserted_rowids]

        except sql.exc.IntegrityError as e:
            if (
                isinstance(e.orig, psycopg.errors.UniqueViolation)
                and e.orig.diag.constraint_name is not None
                and e.orig.diag.constraint_name == self.pk_constraint_name(self.tbl_version.get())
            ):
                pk_cols = self.tbl_version.get().primary_key_columns()
                detail = e.orig.diag.message_detail or ''
                # Postgres reports the store columns, or an index expression such as left(col_3, 2048)
                match = re.fullmatch(r'Key \(.*?\)=\((.*)\) already exists\.', detail, flags=re.DOTALL)
                if match is not None:
                    detail = f'({", ".join(col.name for col in pk_cols)})=({match[1]}) already exists'
                else:
                    for col in pk_cols:
                        detail = detail.replace(col.store_name(), col.name)
                raise excs.RequestError(
                    excs.ErrorCode.CONSTRAINT_VIOLATION,
                    f'Duplicate primary key value: {detail.rstrip(".")}. To skip the rows whose key exists, pass '
                    "`if_exists='ignore'` to `insert()`; to update them, call "
                    "`batch_update(rows, if_not_exists='insert')`.",
                    guide='tables',
                ) from e
            raise

        except sql.exc.OperationalError as e:
            if isinstance(e.orig, psycopg.errors.ProgramLimitExceeded):
                pk_name = self.pk_constraint_name(self.tbl_version.get())
                if re.search(rf'\b{re.escape(pk_name)}\b', str(e.orig)):
                    pk_col_names = [col.name for col in self.tbl_version.get().primary_key_columns()]
                    raise excs.RequestError(
                        excs.ErrorCode.CONSTRAINT_VIOLATION,
                        f'Primary key value too large for index: the combined size of the insert for columns '
                        f'({", ".join(pk_col_names)}) exceeds the maximum btree index row size',
                    ) from e
            self._raise_if_index_row_too_large(e)
            raise

        # TODO: Inserting directly via psycopg delivers a small performance benefit, but is somewhat fraught due to
        #     differences in the data representation that SQLAlchemy/psycopg expect. The below code will do the
        #     insertion in psycopg and can be used if/when we decide to pursue that optimization.
        # col_names_str = ", ".join(store_col_names)
        # placeholders_str = ", ".join('%s' for _ in store_col_names)
        # stmt_text = f'INSERT INTO {self.sa_tbl.name} ({col_names_str}) VALUES ({placeholders_str})'
        # conn.exec_driver_sql(stmt_text, table_rows)

    @classmethod
    def _update_bind_name(cls, store_col_name: str) -> str:
        """Name of the SQL bind parameter used to supply the value for store_col_name.

        The prefix keeps these from colliding with the parameters SQLAlchemy generates itself.
        """
        return f'_{store_col_name}'

    @classmethod
    def _bind_param(cls, sa_col: sql.Column) -> sql.BindParameter:
        col_type = sa_col.type
        if isinstance(col_type, sql.dialects.postgresql.JSONB):
            # a Python None must be stored as a SQL NULL, not as a JSON 'null'
            # TODO(PXT-1527): declare the store's JSONB columns with none_as_null=True and drop this override
            col_type = sql.dialects.postgresql.JSONB(none_as_null=True)
        return sql.bindparam(cls._update_bind_name(sa_col.name), type_=col_type)

    def _create_update_stmt(self, set_col_names: list[str]) -> sql.Update:
        pk_clause = sql.and_(*[c == self._bind_param(c) for c in self._pk_cols])
        set_clause: dict[str, Any] = {name: self._bind_param(self.sa_tbl.c[name]) for name in set_col_names}
        if self.xact_id_col is not None:
            set_clause[self.xact_id_col.name] = self._current_xact_id_sql()
        return sql.update(self.sa_tbl).where(pk_clause).values(set_clause)

    def update_rows(
        self, exec_plan: ExecNode, set_cols: list[catalog.Column], return_rows: bool = False
    ) -> tuple[set[int], RowCountStats, list[dict[str, Any]] | None]:
        """Update rows of an operational table in place with the rows produced by exec_plan.

        exec_plan produces one row per row to update, identified by its pk. Only the store columns of set_cols
        are written; every other store column retains its current value.

        Returns:
            set of column ids that have exceptions, row count stats, updated rows (if return_rows)
        """
        assert not self.tbl_version.get().is_data_versioned
        get_runtime().catalog.assert_rows_write_locked(self.tbl_version.get())
        num_excs = 0
        num_rows = 0
        cols_with_excs: set[int] = set()
        row_builder = exec_plan.row_builder

        store_col_names = row_builder.store_column_names()
        num_pk_cols = len(self._pk_cols)
        assert store_col_names[:num_pk_cols] == [c.name for c in self._pk_cols]
        set_col_names: set[str] = set()
        for col in set_cols:
            set_col_names.add(col.store_name())
            if col.stores_cellmd:
                set_col_names.add(col.cellmd_store_name())
        set_col_idxs = [i for i, name in enumerate(store_col_names) if i >= num_pk_cols and name in set_col_names]
        assert len(set_col_idxs) == len(set_col_names), (store_col_names, set_col_names)
        param_idxs = [*range(num_pk_cols), *set_col_idxs]
        bind_param_names = [self._update_bind_name(store_col_names[i]) for i in param_idxs]
        # stmt can be None if the plan does not actually update anything in the store.
        # But we still want to execute the plan:
        # - exec_plan records which rows matched for `if_not_exists`
        # - for row counts
        # - for returned rows
        # This is a legitimate use case that is supported by data-versioned tables.
        # With an xact_id column, stmt always runs: view propagation finds the updated rows by their xact_id, even if
        # no store column of this table changes (e.g. when recomputing an unstored column with stored view dependents)
        stmt: sql.Update | None = None
        if len(set_col_idxs) > 0 or self.xact_id_col is not None:
            stmt = self._create_update_stmt([store_col_names[i] for i in set_col_idxs])

        table_rows: list[list[Any]] = []
        bind_params: list[dict[str, Any]] = []
        updated_rows: list[dict[str, Any]] = []

        def flush() -> None:
            nonlocal table_rows, bind_params
            if stmt is not None:
                self._sql_update(stmt, bind_params)
            if return_rows:
                updated_rows.extend(row_builder.create_output_rows(table_rows=table_rows, has_pk=True))
            if progress_reporter is not None:
                progress_reporter.update(len(bind_params))
            table_rows = []
            bind_params = []

        def row_value_to_bind_param(val: Any) -> Any:
            # a JSON null arrives as a SQL construct, which can't be a bind parameter value
            # TODO(PXT-1527): remove once the row builder emits None for JSON nulls
            if isinstance(val, sql.sql.elements.Null):
                return None
            return val

        with exec_plan:
            progress_reporter = exec_plan.ctx.add_progress_reporter(
                f'Rows updated (table {self.tbl_version.get().name!r})', 'rows'
            )

            for row_batch in exec_plan:
                num_rows += len(row_batch)
                with telemetry.span('pixeltable.store.build_rows', level=telemetry.DEBUG, rows=len(row_batch)):
                    for row in row_batch:
                        assert len(row.pk) == num_pk_cols
                        table_row, num_row_exc = row_builder.create_store_table_row(row, cols_with_excs, row.pk)
                        num_excs += num_row_exc
                        if return_rows:
                            table_rows.append(table_row)
                        bind_params.append(
                            {
                                bind_param: row_value_to_bind_param(table_row[param_idx])
                                for bind_param, param_idx in zip(bind_param_names, param_idxs)
                            }
                        )

                if len(bind_params) >= self.__INSERT_BATCH_SIZE:
                    flush()

            if len(bind_params) > 0:
                flush()

        row_counts = RowCountStats(updated_rows=num_rows, num_excs=num_excs)
        return cols_with_excs, row_counts, (updated_rows if return_rows else None)

    def _sql_update(self, stmt: sql.Update, params: list[dict[str, Any]]) -> None:
        assert len(params) > 0
        conn = get_runtime().conn
        try:
            with telemetry.span('pixeltable.sa.update_rows'):
                conn.execute(stmt, params)
        except sql.exc.OperationalError as e:
            self._raise_if_index_row_too_large(e)
            raise

    def _raise_if_index_row_too_large(self, e: sql.exc.OperationalError) -> None:
        """Raise the user-facing error if e is a Postgres 'index row size exceeds maximum' error on this table."""
        if not isinstance(e.orig, psycopg.errors.ProgramLimitExceeded):
            return
        msg = str(e.orig)
        tv = self.tbl_version.get()
        for idx_info in tv.idxs.values():
            store_idx_name = tv._store_idx_name(idx_info.id)
            # \b is a word boundary; it prevents 'idx_1' from matching 'idx_10'
            if re.search(rf'\b{re.escape(store_idx_name)}\b', msg):
                raise self._index_row_size_error(idx_info) from e

    def changed_rows_clause(
        self, bases_to_filter_by: set[UUID], *, match_on_vmin: bool = True
    ) -> sql.ColumnElement[bool]:
        """Match the rows that the current write changed in each listed table, which is this table or one of its
        bases. Join through the live rows of any intervening bases.

        Args:
            bases_to_filter_by: the ids of the tables to match changed rows of; nonempty
            match_on_vmin: for a data-versioned table, if True, match the rows created at its current version,
                otherwise the rows retired at it. An operational table has no retired rows and matches the rows
                written by the current transaction.
        """
        assert len(bases_to_filter_by) > 0
        clauses: list[sql.ColumnElement[bool]] = []
        remaining_ids = set(bases_to_filter_by)
        store: StoreBase | None = self
        while len(remaining_ids) > 0:
            assert store is not None
            tv = store.tbl_version.get()
            if tv.id in remaining_ids:
                if tv.is_data_versioned:
                    clauses.append(store.v_min_col == tv.version if match_on_vmin else store.v_max_col == tv.version)
                else:
                    assert match_on_vmin
                    clauses.append(store.current_xact_id_clause())
                remaining_ids.remove(tv.id)
            elif tv.is_data_versioned:
                clauses.append(sql.and_(store.v_min_col <= tv.version, store.v_max_col == schema.Table.MAX_VERSION))
            store = store.base
        return sql.and_(*clauses)

    def delete_rows(self, where_clause: sql.ColumnElement[bool] | None) -> int:
        """Delete rows in an operational table. Use soft_delete_rows for data-versioned tables."""
        assert not self.tbl_version.get().is_data_versioned
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_rows_write_locked(self.tbl_version.get())
        stmt = sql.delete(self.sa_tbl)
        if where_clause is not None:
            # where_clause can reference the bases of a view, which requires joining them
            stmt = stmt.where(self._rowid_join_predicate(), where_clause)
        log_explain(_logger, stmt, conn)
        return conn.execute(stmt).rowcount

    @telemetry.spanned('pixeltable.store.soft_delete_rows')
    def soft_delete_rows(
        self,
        current_version: int,
        bases_to_filter_by: set[UUID],
        match_on_vmin: bool,
        where_clause: sql.ColumnElement[bool] | None,
    ) -> int:
        """Mark rows as deleted in a data-versioned table. Only the rows that are live and were created prior to
        current_version are affected.

        Also: populate the undo columns
        Args:
            bases_to_filter_by: If nonempty, only delete rows derived from rows created (match_on_vmin) or
                retired at the current version of each base with one of these ids. If empty (this table is the write
                target), where_clause alone selects the rows.
            match_on_vmin: if True, match base rows created at their current version, otherwise rows retired at it
            where_clause: if not None, also apply where_clause
        Returns:
            number of deleted rows
        """
        assert self.tbl_version.get().is_data_versioned
        conn = get_runtime().conn
        assert conn is not None
        get_runtime().catalog.assert_rows_write_locked(self.tbl_version.get())
        where_clause = sql.true() if where_clause is None else where_clause
        version_clause = sql.and_(self.v_min_col < current_version, self.v_max_col == schema.Table.MAX_VERSION)
        rowid_join_clause = self._rowid_join_predicate()
        base_rows_clause = (
            sql.true()
            if len(bases_to_filter_by) == 0
            else self.base.changed_rows_clause(bases_to_filter_by, match_on_vmin=match_on_vmin)
        )
        set_clause: dict[sql.Column, int | sql.Column] = {self.v_max_col: current_version}
        for index_info in self.tbl_version.get().idxs_by_name.values():
            if index_info.undo_col is not None:
                # The index maintains an index value column and an undo column.
                # copy value column to undo column
                set_clause[index_info.undo_col.sa_col] = index_info.val_col.sa_col
                # set value column to NULL
                set_clause[index_info.val_col.sa_col] = None

        stmt = (
            sql.update(self.sa_tbl)
            .values(set_clause)
            .where(where_clause)
            .where(version_clause)
            .where(rowid_join_clause)
            .where(base_rows_clause)
        )
        log_explain(_logger, stmt, conn)
        status = conn.execute(stmt)
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.StoreAttrs(rows=status.rowcount))
        return status.rowcount

    def dump_rows(self, version: int, filter_view: StoreBase, filter_view_version: int) -> Iterator[dict[str, Any]]:
        assert self.tbl_version.get().is_data_versioned, 'TODO: implement for operational tables [PXT-1101]'
        filter_predicate = sql.and_(
            filter_view.v_min_col <= filter_view_version,
            filter_view.v_max_col > filter_view_version,
            *[c1 == c2 for c1, c2 in zip(self.rowid_columns(), filter_view.rowid_columns())],
        )
        stmt = (
            sql.select(self.sa_tbl)
            .where(self.v_min_col <= version)
            .where(self.v_max_col > version)
            .where(sql.exists().where(filter_predicate))
        )
        conn = get_runtime().conn
        _logger.debug(stmt)
        log_explain(_logger, stmt, conn)
        result = conn.execute(stmt)
        for row in result:
            yield dict(zip(result.keys(), row))


class StoreTable(StoreBase):
    def __init__(self, tbl_version: catalog.TableVersion):
        assert not tbl_version.is_view
        super().__init__(tbl_version)

    def _create_rowid_columns(self) -> list[sql.Column]:
        # SqlAlchemy auto-enables autoincrement in certain scenarios. We don't need that.
        rowid_col = sql.Column('rowid', self._rowid_col_type(), nullable=False, autoincrement=False)
        return [rowid_col]

    def _storage_name(self) -> str:
        return f'tbl_{self.tbl_version.id.hex}'

    def _rowid_join_predicate(self) -> sql.ColumnElement[bool]:
        return sql.true()


class StoreView(StoreBase):
    def __init__(self, catalog_view: catalog.TableVersion):
        assert catalog_view.is_view
        super().__init__(catalog_view)

    def _create_rowid_columns(self) -> list[sql.Column]:
        # a view row corresponds directly to a single base row, which means it needs to duplicate its rowid columns
        self.rowid_cols = [sql.Column(c.name, c.type, autoincrement=False) for c in self.base.rowid_columns()]
        return self.rowid_cols

    def _storage_name(self) -> str:
        return f'view_{self.tbl_version.id.hex}'

    def _rowid_join_predicate(self) -> sql.ColumnElement[bool]:
        return sql.and_(
            self.base._rowid_join_predicate(),
            *[c1 == c2 for c1, c2 in zip(self.rowid_columns(), self.base.rowid_columns())],
        )


class StoreComponentView(StoreView):
    """A view that stores components of its base, as produced by an iterator

    PK: now also includes pos, the position returned by the iterator for the base row identified by base_rowid
    """

    def __init__(self, catalog_view: catalog.TableVersion):
        super().__init__(catalog_view)

    def _create_rowid_columns(self) -> list[sql.Column]:
        # each base row is expanded into n view rows
        rowid_cols = [sql.Column(c.name, c.type, autoincrement=False) for c in self.base.rowid_columns()]
        # name of pos column: avoid collisions with bases' pos columns
        pos_col = sql.Column(f'pos_{len(rowid_cols) - 1}', sql.BigInteger, nullable=False, autoincrement=False)
        rowid_cols.append(pos_col)
        return rowid_cols

    @property
    def pos_col(self) -> sql.Column:
        return self.rowid_columns()[-1]

    @property
    def pos_col_idx(self) -> int:
        return len(self.rowid_columns()) - 1

    def create_sa_tbl(self, tbl_version: catalog.TableVersion | None = None) -> None:
        if tbl_version is None:
            tbl_version = self.tbl_version.get()
        super().create_sa_tbl(tbl_version)
        # we need to fix up the 'pos' column in TableVersion
        # it is always the first column in iteration order.
        name, pxt_pos_col = next(iter(tbl_version.cols_by_name.items()))
        assert name == 'pos' or name.startswith('pos_'), name
        pxt_pos_col.sa_col = self.pos_col

    def _rowid_join_predicate(self) -> sql.ColumnElement[bool]:
        return sql.and_(
            self.base._rowid_join_predicate(),
            *[c1 == c2 for c1, c2 in zip(self.rowid_columns()[:-1], self.base.rowid_columns())],
        )
