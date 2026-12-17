from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID

import pixeltable.exceptions as excs
import pixeltable.metadata.schema as md_schema
import pixeltable.type_system as ts
from pixeltable import exprs, func
from pixeltable.catalog.globals import _POS_COLUMN_NAME
from pixeltable.runtime import get_runtime
from pixeltable.types import ColumnSpec

from .column import Column
from .globals import IndexSpec, MediaValidation
from .local_table import LocalTable
from .table_path import TablePath, TableVersionPath
from .table_version_handle import TableVersionHandle
from .tbl_ops import AddBaseXactIdColOp, CreateTableMdOp, LoadViewOp, TableOp, TableOpsBuilder
from .types import ColumnVersionMd, TableVersionKey, TableVersionMd
from .update_status import UpdateStatus
from .utils import create_table_version_md

if TYPE_CHECKING:
    from pixeltable._query_base import QueryBase
    from pixeltable.api import TableDataSource
    from pixeltable.plan import SampleClause

    from .path import Path
    from .table import Table
    from .table_metadata import TableMetadata


class View(LocalTable):
    """A `Table` that presents a virtual view of another table (or view).

    A view is typically backed by a store table, which records the view's columns and is joined back to the bases
    at query execution time.
    The exception is a snapshot view without a predicate and without additional columns: in that case, the view
    is simply a reference to a specific set of base versions.
    """

    _snapshot_only: bool

    def __init__(self, id: UUID, tbl_version_path: TableVersionPath, snapshot_only: bool):
        super().__init__(id, tbl_version_path)
        self._snapshot_only = snapshot_only
        if not snapshot_only:
            self._tbl_version = tbl_version_path.tbl_version

    def _display_name(self) -> str:
        if self._tbl_version_path.is_snapshot():
            return 'snapshot'
        if self._tbl_version_path.is_view():
            return 'view'
        return 'table'

    @classmethod
    def validate_view_query(cls, query: QueryBase, *, is_snapshot: bool = False, error_prefix: str = '') -> None:
        """Verify that a view can be defined by query."""
        query_fn_column = 'in a computed column that calls a `@pxt.query` function'
        for clause_name, is_present, hint in (
            (
                'group_by',
                query.group_by_clause is not None or query.grouping_tbl_key is not None,
                f'Call `group_by()` when querying the view, or aggregate {query_fn_column}.',
            ),
            ('order_by', query.order_by_clause is not None, 'Call `order_by()` when querying the view.'),
            (
                'limit',
                query.limit_val is not None or query.offset_val is not None,
                'Call `limit()` when querying the view.',
            ),
            (
                'join',
                query._has_joins(),
                f'Call `join()` when querying the view, or read the other table {query_fn_column}.',
            ),
        ):
            if is_present:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{error_prefix}`{clause_name}` cannot be used in a view definition. {hint}',
                    guide='views',
                )

        aggregate_checks: list[tuple[str, exprs.Expr]] = []
        if query.select_list is not None:
            for expr, name in query.select_list:
                item = 'the `select()` list' if name is None else f'`select()` item {name!r}'
                aggregate_checks.append((item, expr))
        if query.where_clause is not None:
            aggregate_checks.append(('the `where()` clause', query.where_clause))
        for item, expr in aggregate_checks:
            if expr.contains_(cls=exprs.FunctionCall, filter=lambda e: cast(exprs.FunctionCall, e).is_agg_fn_call):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{error_prefix}{item} aggregates over the base table: {expr!s}\n'
                    'Aggregates are not allowed in a view definition.',
                )

        if query.sample_clause is not None and not is_snapshot and not query.sample_clause.is_repeatable:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'{error_prefix}A view that is not a snapshot can only be defined by fractional, '
                'unstratified sampling.',
            )

    @classmethod
    def select_list_to_additional_columns(
        cls, select_list: list[tuple[exprs.Expr, str | None]]
    ) -> dict[str, ColumnSpec]:
        """Returns a list of columns in the same format as the additional_columns parameter of View.create.
        The source is the list of expressions from a select() statement on a Query.
        If the column is a ColumnRef, to a base table column, it is marked to not be stored.sy
        """
        from pixeltable._query import Query

        r: dict[str, ColumnSpec] = {}
        exps, names = Query._normalize_select_list([], select_list)
        for expr, name in zip(exps, names):
            stored = not expr.is_column_ref
            r[name] = {'value': expr, 'stored': stored}
        return r

    @classmethod
    def _create_md(
        cls,
        tbl_id: UUID,
        name: str,
        base: TablePath,
        select_list: list[tuple[exprs.Expr, str | None]] | None,
        additional_columns: list[Column],
        predicate: exprs.Expr | None,
        sample_clause: SampleClause | None,
        is_snapshot: bool,
        has_default_idxs: bool,
        comment: str | None,
        custom_metadata: Any,
        media_validation: MediaValidation,
        iterator_call: func.GeneratingFunctionCall | None,
        additional_idxs: list[IndexSpec],
    ) -> TableVersionMd:
        from pixeltable.exprs import InlineDict

        tbl_handle = TableVersionHandle(TableVersionKey(tbl_id, None))

        # Convert select_list to more additional_columns if present
        include_base_columns: bool = select_list is None
        select_list_columns: list[Column] = []
        if not include_base_columns:
            for col_name, spec in cls.select_list_to_additional_columns(select_list).items():
                col = Column.create(col_name, spec)
                col.tbl_handle = tbl_handle
                select_list_columns.append(col)

        iterator_cols: list[Column] = []
        if iterator_call is not None:
            assert _POS_COLUMN_NAME in iterator_call.outputs
            # An iterator output shadows a base column of the same name. The view's own columns share one namespace
            # with the outputs, though, so a collision there has no resolution.
            declared_names = {col.name for col in select_list_columns + additional_columns}
            duplicates = sorted(name for name in iterator_call.outputs if name in declared_names)
            if len(duplicates) > 0:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_SCHEMA,
                    f'Column name(s) {", ".join(repr(name) for name in duplicates)} are produced by the iterator and '
                    'also declared by the view; rename the declared column(s).',
                )

            for col_name, output_info in iterator_call.outputs.items():
                stores_cellmd = Column.should_store_cellmd(
                    col_type=output_info.col_type, is_stored=output_info.is_stored, is_computed=False
                )
                col = Column(
                    col_name,
                    col_type=output_info.col_type,
                    sa_col_type=output_info.col_type.to_sa_type() if output_info.is_stored else None,
                    is_iterator_col=True,
                    stored=output_info.is_stored,
                    stores_cellmd=stores_cellmd,
                )
                col.tbl_handle = tbl_handle
                iterator_cols.append(col)

        cls._verify_schema(select_list_columns + additional_columns)
        columns = iterator_cols + select_list_columns + additional_columns

        # resolve the indexed column names against the view's visible columns, which shadow base columns of the same
        # name; base columns are only visible with select(*)
        cols_by_name: dict[str, Column | ColumnVersionMd] = {col.name: col for col in columns if col.name is not None}
        if include_base_columns:
            for col_md in base.column_md():
                cols_by_name.setdefault(col_md.name, col_md)
        resolved_idxs: list[IndexSpec] = []
        for idx_spec in additional_idxs:
            assert isinstance(idx_spec.indexed_column, str)
            resolved_idxs.append(idx_spec._replace(indexed_column=cols_by_name[idx_spec.indexed_column]))

        # verify that filters can be evaluated in the context of the base
        if predicate is not None:
            if not predicate.is_bound_by([base]):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'View filter cannot be computed in the context of the base table {base.tbl_name()!r}',
                )
            predicate.validate_storable("A view's filter")
            # create a copy that we can modify and store
            predicate = predicate.copy()

        # verify that the sample clause can be computed in the context of the base
        if sample_clause is not None:
            if sample_clause.stratify_exprs is not None and not all(
                stratify_expr.is_bound_by([base]) for stratify_expr in sample_clause.stratify_exprs
            ):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'View sample clause cannot be computed in the context of the base table {base.tbl_name()!r}',
                )

            for stratify_expr in sample_clause.stratify_exprs or []:
                stratify_expr.validate_storable("A view's sample clause")
            # create a copy that we can modify and store
            sample_clause = dataclasses.replace(sample_clause, stratify_exprs=copy.copy(sample_clause.stratify_exprs))

        # verify that computed column expressions can be evaluated in the context of the base
        # We also include additional columns that are antecedent in the given column
        # ordering. This is necessary to resolve class-based TableModel definitions, where computed columns may
        # reference preceding columns that might not have been created yet.
        # TODO: Normalize _create() to make tbl_id a required parameter (always externally generated)
        for i, col in enumerate(columns):
            antecedent_cols = columns[:i]
            if (
                col.is_computed
                and col.value_expr is not None
                and not col.value_expr.is_bound_by([base], antecedent_cols)
            ):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col.name!r}: Value expression cannot be computed in the context of the '
                    f'base table {base.tbl_name()!r}\n{col.value_expr!s}\n'
                    "A view's computed column can use the base's columns, the iterator's outputs and the view's "
                    'earlier columns; to read another table, call a `@pxt.query` function.',
                    guide='views',
                )

        iterator_args_expr: exprs.Expr = InlineDict(iterator_call.bound_args) if iterator_call is not None else None
        if iterator_args_expr is not None:
            iterator_args_expr.check_method_refs()
            iterator_args_expr.validate_storable("A view's iterator arguments")
        base_version_path: TablePath = base
        # if this is a snapshot, we need to retarget all exprs to the snapshot tbl versions
        if is_snapshot:
            assert isinstance(base, TableVersionPath), 'a snapshot pins table versions, which only a live path has'
            base_version_path = cls._get_snapshot_path(base)
            predicate = predicate.retarget_path(base_version_path) if predicate is not None else None
            if sample_clause is not None:
                exprs.Expr.retarget_path_list(sample_clause.stratify_exprs, base_version_path)
            iterator_args_expr = (
                iterator_args_expr.retarget_path(base_version_path) if iterator_args_expr is not None else None
            )
            for col in columns:
                if col.value_expr is not None:
                    col.set_value_expr(col.value_expr.retarget_path(base_version_path))

        view_md = md_schema.ViewMd(
            is_snapshot=is_snapshot,
            include_base_columns=include_base_columns,
            predicate=predicate.as_dict() if predicate is not None else None,
            sample_clause=sample_clause.as_dict() if sample_clause is not None else None,
            base_versions=base_version_path.as_schema_path(),
            iterator_call=iterator_call.as_dict() if iterator_call is not None else None,
        )

        return create_table_version_md(
            tbl_id,
            name,
            columns,
            comment,
            custom_metadata,
            media_validation=media_validation,
            view_md=view_md,
            is_data_versioned=base.is_data_versioned(),
            has_default_idxs=has_default_idxs,
            additional_idxs=resolved_idxs,
        )

    @classmethod
    def _create(
        cls,
        tbl_id: UUID,
        name: str,
        base: TableVersionPath,
        select_list: list[tuple[exprs.Expr, str | None]] | None,
        additional_columns: list[Column],
        predicate: exprs.Expr | None,
        sample_clause: SampleClause | None,
        is_snapshot: bool,
        has_default_idxs: bool,
        comment: str | None,
        custom_metadata: Any,
        media_validation: MediaValidation,
        iterator_call: func.GeneratingFunctionCall | None,
        additional_idxs: list[IndexSpec],
    ) -> tuple[TableVersionMd, list[TableOp] | None]:
        """Assemble the view's metadata, plus the ops that bring it into being."""
        md = cls._create_md(
            tbl_id,
            name,
            base,
            select_list,
            additional_columns,
            predicate,
            sample_clause,
            is_snapshot,
            has_default_idxs,
            comment,
            custom_metadata,
            media_validation,
            iterator_call,
            additional_idxs,
        )
        if md.tbl_md.is_pure_snapshot:
            # this is purely a snapshot: no store table to create or load
            return md, None
        else:
            assert tbl_id == UUID(md.tbl_md.tbl_id)
            key = TableVersionKey(tbl_id, 0 if is_snapshot else None)
            base_version_path = cls._get_snapshot_path(base) if is_snapshot else base
            view_path = TableVersionPath(TableVersionHandle(key), base=base_version_path)
            ops_builder = TableOpsBuilder(str(tbl_id), tbl_version=md.tbl_md.current_version).add(
                CreateTableMdOp, is_view=True
            )
            if not base.is_data_versioned():
                assert not is_snapshot
                ops_builder.add(AddBaseXactIdColOp)
            ops = ops_builder.add(LoadViewOp, view_path=view_path.as_dict()).build()
            return md, ops

    @classmethod
    def _verify_column(cls, col: Column) -> None:
        # make sure that columns are nullable or have a default
        if not col.col_type.nullable and not col.is_computed:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'Column {col.name!r}: Non-computed columns in views must be nullable. Declare it nullable, as in '
                '`pxt.String | None`.',
            )
        super()._verify_column(col)

    @classmethod
    def _get_snapshot_path(cls, tbl_version_path: TableVersionPath) -> TableVersionPath:
        """Returns snapshot of the given table version path.
        All TableVersions of that path will be snapshot versions. Creates new versions from mutable versions,
        if necessary.
        """
        if tbl_version_path.is_snapshot():
            return tbl_version_path
        tbl_version = tbl_version_path.tbl_version.get()
        assert not tbl_version.is_snapshot

        return TableVersionPath(
            TableVersionHandle(TableVersionKey(tbl_version.id, tbl_version.version)),
            base=cls._get_snapshot_path(tbl_version_path.base) if tbl_version_path.base is not None else None,
        )

    def _is_named_pure_snapshot(self) -> bool:
        """
        Returns True if this is a named pure snapshot (i.e., a pure snapshot that is a separate schema object).
        """
        return self._id != self._tbl_version_path.tbl_id

    def _is_anonymous_snapshot(self) -> bool:
        """
        Returns True if this is an unnamed snapshot (i.e., a snapshot that is not a separate schema object).
        """
        return self._snapshot_only and self._id == self._tbl_version_path.tbl_id

    def _get_metadata(self) -> 'TableMetadata':
        md = super()._get_metadata()
        md['is_view'] = True
        md['is_snapshot'] = self._tbl_version_path.is_snapshot()
        if self._is_anonymous_snapshot():
            # Update name and path with version qualifiers.
            md['name'] = f'{self._name()}:{self._tbl_version_path.version()}'
            md['path'] = f'{self._path()}:{self._tbl_version_path.version()}'
        base_tbl_id = self._base_tbl_id
        if base_tbl_id is not None:
            # base_tbl_id is set, so this view has a base schema object, which must still exist
            base_tbl = self._get_base_table()
            assert base_tbl is not None
            base_path = str(base_tbl._path())
            base_version = self._effective_base_versions[0]
            md['base'] = base_path if base_version is None else f'{base_path}:{base_version}'

        tv = self._tbl_version_path.tbl_version.get()
        if tv.predicate is not None:
            md['view_filter'] = str(tv.predicate)
        if tv.sample_clause is not None:
            md['view_sample'] = str(tv.sample_clause)
        if tv.iterator_call is not None:
            # Mark iterator-produced columns
            columns = self._tbl_version_path.columns()
            for col in columns:
                if col.name in md['columns'] and tv.is_iterator_column(col):
                    md['columns'][col.name]['is_iterator_col'] = True
            md['iterator_call'] = tv.iterator_call.display_str()

        return md

    def insert(
        self,
        source: TableDataSource | None = None,
        /,
        *,
        source_format: Literal['csv', 'excel', 'parquet', 'json'] | None = None,
        schema_overrides: dict[str, ts.ColumnType] | None = None,
        on_error: Literal['abort', 'ignore'] = 'abort',
        if_exists: Literal['error', 'ignore'] = 'error',
        print_stats: bool = False,
        **kwargs: Any,
    ) -> UpdateStatus:
        raise self._row_write_error('insert into')

    def delete(self, where: exprs.Expr | None = None) -> UpdateStatus:
        raise self._row_write_error('delete from')

    @property
    def _base_tbl_key(self) -> TableVersionKey | None:
        if self._tbl_version_path.tbl_id != self._id:
            # _tbl_version_path represents a different schema object from this one. This can only happen if this is a
            # named pure snapshot.
            return self._tbl_version_path.tbl_key
        if self._tbl_version_path.base is None:
            return None
        return self._tbl_version_path.base.tbl_key

    @property
    def _base_tbl_id(self) -> UUID | None:
        key = self._base_tbl_key
        return None if key is None else key.tbl_id

    def _get_base_table(self) -> 'Table' | None:
        """Returns the base table, or None if there is no separate base schema object.

        The latter happens for an anonymous snapshot (a snapshot that is not itself a schema object, where
        _tbl_version_path.tbl_id == self._id): it pins a version of this same table rather than sitting on top of a
        distinct base.
        """
        base_tbl_key = self._base_tbl_key
        if base_tbl_key is None:
            return None
        with get_runtime().catalog.begin_md_read_xact(tbl_keys=[base_tbl_key]):
            return get_runtime().catalog.get_table_by_id(base_tbl_key.tbl_id)

    @property
    def _effective_base_versions(self) -> list[int | None]:
        effective_versions = [tv.effective_version for tv in self._tbl_version_path.get_tbl_versions()]
        if self._snapshot_only and not self._is_anonymous_snapshot():
            return effective_versions  # Named pure snapshot
        else:
            return effective_versions[1:]

    def _table_descriptor(self, path: 'Path | None' = None) -> str:
        result = [self._display_str(path)]
        bases_descrs: list[str] = []
        for base, effective_version in zip(self._get_base_tables(), self._effective_base_versions):
            if effective_version is None:
                bases_descrs.append(f'{base._path()!r}')
            else:
                base_descr = f'{base._path()}:{effective_version}'
                bases_descrs.append(f'{base_descr!r}')
        if len(bases_descrs) > 0:
            result.append(f' (of {", ".join(bases_descrs)})')

        if self._tbl_version_path.tbl_version.get().predicate is not None:
            result.append(f'\nWhere: {self._tbl_version_path.tbl_version.get().predicate!s}')
        if self._tbl_version_path.tbl_version.get().sample_clause is not None:
            result.append(f'\nSample: {self._tbl_version.get().sample_clause!s}')
        return ''.join(result)
