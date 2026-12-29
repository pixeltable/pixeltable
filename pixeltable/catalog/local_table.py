from __future__ import annotations

import abc
import builtins
import datetime
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence, overload
from uuid import UUID

import pandas as pd
import pydantic
from typing_extensions import TypeForm

import pixeltable as pxt
from pixeltable import exceptions as excs, exprs, index, telemetry, telemetry_schemas, type_system as ts
from pixeltable.catalog.table_metadata import (
    ColumnMetadata,
    EmbeddingIndexParams,
    IndexMetadata,
    TableMetadata,
    VersionMetadata,
)
from pixeltable.metadata.utils import MetadataUtils
from pixeltable.row import RowBatch
from pixeltable.runtime import get_runtime
from pixeltable.types import ColumnSpec
from pixeltable.utils.formatter import Formatter

from ..exprs import ColumnRef
from ..utils.description_helper import DescriptionHelper
from ..utils.filecache import FileCache
from .column import Column
from .globals import (
    _ROWID_COLUMN_NAME,
    COLUMN_NAME_HINT,
    IfExistsParam,
    IfNotExistsParam,
    MediaValidation,
    OnErrorParam,
    fold_identifier,
    fold_mapping_keys,
    is_valid_identifier,
    unbound_column_hint,
)
from .path import ROOT_PATH
from .table import Table
from .table_path import TableVersionPath
from .table_version_handle import TableVersionHandle
from .types import QColumnId
from .update_status import UpdateStatus
from .utils import check_no_cellmd_refs

if TYPE_CHECKING:
    import torch.utils.data

    import pixeltable.plan
    from pixeltable.api import TableDataSource

    from .table_version import TableVersion


_logger = logging.getLogger(__name__)


class LocalTable(Table):
    """
    A handle to a local table, view, or snapshot, executed directly against the local catalog.

    Implements the Table public API for tables that live in the local Postgres.

    Thread-safe.
    """

    # Every user-invoked operation that runs an ExecNode tree (directly or indirectly) needs to call
    # FileCache.emit_eviction_warnings() at the end of the operation.

    # the chain of TableVersions needed to run queries and supply metadata (eg, schema)
    _tbl_version_path: TableVersionPath

    # the physical TableVersion backing this Table; None for pure snapshots
    _tbl_version: TableVersionHandle | None

    def __init__(self, id: UUID, tbl_version_path: TableVersionPath):
        super().__init__(id)
        self._tbl_version_path = tbl_version_path
        self._tbl_version = None

    @property
    def _tbl_path(self) -> TableVersionPath:
        return self._tbl_version_path

    def __deepcopy__(self, memo: dict[int, Any]) -> 'Table':
        return self

    def _name(self) -> str:
        from pixeltable.catalog import retrying_read

        return retrying_read(lambda: get_runtime().catalog.read_tbl_record(self._id).md['name'])

    def _dir_id(self) -> UUID | None:
        from pixeltable.catalog import retrying_read

        return retrying_read(lambda: get_runtime().catalog.read_tbl_record(self._id).dir_id)

    def get_metadata(self) -> 'TableMetadata':
        from pixeltable.catalog import retry_md_read_loop

        @retry_md_read_loop()
        def op() -> 'TableMetadata':
            return self._get_metadata()

        return op()

    def _get_metadata(self) -> TableMetadata:
        tvp = self._tbl_version_path
        tv = tvp.tbl_version.get()
        columns = tvp.columns()
        column_info: dict[str, ColumnMetadata] = {}
        for col in columns:
            dependencies: list[tuple[str, str]] | None = None
            if col.is_computed:
                value_expr = col.value_expr
                assert value_expr is not None
                dependencies = sorted(
                    {
                        (col_ref.col.tbl_handle.get().name, col_ref.col.name)
                        for col_ref in value_expr.subexprs(expr_class=exprs.ColumnRef, traverse_matches=False)
                    }
                )
            column_info[col.name] = ColumnMetadata(
                name=col.name,
                type_=repr(col.col_type),
                version_added=col.schema_version_add,
                is_stored=col.is_stored,
                is_primary_key=col.is_pk,
                media_validation=col.media_validation.name.lower() if col.media_validation is not None else None,  # type: ignore[typeddict-item]
                is_computed=col.is_computed,
                computed_with=col.value_expr.display_str(inline=False) if col.value_expr is not None else None,
                is_builtin=(not col.calls_custom_udf) if col.value_expr is not None else None,
                depends_on=dependencies,
                defined_in=col.get_tbl().name,
                comment=col.comment,
                custom_metadata=col.custom_metadata,
                is_iterator_col=False,
                destination=col.display_destination,
            )

        indices = tv.idxs_by_name.values()
        index_info: dict[str, IndexMetadata] = {}
        for info in indices:
            # Only surface indexes whose underlying column is user-visible.
            if info.col.name not in column_info:
                continue
            if isinstance(info.idx, index.EmbeddingIndex):
                indexed_col_md = self._tbl_version_path.get_column_md(QColumnId(info.col.tbl_handle.id, info.col.id))
                embedding_str = str(info.idx.create_value_expr(indexed_col_md))
                index_info[info.name] = IndexMetadata(
                    name=info.name,
                    columns=[info.col.name],
                    index_type='embedding',
                    parameters=EmbeddingIndexParams(
                        metric=info.idx.metric.name.lower(),  # type: ignore[typeddict-item]
                        precision=info.idx.precision.name.lower(),  # type: ignore[typeddict-item]
                        embedding=embedding_str,
                        embedding_functions=[str(fn) for fn in info.idx.embeddings.values()],
                    ),
                )
            elif isinstance(info.idx, index.BtreeIndex):
                index_info[info.name] = IndexMetadata(
                    name=info.name, columns=[info.col.name], index_type='btree', parameters=None
                )

        primary_key: list[str] | None = None
        if any(col.is_pk for col in columns):
            primary_key = [col.name for col in columns if col.is_pk]

        has_default_idxs = self._tbl_version is not None and self._tbl_version.get().has_default_idxs

        return TableMetadata(
            id=self._id,
            name=self._name(),
            path=str(self._path()),
            columns=column_info,
            indexes=index_info,
            is_data_versioned=tv.is_data_versioned,
            has_default_idxs=has_default_idxs,
            is_view=False,
            is_snapshot=False,
            version=self._get_version(),
            version_created=datetime.datetime.fromtimestamp(tv.created_at, tz=datetime.timezone.utc),
            schema_version=tvp.schema_version(),
            comment=self._get_comment(),
            custom_metadata=self._get_custom_metadata(),
            media_validation=self._get_media_validation().name.lower(),  # type: ignore[typeddict-item]
            primary_key=primary_key,
            kind=self._display_name(),  # type: ignore[typeddict-item]
            base=None,
            view_filter=None,
            view_sample=None,
            iterator_call=None,
        )

    def _get_version(self) -> int:
        """Return the current version of this table."""
        return self._tbl_version_path.version()

    def __hash__(self) -> int:
        return hash(self._tbl_version_path.tbl_id)

    def __getattr__(self, name: str) -> 'exprs.ColumnRef':
        col_md = self._tbl_version_path.get_column_md_by_name(name)
        if col_md is None:
            raise AttributeError(self._tbl_version_path.unknown_column_msg(name))
        return ColumnRef(col_md, self._tbl_version_path.is_validate_on_read(col_md))

    def __getitem__(self, name: str) -> 'exprs.ColumnRef':
        return getattr(self, name)

    def list_views(self, *, recursive: bool = True) -> list[str]:
        from pixeltable.catalog import retry_md_read_loop

        # Loading view metadata can encounter pending operations, requiring a retry of the whole listing.
        @retry_md_read_loop(tbl_keys=self._tbl_version_path.tbl_keys)
        def op() -> list[str]:
            paths: list[str] = []
            for t in self._get_views(recursive=recursive):
                try:
                    paths.append(str(t._path()))
                except excs.NotFoundError as e:
                    # view was dropped concurrently between enumeration and _path() call; skip it
                    if not excs.is_table_not_found_error(e):
                        raise
            return paths

        return op()

    def _get_views(self, *, recursive: bool = True, mutable_only: bool = False) -> list['LocalTable']:
        cat = get_runtime().catalog
        view_ids = cat.get_view_ids(self._id)
        views = [t for id in view_ids if (t := cat.get_table_by_id(id, ignore_if_dropped=True)) is not None]
        if mutable_only:
            views = [t for t in views if t._tbl_version_path.is_mutable()]
        if recursive:
            descendants = [t for view in views for t in view._get_views(recursive=True, mutable_only=mutable_only)]
            views.extend(descendants)
        return views

    def columns(self) -> list[str]:
        cols = self._tbl_version_path.columns()
        return [c.name for c in cols]

    @telemetry.spanned('pixeltable.compute', set_current=True)
    def compute(
        self,
        source: Sequence[dict[str, Any]] | Sequence[pydantic.BaseModel],
        /,
        *,
        outputs: Sequence[str | ColumnRef] | None = None,
        on_error: Literal['abort', 'ignore'] = 'abort',
    ) -> RowBatch:
        from pixeltable.io.table_data_conduit import PydanticTableDataConduit, RowDataTableDataConduit, TableDataConduit
        from pixeltable.plan import Planner

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        # str/bytes are technically Sequences; reject them explicitly so we don't fall through to
        # TableDataConduit.create() which would treat a string as a path/URL and trigger file I/O.
        if isinstance(source, (str, bytes)) or not isinstance(source, Sequence) or len(source) == 0:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'compute() requires a non-empty sequence of dicts or pydantic models; got {type(source).__name__}',
            )
        fail_on_exc = OnErrorParam.fail_on_exception(on_error)
        # TableDataConduit.is_rowdata_structure() only accepts list (not arbitrary Sequence) for the
        # dict-source dispatch, so normalize to list here.
        data_source = TableDataConduit.create(list(source))
        if not isinstance(data_source, (RowDataTableDataConduit, PydanticTableDataConduit)):
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'compute() requires a sequence of dicts or pydantic models; got {type(source).__name__}',
            )

        path = self._tbl_version_path
        self._validate_compute()
        try:
            with get_runtime().catalog.begin_data_read_xact(tbl_keys=path.tbl_keys):
                output_md = self._resolve_compute_outputs(outputs)
                # input rows supply values for the base table's columns
                base_tbl = self._get_base_tables()[-1] if path.is_view() else self
                data_source.add_table_info(base_tbl)
                # the compute plan checks for the required columns that the outputs read
                data_source.reqd_col_names.clear()
                data_source.prepare_for_insert_into_table()
                # TODO: this materializes all input rows; streaming them into the compute plan (RowDataNode accepts a
                # stream) would bound memory, but create_compute_plan() currently validates and filters a list
                input_rows = list(data_source.rows())

                output_cols = path.columns()
                if output_md is not None:
                    output_qids = {md.qcolid for md in output_md}
                    output_cols = [c for c in output_cols if c.qid in output_qids]

                plan = Planner.create_compute_plan(path, input_rows, ignore_errors=not fail_on_exc, outputs=output_md)
                data_rows: list[exprs.DataRow] = []
                with plan:
                    # TODO: fix progress reporter
                    for row_batch in plan:
                        if fail_on_exc:
                            for row in row_batch:
                                # if fail_on_exc == True, we need to check for media validation exceptions
                                if row.has_exc():
                                    raise row.get_first_exc()
                        data_rows.extend(row_batch.rows)
                result = plan.row_builder.create_row_batch(data_rows, output_cols=output_cols)
        except excs.ExprEvalError as e:
            excs.raise_from_expr_eval_err(e)

        FileCache.get().emit_eviction_warnings()
        return result

    def _get_base_tables(self) -> list['Table']:
        """The ancestor list of bases of this table, starting with its immediate base. Requires a transaction context"""
        bases: list[Table] = []
        base = self._get_base_table()
        while base is not None:
            bases.append(base)
            base = base._get_base_table()
        return bases

    @property
    @abc.abstractmethod
    def _effective_base_versions(self) -> list[int | None]:
        """The effective versions of the ancestor bases, starting with its immediate base."""

    def _is_data_versioned(self) -> bool:
        return self._tbl_version_path.is_data_versioned()

    def _get_comment(self) -> str:
        return self._tbl_version_path.comment()

    def _get_custom_metadata(self) -> Any:
        return self._tbl_version_path.custom_metadata()

    def _get_media_validation(self) -> MediaValidation:
        return self._tbl_version_path.media_validation()

    def __repr__(self) -> str:
        return self._descriptors().to_string()

    def _repr_html_(self) -> str:
        return self._descriptors().to_html()

    def _descriptors(self, path: 'pxt.catalog.Path | None' = None) -> DescriptionHelper:
        """
        Constructs a list of descriptors for this table that can be pretty-printed.

        path overrides the displayed path in the title (used by delegated execution to show the full
        pxt:// path of a hosted table); when None the local in-catalog path is shown.
        """

        from pixeltable.catalog import retrying_read

        def op() -> DescriptionHelper:
            helper = DescriptionHelper()
            helper.append(self._table_descriptor(path))
            col_df, separator_idxs = self._col_descriptor()
            helper.append(col_df, separator_idxs=separator_idxs)
            idxs = self._index_descriptor()
            if not idxs.empty:
                helper.append(idxs)
            if self._get_comment():
                helper.append(f'Comment: {self._get_comment()}')
            if self._get_custom_metadata():
                helper.append(f'Custom Metadata: {Formatter.summarize_json(self._get_custom_metadata())}')
            return helper

        return retrying_read(op, tbl_keys=self._tbl_version_path.tbl_keys)

    def _column_description(self, column: ColumnRef, html: bool, catalog_uri: pxt.catalog.Path = ROOT_PATH) -> str:
        from pixeltable.catalog import retrying_read

        def op() -> DescriptionHelper:
            col_name = column.col_md.name
            owner = get_runtime().catalog.get_table_by_id(column.col_md.qcolid.tbl_id)
            assert owner is not None
            owner_path = owner._path().with_catalog(catalog_uri)
            # TODO: is this what we want? it's printing the path of the containing table, not of the context table
            helper = DescriptionHelper()
            helper.append(f'Column\n{col_name!r}\n(of table {owner_path!r})')
            col_df, _ = owner._col_descriptor([col_name])
            helper.append(col_df)
            idxs = owner._index_descriptor([col_name])
            if len(idxs) > 0:
                helper.append(idxs)
            return helper

        helper = retrying_read(op, tbl_keys=self._tbl_version_path.tbl_keys)
        return helper.to_html() if html else helper.to_string()

    def _col_descriptor(self, columns: list[str] | None = None) -> tuple[pd.DataFrame, list[int] | None]:
        """Generates column descriptor DataFrame and a list of vertical separators.

        The DataFrame contains the following columns, in addition to Column Name and Type:
        - Source: the table from which the column is inherited, or this table's name if the column originates here.
        - Computed With: The expression that Pixeltable evaluates to fill in this column's values. This could be a
          Python expression, a UDF call, or an iterator name. Blank if the data in the row is not computed.

        The separators are used to visually group columns by their Source when the table description is rendered.

        Args:
            columns: List of columns to include, or all columns if None.

        Returns:
            A tuple of the column descriptor DataFrame, and a list of row indexes after which a vertical separator
            should be placed.
        """
        cols = [col for col in self._tbl_version_path.columns() if columns is None or col.name in columns]
        col_descriptors: list[dict[str, str]] = []
        separator_idxs: list[int] = []
        prev_source: str | None = None
        for i, col in enumerate(cols):
            computed_with = col.value_expr.display_str(inline=False) if col.value_expr is not None else ''
            source_tv = col.get_tbl()
            if source_tv.is_iterator_column(col):
                assert source_tv.iterator_call is not None
                computed_with = source_tv.iterator_call.it.name

            col_descriptors.append(
                {
                    'Column Name': col.name,
                    'Type': repr(col.col_type),
                    'Source': source_tv.name,
                    'Computed With': computed_with,
                    'Comment': col.comment if col.comment is not None else '',
                }
            )
            # Insert a separator if this column's source is different from the last one.
            if prev_source is not None and source_tv.name != prev_source:
                separator_idxs.append(i - 1)
            prev_source = source_tv.name
        return pd.DataFrame(col_descriptors), separator_idxs

    def _index_descriptor(self, columns: list[str] | None = None) -> pd.DataFrame:
        from pixeltable import index

        if self._tbl_version is None:
            return pd.DataFrame([])
        # Only surface indexes whose underlying column is user-visible (same rule as _get_metadata()).
        visible_cols = {col.name for col in self._tbl_version_path.columns() if col.name is not None}
        infos: list[TableVersion.IndexInfo] = []
        for info in self._tbl_version.get().idxs_by_name.values():
            col_name = info.col.name
            if col_name is None or col_name not in visible_cols or (columns is not None and col_name not in columns):
                continue
            if isinstance(info.idx, (index.EmbeddingIndex, index.BtreeIndex)):
                infos.append(info)
        if not infos:
            return pd.DataFrame([])

        # Embedding-only output keeps Index Name/Column/Metric/Embedding. Type is added when a B-tree index is
        # present; Metric/Embedding are blank for those rows and omitted when nothing is an embedding index.
        show_type = any(isinstance(info.idx, index.BtreeIndex) for info in infos)
        show_embedding = any(isinstance(info.idx, index.EmbeddingIndex) for info in infos)
        pd_rows: list[dict[str, str]] = []
        for info in infos:
            assert info.col.name is not None
            row: dict[str, str] = {'Index Name': info.name, 'Column': info.col.name}
            if show_type:
                row['Type'] = info.idx.display_name()
            if not show_embedding:
                pd_rows.append(row)
                continue
            if isinstance(info.idx, index.EmbeddingIndex):
                col_md = self._tbl_version_path.get_column_md(QColumnId(info.col.tbl_handle.id, info.col.id))
                row['Metric'] = str(info.idx.metric.name.lower())
                row['Embedding'] = str(info.idx.create_value_expr(col_md))
            else:
                row['Metric'] = ''
                row['Embedding'] = ''
            pd_rows.append(row)
        return pd.DataFrame(pd_rows)

    @telemetry.spanned('pixeltable.describe', set_current=True)
    def describe(self) -> None:
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        if getattr(builtins, '__IPYTHON__', False):
            from IPython.display import Markdown, display

            display(Markdown(self._repr_html_()))
        else:
            print(repr(self))

    # TODO Factor this out into a separate module.
    # The return type is unresolvable, but torch can't be imported since it's an optional dependency.
    def to_pytorch_dataset(self, image_format: str = 'pt') -> 'torch.utils.data.IterableDataset':
        return self.select().to_pytorch_dataset(image_format=image_format)

    def to_coco_dataset(self) -> Path:
        return self.select().to_coco_dataset()

    def _get_dependent_user_cols(self, col: Column) -> list[Column]:
        """Returns the named (user-visible) columns that depend on `col`."""
        cat = get_runtime().catalog
        return [c for c in cat.get_column_dependents(col.get_tbl().id, col.id) if c.name is not None]

    def _replace_computed_col_hint(self, col: Column) -> str:
        """Return the instructions for replacing col with a computed column of another type."""
        call = f"`add_computed_column({col.name}=..., if_exists='replace')`"
        dependents = sorted(c.qualified_name for c in self._get_dependent_user_cols(col))
        if len(dependents) == 0:
            return f'replace the column with {call}, which recomputes every row.'
        return (
            f'first drop the columns that depend on it ({", ".join(dependents)}), then replace the column with {call} '
            'and add the dropped columns again, which recomputes every row.'
        )

    def _ignore_or_drop_existing_columns(self, new_col_names: list[str], if_exists: IfExistsParam) -> list[str]:
        """Check and handle existing columns in the new column specification based on the if_exists parameter.

        If `if_exists='ignore'`, returns a list of existing columns, if any, in `new_col_names`.
        """
        assert self._tbl_version is not None
        existing_col_names = set(self._get_schema().keys())
        cols_to_ignore = []
        for new_col_name in new_col_names:
            if new_col_name in existing_col_names:
                if if_exists == IfExistsParam.ERROR:
                    raise excs.AlreadyExistsError(
                        excs.ErrorCode.COLUMN_ALREADY_EXISTS,
                        f"Duplicate column name: {new_col_name}. Pass `if_exists='ignore'` to keep the existing "
                        "column, or `if_exists='replace'` to drop it and add the new one.",
                    )
                elif if_exists == IfExistsParam.IGNORE:
                    cols_to_ignore.append(new_col_name)
                elif if_exists in (IfExistsParam.REPLACE, IfExistsParam.REPLACE_FORCE):
                    if new_col_name not in self._tbl_version.get().cols_by_name:
                        # for views, it is possible that the existing column
                        # is a base table column; in that case, we should not
                        # drop/replace that column. Continue to raise error.
                        raise excs.RequestError(
                            excs.ErrorCode.UNSUPPORTED_OPERATION,
                            f'Column {new_col_name!r} is a base table column. Cannot replace it.',
                        )
                    col = self._tbl_version.get().cols_by_name[new_col_name]
                    # cannot drop a column with dependents; so reject
                    # replace directive if column has dependents.
                    dependent_user_cols = self._get_dependent_user_cols(col)
                    if len(dependent_user_cols) > 0:
                        hint = 'To replace it, drop those columns first.'
                        if col.is_computed:
                            hint = (
                                'To change its expression and keep those columns, call '
                                f'`alter_computed_column({new_col_name}=...)`; to replace it, drop those columns first.'
                            )
                        raise excs.AlreadyExistsError(
                            excs.ErrorCode.COLUMN_ALREADY_EXISTS,
                            f'Column {new_col_name!r} already exists and the following columns depend on it: '
                            f'{", ".join(c.name for c in dependent_user_cols)}. '
                            f'Cannot {if_exists.name.lower()} it. {hint}',
                        )
                    self.drop_column(new_col_name)
                    assert new_col_name not in self._tbl_version.get().cols_by_name
        return cols_to_ignore

    @telemetry.spanned('pixeltable.add_columns', set_current=True)
    def add_columns(
        self,
        schema: Mapping[str, TypeForm | ColumnSpec],
        if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
    ) -> UpdateStatus:
        self._validate_column_schema(schema)
        schema = fold_mapping_keys(schema)

        def get_new_cols() -> list[Column]:
            self._check_mutable('add columns to')

            # make a copy of schema so del operations below don't modify the caller's dict
            schema_copy = dict(schema)

            # handle existing columns based on if_exists parameter
            cols_to_ignore = self._ignore_or_drop_existing_columns(
                list(schema_copy.keys()), IfExistsParam.validated(if_exists, 'if_exists')
            )
            for cname in cols_to_ignore:
                assert cname in schema_copy
                del schema_copy[cname]
            new_cols = [Column.create(name, spec) for name, spec in schema_copy.items()]
            for new_col in new_cols:
                self._verify_column(new_col)
            return new_cols

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        get_runtime().catalog.add_columns(self._tbl_version_path, get_new_cols)
        FileCache.get().emit_eviction_warnings()
        # TODO: return the row count here?
        return UpdateStatus()

    def add_column(
        self,
        *,
        if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
        **kwargs: TypeForm | ColumnSpec,
    ) -> UpdateStatus:
        # verify kwargs and construct column schema dict
        self._check_single_column_kwarg('add_column', '`col_name=col_type`', kwargs)
        col_type = next(iter(kwargs.values()))
        if not isinstance(col_type, (ts.ColumnType, dict, exprs.Expr)) and not ts.is_type_form(col_type):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                'The argument to add_column() must be a type; did you intend to use add_computed_column() instead?',
            )
        return self.add_columns(kwargs, if_exists=if_exists)

    @telemetry.spanned('pixeltable.add_computed_column', set_current=True)
    def add_computed_column(
        self,
        *,
        stored: bool | None = None,
        destination: str | Path | None = None,
        custom_metadata: Any = None,
        comment: str = '',
        print_stats: bool = False,
        on_error: Literal['abort', 'ignore'] = 'abort',
        if_exists: Literal['error', 'ignore', 'replace'] = 'error',
        **kwargs: exprs.Expr,
    ) -> UpdateStatus:
        from pixeltable.catalog import retry_md_write_loop

        # a retry loop is necessary because drop column needs it.
        @retry_md_write_loop(tvps=[self._tbl_version_path], lock_mutable_tree=True)
        def do_add_computed_column() -> UpdateStatus:
            self._check_mutable('add columns to')
            self._check_single_column_kwarg(
                'add_computed_column', '`col_name=col_type` or `col_name=expression`', kwargs
            )
            col_name, spec = next(iter(kwargs.items()))
            if not is_valid_identifier(col_name):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_COLUMN_NAME, f'Invalid column name: {col_name}. {COLUMN_NAME_HINT}'
                )
            col_name = fold_identifier(col_name)

            col_schema: ColumnSpec = {'value': spec}
            if stored is not None:
                col_schema['stored'] = stored

            col_schema['destination'] = destination
            col_schema['custom_metadata'] = custom_metadata
            col_schema['comment'] = comment

            if isinstance(spec, exprs.Expr):
                self._verify_computed_col_value(col_name, spec)

            # handle existing columns based on if_exists parameter
            cols_to_ignore = self._ignore_or_drop_existing_columns(
                [col_name], IfExistsParam.validated(if_exists, 'if_exists')
            )
            # if the column to add already exists and user asked to ignore
            # existing column, there's nothing to do.
            result = UpdateStatus()
            if len(cols_to_ignore) != 0:
                assert cols_to_ignore[0] == col_name
                return result

            new_col = Column.create(col_name, col_schema)
            self._verify_column(new_col)
            assert self._tbl_version is not None
            result += self._tbl_version.get().add_columns([new_col], print_stats=print_stats, on_error=on_error)
            FileCache.get().emit_eviction_warnings()
            return result

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        result = do_add_computed_column()
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.op_attrs_from_update_status(result))
        return result

    def _verify_computed_col_value(self, col_name: str, value_expr: 'exprs.Expr') -> None:
        """Verify a user-supplied value expression for a computed column of this table."""
        # alter_computed_column() checks for dependency cycles before Column.check_value_expr() runs
        check_no_cellmd_refs(value_expr)
        if not value_expr.is_bound_by([self._tbl_version_path]):
            msg = f'The value expression of column {col_name!r} ({value_expr!s}) is not bound by {self._display_str()}'
            hint = unbound_column_hint(value_expr, [self._tbl_version_path])
            if hint is not None:
                raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, f'{msg}. {hint}')
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'{msg}: it references a column of another table. To read another table, call a `@pxt.query` function '
                'in the column.',
                guide='queries',
            )

    @classmethod
    def _verify_column(cls, col: Column) -> None:
        """Check integrity of user-supplied Column and supply defaults"""
        col.verify()

    @classmethod
    def _verify_schema(cls, schema: list[Column]) -> None:
        """Check integrity of user-supplied schema and set defaults"""
        for col in schema:
            cls._verify_column(col)

    @telemetry.spanned('pixeltable.drop_column', set_current=True)
    def drop_column(self, column: str | ColumnRef, if_not_exists: Literal['error', 'ignore'] = 'error') -> None:
        from pixeltable.catalog import retry_md_write_loop

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))

        # Retry loop is necessary because table metadata is loaded inside.
        # Note: the provided ColumnRef may belong to a different table.
        # lock_mutable_tree=True: we need to be able to see whether any transitive view has column dependents
        @retry_md_write_loop(tvps=[self._tbl_version_path], lock_mutable_tree=True)
        def do_drop_column() -> None:
            self._check_mutable('drop columns from')
            col: Column = None
            if_not_exists_ = IfNotExistsParam.validated(if_not_exists, 'if_not_exists')

            if isinstance(column, str):
                col = self._tbl_version_path.get_column(column)
                if col is None:
                    if if_not_exists_ == IfNotExistsParam.ERROR:
                        raise excs.NotFoundError(
                            excs.ErrorCode.COLUMN_NOT_FOUND, self._tbl_version_path.unknown_column_msg(column)
                        )
                    assert if_not_exists_ == IfNotExistsParam.IGNORE
                    return
                if col.get_tbl().id != self._tbl_version_path.tbl_id:
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot drop base table column {col.name!r}'
                    )
                col = self._tbl_version.get().cols_by_name[col.name]
            else:
                exists = self._tbl_version_path.has_column(column.col_md.qcolid)
                if not exists:
                    if if_not_exists_ == IfNotExistsParam.ERROR:
                        raise excs.NotFoundError(
                            excs.ErrorCode.COLUMN_NOT_FOUND,
                            self._tbl_version_path.unknown_column_msg(column.col.qualified_name),
                        )
                    assert if_not_exists_ == IfNotExistsParam.IGNORE
                    return
                col = column.col
                if col.get_tbl().id != self._tbl_version_path.tbl_id:
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot drop base table column {col.name!r}'
                    )

            dependent_user_cols = self._get_dependent_user_cols(col)
            if len(dependent_user_cols) > 0:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot drop column {col.name!r} because the following columns depend on it:\n'
                    f'{", ".join(c.name for c in dependent_user_cols)}',
                )

            views = self._get_views(recursive=True, mutable_only=True)

            # See if any view predicates depend on this column
            dependent_views: list[tuple[Table, exprs.Expr]] = []
            for view in views:
                if view._tbl_version is not None:
                    predicate = view._tbl_version.get().predicate
                    if predicate is not None:
                        for predicate_col in exprs.Expr.get_refd_column_ids(predicate.as_dict()):
                            if predicate_col.tbl_id == col.get_tbl().id and predicate_col.col_id == col.id:
                                dependent_views.append((view, predicate))

            if len(dependent_views) > 0:
                dependent_views_str = '\n'.join(
                    sorted(f'view: {view._path()}, predicate: {predicate!s}' for view, predicate in dependent_views)
                )
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot drop column {col.name!r} because the following views depend on it:\n{dependent_views_str}',
                )

            all_columns = self.columns()
            if len(all_columns) == 1 and col.name == all_columns[0]:
                raise excs.RequestError(
                    excs.ErrorCode.MISSING_REQUIRED,
                    f'Cannot drop column {col.name!r} because it is the last remaining column in this table.'
                    f' Tables must have at least one column.',
                )

            self._tbl_version.get().drop_column(col)

        do_drop_column()

    @telemetry.spanned('pixeltable.rename_column', set_current=True)
    def rename_column(self, old_name: str, new_name: str) -> None:
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with get_runtime().catalog.begin_md_write_xact(tvps=[self._tbl_version_path]):
            self._check_mutable('rename columns of')
            self._tbl_version.get().rename_column(old_name, new_name)

    @telemetry.spanned('pixeltable.alter_column', set_current=True)
    def alter_column(self, column: str | ColumnRef, *, type_: TypeForm) -> None:
        from pixeltable.catalog import retry_md_write_loop

        new_col_type = ts.ColumnType.normalize_type(type_, allow_builtin_types=False)
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))

        @retry_md_write_loop(tvps=[self._tbl_version_path], lock_mutable_tree=True)
        def do_alter_column() -> None:
            self._check_mutable('alter columns of')

            if isinstance(column, str):
                col = self._tbl_version_path.get_column(column)
                if col is None:
                    raise excs.NotFoundError(
                        excs.ErrorCode.COLUMN_NOT_FOUND, self._tbl_version_path.unknown_column_msg(column)
                    )
            else:
                if not self._tbl_version_path.has_column(column.col_md.qcolid):
                    raise excs.NotFoundError(
                        excs.ErrorCode.COLUMN_NOT_FOUND,
                        self._tbl_version_path.unknown_column_msg(column.col.qualified_name),
                    )
                col = column.col
            if col.get_tbl().id != self._tbl_version_path.tbl_id:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot alter base table column {col.name!r}'
                )
            if col.is_computed:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot alter the type of computed column {col.name!r}: its type follows from its expression. To '
                    f'change it, {self._replace_computed_col_hint(col)}',
                )
            if col.is_pk:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot alter the type of primary key column {col.name!r}'
                )
            if new_col_type == col.col_type:
                return
            if col.col_type.nullable or new_col_type != col.col_type.copy(nullable=True):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col.name!r} type cannot be changed from {col.col_type} to {new_col_type}: '
                    '`alter_column()` only changes a column to its nullable type, such as `pxt.String` to '
                    '`pxt.String | None`.',
                )
            dependents = get_runtime().catalog.get_non_nullable_dependents(col)
            if len(dependents) > 0:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col.name!r} cannot become nullable: non-nullable columns depend on it: '
                    f'{", ".join(dependents)}. Drop those columns first, and add them again afterwards, which '
                    'recomputes them.',
                )
            self._tbl_version.get().alter_column(col, new_col_type)

        do_alter_column()

    @telemetry.spanned('pixeltable.alter_computed_column', set_current=True)
    def alter_computed_column(self, *, recompute: bool = True, **kwargs: 'exprs.Expr') -> UpdateStatus:
        from pixeltable.catalog import retry_md_write_loop

        self._check_single_column_kwarg('alter_computed_column', '`col_name=expression`', kwargs)
        col_name, spec = next(iter(kwargs.items()))

        @retry_md_write_loop(tvps=[self._tbl_version_path], lock_mutable_tree=True)
        def do_alter_computed_column() -> UpdateStatus:
            self._check_mutable('alter columns of')

            col = self._tbl_version_path.get_column(fold_identifier(col_name))
            if col is None:
                raise excs.NotFoundError(
                    excs.ErrorCode.COLUMN_NOT_FOUND, self._tbl_version_path.unknown_column_msg(col_name)
                )
            if col.get_tbl().id != self._tbl_version_path.tbl_id:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot alter base table column {col.name!r}'
                )
            if not col.is_computed:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Column {col.name!r} is not a computed column'
                )

            new_value_expr = exprs.Expr.from_object(spec)
            if new_value_expr is None:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_EXPRESSION,
                    f'Column {col.name!r}: the new value needs to be a Pixeltable expression, '
                    f'but it is a `{type(spec)}`',
                )
            new_value_expr = new_value_expr.copy()
            new_value_expr.bind_rel_paths()
            self._verify_computed_col_value(col.name, new_value_expr)
            if new_value_expr.col_type.with_open_dicts() != col.col_type:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col.name!r}: the new value expression has type `{new_value_expr.col_type}`, but the '
                    f'column has type `{col.col_type}`. `alter_computed_column()` keeps the column type: pass an '
                    f'expression of that type, or {self._replace_computed_col_hint(col)}',
                )

            tv = self._tbl_version.get()
            result = tv.alter_computed_column(col, new_value_expr, recompute=recompute)
            FileCache.get().emit_eviction_warnings()
            return result

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        result = do_alter_computed_column()
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.op_attrs_from_update_status(result))
        return result

    @telemetry.spanned('pixeltable.add_btree_index', set_current=True)
    def add_btree_index(
        self, column: str | ColumnRef, *, idx_name: str | None = None, if_exists: Literal['error', 'ignore'] = 'error'
    ) -> None:
        self._check_mutable('add an index to')
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        # A B-tree index is parameterless, so replacing one with another achieves nothing; only 'error' and
        # 'ignore' are meaningful.
        if if_exists not in ('error', 'ignore'):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, f"if_exists must be one of: ['error', 'ignore']; got {if_exists!r}"
            )
        if_exists_ = IfExistsParam.validated(if_exists, 'if_exists')

        if idx_name is not None:
            # Index name must be a valid pixeltable column name
            Column.validate_name(idx_name)

        with get_runtime().catalog.begin_md_write_xact(tvps=[self._tbl_version_path], lock_mutable_tree=True):
            tv = self._tbl_version.get()
            col = self._resolve_column_parameter(column)

            existing_idx_by_name = tv.get_idx_by_name(idx_name) if idx_name is not None else None
            if existing_idx_by_name is not None and not isinstance(existing_idx_by_name.idx, index.BtreeIndex):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Index {idx_name!r} already exists, but is not a B-tree index.',
                )
            # Do nothing if an index already exists, if_exists is 'ignore', and no other error that TableVersion will
            # raise should take precedence.
            if (
                if_exists_ == IfExistsParam.IGNORE
                and not tv.has_default_idxs
                and (existing_idx_by_name is None or existing_idx_by_name.col.qid == col.qid)
                and col.tbl_handle.id == tv.id
                and tv.find_btree_index(col) is not None
            ):
                return

            _ = tv.add_index(col, idx_name=idx_name, idx=index.BtreeIndex(uses_value_col=tv.is_data_versioned))

        FileCache.get().emit_eviction_warnings()

    @telemetry.spanned('pixeltable.add_embedding_index', set_current=True)
    def add_embedding_index(
        self,
        column: str | ColumnRef,
        *,
        idx_name: str | None = None,
        embedding: pxt.Function | None = None,
        string_embed: pxt.Function | None = None,
        image_embed: pxt.Function | None = None,
        audio_embed: pxt.Function | None = None,
        video_embed: pxt.Function | None = None,
        document_embed: pxt.Function | None = None,
        metric: Literal['cosine', 'ip', 'l2'] = 'cosine',
        precision: Literal['fp16', 'fp32'] = 'fp16',
        if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
    ) -> None:
        self._validate_embedding_args(embedding, string_embed, image_embed)

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with get_runtime().catalog.begin_md_write_xact(tvps=[self._tbl_version_path], lock_mutable_tree=True):
            self._check_mutable('add an index to')
            col = self._resolve_column_parameter(column)

            # idx_name must be a valid pixeltable column name
            if idx_name is not None:
                Column.validate_name(idx_name)
                # Named index: duplicate detection is by name. Handle a name collision before constructing the new
                # index, so that if_exists='ignore' remains a true no-op and never surfaces validation errors.
                existing_idx = self._tbl_version.get().get_idx_by_name(idx_name)
                if existing_idx is not None:
                    if_exists_ = IfExistsParam.validated(if_exists, 'if_exists')
                    # An index with the same name already exists. Handle it according to if_exists.
                    if if_exists_ == IfExistsParam.ERROR:
                        raise excs.AlreadyExistsError(
                            excs.ErrorCode.INDEX_ALREADY_EXISTS, f'Duplicate index name: {idx_name}'
                        )
                    if not isinstance(existing_idx.idx, index.EmbeddingIndex):
                        raise excs.RequestError(
                            excs.ErrorCode.UNSUPPORTED_OPERATION,
                            f'Index {idx_name!r} is not an embedding index. Cannot {if_exists_.name.lower()} it.',
                        )
                    if if_exists_ == IfExistsParam.IGNORE:
                        return
                    assert if_exists_ in (IfExistsParam.REPLACE, IfExistsParam.REPLACE_FORCE)
                    self.drop_index(idx_name=idx_name)
                    assert self._tbl_version.get().get_idx_by_name(idx_name) is None

            from pixeltable.index import EmbeddingIndex

            # validate EmbeddingIndex args; the resulting index is also used for duplicate detection
            idx = EmbeddingIndex(
                metric=metric,
                precision=precision,
                embed=embedding,
                string_embed=string_embed,
                image_embed=image_embed,
                audio_embed=audio_embed,
                video_embed=video_embed,
                document_embed=document_embed,
                column=col,  # Pass column for shape validation
            )
            _ = idx.create_value_expr(col.column_version_md())  # validation only; result discarded

            if idx_name is None:
                # Unnamed index: duplicate detection is by index definition on this column.
                matches = self._find_matching_embedding_idxs(col, idx)
                if len(matches) > 0:
                    if_exists_ = IfExistsParam.validated(if_exists, 'if_exists')
                    if if_exists_ == IfExistsParam.ERROR:
                        raise excs.AlreadyExistsError(
                            excs.ErrorCode.INDEX_ALREADY_EXISTS,
                            f'An identical embedding index already exists on column {col.name!r} '
                            f'(index {matches[0].name!r}). Pass a distinct idx_name, '
                            f"or if_exists='ignore' / 'replace'.",
                        )
                    if if_exists_ == IfExistsParam.IGNORE:
                        return
                    assert if_exists_ in (IfExistsParam.REPLACE, IfExistsParam.REPLACE_FORCE)
                    for info in matches:
                        self.drop_index(idx_name=info.name)

            _ = self._tbl_version.get().add_index(col, idx_name=idx_name, idx=idx)
            # TODO: how to deal with exceptions here? drop the index and raise?
            FileCache.get().emit_eviction_warnings()

    def _find_matching_embedding_idxs(self, col: Column, idx: index.EmbeddingIndex) -> list[TableVersion.IndexInfo]:
        """Return existing embedding indices on col that are defined identically to idx."""
        # the serialized dict contains everything we care about
        target = idx.as_dict()
        return [
            info
            for info in self._tbl_version.get().idxs_by_col.get(col.qid, [])
            if isinstance(info.idx, index.EmbeddingIndex) and info.idx.as_dict() == target
        ]

    @telemetry.spanned('pixeltable.drop_embedding_index', set_current=True)
    def drop_embedding_index(
        self,
        *,
        column: str | ColumnRef | None = None,
        idx_name: str | None = None,
        if_not_exists: Literal['error', 'ignore'] = 'error',
    ) -> None:
        if (column is None) == (idx_name is None):
            raise excs.RequestError(
                excs.ErrorCode.MISSING_REQUIRED, "Exactly one of 'column' or 'idx_name' must be provided"
            )

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with get_runtime().catalog.begin_md_write_xact(tvps=[self._tbl_version_path], lock_mutable_tree=True):
            col: Column = None
            if idx_name is None:
                col = self._resolve_column_parameter(column)
                assert col is not None

            self._drop_index(col=col, idx_name=idx_name, _idx_class=index.EmbeddingIndex, if_not_exists=if_not_exists)

    def _resolve_column_parameter(self, column: str | ColumnRef) -> Column:
        """Resolve a column parameter to a Column object"""
        col: Column = None
        if isinstance(column, str):
            col = self._tbl_version_path.get_column(column)
            if col is None:
                raise excs.NotFoundError(
                    excs.ErrorCode.COLUMN_NOT_FOUND, self._tbl_version_path.unknown_column_msg(column)
                )
        elif isinstance(column, ColumnRef):
            exists = self._tbl_version_path.has_column(column.col.qid)
            if not exists:
                raise excs.NotFoundError(
                    excs.ErrorCode.COLUMN_NOT_FOUND,
                    self._tbl_version_path.unknown_column_msg(column.col.qualified_name),
                )
            col = column.col
        else:
            raise excs.RequestError(excs.ErrorCode.TYPE_MISMATCH, f'Invalid column parameter type: {type(column)}')
        return col

    @telemetry.spanned('pixeltable.drop_index', set_current=True)
    def drop_index(
        self,
        *,
        column: str | ColumnRef | None = None,
        idx_name: str | None = None,
        if_not_exists: Literal['error', 'ignore'] = 'error',
    ) -> None:
        if (column is None) == (idx_name is None):
            raise excs.RequestError(
                excs.ErrorCode.MISSING_REQUIRED, "Exactly one of 'column' or 'idx_name' must be provided"
            )

        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with get_runtime().catalog.begin_md_write_xact(tvps=[self._tbl_version_path], lock_mutable_tree=True):
            col: Column = None
            if idx_name is None:
                col = self._resolve_column_parameter(column)
                assert col is not None

            self._drop_index(col=col, idx_name=idx_name, if_not_exists=if_not_exists)

    def _drop_index(
        self,
        *,
        col: Column | None = None,
        idx_name: str | None = None,
        _idx_class: type[index.IndexBase] | None = None,
        if_not_exists: Literal['error', 'ignore'] = 'error',
    ) -> None:
        self._check_mutable('drop an index from')
        assert (col is None) != (idx_name is None)

        if idx_name is not None:
            if_not_exists_ = IfNotExistsParam.validated(if_not_exists, 'if_not_exists')
            idx_info = self._tbl_version.get().get_idx_by_name(idx_name)
            if idx_info is None:
                if if_not_exists_ == IfNotExistsParam.ERROR:
                    raise excs.NotFoundError(excs.ErrorCode.INDEX_NOT_FOUND, f'Index {idx_name!r} does not exist')
                assert if_not_exists_ == IfNotExistsParam.IGNORE
                return
        else:
            if col.get_tbl().id != self._tbl_version.id:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col.name!r}: '
                    f'cannot drop index from column that belongs to base table {col.get_tbl().name!r}',
                )
            idx_info_list = [info for info in self._tbl_version.get().idxs_by_name.values() if info.col.id == col.id]
            if _idx_class is not None:
                idx_info_list = [info for info in idx_info_list if isinstance(info.idx, _idx_class)]
            if len(idx_info_list) == 0:
                if_not_exists_ = IfNotExistsParam.validated(if_not_exists, 'if_not_exists')
                if if_not_exists_ == IfNotExistsParam.ERROR:
                    raise excs.NotFoundError(
                        excs.ErrorCode.INDEX_NOT_FOUND, f'Column {col.name!r} does not have an index'
                    )
                assert if_not_exists_ == IfNotExistsParam.IGNORE
                return
            if len(idx_info_list) > 1:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col.name!r} has multiple indices; specify `idx_name` explicitly to drop one',
                )
            idx_info = idx_info_list[0]

        # Find out if anything depends on this index. An index that is created directly on the indexed column has no
        # value column, and therefore nothing that can reference it.
        if idx_info.val_col is not None:
            dependent_user_cols = self._get_dependent_user_cols(idx_info.val_col)
            if len(dependent_user_cols) > 0:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot drop index {idx_info.name!r} because the following columns depend on it:\n'
                    f'{", ".join(c.name for c in dependent_user_cols)}',
                )
        self._tbl_version.get().drop_index(idx_info.id)

    @overload
    def insert(
        self,
        source: TableDataSource,
        /,
        *,
        source_format: Literal['csv', 'excel', 'parquet', 'json'] | None = None,
        schema_overrides: dict[str, ts.ColumnType] | None = None,
        on_error: Literal['abort', 'ignore'] = 'abort',
        if_exists: Literal['error', 'ignore'] = 'error',
        print_stats: bool = False,
        return_rows: bool = False,
        **kwargs: Any,
    ) -> UpdateStatus: ...

    @overload
    def insert(
        self,
        /,
        *,
        on_error: Literal['abort', 'ignore'] = 'abort',
        if_exists: Literal['error', 'ignore'] = 'error',
        print_stats: bool = False,
        return_rows: bool = False,
        **kwargs: Any,
    ) -> UpdateStatus: ...

    @abc.abstractmethod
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
        return_rows: bool = False,
        **kwargs: Any,
    ) -> UpdateStatus:
        raise NotImplementedError

    @telemetry.spanned('pixeltable.update', set_current=True)
    def update(
        self, value_spec: dict[str, Any], where: 'exprs.Expr' | None = None, *, return_rows: bool = False
    ) -> UpdateStatus:
        self._validate_update_value_spec(value_spec)
        self._validate_where(where)
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with get_runtime().catalog.begin_data_write_xact(tvps=[self._tbl_version_path]):
            self._check_mutable('update')
            tv = self._tbl_version.get()
            result = tv.update(value_spec, where, return_rows=return_rows)
            telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table=tv.name, version=tv.version))
            telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.op_attrs_from_update_status(result))
            FileCache.get().emit_eviction_warnings()
            return result

    @telemetry.spanned('pixeltable.batch_update', set_current=True)
    def batch_update(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        if_not_exists: Literal['error', 'ignore', 'insert'] = 'error',
        return_rows: bool = False,
    ) -> UpdateStatus:
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with get_runtime().catalog.begin_data_write_xact(tvps=[self._tbl_version_path]):
            self._check_mutable('update')
            rows = list(rows)
            if len(rows) == 0:
                return UpdateStatus(rows=[] if return_rows else None)
            row_updates: list[dict[Column, exprs.Expr]] = []
            pk_col_names = {c.name for c in self._tbl_version.get().primary_key_columns()}

            # pseudo-column _rowid: contains the rowid of the row to update and can be used instead of the primary key
            has_rowid = _ROWID_COLUMN_NAME in rows[0]
            if not self._tbl_version.get().is_data_versioned and any(_ROWID_COLUMN_NAME in row for row in rows):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'batch_update(): {_ROWID_COLUMN_NAME} is not supported for operational tables',
                )
            rowids: list[tuple[int, ...]] = []
            if len(pk_col_names) == 0 and not has_rowid:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_ARGUMENT,
                    'Table must have primary key for batch update. Use `update()` with `where=` instead; a primary key '
                    'is declared when the table is created.',
                    guide='tables',
                )

            for row_spec in rows:
                col_vals = self._tbl_version.get()._validate_update_spec(
                    row_spec, allow_pk=not has_rowid, allow_exprs=False, allow_media=False
                )
                if has_rowid:
                    # every row must specify _rowid if any does
                    if _ROWID_COLUMN_NAME not in row_spec:
                        raise excs.InternalError(
                            excs.ErrorCode.INTERNAL_ERROR,
                            f'Malformed batch update: row is missing {_ROWID_COLUMN_NAME}',
                        )
                    rowids.append(row_spec[_ROWID_COLUMN_NAME])
                else:
                    col_names = {col.name for col in col_vals}
                    if any(pk_col_name not in col_names for pk_col_name in pk_col_names):
                        missing_cols = pk_col_names - {col.name for col in col_vals}
                        raise excs.RequestError(
                            excs.ErrorCode.UNSUPPORTED_OPERATION,
                            f'Primary key column(s) {", ".join(repr(c) for c in missing_cols)} missing in {row_spec}',
                        )
                row_updates.append(col_vals)

            tv = self._tbl_version.get()
            result = tv.batch_update(
                row_updates,
                rowids,
                error_if_not_exists=if_not_exists == 'error',
                insert_if_not_exists=if_not_exists == 'insert',
                return_rows=return_rows,
            )
            telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table=tv.name, version=tv.version))
            telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.op_attrs_from_update_status(result))
            FileCache.get().emit_eviction_warnings()
            return result

    @telemetry.spanned('pixeltable.recompute_columns', set_current=True)
    def recompute_columns(
        self, *columns: str | ColumnRef, where: 'exprs.Expr' | None = None, errors_only: bool = False
    ) -> UpdateStatus:
        cat = get_runtime().catalog
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with cat.begin_data_write_xact(tvps=[self._tbl_version_path]):
            col_names = self._recompute_col_names(columns, errors_only)
            if where is not None and not where.is_bound_by([self._tbl_version_path]):
                msg = f'`where` predicate ({where!s}) is not bound by {self._display_str()}'
                hint = unbound_column_hint(where, [self._tbl_version_path])
                if hint is not None:
                    raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, f'{msg}. {hint}')
                msg += ': it references a column of another table.'
                if any(col.is_pk for col in self._tbl_version_path.column_md()):
                    msg += (
                        ' To choose rows by another table, collect their primary keys from a join query and pass them '
                        'to `where`.'
                    )
                raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, msg, guide='tables')

            tv = self._tbl_version.get()
            result = tv.recompute_columns(col_names, where=where, errors_only=errors_only)
            telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table=tv.name, version=tv.version))
            telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.op_attrs_from_update_status(result))
            FileCache.get().emit_eviction_warnings()
            return result

    def _check_recompute(self, *columns: str | ColumnRef, errors_only: bool = False) -> list[str]:
        with get_runtime().catalog.begin_data_read_xact(tvps=[self._tbl_version_path]):
            return self._recompute_col_names(columns, errors_only)

    def _recompute_col_names(self, columns: Sequence[str | ColumnRef], errors_only: bool) -> list[str]:
        """Validate the arguments of recompute_columns() and return the names of the columns to recompute."""
        self._check_mutable('recompute columns of')
        if len(columns) == 0:
            raise excs.RequestError(
                excs.ErrorCode.MISSING_REQUIRED, 'At least one column must be specified to recompute'
            )
        if errors_only and len(columns) > 1:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                'Cannot use errors_only=True with multiple columns. Call `recompute_columns(col, errors_only=True)` '
                'once per column.',
            )

        col_names: list[str] = []
        for column in columns:
            resolved_column: Column
            if isinstance(column, str):
                resolved_column = self._tbl_version_path.get_column(column)
                if resolved_column is None:
                    raise excs.NotFoundError(
                        excs.ErrorCode.COLUMN_NOT_FOUND, self._tbl_version_path.unknown_column_msg(column)
                    )
            else:
                assert isinstance(column, ColumnRef)
                resolved_column = column.col
                if not self._tbl_version_path.has_column(resolved_column.qid):
                    raise excs.NotFoundError(
                        excs.ErrorCode.COLUMN_NOT_FOUND,
                        self._tbl_version_path.unknown_column_msg(resolved_column.qualified_name),
                    )
            if not resolved_column.is_computed:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Column {resolved_column.name!r} is not a computed column'
                )
            if resolved_column.get_tbl().id != self._tbl_version_path.tbl_id:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot recompute column of a base: {resolved_column.name}'
                )
            col_names.append(resolved_column.name)
        return col_names

    def delete(self, where: 'exprs.Expr' | None = None) -> UpdateStatus:
        raise NotImplementedError

    @telemetry.spanned('pixeltable.revert', set_current=True)
    def revert(self) -> None:
        telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table_id=str(self._id)))
        with get_runtime().catalog.begin_md_write_xact(tvps=[self._tbl_version_path], lock_mutable_tree=True):
            self._check_mutable('revert')
            tv = self._tbl_version.get()
            if not tv.is_data_versioned:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, 'Revert is supported on data-versioned tables only'
                )
            tv.revert()
            telemetry.add_attrs(telemetry.func_span(), **telemetry_schemas.OpAttrs(table=tv.name, version=tv.version))
            # remove cached md in order to force a reload on the next operation
            self._tbl_version_path.clear_cached_md()

    def __dir__(self) -> list[str]:
        return list(super().__dir__()) + list(self._get_schema().keys())

    def _ipython_key_completions_(self) -> list[str]:
        return list(self._get_schema().keys())

    def get_versions(self, n: int | None = None) -> list[VersionMetadata]:
        if n is None:
            n = 1_000_000_000
        if not isinstance(n, int) or n < 1:
            raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, f'Invalid value for `n`: {n}')

        # Retrieve the table history components from the catalog
        tbl_id = self._id
        # Collect an extra version, if available, to allow for computation of the first version's schema change
        vers_list = get_runtime().catalog.collect_tbl_history(tbl_id, n + 1)

        # Construct the metadata change description dictionary
        md_list = [(vers_md.version_md.version, vers_md.schema_version_md.columns) for vers_md in vers_list]
        md_dict = MetadataUtils.create_md_change_dict(md_list)

        # Construct report lines
        if len(vers_list) > n:
            assert len(vers_list) == n + 1
            over_count = 1
        else:
            over_count = 0

        metadata_dicts: list[VersionMetadata] = []
        for vers_md in vers_list[0 : len(vers_list) - over_count]:
            version = vers_md.version_md.version
            schema_change = md_dict.get(version, None)
            update_status = vers_md.version_md.update_status
            if update_status is None:
                update_status = UpdateStatus()
            change_type: Literal['schema', 'data'] = 'schema' if schema_change is not None else 'data'
            rcs = update_status.row_count_stats + update_status.cascade_row_count_stats
            metadata_dicts.append(
                VersionMetadata(
                    version=version,
                    created_at=datetime.datetime.fromtimestamp(vers_md.version_md.created_at, tz=datetime.timezone.utc),
                    user=vers_md.version_md.user,
                    change_type=change_type,
                    inserts=rcs.inserted_rows,
                    updates=rcs.updated_rows,
                    deletes=rcs.deleted_rows,
                    errors=rcs.num_excs,
                    schema_change=schema_change,
                )
            )

        return metadata_dicts
