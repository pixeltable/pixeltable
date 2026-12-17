from __future__ import annotations

import copy
import dataclasses
import itertools
import logging
import time
import warnings
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Literal, Sequence
from uuid import UUID

import sqlalchemy as sql
from sqlalchemy import exc as sql_exc

import pixeltable.exceptions as excs
import pixeltable.exprs as exprs
import pixeltable.index as index
import pixeltable.type_system as ts
from pixeltable import telemetry, telemetry_schemas
from pixeltable.env import Env
from pixeltable.exprs.inline_expr import InlineDict
from pixeltable.func.iterator import GeneratingFunctionCall
from pixeltable.metadata import schema
from pixeltable.runtime import get_runtime
from pixeltable.utils.object_stores import ObjectOps

from .column import Column
from .globals import (
    _ROWID_COLUMN_NAME,
    PY_RERUN_HINT,
    IndexSpec,
    MediaValidation,
    fold_identifier,
    fold_mapping_keys,
    is_valid_identifier,
)
from .tbl_ops import (
    CreateColumnMdOp,
    CreateStoreColumnsOp,
    CreateStoreIdxsOp,
    CreateTableVersionOp,
    DeleteTableMdOp,
    DeleteTableMediaFilesOp,
    TableOp,
    TableOpsBuilder,
)
from .types import QColumnId, TableVersionKey, TableVersionMd
from .update_status import RowCountStats, UpdateStatus
from .utils import generate_idx_name, validate_idxs

if TYPE_CHECKING:
    from pixeltable import exec, store
    from pixeltable._query import Query
    from pixeltable.catalog.table_version_handle import TableVersionHandle
    from pixeltable.io.data_sources import SqlDataSource
    from pixeltable.plan import SampleClause, UpdatePlan

    from .table_path import TableVersionPath

_logger = logging.getLogger(__name__)

_ADD_PK_COLUMN_HINT = (
    'A primary key is declared when the table is created. Without `primary_key=True`, the column is added as a '
    "regular column; to make it a key, create a new table with the key and insert this table's rows."
)

_ADD_COMPUTED_COLUMN_FIX = (
    "To add the column anyway, pass `on_error='ignore'` to `add_computed_column()`: the failed cells are null, and the "
    "column's `errortype` and `errormsg` record their errors."
)

_SCHEMA_UPDATE_FIX = f"Change the column's expression to handle that row, or change the row. {PY_RERUN_HINT}"

_ADD_NON_NULLABLE_COLUMN_HINT = 'Declare it nullable, as in `pxt.String | None`.'


def _plan_node_names(plan: 'exec.ExecNode') -> list[str]:
    """Node class names in plan-chain order (consumer first), for PlanAttrs.nodes."""
    names: list[str] = []
    node: exec.ExecNode | None = plan
    while node is not None:
        names.append(type(node).__name__)
        node = node.input
    return names


class _CycleFoundError(Exception):
    """Raised by _topological_sort() when the graph turns out to be cyclic."""

    cycle: list[int]

    def __init__(self, cycle: list[int]):
        super().__init__(f'cycle: {cycle}')
        self.cycle = cycle


def _topological_sort(graph: dict[int, set[int]]) -> list[int]:
    """Return the nodes of graph, each one preceded by the nodes it points at.

    graph maps a node to the nodes it points at; each of those needs an entry of its own.

    Raises:
        _CycleFoundError: if graph is cyclic
    """
    # sort the graph for a deterministic result
    sorted_graph: dict[int, list[int]] = {node: sorted(graph[node]) for node in sorted(graph)}

    # result and current_path need to be sorted sets for order preservation and fast membership checks
    result: dict[int, None] = {}
    # records the current tree path
    current_path: dict[int, None] = {}

    def dfs(node: int) -> None:
        if node in result:
            return
        if node in current_path:
            path = list(current_path)
            raise _CycleFoundError(path[path.index(node) :])
        current_path[node] = None
        for next_ in sorted_graph[node]:
            dfs(next_)
        del current_path[node]
        result[node] = None

    for node in sorted_graph:
        dfs(node)
    return list(result)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ViewPropagationInfo:
    """Metadata needed to propagate an insert/update to the target's views.

    The fields refer to the original write target.
    """

    # The columns changed by the write operation, directly or transitively: the columns named in the update (assigned,
    # or recomputed on request), and every column of the table and its views that transitively depends on them through
    # a value expression or iterator arguments. Includes unstored columns and iterator columns. Empty for an insert.
    updated_cols: list[Column]

    # The stored, user-visible columns in updated_cols that the update doesn't assign. Empty for an insert.
    recomputed_cols: list[Column]

    # The table's next_row_id before the insert. For rows created at the current version:
    # rowid < first_inserted_rowid: updated row
    # rowid >= first_inserted_rowid: inserted row
    # None for a write without inserts and for an operational table.
    first_inserted_rowid: int | None

    # The creation time of the new versions of the table and its views
    timestamp: float

    # True if the write may have inserted rows into the write target
    has_inserts: bool = False


class TableVersion:
    """
    TableVersion represents a particular version of a table/view along with its physical representation:
    - the physical representation is a store table with indices
    - the version can be mutable or a snapshot
    - tables and their recursive views form a tree, and a mutable TableVersion also records its own
      mutable views in order to propagate updates
    - each view TableVersion records its base:
      * the base is correct only for mutable views (snapshot versions form a DAG, not a tree)
      * the base is useful for getting access to the StoreTable and the base id
      * TODO: create a separate hierarchy of objects that records the version-independent tree of tables/views, and
        have TableVersions reference those
    - mutable TableVersions record their TableVersionPath, which is needed for expr evaluation in updates

    Effective version distinguishes between live tables and snapshots:
    - None for a live table (that can receive updates)
    - VersionMd.version for a snapshot

    Instances of TableVersion should not be stored as member variables (ie, used across transaction boundaries).
    Use a TableVersionHandle instead.

    Only TableVersion and Catalog interact directly with stored metadata. Everything else needs to go through these
    two classes.
    """

    # number of rows per delete statement, when the rows to delete are identified in Python
    _DELETE_BATCH_SIZE = 10_000

    key: TableVersionKey

    # record metadata stored in catalog
    _tbl_md: schema.TableMd
    _version_md: schema.VersionMd
    # User and system columns that are visible in this schema version.
    _schema_version_md: schema.SchemaVersionMd

    path: 'TableVersionPath' | None  # only set for non-snapshots; needed to resolve computed cols
    base: TableVersionHandle | None  # only set for views
    predicate: exprs.Expr | None
    sample_clause: 'SampleClause' | None

    iterator_call: GeneratingFunctionCall | None
    num_iterator_cols: int

    # target for data operation propagation (only set for non-snapshots, and only records non-snapshot views)
    mutable_views: frozenset[TableVersionHandle]

    # User and system columns that are live in this schema version, guaranteed to be ordered by column id (asc)
    cols_by_id: dict[int, Column]
    # Only the user-facing (named) columns visible in this version, guaranteed to be ordered by column id (asc)
    cols_by_name: dict[str, Column]

    # True if this TableVersion instance can have indices:
    # - live version of a mutable table
    supports_idxs: bool

    # only populated with indices visible in this TableVersion instance
    idxs: dict[int, TableVersion.IndexInfo]  # key: index id
    idxs_by_name: dict[str, TableVersion.IndexInfo]
    idxs_by_col: dict[QColumnId, list[TableVersion.IndexInfo]]

    store_tbl: 'store.StoreBase' | None

    is_initialized: bool  # True if init() has been called

    # used by Catalog to invalidate cached instances at the end of a transaction;
    # True if this instance reflects the state of stored metadata in the context of this transaction and
    # it is the instance cached in Catalog
    is_validated: bool

    @dataclasses.dataclass
    class IndexInfo:
        id: int
        name: str
        idx: index.IndexBase
        col: Column
        # Three valid combinations of value and undo columns:
        # 1. val_col and undo_col are both None: the index is backed by a store index created directly on the
        #    indexed column. Example: any B-tree index on an operational table.
        # 2. val_col is present, undo_col is None: no row is ever soft-deleted, so there is no index value to
        #    preserve. Example: an embedding index on an operational table.
        # 3. val_col and undo_col are both present: undo_col preserves the index value of an expired row.
        #    Example: any index on a data-versioned table.
        val_col: Column | None
        undo_col: Column | None

        @property
        def columns(self) -> list[Column]:
            """This index's value and undo columns, if it has them."""
            return [c for c in (self.val_col, self.undo_col) if c is not None]

        @property
        def indexed_sa_col(self) -> sql.Column:
            """The store column that the store index is created on."""
            if self.idx.uses_value_col:
                return self.val_col.sa_col
            return self.col.sa_col

    def __init__(
        self,
        key: TableVersionKey,
        tbl_md: schema.TableMd,
        version_md: schema.VersionMd,
        schema_version_md: schema.SchemaVersionMd,
        mutable_views: list[TableVersionHandle],
        base_path: 'TableVersionPath' | None = None,
        base: TableVersionHandle | None = None,
    ):
        self.is_validated = True  # a freshly constructed instance is always valid
        self.is_initialized = False
        self.key = key
        self._tbl_md = copy.deepcopy(tbl_md)
        self._version_md = copy.deepcopy(version_md)
        self._schema_version_md = copy.deepcopy(schema_version_md)
        assert self.is_data_versioned or self._version_md.version == self._schema_version_md.schema_version, (
            self._version_md,
            self._schema_version_md,
        )
        assert not (self.is_view and base is None)
        self.base = base
        self.store_tbl = None

        # mutable tables need their TableVersionPath for expr eval during updates
        from .table_path import TableVersionPath
        from .table_version_handle import TableVersionHandle

        if self.is_snapshot:
            self.path = None
        else:
            self_handle = TableVersionHandle(key)
            if self.is_view:
                assert base_path is not None
            self.path = TableVersionPath(self_handle, base=base_path)

        # view-specific initialization
        from pixeltable import exprs
        from pixeltable.plan import SampleClause

        predicate_dict = None if self.view_md is None or self.view_md.predicate is None else self.view_md.predicate
        self.predicate = exprs.Expr.from_dict(predicate_dict) if predicate_dict is not None else None
        sample_dict = None if self.view_md is None or self.view_md.sample_clause is None else self.view_md.sample_clause
        self.sample_clause = SampleClause.from_dict(sample_dict) if sample_dict is not None else None

        # component view-specific initialization
        self.iterator_call = None
        self.num_iterator_cols = 0
        if self.view_md is not None and self.view_md.iterator_call is not None:
            self.iterator_call = GeneratingFunctionCall.from_dict(self.view_md.iterator_call)
            # outputs is None: this catches views created before iterator outputs were persisted;
            # for those, num_iterator_cols stays 0, which keeps the view loadable and its stored data readable
            if self.iterator_call.outputs is not None:
                self.num_iterator_cols = len(self.iterator_call.outputs)

        self.mutable_views = frozenset(mutable_views)
        assert self.is_mutable or len(self.mutable_views) == 0

        self.cols_by_name = {}
        self.cols_by_id = {}
        self.idxs = {}
        self.idxs_by_name = {}
        self.idxs_by_col = {}
        self.supports_idxs = self.effective_version is None

    def __hash__(self) -> int:
        return hash(self.id)

    @property
    def versioned_name(self) -> str:
        if self.effective_version is None:
            return self.name
        else:
            return f'{self.name}:{self.effective_version}'

    def __repr__(self) -> str:
        version_info = ''
        if self.is_data_versioned:
            version_info = f', effective_version={self.effective_version}, version={self.version}'
        return (
            f'TableVersion(id={self.id!r}, name={self.name!r}, '
            f'is_data_versioned={self.is_data_versioned}{version_info})'
        )

    @property
    def handle(self) -> 'TableVersionHandle':
        from .table_version_handle import TableVersionHandle

        return TableVersionHandle(self.key)

    @telemetry.spanned('pixeltable.media.delete', level=telemetry.DEBUG)
    def delete_media(self, tbl_version: int | None = None) -> None:
        # Assemble a set of column destinations and delete objects from all of them
        # None is a valid column destination which refers to the default object location
        destinations = {col.destination for col in self.cols_by_id.values() if col.is_stored}
        # the files that CellMaterializationNode wrote for this table's array, binary and json cells
        destinations.add(Env.get().cell_materialization_dest)
        counts = [ObjectOps.delete(dest, self.id, tbl_version=tbl_version) for dest in destinations]
        reported_counts = [c for c in counts if c is not None]
        telemetry.add_attrs(
            telemetry.func_span(),
            **telemetry_schemas.MediaDeleteAttrs(
                destinations=[str(d) if d is not None else str(Env.get().media_dir) for d in destinations],
                num_files=sum(reported_counts) if reported_counts else None,
            ),
        )

    def drop_ops(self) -> tuple[list[TableOp], bool]:
        """Return the drop operations, and whether versions were advanced."""
        new_version = self.is_mutable and self.is_data_versioned
        if new_version:
            self.bump_version(bump_schema_version=True)
        id_str = str(self.id)
        ops = (
            TableOpsBuilder(id_str, tbl_version=self._tbl_md.current_version)
            .add(DeleteTableMediaFilesOp)
            .add(DeleteTableMdOp, is_view=self.is_view)
            .build()
        )
        return ops, new_version

    def init(self) -> None:
        """
        Initialize schema-related in-memory metadata separately, now that this TableVersion instance is visible
        in Catalog.
        """
        cat = get_runtime().catalog
        assert self.key in cat._tbl_versions
        self._init_schema()
        if self.is_mutable:
            cat.record_column_dependencies(self)

        self.is_initialized = True

    def _init_schema(self) -> None:
        from pixeltable.store import StoreComponentView, StoreTable, StoreView

        assert len(self.cols_by_id) == 0
        assert len(self.idxs) == 0

        # Construct a target table versions dict for column retargeting, if needed
        tvp: TableVersionPath | None = None
        if self.effective_version is not None:
            # for snapshot TableVersion instances, we need to retarget the column value_exprs to the snapshot;
            # otherwise they'll incorrectly refer to the live table. So, construct a full TableVersionPath to
            # use for retargeting.
            tvp = get_runtime().catalog.construct_tvp(
                self.id, self.effective_version, self.tbl_md.ancestors, self.version_md.created_at
            )
        target_tbl_versions = {tvh.id: tvh.get() for tvh in tvp.get_tbl_versions()} if tvp is not None else None

        # Reconstruct Column and Index objects from metadata, populating all internal lookup structures.
        for col_md in self._column_md_in_resolution_order():
            schema_col_md = self._schema_version_md.columns[col_md.id]
            col_type = ts.ColumnType.from_dict(schema_col_md.col_type)
            media_val = (
                MediaValidation[schema_col_md.media_validation.upper()]
                if schema_col_md.media_validation is not None
                else None
            )

            is_iterator_col = self.is_component_view and col_md.id < self.num_iterator_cols
            value_expr = self._init_col_value_expr_from_md(schema_col_md, target_tbl_versions)

            col = Column(
                col_id=col_md.id,
                name=schema_col_md.name,
                col_type=col_type,
                is_pk=schema_col_md.is_pk,
                is_iterator_col=is_iterator_col,
                stored=col_md.stored,
                media_validation=media_val,
                sa_col_type=ts.sa_type_from_dict(col_md.sa_col_type) if col_md.sa_col_type is not None else None,
                schema_version_add=col_md.schema_version_add,
                schema_version_drop=col_md.schema_version_drop,
                stores_cellmd=col_md.stores_cellmd,
                computed_with=value_expr,
                value_expr_dict=schema_col_md.value_expr,
                tbl_handle=self.handle,
                destination=col_md.destination,
                custom_metadata=schema_col_md.custom_metadata if schema_col_md is not None else None,
                comment=schema_col_md.comment,
            )

            self.cols_by_id[col.id] = col
            if not col.is_system_col:
                self.cols_by_name[col.name] = col

        # Various usages of cols_by_id and cols_by_name require them ordered by id
        self.cols_by_id = dict(sorted(self.cols_by_id.items()))
        self.cols_by_name = {col.name: col for col in self.cols_by_id.values() if not col.is_system_col}

        # Initialize indexes
        if self.supports_idxs:
            for idx_md in self.tbl_md.index_md.values():
                if not idx_md.is_visible_in_version(self.schema_version):
                    continue
                cls_name = idx_md.class_fqn.rsplit('.', 1)[-1]
                cls = getattr(index, cls_name)
                self._init_idx(cls.from_dict(idx_md.init_args), idx_md)

        # create the sqlalchemy schema, after instantiating all Columns
        if self.is_component_view:
            self.store_tbl = StoreComponentView(self)
        elif self.is_view:
            self.store_tbl = StoreView(self)
        else:
            self.store_tbl = StoreTable(self)

    def _init_col_value_expr_from_md(
        self, schema_col_md: schema.SchemaColumn, target_tbl_versions: dict[UUID, 'TableVersion'] | None
    ) -> exprs.Expr | None:
        if schema_col_md.value_expr is None:
            return None
        value_expr = exprs.Expr.from_dict(schema_col_md.value_expr, target_tbl_versions)
        value_expr.bind_rel_paths()
        if not value_expr.is_valid:
            col_name = schema_col_md.name if schema_col_md is not None else '<unnamed>'
            message = '\n'.join(
                (
                    f'The computed column {col_name!r} in table {self.name!r} is no longer valid.',
                    value_expr.validation_error.catalog_error_msg(),
                    'You can continue to query existing data from this column, '
                    'but evaluating it on new data will raise an error.',
                )
            )
            warnings.warn(message, category=excs.PixeltableWarning)  # noqa: B028
        return value_expr

    def _column_md_in_resolution_order(self) -> list[schema.ColumnMd]:
        """The md of the columns visible in this schema version, ordered so that a column's value expression only
        references columns that precede it.
        """
        visible: dict[int, schema.ColumnMd] = {
            md.id: md for md in self.tbl_md.column_md.values() if md.is_visible_in_version(self.schema_version)
        }
        deps: dict[int, set[int]] = {}
        for col_id in visible:
            own_refs = self._own_col_refs(self._schema_version_md.columns[col_id].value_expr)
            non_visible_refs: set[int] = own_refs - visible.keys()
            assert len(non_visible_refs) == 0, (
                f'{self.name}: column {col_id} references dropped columns {non_visible_refs}'
            )
            deps[col_id] = own_refs

        try:
            return [visible[col_id] for col_id in _topological_sort(deps)]
        except _CycleFoundError as exc:
            raise AssertionError(f'{self.name}: circular dependency among columns {exc.cycle}') from exc

    def _init_idx(self, idx: index.IndexBase, md: schema.IndexMd) -> None:
        indexed_col_id = QColumnId(UUID(md.indexed_col_tbl_id), md.indexed_col_id)
        idx_col = self.lookup_column(indexed_col_id)
        assert idx_col is not None
        assert (md.index_val_col_id is not None) == idx.uses_value_col, md
        assert md.index_val_undo_col_id is None or md.index_val_col_id is not None, md
        info = self.IndexInfo(
            id=md.id,
            name=md.name,
            idx=idx,
            col=idx_col,
            val_col=None if md.index_val_col_id is None else self.cols_by_id[md.index_val_col_id],
            undo_col=None if md.index_val_undo_col_id is None else self.cols_by_id[md.index_val_undo_col_id],
        )
        self.idxs[md.id] = info
        self.idxs_by_name[md.name] = info
        self.idxs_by_col.setdefault(indexed_col_id, []).append(info)

    def lookup_column(self, qid: QColumnId) -> Column | None:
        """
        Look up the column with the given table id and column id, searching through the ancestors of this TableVersion
        to find it. We avoid referencing TableVersionPath in order to work properly with snapshots as well.
        """
        if qid.tbl_id == self.id:
            return self.cols_by_id.get(qid.col_id)
        elif self.base is not None:
            return self.base.get().lookup_column(qid)
        else:
            return None

    def _write_md(self, new_version: bool, new_schema_version: bool) -> None:
        get_runtime().catalog.write_tbl_md(
            self.id,
            None,
            self._tbl_md,
            self._version_md if new_version else None,
            self._schema_version_md if new_schema_version else None,
        )

    def _store_idx_name(self, idx_id: int) -> str:
        """Return name of index in the store, which needs to be globally unique"""
        return f'idx_{self.id.hex}_{idx_id}'

    def add_index(self, col: Column, idx_name: str | None, idx: index.IndexBase) -> UpdateStatus:
        idx_name = None if idx_name is None else fold_identifier(idx_name)
        validate_idxs(self.id, [IndexSpec(col, idx_name, idx)], self.has_default_idxs, self.idxs.values())
        # we're creating a new schema version
        self.bump_version(bump_schema_version=True)
        self._add_index_md(col, idx_name, idx)
        # an index column records an error in its cell metadata rather than aborting, so no fix_hint applies
        status = self._materialize_new_columns(print_stats=False, on_error='abort', fix_hint='')
        self.set_version_update_status(status)
        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(f'Added index {idx_name} on column {col.name} to table {self.name}')
        return status

    def _create_index_md(
        self, col: Column, val_col: Column | None, undo_col: Column | None, idx_name: str | None, idx: index.IndexBase
    ) -> int:
        """Create md for given index and update self._tbl_md. Returns index id."""
        existing_names = {i.name for i in self._tbl_md.index_md.values()}
        if idx_name is None:
            idx_name = generate_idx_name(existing_names)
        else:
            assert is_valid_identifier(idx_name)
            assert idx_name not in existing_names
        idx_id = self.next_idx_id
        self.next_idx_id += 1

        # create and register the index metadata
        idx_cls = type(idx)
        idx_md = schema.IndexMd(
            id=idx_id,
            name=idx_name,
            indexed_col_id=col.id,
            indexed_col_tbl_id=str(col.get_tbl().id),
            index_val_col_id=None if val_col is None else val_col.id,
            index_val_undo_col_id=None if undo_col is None else undo_col.id,
            schema_version_add=self.schema_version,
            schema_version_drop=None,
            class_fqn=idx_cls.__module__ + '.' + idx_cls.__name__,
            init_args=idx.as_dict(),
        )
        self._tbl_md.index_md[idx_id] = idx_md
        return idx_id

    def _record_new_index(
        self, col: Column, val_col: Column | None, undo_col: Column | None, idx_name: str | None, idx: index.IndexBase
    ) -> int:
        """Record the given index's md and register it, leaving the store index to be built separately."""
        assert (val_col is not None) == idx.uses_value_col
        assert undo_col is None or val_col is not None
        idx_id = self._create_index_md(col, val_col, undo_col, idx_name, idx)
        idx_name = self.tbl_md.index_md[idx_id].name
        idx_info = self.IndexInfo(id=idx_id, name=idx_name, idx=idx, col=col, val_col=val_col, undo_col=undo_col)
        self.idxs[idx_id] = idx_info
        self.idxs_by_name[idx_name] = idx_info
        self.idxs_by_col.setdefault(col.qid, []).append(idx_info)
        return idx_id

    def _create_index_columns(self, col: Column, idx: index.IndexBase) -> tuple[Column | None, Column | None]:
        """Create the columns that idx needs in order to index col of this table."""
        return Column.create_index_columns(
            self.handle,
            col.column_version_md(),
            idx,
            schema_version=self.schema_version,
            is_data_versioned=self.is_data_versioned,
            next_col_id=self.next_col_id,
        )

    def _add_index_md(self, col: Column, idx_name: str | None, idx: index.IndexBase) -> None:
        """Record an index's columns and md; call _materialize_new_columns() afterwards to make the store changes."""
        val_col, undo_col = self._create_index_columns(col, idx)
        new_cols = [c for c in (val_col, undo_col) if c is not None]
        if len(new_cols) > 0:
            self._record_new_columns(new_cols)
        self._record_new_index(col, val_col, undo_col, idx_name, idx)

    def _validate_idx_drops(self, idx_ids: Iterable[int]) -> None:
        """Reject the removal of a default B-tree index."""
        if not self.has_default_idxs:
            return
        for idx_id in idx_ids:
            info = self.idxs[idx_id]
            if isinstance(info.idx, index.BtreeIndex):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot drop B-tree index {info.name!r} from a table with has_default_idxs=True',
                )

    def drop_index(self, idx_id: int) -> None:
        assert self.is_mutable
        assert idx_id in self._tbl_md.index_md
        self._validate_idx_drops([idx_id])

        idx_name = self._tbl_md.index_md[idx_id].name
        # we're creating a new schema version
        self.bump_version(bump_schema_version=True)
        cols_to_drop = self._cascade_drop_index(idx_id)
        if len(cols_to_drop) > 0:
            self._drop_columns(cols_to_drop)
        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(f'Dropped index {idx_name} on table {self.name}')

    def _cascade_drop_index(self, idx_id: int) -> list[Column]:
        """
        Mark an index as dropped, drop it from the store, and remove it from the in-memory and persistent lookup
        structures. Returns its value and undo columns.
        """
        assert idx_id in self._tbl_md.index_md
        idx_md = self._tbl_md.index_md[idx_id]
        idx_md.schema_version_drop = self.schema_version
        assert idx_md.name in self.idxs_by_name
        idx_info = self.idxs[idx_id]

        # Drop the physical index from the store
        self.store_tbl.drop_index(idx_id)

        # remove this index entry from the active indexes (in memory)
        # and the index metadata (in persistent table metadata)
        # TODO(PXT-1254): this is wrong, it breaks revert()
        del self.idxs[idx_id]
        del self.idxs_by_name[idx_md.name]
        if idx_info.col.qid in self.idxs_by_col:
            self.idxs_by_col[idx_info.col.qid].remove(idx_info)
        del self._tbl_md.index_md[idx_id]

        return idx_info.columns

    def add_columns_ops(self, cols: Iterable[Column]) -> tuple[TableVersionMd, list[TableOp]]:
        """Applies the column-addition metadata changes and builds the TableOps to execute them in the store."""
        assert self.is_mutable
        assert all(is_valid_identifier(col.name) for col in cols if col.name is not None)
        assert all(col.stored is not None for col in cols)
        assert all(col.name not in self.cols_by_name for col in cols if col.name is not None)
        # row count computed on demand
        row_count: int | None = None
        for col in cols:
            if col.is_pk:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot add primary key column {col.name!r} after table creation. {_ADD_PK_COLUMN_HINT}',
                    guide='tables',
                )
            # TODO: check this elsewhere?
            if not col.col_type.nullable and not col.is_computed:
                if row_count is None:
                    row_count = self.store_tbl.count()
                if row_count > 0:
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION,
                        f'Cannot add non-nullable column {col.name!r} to table {self.name!r} with existing rows. '
                        f'{_ADD_NON_NULLABLE_COLUMN_HINT}',
                        guide='tables',
                    )
            col.tbl_handle = self.handle
            col.id = self.next_col_id()

        # collect all columns we need to add, plus indices
        index_cols: dict[Column, tuple[index.BtreeIndex, Column | None, Column | None]] = {}
        all_cols: list[Column] = []
        for col in cols:
            all_cols.append(col)
            if self.has_default_idxs and col.name is not None and index.BtreeIndex.can_index(col):
                idx = index.BtreeIndex(uses_value_col=self.is_data_versioned)

                val_col, undo_col = self._create_index_columns(col, idx)
                index_cols[col] = (idx, val_col, undo_col)
                all_cols.extend(c for c in (val_col, undo_col) if c is not None)

        # we're creating a new schema version
        self.bump_version(bump_schema_version=True)

        # create column md
        next_pos = self._next_col_pos()
        for col in all_cols:
            assert col.id is not None
            col.schema_version_add = self.schema_version
            assert col.schema_version_drop is None
            pos = next(next_pos) if not col.is_system_col else None
            col_md, sch_col_md = col.to_md(pos=pos)
            assert col.id not in self._tbl_md.column_md
            self._tbl_md.column_md[col.id] = col_md
            assert col.id not in self._schema_version_md.columns
            self._schema_version_md.columns[col.id] = sch_col_md

        # Create index md
        idx_ids: list[int] = []
        for col, (idx, val_col, undo_col) in index_cols.items():
            idx_ids.append(self._create_index_md(col, val_col, undo_col, idx_name=None, idx=idx))

        id_str = str(self.id)
        col_ids = [col.id for col in all_cols]
        tbl_ops = (
            TableOpsBuilder(id_str, tbl_version=self._tbl_md.current_version)
            .add(CreateTableVersionOp)
            .add(CreateColumnMdOp, column_ids=col_ids)
            .add(CreateStoreColumnsOp, column_ids=col_ids)
            .add(CreateStoreIdxsOp, idx_ids=idx_ids)
            .build()
        )
        return TableVersionMd(self._tbl_md, self._version_md, self._schema_version_md), tbl_ops

    def add_columns(self, cols: list[Column], print_stats: bool, on_error: Literal['abort', 'ignore']) -> UpdateStatus:
        """Adds columns to the table."""
        assert self.is_mutable

        # we're creating a new schema version
        start_ts = time.perf_counter()
        self.bump_version(bump_schema_version=True)
        self._apply_column_changes_md(cols, ())
        status = self._materialize_new_columns(
            print_stats=print_stats, on_error=on_error, fix_hint=_ADD_COMPUTED_COLUMN_FIX
        )
        self.set_version_update_status(status)
        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(f'Added columns {[col.name for col in cols]} to table {self.name}, new version: {self.version}')

        duration = time.perf_counter() - start_ts
        rate_str = f' ({status.num_rows / duration:.2f} rows/s)' if duration > 0 and status.num_rows > 0 else ''
        msg = (
            f'Added {status.num_rows} column value{"" if status.num_rows == 1 else "s"} '
            f'with {status.num_excs} error{"" if status.num_excs == 1 else "s"} '
            f'in {duration:.2f} s{rate_str}'
        )
        Env.get().console_logger.info(msg)
        _logger.info(f'Columns {[col.name for col in cols]}: {msg}')
        return status

    def _record_new_columns(self, cols: Iterable[Column]) -> None:
        """Record columns in this version's metadata; call _materialize_new_columns() afterwards to make the store
        changes."""
        cols_to_add = list(cols)

        row_count = self.store_tbl.count()
        for col in cols_to_add:
            assert col.tbl_handle.id == self.id
            if not col.col_type.nullable and not col.is_computed and row_count > 0:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot add non-nullable column {col.name!r} to table {self.name!r} with existing rows. '
                    f'{_ADD_NON_NULLABLE_COLUMN_HINT}',
                    guide='tables',
                )

        next_pos = self._next_col_pos()
        for col in cols_to_add:
            assert col.id is not None
            col.schema_version_add = self.schema_version
            self.cols_by_id[col.id] = col
            if not col.is_system_col:
                self.cols_by_name[col.name] = col
            pos = next(next_pos) if not col.is_system_col else None
            col_md, col_schema_md = col.to_md(pos=pos)
            assert col.id not in self._tbl_md.column_md
            self._tbl_md.column_md[col.id] = col_md
            assert col.id not in self._schema_version_md.columns
            self._schema_version_md.columns[col.id] = col_schema_md

            # cols_by_id was just mutated in-place; invalidate the TVP's cached ColumnVersionMd so the next
            # create_add_column_plan() call (e.g. for a btree index column) sees the new column.
            self.path.clear_cached_md()

    def _populate_columns(
        self, cols: Iterable[Column], print_stats: bool, on_error: Literal['abort', 'ignore'], fix_hint: str
    ) -> UpdateStatus:
        """Compute and store the values of cols. The columns must be already recorded in this version's metadata.

        An index value expression that raises records the error in its cell metadata rather than aborting, so
        on_error does not apply to index columns.
        """
        from pixeltable.plan import Planner

        # TODO support on_error='abort' for indices; it's tricky because of the way metadata changes are entangled
        # with the database operations
        idx_cols: set[Column] = self.idx_val_cols | self.idx_undo_cols
        row_count = self.store_tbl.count()
        num_excs = 0
        cols_with_excs: list[int] = []
        for col in cols:
            if not col.is_computed or not col.is_stored or row_count == 0:
                continue

            # populate the column
            with telemetry.span('pixeltable.plan.create', level=telemetry.DEBUG) as plan_span:
                plan = Planner.create_add_column_plan(self.path, col)
                telemetry.add_attrs(plan_span, **telemetry_schemas.PlanAttrs(nodes=_plan_node_names(plan)))
            excs_per_col = 0
            with get_runtime().report_progress():
                try:
                    plan.ctx.title = self.display_str()
                    excs_per_col = self.store_tbl.write_column(
                        col, plan, on_error == 'abort' and col not in idx_cols, fix_hint
                    )
                except sql_exc.DBAPIError as exc:
                    get_runtime().catalog.convert_sql_exc(exc, self.id, self.handle, convert_db_excs=True)
                    # If it wasn't converted, re-raise as a generic Pixeltable error
                    # (this means it's not a known concurrency error; it's something else)
                    raise excs.InternalError(
                        excs.ErrorCode.INTERNAL_ERROR,
                        f'Unexpected SQL error during execution of computed column {col.name!r}:\n{exc}',
                    ) from exc
            if excs_per_col > 0:
                cols_with_excs.append(col.id)
                num_excs += excs_per_col

        get_runtime().catalog.record_column_dependencies(self)

        if print_stats:
            plan.ctx.profile.print(num_rows=row_count)

        # TODO: what to do about system columns with exceptions?
        row_counts = RowCountStats(updated_rows=row_count, num_excs=num_excs)  # add_columns
        return UpdateStatus(cols_with_excs=self._cols_with_excs_names(cols_with_excs), row_count_stats=row_counts)

    def _own_col_refs(self, value_expr_dict: dict[str, Any] | None) -> set[int]:
        """The ids of the columns of this table that value_expr_dict references. value_expr_dict can be None for if
        it's a regular non-computed column."""
        if value_expr_dict is None:
            return set()
        return {qid.col_id for qid in exprs.Expr.get_refd_column_ids(value_expr_dict) if qid.tbl_id == self.id}

    def _col_ref_substitutions(self, cols: Sequence[Column]) -> 'exprs.ExprDict[exprs.Expr]':
        """Maps a ColumnRefByName placeholder to a ColumnRef."""
        assert all(col.id is not None for col in cols)
        return exprs.ExprDict[exprs.Expr](
            (
                exprs.ColumnRefByName(col.name),
                exprs.ColumnRef(
                    col.column_version_md(),
                    perform_validation=((col.media_validation or self.media_validation) == MediaValidation.ON_READ),
                ),
            )
            for col in cols
        )

    def _next_col_pos(self) -> itertools.count:
        """Returns a counter starting at the next available column position."""
        highest_pos = max((c.pos for c in self._schema_version_md.columns.values() if c.pos is not None), default=-1)
        return itertools.count(start=highest_pos + 1)

    def _cols_with_excs_names(self, col_ids: Iterable[int]) -> list[str]:
        """Qualified names of the given columns, for UpdateStatus.cols_with_excs.

        An index value column is named as '<table>.<indexed_column>:<index>'.
        """
        idxs_by_val_col_id = {info.val_col.id: info for info in self.idxs.values() if info.val_col is not None}
        names: list[str] = []
        for col_id in col_ids:
            col = self.cols_by_id[col_id]
            if not col.is_system_col:
                names.append(f'{self.name}.{col.name}')
            elif col_id in idxs_by_val_col_id:
                info = idxs_by_val_col_id[col_id]
                names.append(f'{self.name}.{info.col.name}:{info.name}')
        return names

    def drop_column(self, col: Column) -> None:
        """Drop a column from the table."""

        assert self.is_mutable

        # we're creating a new schema version
        self.bump_version(bump_schema_version=True)
        cols_to_drop = self._cascade_drop_column(col)
        self._drop_columns(cols_to_drop)
        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(f'Dropped column {col.name} from table {self.name}, new version: {self.version}')

    def _cascade_drop_column(self, col: Column) -> list[Column]:
        """
        Drops any indices on the column and returns the column together with the value and undo columns of
        those indices. On a data-versioned table the indices are marked as dropped; on an operational table their
        metadata is removed outright.
        Also fixes up idxs/idxs_by_name/idxs_by_col.
        """
        if col.is_pk:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot drop primary key column {col.name!r}'
            )

        # drop this column and all dependent index columns and indices
        to_drop = [col]
        dropped_idx_info: list[TableVersion.IndexInfo] = []
        for idx_info in self.idxs_by_name.values():
            if idx_info.col != col:
                continue
            to_drop.extend(idx_info.columns)
            idx_md = self._tbl_md.index_md[idx_info.id]
            idx_md.schema_version_drop = self.schema_version
            assert idx_md.name in self.idxs_by_name
            dropped_idx_info.append(idx_info)

        # update index lookup structures
        for info in dropped_idx_info:
            del self.idxs[info.id]
            del self.idxs_by_name[info.name]
            if not self.is_data_versioned:
                del self._tbl_md.index_md[info.id]
        if col.qid in self.idxs_by_col:
            del self.idxs_by_col[col.qid]
        return to_drop

    def _drop_columns(self, cols: Iterable[Column]) -> None:
        """Mark columns as dropped on a data-versioned table. On an operational table, remove them outright"""
        assert self.is_mutable

        for col in cols:
            if col.name is not None:
                assert col.name in self.cols_by_name
                del self.cols_by_name[col.name]
            assert col.id in self.cols_by_id
            del self.cols_by_id[col.id]
            # update stored md
            if self.is_data_versioned:
                col.schema_version_drop = self.schema_version
                self._tbl_md.column_md[col.id].schema_version_drop = col.schema_version_drop
            else:
                if col.is_stored:
                    self.store_tbl.drop_column(col, if_exists=False)
                del self._tbl_md.column_md[col.id]
            del self._schema_version_md.columns[col.id]

        # Update positions of user columns
        pos = itertools.count()
        for schema_col in self._schema_version_md.columns.values():
            if not schema_col.is_system_column:
                schema_col.pos = next(pos)

        self.store_tbl.create_sa_tbl()
        get_runtime().catalog.record_column_dependencies(self)

    def apply_schema_change_md(
        self,
        expected_schema_version: int,
        added_cols: list[Column],
        altered_cols: Sequence[tuple[Column, exprs.Expr]],
        dropped_cols: list[Column],
        added_idxs: list[IndexSpec],
        dropped_idx_ids: list[int],
    ) -> None:
        """Record multiple column and index add/drop operations as a single new schema version.

        The new version is built in memory; materialize_schema_change() must be called to make the store changes and
        write its metadata.

        - added_cols are in declaration order; their value expressions may still contain exprs.ColumnRefByName
          referencing other columns in added_cols, which are resolved here once ids are assigned
        - Drops precede adds, and index drops precede column drops, so an index that is both explicitly dropped and
          attached to a dropped column is processed only once.
        - altered_cols pair an existing computed column with its new value expression, which may reference a column
          in added_cols by name; they only change metadata (no recomputing).
        """
        assert self.is_mutable

        if self.schema_version != expected_schema_version:
            raise excs.ConcurrencyError(
                excs.ErrorCode.CONCURRENT_MODIFICATION,
                f'Table {self.name!r} was modified while this update was in progress. {PY_RERUN_HINT}',
            )

        self._validate_idx_drops(dropped_idx_ids)

        self.bump_version(bump_schema_version=True)

        cols_to_drop: list[Column] = []
        for idx_id in dropped_idx_ids:
            cols_to_drop.extend(self._cascade_drop_index(idx_id))
        for col in dropped_cols:
            cols_to_drop.extend(self._cascade_drop_column(col))
        if len(cols_to_drop) > 0:
            self._drop_columns(cols_to_drop)

        # Validate the new indexes against the post-drop state, so that dropping an index and adding another one with
        # the same name, or on the same column, in a single change set is allowed.
        validate_idxs(self.id, added_idxs, self.has_default_idxs, self.idxs.values())

        if len(added_cols) > 0 or len(altered_cols) > 0:
            self._apply_column_changes_md(added_cols, altered_cols)
        for col, idx_name, idx in added_idxs:
            assert isinstance(col, Column)
            self._add_index_md(col, idx_name, idx)

        get_runtime().catalog.record_column_dependencies(self)
        self.path.clear_cached_md()

    def materialize_schema_change(self) -> UpdateStatus:
        """Make the store changes of a schema change prepared by apply_schema_change_md(), and write the new version's
        metadata."""
        assert self.is_mutable
        status = self._materialize_new_columns(print_stats=False, on_error='abort', fix_hint=_SCHEMA_UPDATE_FIX)
        self.set_version_update_status(status)
        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(f'Applied model updates to table {self.name}, new version: {self.version}')
        return status

    def _apply_column_changes_md(
        self, new_cols: list[Column], altered_cols: Sequence[tuple[Column, exprs.Expr]]
    ) -> None:
        """Record new_cols within the current schema version, each with a default btree index if the table enables
        those, and replace the value expressions of altered_cols.

        Records metadata only, does not populate or recompute the values in the affected columns.

        - the caller is responsible for recording the schema version change
        - value expressions that carry ColumnRefByName placeholders are resolved against cols, which need to be in
          declaration order, so a computed column only refers back to columns preceding it
        - an expression without placeholders is left as it is.
        """
        assert all(is_valid_identifier(col.name) for col in new_cols if col.name is not None)
        assert all(col.stored is not None for col in new_cols)
        assert all(col.name not in self.cols_by_name for col in new_cols if col.name is not None)

        # assign column ids
        for col in new_cols:
            if col.is_pk:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Cannot add primary key column {col.name!r} after table creation. {_ADD_PK_COLUMN_HINT}',
                    guide='tables',
                )
            col.tbl_handle = self.handle
            col.id = self.next_col_id()
            # do this before _col_ref_substitutions(), which requires a valid value expression
            if col.is_computed:
                col.check_value_expr()

        # the ids exist now, so a placeholder can be resolved to the actual column
        subst = self._col_ref_substitutions(new_cols)
        for col in new_cols:
            value_expr = col.value_expr
            if value_expr is not None:
                col.set_value_expr(value_expr.substitute(subst))

        default_idxs: list[tuple[Column, index.BtreeIndex, Column | None, Column | None]] = []
        all_cols: list[Column] = []
        for col in new_cols:
            all_cols.append(col)
            if self.has_default_idxs and col.name is not None and index.BtreeIndex.can_index(col):
                idx = index.BtreeIndex(uses_value_col=self.is_data_versioned)
                val_col, undo_col = self._create_index_columns(col, idx)
                default_idxs.append((col, idx, val_col, undo_col))
                all_cols.extend(c for c in (val_col, undo_col) if c is not None)

        self._record_new_columns(all_cols)
        for col, idx, val_col, undo_col in default_idxs:
            self._record_new_index(col, val_col, undo_col, idx_name=None, idx=idx)

        # altered_cols are applied after new_cols are recorded, so that an updated value expression can reference
        # a column added in the same change set. Just as importantly, this is done before the new columns are populated,
        # so that new column values are computed using the updated value expressions of altered columns they depend on.
        resolved_alters: list[tuple[Column, exprs.Expr]] = [
            (col, expr.substitute(self._col_ref_substitutions(new_cols))) for col, expr in altered_cols
        ]
        for col, new_value_expr in resolved_alters:
            self._alter_value_expr_in_version(col, new_value_expr)
        if len(resolved_alters) > 0:
            # the altered value expressions are part of the CVMD that create_add_column_plan() reads
            self.path.clear_cached_md()

    def _materialize_new_columns(
        self, print_stats: bool, on_error: Literal['abort', 'ignore'], fix_hint: str
    ) -> UpdateStatus:
        """Materialize the columns and indexes added by the current schema version in the store.

        Do not recompute altered computed columns. With on_error='abort', the error for a computed column that raises
        ends with fix_hint, the user's next action."""
        new_cols: list[Column] = [
            col for col in self.cols_by_id.values() if col.schema_version_add == self.schema_version
        ]
        new_idx_ids: list[int] = [
            info.id
            for info in self.idxs.values()
            if self.tbl_md.index_md[info.id].schema_version_add == self.schema_version
        ]
        if len(new_cols) == 0 and len(new_idx_ids) == 0:
            return UpdateStatus()

        for col in new_cols:
            if col.is_stored:
                self.store_tbl.add_column(col, if_not_exists=False)
        status = self._populate_columns(
            self._topological_order(new_cols), print_stats=print_stats, on_error=on_error, fix_hint=fix_hint
        )
        for idx_id in new_idx_ids:
            self.store_tbl.create_index(idx_id)
        return status

    def _topological_order(self, cols: list[Column]) -> list[Column]:
        """Returns cols, reordered so that a column follows its dependencies. That includes its transitive dependencies
        in this table regardless of whether they are in the provided list."""
        assert all(col.id in self.cols_by_id for col in cols)
        deps: dict[int, set[int]] = {
            col.id: self._own_col_refs(col.value_expr_dict) for col in self.cols_by_id.values()
        }
        input_cols_by_id: dict[int, Column] = {col.id: col for col in cols}
        return [input_cols_by_id[col_id] for col_id in _topological_sort(deps) if col_id in input_cols_by_id]

    def rename_column(self, old_name: str, new_name: str) -> None:
        """Rename a column."""
        Column.validate_name(new_name)
        old_name = fold_identifier(old_name)
        new_name = fold_identifier(new_name)
        if not self.is_mutable:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot rename column for immutable table {self.name!r}'
            )
        col = self.path.get_column(old_name)
        if col is None:
            raise excs.NotFoundError(excs.ErrorCode.COLUMN_NOT_FOUND, f'Unknown column: {old_name}')
        if col.get_tbl().id != self.id:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'Cannot rename base table column {col.name!r}'
            )
        if old_name == new_name:
            # no-op: return early and do not create a new schema version
            return
        if new_name in self.cols_by_name:
            raise excs.AlreadyExistsError(excs.ErrorCode.COLUMN_ALREADY_EXISTS, f'Column {new_name!r} already exists')
        col.name = new_name
        # Rebuild col_by_name as it must maintain the order.
        self.cols_by_name = {c.name: c for c in self.cols_by_id.values() if not c.is_system_col}
        self._schema_version_md.columns[col.id].name = new_name

        # we're creating a new schema version
        self.bump_version(bump_schema_version=True)

        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(f'Renamed column {old_name} to {new_name} in table {self.name}, new version: {self.version}')

    def alter_column(self, col: Column, type_: ts.ColumnType) -> None:
        """Change the type of a data column as a new schema version."""
        old_type = col.col_type
        self.alter_col_type_in_version(col, type_)
        self.bump_version(bump_schema_version=True)
        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(
            f'Altered column {col.name!r} type from {old_type} to {type_} in table {self.name}, new version: '
            f'{self.version}'
        )

    def alter_col_type_in_version(self, col: Column, type_: ts.ColumnType) -> None:
        """Change the type of a data column within the current schema version, without writing the metadata."""
        assert self.is_mutable
        assert not col.is_computed and not col.is_pk
        # the only supported change makes the column nullable
        assert not col.col_type.nullable and type_ == col.col_type.copy(nullable=True)
        cat = get_runtime().catalog
        cat.mark_modified_tv(self.handle)
        # the expressions that reference col keep its old type
        cat.invalidate_after_xact(self)
        col.col_type = type_
        self._schema_version_md.columns[col.id].col_type = type_.as_dict()

    def _alter_value_expr_in_version(self, col: Column, new_value_expr: exprs.Expr) -> None:
        """Replace a computed column's value expression within the current schema version."""
        assert self.is_mutable
        assert col.is_computed
        assert col.get_tbl().id == self.id
        self._validate_altered_value_expr(col, new_value_expr)
        col.set_value_expr(new_value_expr)
        col.check_value_expr()
        self._schema_version_md.columns[col.id].value_expr = col.value_expr_dict

    def _validate_altered_value_expr(self, col: Column, new_value_expr: exprs.Expr) -> None:
        """Verify that new_value_expr can replace col's current value expression."""
        assert col.is_computed
        if new_value_expr.col_type.with_open_dicts() != col.col_type:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Column {col.name!r}: the new value expression has type `{new_value_expr.col_type}`, but the '
                f'column has type `{col.col_type}`. Changing the type of a computed column is not supported.',
            )

    def validate_column_dependencies(self) -> None:
        """Verify that this version's value expressions and predicates reference columns that exist. It also checks for
        reference cycles between columns.

        This check is intended to run during a schema change, so the error messages use the conditional tense."""
        assert self.is_mutable

        def resolves(ref: exprs.ColumnRef) -> bool:
            col = self.lookup_column(ref.col_md.qcolid)
            return col is not None and col.get_tbl().effective_version == ref.col_md.col_effective_version

        def unresolved_ref_error(dependent: str, ref: exprs.ColumnRef) -> excs.RequestError:
            qid = ref.col_md.qcolid
            tbl: TableVersion | None = self
            while tbl is not None and tbl.id != qid.tbl_id:
                tbl = tbl.base.get() if tbl.base is not None else None
            if tbl is None:
                return excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{dependent} a column of a table that {self.name!r} cannot reference.',
                )
            # Grab the column's name from the reference itself, which is the only place where it survives a drop.
            # System columns don't have names.
            col_name = ref.col_md.name
            named = f"column '{tbl.name}.{col_name}'" if col_name is not None else f'a column of {tbl.name!r}'
            if self.lookup_column(qid) is not None:
                # the column exists, but the reference is pinned to a snapshot of the table rather than to this one
                return excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{dependent} {named} as of a snapshot, which it cannot reference.',
                )
            return excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'{dependent} {named}, which no longer exists.'
            )

        def dependent_str(col: Column) -> str:
            """User-friendly description of the column"""
            if col.name is not None:
                return f'Column {col.name!r} in {self.name!r}'
            idx_info = next((i for i in self.idxs.values() if col in i.columns), None)
            if idx_info is not None:
                return f'Index {idx_info.name!r} on {self.name!r}'
            return f'Column id {col.id} in {self.name!r}'

        for col in self.cols_by_id.values():
            if col.value_expr is None:
                continue
            for ref in col.value_expr.subexprs(exprs.ColumnRef):
                if not resolves(ref):
                    raise unresolved_ref_error(f'{dependent_str(col)} would be left referencing', ref)

        # a view's predicate and, for a component view, its iterator arguments read base columns without going
        # through a value expression of their own
        for what, e in (('predicate', self.predicate), ('iterator arguments', self.iterator_args_expr())):
            if e is None:
                continue
            for ref in e.subexprs(exprs.ColumnRef):
                if not resolves(ref):
                    raise unresolved_ref_error(f'The {what} of view {self.name!r} would be left referencing', ref)

        deps: dict[int, set[int]] = {
            col.id: self._own_col_refs(col.value_expr_dict) for col in self.cols_by_id.values()
        }
        try:
            _ = _topological_sort(deps)
        except _CycleFoundError as exc:
            names = ', '.join(repr(self.cols_by_id[col_id].name) for col_id in exc.cycle)
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'The value expressions of {self.name!r} would create a circular dependency between columns {names}.',
            ) from exc

    def _validate_no_dependency_cycles(self, new_value_exprs: dict[int, exprs.Expr]) -> None:
        """Verify that the value expressions in new_value_exprs, applied together, do not create a dependency cycle."""

        # Columns can depend on other columns in the same table or its ancestors but not descendants, therefore a cycle
        # is only possible among the column dependencies within this table. Ignore ancestor dependencies.

        # Build the proposed graph of dependencies using the new value exprs overlaid on existing dependencies.
        deps: dict[int, set[int]] = {
            col.id: self._own_col_refs(col.value_expr_dict) for col in self.cols_by_id.values()
        }
        deps.update({col_id: self._own_col_refs(e.as_dict()) for col_id, e in new_value_exprs.items()})

        try:
            _ = _topological_sort(deps)
        except _CycleFoundError as exc:
            names = ', '.join(repr(self.cols_by_id[col_id].name) for col_id in exc.cycle)
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'The new value expressions create a circular dependency between columns {names}.',
            ) from exc

    def alter_computed_column(self, col: Column, new_value_expr: exprs.Expr, *, recompute: bool) -> UpdateStatus:
        """Replace the value expression of a computed column, optionally recomputing its stored values."""
        assert self.is_mutable
        assert col.is_computed
        if col.value_expr_dict == new_value_expr.as_dict():
            # no-op: return early and do not create a new schema version
            return UpdateStatus()

        self._validate_no_dependency_cycles({col.id: new_value_expr})
        get_runtime().catalog.mark_modified_tv(self.handle)
        self.bump_version(bump_schema_version=True)
        old_value_expr = col.value_expr
        self._alter_value_expr_in_version(col, new_value_expr)
        get_runtime().catalog.record_column_dependencies(self)
        self.path.clear_cached_md()
        _logger.info(
            f'Altered value expression of column {col.name!r} in table {self.name} from {old_value_expr!s} to '
            f'{new_value_expr!s}, new version: {self.version}'
        )

        if not recompute:
            self._write_md(new_version=True, new_schema_version=True)
            return UpdateStatus()
        status = self._recompute_columns([col], where_clause=None)
        # _recompute_columns() on a data-versioned table ends with table md write
        if not self.is_data_versioned:
            self.set_version_update_status(status)
            self._write_md(new_version=True, new_schema_version=True)
        return status

    def set_comment(self, new_comment: str | None) -> None:
        _logger.info(f'[{self.name}] Updating comment: {new_comment}')
        self.comment = new_comment
        self._create_schema_version()

    def _create_schema_version(self) -> None:
        # we're creating a new schema version
        self.bump_version(bump_schema_version=True)
        self._write_md(new_version=True, new_schema_version=True)
        _logger.info(f'[{self.name}] Updating table schema to version: {self.version}')

    def insert(
        self,
        source: Iterable[dict[str, Any]] | SqlDataSource | None,
        query: Query | None,
        print_stats: bool = False,
        fail_on_exception: bool = True,
        return_rows: bool = False,
        skip_existing_keys: bool = False,
    ) -> UpdateStatus:
        """
        Insert rows into this table from a stream of row dicts, a Query, or a SqlDataSource.

        With skip_existing_keys, a row whose primary key is already in the table is not inserted.
        """
        assert self.is_insertable
        plan = self._create_insert_plan(source, query, fail_on_exception, skip_existing_keys)
        with get_runtime().report_progress():
            timestamp = time.time()
            first_inserted_rowid: int | None = None
            new_rowids: Iterator[int] | None = None
            if self.is_data_versioned:
                self.bump_version(timestamp, bump_schema_version=False)
                first_inserted_rowid, new_rowids = self._new_rowids()
            result = self._insert_rows(
                plan,
                rowids=new_rowids,
                abort_on_exc=fail_on_exception,
                return_rows=return_rows,
                skip_existing_keys=skip_existing_keys,
            )
            propagate = ViewPropagationInfo(
                updated_cols=[],
                recomputed_cols=[],
                first_inserted_rowid=first_inserted_rowid,
                timestamp=timestamp,
                has_inserts=True,
            )
            result += self._propagate_to_views([self.version], propagate, print_stats=print_stats)
            if self.is_data_versioned:
                self._record_version(result)
            if print_stats:
                plan.ctx.profile.print(num_rows=result.num_rows)
            return result

    def _create_insert_plan(
        self,
        source: Iterable[dict[str, Any]] | SqlDataSource | None,
        query: Query | None,
        fail_on_exception: bool,
        skip_existing_keys: bool,
    ) -> exec.ExecNode:
        from pixeltable.plan import Planner

        # Exactly one of source / query must be specified
        assert (source is None) != (query is None)
        with telemetry.span('pixeltable.plan.create', level=telemetry.DEBUG) as plan_span:
            if query is not None:
                plan = Planner.create_query_insert_plan(
                    self, query, ignore_errors=not fail_on_exception, skip_existing_keys=skip_existing_keys
                )
            else:
                plan = Planner.create_insert_plan(
                    self, source, ignore_errors=not fail_on_exception, skip_existing_keys=skip_existing_keys
                )
            telemetry.add_attrs(plan_span, **telemetry_schemas.PlanAttrs(nodes=_plan_node_names(plan)))
        return plan

    def _new_rowids(self) -> tuple[int, Iterator[int]]:
        """Return the first new rowid of a data-versioned table and a generator of new rowids, starting at it and
        advancing _tbl_md.next_row_id.
        """
        assert self.is_data_versioned
        assert self.effective_version is None

        def rowids() -> Iterator[int]:
            while True:
                rowid = self._tbl_md.next_row_id
                self._tbl_md.next_row_id += 1
                yield rowid

        return self._tbl_md.next_row_id, rowids()

    def _insert_rows(
        self,
        exec_plan: exec.ExecNode,
        *,
        rowids: Iterator[int] | None = None,
        abort_on_exc: bool = False,
        return_rows: bool = False,
        skip_existing_keys: bool = False,
    ) -> UpdateStatus:
        """Insert the rows of exec_plan at the current version, without propagating them to views.

        Args:
            rowids: the rowids of the new rows of a data-versioned table; if None, a view takes the rowids of its rows
                from exec_plan, and an operational table generates them in the store
        """
        exec_plan.ctx.title = self.display_str()
        cols_with_excs, row_counts, rows = self.store_tbl.insert_rows(
            exec_plan,
            rowids=rowids,
            abort_on_exc=abort_on_exc,
            return_rows=return_rows,
            skip_existing_keys=skip_existing_keys,
        )
        return UpdateStatus(
            cols_with_excs=self._cols_with_excs_names(cols_with_excs), rows=rows, row_count_stats=row_counts
        )

    def update(
        self, value_spec: dict[str, Any], where: exprs.Expr | None = None, return_rows: bool = False
    ) -> UpdateStatus:
        """Update rows in this TableVersionPath, and all computed columns that transitively depend on the assigned
        columns, including within views.
        Args:
            value_spec: a list of (column, value) pairs specifying the columns to update and their new values.
            where: a predicate to filter rows to update.
            return_rows: if True, capture the post-update row state in UpdateStatus.rows.
        """
        from pixeltable.plan import Planner

        assert self.is_mutable

        update_spec = self._validate_update_spec(value_spec, allow_pk=False, allow_exprs=True, allow_media=True)
        if where is not None:
            self._validate_where_clause(where, error_prefix='`where` argument')

        with telemetry.span('pixeltable.plan.create', level=telemetry.DEBUG) as plan_span:
            update_plan = Planner.create_update_plan(
                self.path, update_targets=update_spec, recompute_targets=[], where=where, return_rows=return_rows
            )
            telemetry.add_attrs(plan_span, **telemetry_schemas.PlanAttrs(nodes=_plan_node_names(update_plan.root)))

        propagate = ViewPropagationInfo(
            updated_cols=update_plan.updated_cols,
            recomputed_cols=update_plan.recomputed_cols,
            first_inserted_rowid=None,
            timestamp=time.time(),
        )
        if self.is_data_versioned:
            self.bump_version(propagate.timestamp, bump_schema_version=False)
        result = self._update_rows(update_plan, return_rows=return_rows)
        result += self._propagate_to_views([self.version], propagate)
        if self.is_data_versioned:
            self._record_version(result)
        return result + UpdateStatus(
            updated_cols=[c.qualified_name for c in update_plan.updated_cols if c.is_stored and c.name is not None]
        )

    def batch_update(
        self,
        batch: list[dict[Column, exprs.Expr]],
        rowids: list[tuple[int, ...]],
        insert_if_not_exists: bool,
        error_if_not_exists: bool,
        return_rows: bool = False,
    ) -> UpdateStatus:
        """Update rows in batch, and insert the rows that match no existing row if insert_if_not_exists is True.

        The matched rows are updated first, then the unmatched rows are inserted at the same version, and both
        propagate to the views together, so the operation creates one version of this table and of each affected view.
        The inserted rows get rowids from next_row_id onwards, above the rowids of all existing rows; the views tell
        them apart from the updated rows by comparing the rowid with first_inserted_rowid.

        Args:
            batch: one dict per row, each mapping Columns to LiteralExprs representing the new values
            rowids: if not empty, one tuple per row, each containing the rowid values for the corresponding row in batch
            return_rows: if True, returns all newly-inserted/updated rows in UpdateStatus.rows.
        """
        from pixeltable.plan import Planner

        # if we do lookups of rowids, we must have one for each row in the batch
        assert len(rowids) == 0 or len(rowids) == len(batch)

        with telemetry.span('pixeltable.plan.create', level=telemetry.DEBUG) as plan_span:
            update_plan = Planner.create_batch_update_plan(self.path, batch, rowids, return_rows=return_rows)
            telemetry.add_attrs(plan_span, **telemetry_schemas.PlanAttrs(nodes=_plan_node_names(update_plan.root)))

        timestamp = time.time()
        if self.is_data_versioned:
            self.bump_version(timestamp, bump_schema_version=False)
        result = self._update_rows(update_plan, return_rows=return_rows)

        assert update_plan.row_update_node is not None
        unmatched_rows = update_plan.row_update_node.unmatched_rows()
        insert_plan: exec.ExecNode | None = None
        if len(unmatched_rows) > 0:
            if error_if_not_exists:
                raise excs.NotFoundError(
                    excs.ErrorCode.ROW_NOT_FOUND,
                    f"batch_update(): {len(unmatched_rows)} row(s) not found. Pass `if_not_exists='insert'` to "
                    "insert them, or `if_not_exists='ignore'` to skip them.",
                )
            if insert_if_not_exists:
                if not self.is_insertable:
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION, f'batch_update(): cannot insert into {self.display_str()}'
                    )
                Planner.check_required_input_columns(self.path, unmatched_rows, None)
                insert_plan = self._create_insert_plan(
                    unmatched_rows, None, fail_on_exception=False, skip_existing_keys=False
                )

        with get_runtime().report_progress():
            first_inserted_rowid: int | None = None
            if insert_plan is not None:
                new_rowids: Iterator[int] | None = None
                if self.is_data_versioned:
                    first_inserted_rowid, new_rowids = self._new_rowids()
                result += self._insert_rows(insert_plan, rowids=new_rowids, return_rows=return_rows)
            propagate = ViewPropagationInfo(
                updated_cols=update_plan.updated_cols,
                recomputed_cols=update_plan.recomputed_cols,
                first_inserted_rowid=first_inserted_rowid,
                timestamp=timestamp,
                has_inserts=insert_plan is not None,
            )
            result += self._propagate_to_views([self.version], propagate)
            if self.is_data_versioned:
                self._record_version(result)
        return result + UpdateStatus(
            updated_cols=[c.qualified_name for c in update_plan.updated_cols if c.is_stored and c.name is not None]
        )

    def _validate_update_spec(
        self, value_spec: dict[str, Any], allow_pk: bool, allow_exprs: bool, allow_media: bool
    ) -> dict[Column, exprs.Expr]:
        update_targets: dict[Column, exprs.Expr] = {}
        for raw_col_name in value_spec:
            if not isinstance(raw_col_name, str):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_ARGUMENT,
                    f'Update specification: dict key must be column name; got {raw_col_name!r}',
                )
        value_spec = fold_mapping_keys(value_spec)

        for col_name, val in value_spec.items():
            if col_name == _ROWID_COLUMN_NAME:
                # a valid rowid is a list of ints, one per rowid column
                num_rowid_cols = len(self.store_tbl.rowid_columns())
                if len(val) != num_rowid_cols:
                    raise excs.InternalError(
                        excs.ErrorCode.INTERNAL_ERROR,
                        f'Malformed _rowid: expected {num_rowid_cols} components, got {len(val)}',
                    )
                if not all(isinstance(el, int) for el in val):
                    raise excs.InternalError(
                        excs.ErrorCode.INTERNAL_ERROR, f'Malformed _rowid: all components must be int, got {val!r}'
                    )
                continue
            col = self.path.get_column(col_name)
            if col is None:
                raise excs.NotFoundError(excs.ErrorCode.COLUMN_NOT_FOUND, f'Unknown column: {col_name}')
            if col.get_tbl().id != self.id:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col.name!r} is a base table column and cannot be updated',
                )
            is_match_col = col.is_pk and allow_pk  # batch_update() provides a pk value
            if col.is_computed and not is_match_col:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Column {col_name!r} is computed and cannot be updated'
                )
            if col.is_pk and not allow_pk:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Column {col_name!r} is a primary key column and cannot be updated',
                )
            if col.col_type.is_media_type() and not allow_media:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'batch_update() cannot update the media column {col_name!r}; use update() with `where=` instead.',
                )

            # make sure that the value is compatible with the column type, whose dict schemas are closed on update
            closed_type = col.col_type.with_closed_dicts()
            value_expr: exprs.Expr
            try:
                # check if this is a literal
                value_expr = exprs.Literal(val, col_type=closed_type)
            except TypeError as exc:
                if not allow_exprs:
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION,
                        f'Column {col_name!r}: value is not a valid literal for this column '
                        f'(expected `{col.col_type}`): {val!r}',
                    ) from exc
                # it's not a literal, let's try to create an expr from it
                value_expr = exprs.Expr.from_object(val)
                if value_expr is None:
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION,
                        f'Column {col_name!r}: value is not a recognized literal or expression: {val!r}',
                    ) from exc
                value_expr.check_method_refs(f'Column {col_name!r}: ')
                if value_expr.contains_(
                    filter=lambda e: isinstance(e, exprs.FunctionCall) and e.is_partition_window_fn_call
                ):
                    raise excs.RequestError(
                        excs.ErrorCode.UNSUPPORTED_OPERATION,
                        f'Column {col_name!r}: update() values cannot contain window functions without order_by: '
                        f'{value_expr!s}. Select the window function in a query when you need its value.',
                        guide='queries',
                    ) from None
                # expression values aren't validated, so every key of the expression's type must be in the column type
                if not closed_type.is_supertype_of(value_expr.col_type.with_closed_dicts(), ignore_nullable=True):
                    raise excs.RequestError(
                        excs.ErrorCode.TYPE_MISMATCH,
                        f'Column {col_name!r}: the value {value_expr!s} has type `{value_expr.col_type}`, which is not '
                        f'compatible with the column type `{col.col_type}`',
                    ) from exc
            update_targets[col] = value_expr

        return update_targets

    def recompute_columns(
        self, col_names: list[str], where: exprs.Expr | None = None, errors_only: bool = False
    ) -> UpdateStatus:
        from pixeltable.exprs import CompoundPredicate

        assert self.is_mutable
        assert all(name in self.cols_by_name for name in col_names)
        assert len(col_names) > 0
        assert len(col_names) == 1 or not errors_only

        target_columns = [self.cols_by_name[name] for name in col_names]
        where_clause: exprs.Expr | None = None
        if where is not None:
            self._validate_where_clause(where, error_prefix='`where` argument')
            where_clause = where
        if errors_only:
            errortype_pred = (
                exprs.ColumnPropertyRef(
                    exprs.ColumnRef(self.path.get_column_md(target_columns[0].qid)),
                    exprs.ColumnPropertyRef.Property.ERRORTYPE,
                )
                != None
            )
            where_clause = CompoundPredicate.make_conjunction([where_clause, errortype_pred])

        if self.is_data_versioned:
            self.bump_version(bump_schema_version=False)
        return self._recompute_columns(target_columns, where_clause)

    def _recompute_columns(self, cols: list[Column], where_clause: exprs.Expr | None) -> UpdateStatus:
        """Recompute cols in the rows that match where_clause.

        On a data-versioned table, the caller must call bump_version() first.
        """
        from pixeltable.plan import Planner

        with telemetry.span('pixeltable.plan.create', level=telemetry.DEBUG) as plan_span:
            update_plan = Planner.create_update_plan(
                self.path, update_targets={}, recompute_targets=cols, where=where_clause, return_rows=False
            )
            telemetry.add_attrs(plan_span, **telemetry_schemas.PlanAttrs(nodes=_plan_node_names(update_plan.root)))

        result = self._update_rows(update_plan, return_rows=False)
        propagate = ViewPropagationInfo(
            updated_cols=update_plan.updated_cols,
            recomputed_cols=update_plan.recomputed_cols,
            first_inserted_rowid=None,
            # created_at: produced by the preceding bump_version() call
            timestamp=self.created_at,
        )
        result += self._propagate_to_views([self.version], propagate)
        if self.is_data_versioned:
            self._record_version(result)
        return result + UpdateStatus(
            updated_cols=[c.qualified_name for c in update_plan.updated_cols if c.is_stored and c.name is not None]
        )

    def _update_rows(self, update_plan: UpdatePlan, *, return_rows: bool) -> UpdateStatus:
        """Update the rows of update_plan, without propagating them to views.

        A data-versioned table replaces the rows at its current version. An operational table updates them in place.
        """
        if not self.is_data_versioned:
            # update rows in-place
            get_runtime().catalog.mark_modified_tv(self.handle)
            update_plan.root.ctx.title = self.display_str()
            cols_with_excs, row_counts, rows = self.store_tbl.update_rows(
                update_plan.root, update_plan.set_cols, return_rows=return_rows
            )
            return UpdateStatus(
                row_count_stats=row_counts, cols_with_excs=self._cols_with_excs_names(cols_with_excs), rows=rows
            )

        assert update_plan.soft_delete_where_clause is not None
        return self._replace_rows(
            [update_plan.root], update_plan.soft_delete_where_clause, base_versions=[], return_rows=return_rows
        )

    def _replace_rows(
        self,
        plans: list[exec.ExecNode],
        where_clause: sql.ColumnElement | None,
        base_versions: list[int | None],
        return_rows: bool = False,
    ) -> UpdateStatus:
        """Retire the rows that the output of plans replaces, and insert that output at the current version."""
        result = UpdateStatus()
        if len(plans) > 0:
            # soft delete must be done before insert, otherwise the insert produces duplicate primary key values
            self.store_tbl.soft_delete_rows(
                self.version, base_versions=base_versions, match_on_vmin=True, where_clause=where_clause
            )

            if self.base is not None and self.base.get().is_view:
                # a view base can retire a row without replacing it:
                # - a component view's iterator can yield fewer rows
                # - a row can stop satisfying a filter
                # Our rows under such a base row join to a base row created at
                # an earlier version, so the match above doesn't reach them; match on the retired base rows instead.
                # An insertable-table base always replaces the rows it retires, so nothing is left behind there.
                self.store_tbl.soft_delete_rows(
                    self.version, base_versions=base_versions, match_on_vmin=False, where_clause=where_clause
                )

        for p in plans:
            cols_with_excs, row_counts, rows = self.store_tbl.insert_rows(p, return_rows=return_rows)
            result += UpdateStatus(
                row_count_stats=row_counts.insert_to_update(),
                cols_with_excs=self._cols_with_excs_names(cols_with_excs),
                rows=rows,
            )
        return result

    def _propagate_to_views(
        self,
        base_versions: list[int | None],
        propagate: ViewPropagationInfo,
        *,
        base_membership_change: bool = False,
        print_stats: bool = False,
    ) -> UpdateStatus:
        """Propagate this table's rows created at its current version to its views."""
        result = UpdateStatus()
        for view in self.mutable_views:
            view_tv = view.get()
            # Make this span current only when it is nested under an operation span.
            with telemetry.span(
                'pixeltable.view_load', set_current=telemetry.current_span() is not None, view=view_tv.name
            ):
                status = view_tv._propagate_from_bases(
                    base_versions, propagate, base_membership_change=base_membership_change, print_stats=print_stats
                )
            result += status.to_cascade()
        return result

    def _propagate_from_bases(
        self,
        base_versions: list[int | None],
        propagate: ViewPropagationInfo,
        *,
        base_membership_change: bool,
        print_stats: bool,
    ) -> UpdateStatus:
        """Propagate the bases' rows created at their current versions to this view, and from it to its views.

        Args:
            base_versions: one entry per base, nearest first, ending at the table of the write: the base's current
                version, so that the replacement reads only its rows created at that version, or None, so that it
                reads the base's visible rows; the table of the write always has its version, a view only if it
                replaced rows
            base_membership_change: True if the write may have added rows to this view's base; this view needs to load
                them, whether or not it has a predicate of its own
            print_stats: if True, print the profile of each plan that loads new rows into a view
        """
        from pixeltable.plan import Planner

        updated_qids = {c.qid for c in propagate.updated_cols}
        # an update can move a row in or out of a filtered view, but only if it changed a column in the filter
        predicate_change = (
            self.predicate is not None
            and len(exprs.Expr.get_refd_column_ids(self.predicate.as_dict()) & updated_qids) > 0
        )
        # a view without a predicate still gains its base's new rows
        membership_change = base_membership_change or predicate_change
        if not self.is_data_versioned:
            return self._propagate_from_bases_in_place(
                base_versions,
                propagate,
                predicate_change=predicate_change,
                membership_change=membership_change,
                print_stats=print_stats,
            )

        replace_plans = self._create_replace_plans(base_versions, propagate, membership_change)
        insert_plans: list[exec.ExecNode] = []
        if propagate.first_inserted_rowid is not None:
            insert_plans.append(
                Planner.create_view_load_plan(
                    self.path,
                    created_at_current_version=self.path.get_bases(),
                    min_rowid=propagate.first_inserted_rowid,
                )
            )

        has_plans = len(replace_plans) > 0 or len(insert_plans) > 0
        if has_plans:
            self.bump_version(propagate.timestamp, bump_schema_version=False)
        # These plans were built before the version bump, but read their inputs when executed. _replace_rows() retires
        # the old view rows first; update plans read those rows to preserve unchanged stored values.
        result = self._replace_rows(replace_plans, None, base_versions)
        for p in insert_plans:
            result += self._insert_rows(p)
        # A descendant can depend on changed base columns even when this view has no rows to rewrite.
        result += self._propagate_to_views(
            [None if len(replace_plans) == 0 else self.version, *base_versions],
            propagate,
            base_membership_change=membership_change,
            print_stats=print_stats,
        )
        if has_plans:
            self._record_version(result)
        if print_stats:
            for p in insert_plans:
                p.ctx.profile.print(num_rows=result.num_rows)
        return result

    def _create_replace_plans(
        self, base_versions: list[int | None], propagate: ViewPropagationInfo, membership_change: bool
    ) -> list[exec.ExecNode]:
        """Create the plans that replace this view's rows derived from updated base rows.

        The plans exclude the inserted base rows: load plans by rowid, update plans by reading only the just-retired
        view rows.
        """
        from pixeltable.plan import Planner

        updated_bases = [b for b, v in zip(self.path.get_bases(), base_versions) if v is not None]
        assert len(updated_bases) > 0  # the table of the write always has its version in base_versions
        # any and all are equivalent since all iterator columns share the same input columns meaning
        # if one is recomputed they all are. However any is more efficient since it can short circuit.
        needs_iterator_reload = any(self.is_iterator_column(col) for col in propagate.updated_cols)
        if needs_iterator_reload:
            return [
                Planner.create_view_load_plan(
                    self.path, created_at_current_version=updated_bases, max_rowid=propagate.first_inserted_rowid
                )
            ]
        recomputed_cols = [col for col in propagate.recomputed_cols if col.get_tbl().id == self.id]
        if membership_change:
            return [
                # rows already in the view that still satisfy the predicate; their stored columns that aren't
                # recomputed carry over from the row that was just soft-deleted
                Planner.create_view_update_plan(
                    self.path, recomputed_cols=recomputed_cols, created_at_current_version=updated_bases
                )[0],
                # rows that satisfy the predicate now and weren't in the view; nothing to carry over
                Planner.create_view_load_plan(
                    self.path,
                    created_at_current_version=updated_bases,
                    exclude_existing_rows=True,
                    max_rowid=propagate.first_inserted_rowid,
                ),
            ]
        if len(recomputed_cols) > 0:
            return [
                Planner.create_view_update_plan(
                    self.path, recomputed_cols=recomputed_cols, created_at_current_version=updated_bases
                )[0]
            ]
        return []

    def _propagate_from_bases_in_place(
        self,
        base_versions: list[int | None],
        propagate: ViewPropagationInfo,
        *,
        predicate_change: bool,
        membership_change: bool,
        print_stats: bool,
    ) -> UpdateStatus:
        """Propagate the rows that the current transaction wrote to the write target to this operational view, and from
        it to its views. See docs/design/view-propagation.md.

        Unlike a data-versioned view, this view updates and deletes its rows in place, so it needs the changed base rows
        only to find its own rows to change. Every change of a view row is caused by a change of a row of the write
        target, so the plans select the rows derived from the rows of the write target whose xact_id is the current
        transaction id.

        Args:
            base_versions: as in _propagate_from_bases(); only the entry of the write target is not None
            predicate_change: True if the write changed a column that this view's predicate references
            membership_change: True if predicate_change, or if the write may have added rows to this view's base
        """
        from pixeltable.plan import Planner

        changed_bases = [b for b, v in zip(self.path.get_bases(), base_versions) if v is not None]
        assert len(changed_bases) == 1, changed_bases
        changed_rows_clause = changed_bases[0].get().store_tbl.current_xact_id_clause()
        # the changed rows of the write target can include rows that existed before the write, and that this view
        # already has rows for
        has_updates = len(propagate.updated_cols) > 0
        needs_iterator_reload = any(self.is_iterator_column(col) for col in propagate.updated_cols)
        recomputed_cols = [col for col in propagate.recomputed_cols if col.get_tbl().id == self.id]

        result = UpdateStatus()
        if needs_iterator_reload:
            # the changed base rows can produce different components: delete their rows and reload them below
            result += self._delete_rows_in_place(changed_rows_clause)
        elif predicate_change:
            result += self._delete_rows_leaving_view(changed_bases)

        if has_updates and not needs_iterator_reload and len(recomputed_cols) > 0:
            plan, set_cols = Planner.create_view_update_plan(
                self.path, recomputed_cols=recomputed_cols, created_at_current_version=changed_bases
            )
            get_runtime().catalog.mark_modified_tv(self.handle)
            plan.ctx.title = self.display_str()
            cols_with_excs, row_counts, _ = self.store_tbl.update_rows(plan, set_cols)
            result += UpdateStatus(
                row_count_stats=row_counts, cols_with_excs=self._cols_with_excs_names(cols_with_excs)
            )

        insert_plan: exec.ExecNode | None = None
        if propagate.has_inserts or membership_change or needs_iterator_reload:
            insert_plan = Planner.create_view_load_plan(
                self.path,
                created_at_current_version=changed_bases,
                # after an iterator reload, no changed base row has rows in this view
                exclude_existing_rows=has_updates and not needs_iterator_reload,
            )
            result += self._insert_rows(insert_plan)

        # A descendant can depend on changed base columns even when this view has no rows to change. Rows of this view
        # that were reloaded or loaded are new to its views.
        result += self._propagate_to_views(
            [None, *base_versions],
            propagate,
            base_membership_change=membership_change or needs_iterator_reload,
            print_stats=print_stats,
        )
        if print_stats and insert_plan is not None:
            insert_plan.ctx.profile.print(num_rows=result.num_rows)
        return result

    def _delete_rows_leaving_view(self, changed_bases: list[TableVersionHandle]) -> UpdateStatus:
        """Delete the rows of this operational view whose changed base rows no longer satisfy its predicate, along with
        the rows derived from them in its views.
        """
        from pixeltable import exec
        from pixeltable.plan import FromClause, Planner

        assert self.predicate is not None
        changed_rows_clause = changed_bases[0].get().store_tbl.current_xact_id_clause()
        predicate_clause = self.predicate.sql_expr(exprs.SqlElementCache())
        if predicate_clause is not None:
            # a base row is in the view only if the predicate is true; null doesn't qualify
            return self._delete_rows_in_place(sql.and_(changed_rows_clause, predicate_clause.is_not(True)))

        # The predicate requires Python evaluation: evaluate it for this view's rows of the changed base rows, and
        # delete the rows that fail it in batches. The query snapshot doesn't see these deletes.
        select_list = [self.predicate.copy()]
        plan = Planner.create_query_plan(
            FromClause(tbls=[self.path]),
            select_list=select_list,
            ignore_errors=True,
            created_at_current_version=changed_bases,
        )
        predicate_slot_idx = select_list[0].slot_idx
        sql_node = plan.get_node(exec.SqlNode)
        assert sql_node is not None
        sql_node.set_stream_results(True)
        rowid_cols = self.store_tbl.rowid_columns()
        result = UpdateStatus()
        pks: list[tuple] = []

        def delete_pks() -> None:
            nonlocal result
            result += self._delete_rows_in_place(sql.tuple_(*rowid_cols).in_(pks))
            pks.clear()

        with plan:
            for row_batch in plan:
                for row in row_batch:
                    # same as FilterNode: a predicate that fails to evaluate doesn't qualify
                    if row.has_exc(predicate_slot_idx) or not row[predicate_slot_idx]:
                        pks.append(row.pk)
                if len(pks) >= self._DELETE_BATCH_SIZE:
                    delete_pks()
        if len(pks) > 0:
            delete_pks()
        return result

    def _delete_rows_in_place(self, where_clause: sql.ColumnElement[bool] | None) -> UpdateStatus:
        """Delete the rows that match where_clause from this operational table, and the rows derived from them from its
        views.

        where_clause can reference this table and its bases. The views delete their rows first: their delete statements
        join this table to find the rows derived from the deleted rows.
        """
        assert not self.is_data_versioned
        result = UpdateStatus()
        for view in self.mutable_views:
            result += view.get()._delete_rows_in_place(where_clause).to_cascade()
        get_runtime().catalog.mark_modified_tv(self.handle)
        deleted_rows = self.store_tbl.delete_rows(where_clause=where_clause)
        return UpdateStatus(row_count_stats=RowCountStats(deleted_rows=deleted_rows)) + result

    def _record_version(self, status: UpdateStatus) -> None:
        """Record status as the update status of the current version, and write the metadata of the new version."""
        self.set_version_update_status(status)
        self._write_md(new_version=True, new_schema_version=self.version == self.schema_version)
        _logger.info(f'TableVersion {self.name}: new version {self.version}')

    def _validate_where_clause(self, pred: exprs.Expr, error_prefix: str) -> None:
        """Validates that pred can be expressed as a SQL Where clause"""
        assert self.is_mutable
        from pixeltable.exprs import Expr
        from pixeltable.plan import Planner

        if not isinstance(pred, Expr):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                f'{error_prefix} must be a valid Pixeltable expression; got `{type(pred)}`',
            )
        pred.check_method_refs(f'{error_prefix}: ')
        analysis_info = Planner.analyze(self.path, pred)
        # for now we require that the updated rows can be identified via SQL, rather than via a Python filter
        if analysis_info.filter is not None:
            pk = self.primary_key
            if len(pk) == 1:
                fix = (
                    f'collect the keys of the matching rows, as in `keys = t.where(...).select(t.{pk[0]}).collect()'
                    f"['{pk[0]}']`, then pass `where=t.{pk[0]}.isin(keys)`"
                )
            elif len(pk) > 1:
                key_cols = ', '.join(f't.{name}' for name in pk)
                key_match = ' & '.join(f"(t.{name} == r['{name}'])" for name in pk)
                fix = (
                    f'collect the keys of the matching rows, as in `rows = t.where(...).select({key_cols}).collect()`, '
                    f'then build one `{key_match}` per row `r`, join them with `|` and pass the result as `where`'
                )
            else:
                fix = (
                    'add a computed column with the condition, as in `t.add_computed_column(wide=t.img.width > 100)`, '
                    'then pass `where=t.wide == True`'
                )
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Filter not expressible in SQL: {analysis_info.filter!s}. The `where` condition must run in SQL; '
                f'{fix}.',
                guide='tables',
            )

    def delete(self, where: exprs.Expr | None = None) -> UpdateStatus:
        assert self.is_insertable
        if where is not None:
            self._validate_where_clause(where, error_prefix='`where` argument')
        status = self.propagate_delete(where, base_versions=[], timestamp=time.time())
        return status

    def propagate_delete(
        self, where: exprs.Expr | None, base_versions: list[int | None], timestamp: float
    ) -> UpdateStatus:
        """Delete rows in this table and propagate to views"""
        get_runtime().catalog.mark_modified_tv(self.handle)

        sql_where_clause = where.sql_expr(exprs.SqlElementCache()) if where is not None else None
        if not self.is_data_versioned:
            return self._delete_rows_in_place(sql_where_clause)

        deleted_rows = self.store_tbl.soft_delete_rows(
            self.version + 1, base_versions=base_versions, match_on_vmin=False, where_clause=sql_where_clause
        )
        row_counts = RowCountStats(deleted_rows=deleted_rows)  # delete
        result = UpdateStatus(row_count_stats=row_counts)
        if deleted_rows == 0:
            # self.version belongs to an earlier operation, and the views would match that operation's retired rows
            return result

        # we're creating a new version
        self.bump_version(timestamp, bump_schema_version=False)
        for view in self.mutable_views:
            status = view.get().propagate_delete(
                where=None, base_versions=[self.version, *base_versions], timestamp=timestamp
            )
            result += status.to_cascade()
        self._record_version(result)

        return result

    def revert(self) -> None:
        """Reverts the table to the previous version."""
        assert self.is_mutable
        assert self.is_data_versioned
        if self.version == 0:
            raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, 'Cannot revert version 0')
        self._revert()

    @telemetry.spanned('pixeltable.catalog.revert_version')
    def _revert(self) -> None:
        """
        Reverts the stored metadata for this table version and propagates to views.

        Doesn't attempt to revert the in-memory metadata, but instead invalidates this TableVersion instance
        and relies on Catalog to reload it
        """
        telemetry.add_attrs(
            telemetry.func_span(), **telemetry_schemas.CatalogAttrs(table_id=str(self.id), version=self.version)
        )
        conn = get_runtime().conn
        # make sure we don't have a snapshot referencing this version
        # (unclear how to express this with sqlalchemy)
        query = (
            f"select ts.dir_id, ts.md->'name' "
            f'from {schema.Table.__tablename__} ts '
            f"cross join lateral jsonb_path_query(md, '$.view_md.base_versions[*]') as tbl_version "
            f"where tbl_version->>0 = '{self.id.hex}' and (tbl_version->>1)::int = {self.version}"
        )
        result = list(conn.execute(sql.text(query)))
        if len(result) > 0:
            names = [row[1] for row in result]
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Current version is needed for {len(result)} snapshot{"s" if len(result) > 1 else ""}: '
                f'({", ".join(names)})',
            )

        conn.execute(sql.delete(self.store_tbl.sa_tbl).where(self.store_tbl.sa_tbl.c.v_min == self.version))

        # revert new deletions
        set_clause: dict[sql.Column, Any] = {self.store_tbl.sa_tbl.c.v_max: schema.Table.MAX_VERSION}
        for index_info in self.idxs.values():
            assert index_info.val_col is not None
            assert index_info.undo_col is not None
            # copy the index value back from the undo column and reset the undo column to NULL
            set_clause[index_info.val_col.sa_col] = index_info.undo_col.sa_col
            set_clause[index_info.undo_col.sa_col] = None
        stmt = sql.update(self.store_tbl.sa_tbl).values(set_clause).where(self.store_tbl.sa_tbl.c.v_max == self.version)
        conn.execute(stmt)

        # revert schema changes:
        # - undo changes to self._tbl_md and write that back
        # - delete newly-added TableVersion/TableSchemaVersion records
        get_runtime().catalog.mark_modified_tv(self.handle)
        old_version = self.version
        if self.version == self.schema_version:
            # physically delete newly-added columns and remove them from the stored md
            added_cols = [col for col in self.cols_by_id.values() if col.schema_version_add == self.schema_version]
            if len(added_cols) > 0:
                self._tbl_md.next_col_id = min(col.id for col in added_cols)
                for col in added_cols:
                    if col.is_stored:
                        self.store_tbl.drop_column(col, if_exists=False)
                    del self._tbl_md.column_md[col.id]
                    del self._schema_version_md.columns[col.id]

            # remove newly-added indices from the lookup structures
            # (the value and undo columns got removed in the preceding step)
            added_idx_md = [md for md in self._tbl_md.index_md.values() if md.schema_version_add == self.schema_version]
            if len(added_idx_md) > 0:
                self._tbl_md.next_idx_id = min(md.id for md in added_idx_md)
                for md in added_idx_md:
                    # TODO: drop the index
                    del self._tbl_md.index_md[md.id]

            # make newly-dropped columns visible again
            dropped_col_md = [
                md for md in self._tbl_md.column_md.values() if md.schema_version_drop == self.schema_version
            ]
            for col_md in dropped_col_md:
                col_md.schema_version_drop = None

            # make newly-dropped indices visible again
            dropped_idx_md = [
                md for md in self._tbl_md.index_md.values() if md.schema_version_drop == self.schema_version
            ]
            for idx_md in dropped_idx_md:
                idx_md.schema_version_drop = None

            conn.execute(
                sql.delete(schema.TableSchemaVersion.__table__)
                .where(schema.TableSchemaVersion.tbl_id == self.id)
                .where(schema.TableSchemaVersion.schema_version == self.schema_version)
            )
            self._tbl_md.current_schema_version = self._schema_version_md.preceding_schema_version

        conn.execute(
            sql.delete(schema.TableVersion.__table__)
            .where(schema.TableVersion.tbl_id == self.id)
            .where(schema.TableVersion.version == self.version)
        )

        self._tbl_md.current_version = self._version_md.version = self.version - 1

        self._write_md(new_version=False, new_schema_version=False)

        # propagate to views
        for view in self.mutable_views:
            view.get()._revert()

        # force reload on next operation
        get_runtime().catalog.invalidate_version(self.id, old_version)

        # delete newly-added data
        # Do this at the end, after all DB operations have completed.
        # TODO: The transaction could still fail. Really this should be done via PendingTableOps.
        self.delete_media(tbl_version=old_version)
        _logger.info(f'TableVersion {self.name!r}: reverted to version {self.version}')

    @property
    def id(self) -> UUID:
        return self.key.tbl_id

    @property
    def effective_version(self) -> int | None:
        if not self.is_data_versioned:
            assert self.key.effective_version is None
        return self.key.effective_version

    @property
    def tbl_md(self) -> schema.TableMd:
        return self._tbl_md

    @property
    def version_md(self) -> schema.VersionMd:
        return self._version_md

    @property
    def schema_version_md(self) -> schema.SchemaVersionMd:
        return self._schema_version_md

    @property
    def view_md(self) -> schema.ViewMd | None:
        return self._tbl_md.view_md

    @property
    def name(self) -> str:
        return self._tbl_md.name

    @property
    def user(self) -> str | None:
        return self._tbl_md.user

    @property
    def comment(self) -> str | None:
        return self._schema_version_md.comment

    @comment.setter
    def comment(self, c: str | None) -> None:
        assert self.effective_version is None
        self._schema_version_md.comment = c

    @property
    def custom_metadata(self) -> Any:
        return self._schema_version_md.custom_metadata

    @property
    def version(self) -> int:
        return self._version_md.version

    @property
    def created_at(self) -> float:
        return self._version_md.created_at

    @property
    def schema_version(self) -> int:
        return self._schema_version_md.schema_version

    @property
    def is_data_versioned(self) -> bool:
        return self._tbl_md.is_data_versioned

    @property
    def tracks_xact_ids(self) -> bool:
        """True if the store table has an xact_id column: an operational table with mutable views.

        AddBaseXactIdColOp adds the column in a finalization transaction after the first mutable view's metadata
        commits, and _delete_tbl_md_and_store() drops it with the last mutable view's metadata.
        """
        return not self.is_data_versioned and len(self.mutable_views) > 0

    @property
    def has_default_idxs(self) -> bool:
        """Whether eligible columns of this table get a default B-tree index.

        This is fixed at creation time and is the sole determinant for columns added later.

        For tables created before this property was recorded in the metadata, fall back to True except for snapshots
        (that are not allowed to have indexes).
        """
        if self._tbl_md.has_default_idxs is None:
            return not self._tbl_md.is_snapshot
        return self._tbl_md.has_default_idxs

    def bump_version(self, timestamp: float | None = None, *, bump_schema_version: bool) -> None:
        """
        Increments the table version and adjusts all associated metadata. This will *not* trigger a database action;
        _write_md() must be called separately to persist the changes.

        Args:
            timestamp: the creation time for the new version. Can be used to synchronize multiple metadata changes
                to the same timestamp. If `None`, then defaults to `time.time()`.
            bump_schema_version: if True, also adjusts the schema version (setting it equal to the new version)
                and associated metadata.
        """
        # on operational tables, only a schema change can trigger a version bump
        assert self.is_data_versioned or bump_schema_version
        assert self.effective_version is None

        if timestamp is None:
            timestamp = time.time()

        get_runtime().catalog.mark_modified_tv(self.handle)

        old_version = self._tbl_md.current_version
        assert self._version_md.version == old_version
        new_version = old_version + 1
        self._tbl_md.current_version = new_version
        self._version_md.version = new_version
        self._version_md.created_at = timestamp
        self._version_md.update_status = None

        if bump_schema_version:
            old_schema_version = self._tbl_md.current_schema_version
            assert self._version_md.schema_version == old_schema_version
            assert self._schema_version_md.schema_version == old_schema_version
            self._tbl_md.current_schema_version = new_version
            self._version_md.schema_version = new_version
            self._schema_version_md.preceding_schema_version = old_schema_version
            self._schema_version_md.schema_version = new_version

    @property
    def preceding_schema_version(self) -> int | None:
        return self._schema_version_md.preceding_schema_version

    def set_version_update_status(self, status: UpdateStatus) -> None:
        """Record status as the UpdateStatus of the change that created the current version."""
        assert self.effective_version is None
        # we need to strip out UpdateStatus.rows, if set
        if status.rows is not None:
            status = dataclasses.replace(status, rows=None)
        self._version_md.update_status = status

    @property
    def media_validation(self) -> MediaValidation:
        return MediaValidation[self._schema_version_md.media_validation.upper()]

    def next_col_id(self) -> int:
        val = self._tbl_md.next_col_id
        self._tbl_md.next_col_id += 1
        return val

    @property
    def next_idx_id(self) -> int:
        return self._tbl_md.next_idx_id

    @next_idx_id.setter
    def next_idx_id(self, idx_id: int) -> None:
        assert self.effective_version is None
        self._tbl_md.next_idx_id = idx_id

    @property
    def is_snapshot(self) -> bool:
        return self.effective_version is not None

    @property
    def is_mutable(self) -> bool:
        return not self.is_snapshot

    @property
    def is_view(self) -> bool:
        return self.view_md is not None

    @property
    def include_base_columns(self) -> bool:
        return self.view_md is not None and self.view_md.include_base_columns

    @property
    def is_component_view(self) -> bool:
        return self.iterator_call is not None

    @property
    def is_insertable(self) -> bool:
        """Returns True if this corresponds to an InsertableTable"""
        return self.is_mutable and not self.is_view

    def display_str(self) -> str:
        return f'{"Table" if self.is_insertable else "View"} {self.name!r}'

    def is_iterator_column(self, col: Column) -> bool:
        """Returns True if col is produced by this table's iterator (including the pos column)"""
        return col.get_tbl().id == self.id and col.is_iterator_col

    def iterator_columns(self) -> list[Column]:
        """Return all iterator-produced columns (including the pos column)"""
        # This is correct because self.cols_by_id is ordered by id (asc).
        return list(self.cols_by_id.values())[: self.num_iterator_cols]

    def iterator_args_expr(self) -> InlineDict | None:
        if self.is_component_view:
            return InlineDict(self.iterator_call.bound_args).copy()
        return None

    def primary_key_columns(self) -> list[Column]:
        """Return all non-system columns"""
        return [c for c in self.cols_by_id.values() if c.is_pk]

    @property
    def primary_key(self) -> list[str]:
        """Return the names of the primary key columns"""
        return [c.name for c in self.cols_by_id.values() if c.is_pk]

    def get_required_col_names(self) -> list[str]:
        """Return the names of all columns for which values must be specified in insert()"""
        assert not self.is_view
        names = [c.name for c in self.cols_by_name.values() if not c.is_computed and not c.col_type.nullable]
        return names

    def get_computed_col_names(self) -> list[str]:
        """Return the names of all computed columns"""
        names = [c.name for c in self.cols_by_name.values() if c.is_computed]
        return names

    @property
    def idx_val_cols(self) -> set[Column]:
        """All index value columns of all indexes in this version."""
        return {info.val_col for info in self.idxs.values() if info.val_col is not None}

    @property
    def idx_undo_cols(self) -> set[Column]:
        return {info.undo_col for info in self.idxs.values() if info.undo_col is not None}

    def get_idx_val_columns(self, cols: Iterable[Column]) -> set[Column]:
        # assumes that the indexed columns are all in this table
        assert all(col.get_tbl().id == self.id for col in cols)
        col_ids = {col.id for col in cols}
        return {info.val_col for info in self.idxs.values() if info.col.id in col_ids and info.val_col is not None}

    def get_idx(self, col: Column, idx_name: str | None, idx_cls: type[index.IndexBase]) -> TableVersion.IndexInfo:
        idx_name = None if idx_name is None else fold_identifier(idx_name)
        if not self.supports_idxs:
            raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, 'Snapshot does not support indices')
        candidates = [info for info in self.idxs_by_col.get(col.qid, []) if isinstance(info.idx, idx_cls)]
        if len(candidates) == 0:
            raise idx_cls.not_found_error(col.name)
        if len(candidates) > 1 and idx_name is None:
            raise idx_cls.ambiguous_error(col.name, (info.name for info in candidates))
        if idx_name is not None and idx_name not in [info.name for info in candidates]:
            raise idx_cls.name_not_found_error(idx_name, col.name)
        return candidates[0] if idx_name is None else next(info for info in candidates if info.name == idx_name)

    def get_idx_by_name(self, name: str) -> TableVersion.IndexInfo | None:
        """Return the index with the given name, or None if there is none."""
        return self.idxs_by_name.get(fold_identifier(name))

    def find_btree_index(self, col: Column) -> TableVersion.IndexInfo | None:
        """Return the B-tree index on col, or None if it doesn't have one."""
        assert col.tbl_handle.id == self.id
        infos = [info for info in self.idxs_by_col.get(col.qid, []) if isinstance(info.idx, index.BtreeIndex)]
        assert len(infos) <= 1, repr(col)  # at most one B-tree index per column
        return infos[0] if len(infos) > 0 else None

    def get_dependent_columns(self, cols: Iterable[Column]) -> set[Column]:
        """
        Return the set of columns that transitively depend on any of the given ones.
        """
        cat = get_runtime().catalog
        result = set().union(*[cat.get_column_dependents(col.get_tbl().id, col.id) for col in cols])
        if len(result) > 0:
            result.update(self.get_dependent_columns(result))
        return result

    def num_rowid_columns(self) -> int:
        """Return the number of columns of the rowids, without accessing store_tbl"""
        if self.is_component_view:
            return 1 + self.base.get().num_rowid_columns()
        return 1

    def as_dict(self) -> dict:
        return self.key.as_dict()

    @classmethod
    def from_dict(cls, d: dict) -> TableVersion:
        key = TableVersionKey.from_dict(d)
        return get_runtime().catalog.get_tbl_version(key)
