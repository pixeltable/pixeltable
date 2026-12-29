from __future__ import annotations

import dataclasses
import sys
import time
from typing import TYPE_CHECKING, Any, Collection, Iterable, NamedTuple, NoReturn, Sequence, TypeVar
from uuid import UUID

import numpy as np
import sqlalchemy as sql

from pixeltable import catalog, exceptions as excs, exprs, utils
from pixeltable.catalog.globals import NULLABLE_HINT
from pixeltable.env import Env
from pixeltable.row import CellError, RowBatch
from pixeltable.type_system import ColumnType
from pixeltable.utils.misc import non_none_dict_factory

from .data_row import DataRow, StoredError
from .expr import Expr, ExprScope
from .expr_dict import ExprDict
from .expr_set import ExprSet

if TYPE_CHECKING:
    from .column_ref import ColumnRef


class ExecProfile:
    def __init__(self, row_builder: RowBuilder):
        self.eval_time = [0.0] * row_builder.num_materialized
        self.eval_count = [0] * row_builder.num_materialized
        self.row_builder = row_builder

    def print(self, num_rows: int) -> None:
        for i in range(self.row_builder.num_materialized):
            if self.eval_count[i] == 0:
                continue
            per_call_time = self.eval_time[i] / self.eval_count[i]
            calls_per_row = self.eval_count[i] / num_rows
            multiple_str = f'({calls_per_row}x)' if calls_per_row > 1 else ''
            Env.get().console_logger.info(
                f'{self.row_builder.unique_exprs[i]!s}: {utils.print_perf_counter_delta(per_call_time)} {multiple_str}'
            )


class ColumnSlotIdx(NamedTuple):
    """Info for how to locate materialized column in DataRow
    TODO: can this be integrated into RowBuilder directly?
    """

    col: catalog.Column
    slot_idx: int


class OutputMapEntry(NamedTuple):
    """Info needed to materialize one column of an output row from a DataRow."""

    col: catalog.Column
    slot_idx: int | None  # None for pass-through columns that don't need to get evaluated
    display_name: str  # column name, or index name for an index value column
    is_index_val: bool


class RowBuilder:
    """Create and populate DataRows and table rows from exprs and computed columns

    For ColumnRefs to unstored iterator columns:
    - in order for them to be executable, we also record the iterator args and pass them to the ColumnRef

    Args:
        output_exprs: list of Exprs to be evaluated
        columns: list of columns to be materialized
        input_exprs: list of Exprs that are excluded from evaluation (because they're already materialized)
    TODO: enforce that output_exprs doesn't overlap with input_exprs?
    """

    unique_exprs: ExprSet
    next_slot_idx: int
    input_expr_slot_idxs: set[int]

    # output exprs: all exprs the caller wants to materialize
    # - explicitly requested output_exprs
    # - values for computed columns
    output_exprs: ExprSet

    input_exprs: ExprSet

    tbl: catalog.TableVersion | None  # the table the output columns are written to; None for a read-only plan
    for_view_load: bool  # True if this RowBuilder represents a view load

    # value: slot idx, if the result of an expr, or None if it's an identity column, i.e. if its value is simply copied
    # from the input
    table_columns: dict[catalog.Column, int | None]
    default_eval_ctx: EvalCtx
    unstored_iter_args: dict[UUID, Expr]
    unstored_iter_outputs: dict[UUID, list['ColumnRef']]

    # transitive dependents for the purpose of exception propagation: an exception for slot i is propagated to
    # _exc_dependents[i]
    # (list of set of slot_idxs, indexed by slot_idx)
    _exc_dependents: list[set[int]]

    # dependents[i] = direct dependents of expr with slot idx i; dependents[i, j] == True: expr j depends on expr i
    dependents: np.ndarray  # of bool
    transitive_dependents: np.ndarray  # of bool
    # dependencies[i] = direct dependencies of expr with slot idx i; transpose of dependents
    dependencies: np.ndarray  # of bool
    # num_dependencies[i] = number of direct dependencies of expr with slot idx i
    num_dependencies: np.ndarray  # of int

    # records the output_expr that a subexpr belongs to
    # (a subexpr can be shared across multiple output exprs)
    output_expr_ids: list[set[int]]

    img_slot_idxs: list[int]  # Indices of image slots
    media_slot_idxs: list[int]  # Indices of non-image media slots
    array_slot_idxs: list[int]  # Indices of array slots
    json_slot_idxs: list[int]  # Indices of json slots

    output_row_has_pk: bool | None  # value of has_pk arg of create_output_row()

    # for create_output_row(table_rows): mappings of index into table row -> key in output row
    table_row_output_vals: list[tuple[int, str]] | None
    table_row_output_error_vals: list[tuple[int, str]] | None

    # for create_row_batch(): per-output-column conversion info plus the batch's column types
    row_batch_output_map: list[OutputMapEntry] | None
    row_batch_col_types: dict[str, ColumnType] | None

    # for create_store_table_row(): the input columns that get a value from a slot
    _checked_input_cols: set[catalog.Column] | None

    @dataclasses.dataclass
    class EvalCtx:
        """Context for evaluating a set of target exprs"""

        slot_idxs: list[int]  # slot idxs of exprs needed to evaluate target exprs; does not contain duplicates
        exprs: list[Expr]  # exprs corresponding to slot_idxs
        target_slot_idxs: list[int]  # slot idxs of target exprs; might contain duplicates
        target_exprs: list[Expr]  # exprs corresponding to target_slot_idxs

    def __init__(
        self,
        output_exprs: Sequence[Expr],
        columns: Sequence[catalog.Column],
        input_exprs: Iterable[Expr],
        tbl: catalog.TableVersion | None = None,
        for_view_load: bool = False,
        allow_unstored: bool = False,
        iter_args: 'dict[UUID, Expr] | None' = None,
    ):
        from .column_property_ref import ColumnPropertyRef
        from .column_ref import ColumnRef

        self.unique_exprs: ExprSet[Expr] = ExprSet()  # dependencies precede their dependents
        self.next_slot_idx = 0

        # record input exprs; make copies to avoid reusing execution state
        unique_input_exprs = [self._record_unique_expr(e.copy(), recursive=False) for e in input_exprs]

        self.input_expr_slot_idxs = {e.slot_idx for e in unique_input_exprs}

        resolve_cols = set(columns)
        self.output_exprs = ExprSet(
            self._record_unique_expr(e.copy().resolve_computed_cols(resolve_cols=resolve_cols), recursive=True)
            for e in output_exprs
        )

        # if init(columns):
        # - we are creating table rows and need to record columns for create_store_table_row()
        # - output_exprs materialize those columns
        # - input_exprs are ColumnRefs of the non-computed columns (ie, what needs to be provided as input)
        # - media validation:
        #   * for write-validated columns, we need to create validating ColumnRefs
        #   * further references to that column (eg, computed cols) need to resolve to the validating ColumnRef

        self.for_view_load = for_view_load
        self.tbl = tbl
        self.table_columns = {}
        self.input_exprs = ExprSet()
        # key: non-validating colref, value: corresp. validating colref
        validating_colrefs: ExprDict[Expr] = ExprDict()

        for col in columns:
            expr: Expr
            if col.is_computed:
                assert col.value_expr is not None
                # create a copy here so we don't reuse execution state and resolve references to computed columns
                expr = col.value_expr.copy().resolve_computed_cols(resolve_cols=resolve_cols)
                expr = expr.substitute(validating_colrefs)
                expr = self._record_unique_expr(expr, recursive=True)
            else:
                # record a ColumnRef so that references to this column resolve to the same slot idx
                perform_validation = (
                    None
                    if not col.col_type.is_media_type()
                    else col.media_validation == catalog.MediaValidation.ON_WRITE
                )
                pv = bool(perform_validation) if perform_validation is not None else False
                expr = ColumnRef(col.column_version_md(), pv)
                # recursive=True: needed for validating ColumnRef
                expr = self._record_unique_expr(expr, recursive=True)

                if perform_validation:
                    # if expr is a validating ColumnRef, the input is the non-validating ColumnRef
                    non_validating_colref = expr.components[0]
                    self.input_exprs.add(non_validating_colref)
                    validating_colrefs[non_validating_colref] = expr
                else:
                    self.input_exprs.add(expr)

            self._add_table_column(col, expr.slot_idx, allow_unstored=allow_unstored)
            self.output_exprs.add(expr)

        # default eval ctx: all output exprs
        self.default_eval_ctx = self.create_eval_ctx(list(self.output_exprs), exclude=unique_input_exprs)

        # references to unstored iterator columns:
        # - those ColumnRefs need to instantiate iterators
        # - we create and record the iterator args here and pass them to their respective ColumnRefs
        # - we do this instead of simply recording the iterator args as a component of those ColumnRefs,
        #   because that would cause them to be evaluated for every single row
        # - the separate eval ctx allows the ColumnRef to materialize the iterator args only when the underlying
        #   iterated object changes

        col_refs = [e for e in self.unique_exprs if isinstance(e, ColumnRef)]
        col_refs_needing_iter_eval = [col_ref for col_ref in col_refs if col_ref.needs_iterator_evaluation]
        component_views = [col_ref.col.get_tbl() for col_ref in col_refs_needing_iter_eval]

        # The (stored) iterator args reference base columns and must resolve to the same TableVersion instances as
        # the rest of the query (e.g. a snapshot's pinned base, not the live base). The caller that knows the query's
        # table instances (the planner) supplies the already-retargeted args in iter_args; absent that, the view's
        # own (live) args are used as-is, which is correct when the component view is the live target being populated.
        unstored_iter_args = {
            view.id: iter_args[view.id] if iter_args is not None else view.iterator_args_expr()
            for view in component_views
        }

        # the *stored* output columns of the unstored iterators
        self.unstored_iter_outputs = {
            view.id: [
                self._record_unique_expr(ColumnRef(col.column_version_md()), recursive=True)
                for col in view.iterator_columns()
                if col.is_stored
            ]
            for view in component_views
        }

        self.unstored_iter_args = {
            id: self._record_unique_expr(args, recursive=True) for id, args in unstored_iter_args.items()
        }

        unstored_iter_col_refs = [
            self._record_unique_expr(col_ref, recursive=True) for col_ref in col_refs_needing_iter_eval
        ]

        for col_ref in unstored_iter_col_refs:
            iter_arg_ctx = self.create_eval_ctx([self.unstored_iter_args[col_ref.col.get_tbl().id]])
            iter_outputs = self.unstored_iter_outputs[col_ref.col.get_tbl().id]
            col_ref.set_iter_arg_ctx(iter_arg_ctx, iter_outputs)

        # we guarantee that we can compute the expr DAG in a single front-to-back pass
        for i, expr in enumerate(self.unique_exprs):
            assert expr.slot_idx == i

        # determine transitive dependencies for the purpose of exception propagation
        # (list of set of slot_idxs, indexed by slot_idx)
        # self.dependents = np.zeros((self.num_materialized, self.num_materialized), dtype=bool)
        self.dependencies = np.zeros((self.num_materialized, self.num_materialized), dtype=bool)
        exc_dependencies: list[set[int]] = [set() for _ in range(self.num_materialized)]

        for expr in self.unique_exprs:
            if expr.slot_idx in self.input_expr_slot_idxs:
                # this is input and therefore doesn't depend on other exprs
                continue
            # error properties don't have exceptions themselves
            if isinstance(expr, ColumnPropertyRef) and expr.is_cellmd_prop():
                continue
            dependency_idxs = [d.slot_idx for d in expr.dependencies()]
            self.dependencies[expr.slot_idx, dependency_idxs] = True
            for d in expr.dependencies():
                exc_dependencies[expr.slot_idx].add(d.slot_idx)
                exc_dependencies[expr.slot_idx].update(exc_dependencies[d.slot_idx])

        self.num_dependencies = np.sum(self.dependencies, axis=1)
        self.dependents = self.dependencies.T
        self.transitive_dependents = np.zeros((self.num_materialized, self.num_materialized), dtype=bool)
        for i in reversed(range(self.num_materialized)):
            self.transitive_dependents[i] = self.dependents[i] | np.any(
                self.transitive_dependents[self.dependents[i]], axis=0
            )

        self._exc_dependents = [set() for _ in range(self.num_materialized)]
        for expr in self.unique_exprs:
            assert expr.slot_idx is not None
            for d_idx in exc_dependencies[expr.slot_idx]:
                self._exc_dependents[d_idx].add(expr.slot_idx)

        self.output_expr_ids = [set() for _ in range(self.num_materialized)]
        for e in self.output_exprs:
            self._record_output_expr_id(e, e.slot_idx)

        self.img_slot_idxs = [e.slot_idx for e in self.unique_exprs if e.col_type.is_image_type()]
        self.media_slot_idxs = [
            e.slot_idx for e in self.unique_exprs if e.col_type.is_media_type() and not e.col_type.is_image_type()
        ]
        self.array_slot_idxs = [e.slot_idx for e in self.unique_exprs if e.col_type.is_array_type()]
        self.json_slot_idxs = [e.slot_idx for e in self.unique_exprs if e.col_type.is_json_type()]

        self.output_row_has_pk = None
        self.table_row_output_vals = None
        self.table_row_output_error_vals = None
        self.row_batch_output_map = None
        self.row_batch_col_types = None
        self._checked_input_cols = None

    def set_table_output(
        self,
        tbl: catalog.TableVersion,
        *,
        identity_cols: Sequence[catalog.Column] = (),
        expr_cols: Sequence[tuple[catalog.Column, int]] = (),
    ) -> None:
        """Record the table that receives the output columns, together with those columns.

        Args:
            tbl: the table the rows are written to
            identity_cols: columns carried over from the input rows verbatim, not produced by an expr
            expr_cols: columns paired with the slot idx of the expr that produces the value
        """
        assert self.tbl is None
        assert len(self.table_columns) == 0
        assert set(identity_cols).isdisjoint(col for col, _ in expr_cols), (tbl, identity_cols, expr_cols)
        self.tbl = tbl
        for col in identity_cols:
            self.table_columns[col] = None
        for col, slot_idx in expr_cols:
            self._add_table_column(col, slot_idx)

    def _add_table_column(self, col: catalog.Column, slot_idx: int, *, allow_unstored: bool = False) -> None:
        """Record an output column for which the value is produced via expr evaluation."""
        assert allow_unstored or col.is_stored, col
        self.table_columns[col] = slot_idx

    @property
    def media_output_col_info(self) -> list[ColumnSlotIdx]:
        """Return slot idxs for media output columns whose values are produced by expr evaluation"""
        return [
            ColumnSlotIdx(col, slot_idx)
            for col, slot_idx in self.table_columns.items()
            if col.col_type.is_media_type() and slot_idx is not None
        ]

    @property
    def num_materialized(self) -> int:
        return self.next_slot_idx

    def get_output_exprs(self) -> list[Expr]:
        """Returns exprs that were requested in the c'tor and require evaluation"""
        return list(self.output_exprs)

    def _next_slot_idx(self) -> int:
        result = self.next_slot_idx
        self.next_slot_idx += 1
        return result

    T = TypeVar('T', bound=Expr)

    def _record_unique_expr(self, expr: T, recursive: bool) -> T:
        """Records the expr if it's not a duplicate and assigns a slot idx to expr and its components"
        Returns:
            the unique expr
        """
        if expr in self.unique_exprs:
            # expr is a duplicate: we use the original instead
            return self.unique_exprs[expr]

        # expr value needs to be computed via Expr.eval()
        if recursive:
            for i, c in enumerate(expr.components):
                # make sure we only refer to components that have themselves been recorded
                expr.components[i] = self._record_unique_expr(c, True)
        assert expr.slot_idx is None, expr
        expr.slot_idx = self._next_slot_idx()
        self.unique_exprs.add(expr)
        return expr

    def _record_output_expr_id(self, e: Expr, output_expr_id: int) -> None:
        assert e.slot_idx is not None
        assert output_expr_id is not None
        if e.slot_idx in self.input_expr_slot_idxs:
            return
        self.output_expr_ids[e.slot_idx].add(output_expr_id)
        for d in e.dependencies():
            self._record_output_expr_id(d, output_expr_id)

    def _compute_dependencies(
        self, target_slot_idxs: list[int], excluded_slot_idxs: list[int], target_scope: ExprScope | None = None
    ) -> list[int]:
        """Compute exprs needed to materialize the given target slots, excluding 'excluded_slot_idxs'

        If target_scope != None, stops transitive dependency resolution when leaving target_scope (ie, includes
        immediate dependents that aren't in target_scope, but doesn't resolve those).
        """
        dependencies: list[set[int]] = [set() for _ in range(self.num_materialized)]  # indexed by slot_idx
        # doing this front-to-back ensures that we capture transitive dependencies
        max_target_slot_idx = max(target_slot_idxs)
        for expr in self.unique_exprs:
            if expr.slot_idx > max_target_slot_idx:
                # we're done
                break
            if expr.slot_idx in excluded_slot_idxs:
                continue
            if expr.slot_idx in self.input_expr_slot_idxs:
                # this is input and therefore doesn't depend on other exprs
                continue
            if target_scope is not None and expr.scope() != target_scope:
                # don't resolve dependencies outside of target_scope
                continue
            for d in expr.dependencies():
                assert d.slot_idx is not None, f'{expr!s}, {d!s}'
                if d.slot_idx in excluded_slot_idxs:
                    continue
                dependencies[expr.slot_idx].add(d.slot_idx)
                dependencies[expr.slot_idx].update(dependencies[d.slot_idx])
        # merge dependencies and convert to list
        return sorted(set().union(*[dependencies[i] for i in target_slot_idxs]))

    def set_slot_idxs(self, expr_list: Sequence[Expr], remove_duplicates: bool = True) -> None:
        """
        Recursively sets slot_idx in expr_list and its components

        remove_duplicates == True: removes duplicates in-place
        """
        for e in expr_list:
            self.__set_slot_idxs_aux(e)
        if remove_duplicates:
            # only allowed if `expr_list` is a mutable list
            assert isinstance(expr_list, list)
            deduped = list(ExprSet(expr_list))
            expr_list[:] = deduped

    def __set_slot_idxs_aux(self, e: Expr) -> None:
        """Recursively sets slot_idx in e and its components"""
        if e not in self.unique_exprs:
            return
        e.slot_idx = self.unique_exprs[e].slot_idx
        for c in e.components:
            self.__set_slot_idxs_aux(c)

    def get_dependencies(
        self, targets: Iterable[Expr], exclude: Iterable[Expr] | None = None, limit_scope: bool = True
    ) -> list[Expr]:
        """
        Return list of dependencies needed to evaluate the given target exprs (expressed as slot idxs).
        The exprs given in 'exclude' are excluded.
        If limit_scope == True, only returns dependencies in the same scope and immediate (ie, not transitive)
        dependencies from enclosing scopes.

        Returns:
            list of Exprs from unique_exprs (= with slot_idx set)
        """
        targets = list(targets)
        if exclude is None:
            exclude = []
        if len(targets) == 0:
            return []
        # make sure we only refer to recorded exprs
        targets = [self.unique_exprs[e] for e in targets]
        target_scope: ExprScope | None = None
        if limit_scope:
            # make sure all targets are from the same scope
            target_scopes = {e.scope() for e in targets}
            assert len(target_scopes) == 1
            target_scope = target_scopes.pop()
        exclude = [self.unique_exprs[e] for e in exclude]
        target_slot_idxs = [e.slot_idx for e in targets]
        excluded_slot_idxs = [e.slot_idx for e in exclude]
        all_dependencies = set(
            self._compute_dependencies(target_slot_idxs, excluded_slot_idxs, target_scope=target_scope)
        )
        all_dependencies.update(target_slot_idxs)
        result_ids = list(all_dependencies)
        result_ids.sort()
        return [self.unique_exprs[id] for id in result_ids]

    def create_eval_ctx(
        self, targets: Iterable[Expr], exclude: Iterable[Expr] | None = None, limit_scope: bool = True
    ) -> EvalCtx:
        """Return EvalCtx for targets"""
        targets = list(targets)
        if exclude is None:
            exclude = []
        if len(targets) == 0:
            return self.EvalCtx([], [], [], [])
        dependencies = self.get_dependencies(targets, exclude, limit_scope=limit_scope)
        targets = [self.unique_exprs[e] for e in targets]
        target_slot_idxs = [e.slot_idx for e in targets]
        ctx_slot_idxs = [e.slot_idx for e in dependencies]
        return self.EvalCtx(
            slot_idxs=ctx_slot_idxs,
            exprs=[self.unique_exprs[slot_idx] for slot_idx in ctx_slot_idxs],
            target_slot_idxs=target_slot_idxs,
            target_exprs=targets,
        )

    def set_exc(self, data_row: DataRow, slot_idx: int, exc: Exception) -> None:
        """Record an exception in data_row and propagate it to dependents"""
        data_row.set_exc(slot_idx, exc)
        for idx in self._exc_dependents[slot_idx]:
            data_row.set_exc(idx, exc)

    def eval(
        self,
        data_row: DataRow,
        ctx: EvalCtx,
        profile: ExecProfile | None = None,
        ignore_errors: bool = False,
        force_eval: ExprScope | None = None,
    ) -> None:
        """
        Populates the slots in data_row given in ctx.
        If an expr.eval() raises an exception, records the exception in the corresponding slot of data_row
        and omits any of that expr's dependents's eval().
        profile: if present, populated with execution time of each expr.eval() call; indexed by expr.slot_idx
        ignore_errors: if False, raises ExprEvalError if any expr.eval() raises an exception
        force_eval: forces exprs in the specified scope to be reevaluated, even if they already have a value
        """
        for expr in ctx.exprs:
            assert expr.slot_idx >= 0
            if expr.scope() != force_eval and (data_row.has_val[expr.slot_idx] or data_row.has_exc(expr.slot_idx)):
                continue
            try:
                start_time = time.perf_counter()
                expr.eval(data_row, self)
                if profile is not None:
                    profile.eval_time[expr.slot_idx] += time.perf_counter() - start_time
                    profile.eval_count[expr.slot_idx] += 1
            except Exception as exc:
                _, _, exc_tb = sys.exc_info()
                self.set_exc(data_row, expr.slot_idx, exc)
                if not ignore_errors:
                    input_vals = [data_row[d.slot_idx] for d in expr.dependencies()]
                    raise excs.ExprEvalError(
                        expr, f'expression {expr!s}', data_row.get_exc(expr.slot_idx), exc_tb, input_vals, 0
                    ) from exc

    def create_output_rows(self, *, table_rows: list[list[Any]], has_pk: bool) -> list[dict[str, Any]]:
        """
        Convert table rows to output rows (as returned by Table.insert(return_rows=True)).

        Output row format:
        - for a column value: <column name> -> column value
        - for an index value: <column name>:<index name> -> index value
        - for an error: <column name>:md -> {'errortype': ..., 'errormsg': ...}
        """
        if self.output_row_has_pk is None:
            self.output_row_has_pk = has_pk
        else:
            assert self.output_row_has_pk == has_pk, (self.output_row_has_pk, has_pk)

        return self._convert_table_rows(table_rows, has_pk)

    def _convert_table_rows(self, table_rows: list[list[Any]], has_pk: bool) -> list[dict[str, Any]]:
        """Convert table rows to output rows."""
        if self.table_row_output_vals is None:
            assert self.table_row_output_error_vals is None
            self.table_row_output_vals = []
            self.table_row_output_error_vals = []
            self.output_row_has_pk = has_pk
            tbl_row_idx = len(self.tbl.store_tbl.pk_columns()) if has_pk else 0
            # idx value column id -> (indexed column name, index name)
            idx_map = {
                info.val_col.id: (info.col.name, name)
                for name, info in self.tbl.idxs_by_name.items()
                if info.val_col is not None
            }
            # idx undo column ids
            undo_col_ids = {c.id for c in self.tbl.idx_undo_cols}

            for col in self.table_columns:
                if col.id in undo_col_ids:
                    # skip undo cols
                    tbl_row_idx += 1
                    if col.stores_cellmd:
                        tbl_row_idx += 1
                    continue

                if col.id in idx_map:
                    # index value columns have no names; key their output values by '<indexed col>:<index name>'.
                    indexed_col_name, idx_name = idx_map[col.id]
                    display_name = f'{indexed_col_name}:{idx_name}'
                else:
                    display_name = col.name
                self.table_row_output_vals.append((tbl_row_idx, display_name))
                tbl_row_idx += 1

                if col.stores_cellmd:
                    self.table_row_output_error_vals.append((tbl_row_idx, f'{display_name}:md'))
                    tbl_row_idx += 1

        # bind to locals to avoid attribute lookups in the loop
        output_row_vals = self.table_row_output_vals
        output_row_error_vals = self.table_row_output_error_vals
        # we need to convert sql.sql.null() values for jsonb columns back to Nones
        null_type = sql.sql.elements.Null

        output_rows: list[dict[str, Any]] = []
        for table_row in table_rows:
            row: dict[str, Any] = {}
            for idx, key in output_row_vals:
                v = table_row[idx]
                row[key] = None if type(v) is null_type else v
            for idx, key in output_row_error_vals:
                cell = table_row[idx]
                if isinstance(cell, dict) and 'errortype' in cell:
                    row[key] = {'errortype': cell['errortype'], 'errormsg': cell['errormsg']}
            output_rows.append(row)
        return output_rows

    def create_row_batch(
        self, data_rows: list[DataRow], output_cols: Collection[catalog.Column] | None = None
    ) -> RowBatch:
        """Convert DataRows to a RowBatch.

        Batch columns are the named table columns (restricted to output_cols if given; the restriction is
        fixed on the first call); index values and per-cell error info go into each Row's
        index_values/errors instead of the column namespace.
        """
        from pixeltable.exprs.column_property_ref import ColumnPropertyRef

        if self.row_batch_output_map is None:
            assert self.row_batch_col_types is None
            self.row_batch_output_map = []
            self.row_batch_col_types = {}
            tbls = {col.get_tbl().id: col.get_tbl() for col in self.table_columns}
            idx_names = {
                info.val_col.qid: name
                for tbl in tbls.values()
                for name, info in tbl.idxs_by_name.items()
                if info.val_col is not None
            }
            undo_col_qids = {c.qid for tbl in tbls.values() for c in tbl.idx_undo_cols}
            for col, slot_idx in self.table_columns.items():
                if col.qid in undo_col_qids:
                    # skip undo cols
                    continue
                idx_name = idx_names.get(col.qid)
                if idx_name is not None:
                    # index value columns have no names; key their output values by index name (unique within the table)
                    self.row_batch_output_map.append(OutputMapEntry(col, slot_idx, idx_name, True))
                elif output_cols is None or col in output_cols:
                    self.row_batch_col_types[col.name] = col.col_type
                    self.row_batch_output_map.append(OutputMapEntry(col, slot_idx, col.name, False))

        # bind to locals to avoid attribute lookups in the loop
        output_map = self.row_batch_output_map
        # we need to convert sql.sql.null() values for jsonb columns back to Nones
        null_type = sql.sql.elements.Null

        data: list[tuple[Any, ...]] = []
        errors: list[dict[str, CellError]] = []
        index_values: list[dict[str, Any]] = []
        for data_row in data_rows:
            row_vals: list[Any] = []
            row_errors: dict[str, CellError] = {}
            row_index_values: dict[str, Any] = {}
            for col, slot_idx, display_name, is_index_val in output_map:
                if slot_idx is not None and data_row.has_exc(slot_idx):
                    exc = data_row.get_exc(slot_idx)
                    assert exc is not None
                    val = None
                    row_errors[display_name] = ColumnPropertyRef.create_cellmd_exc(exc)
                elif col.id in data_row.cell_vals:
                    val = data_row.cell_vals[col.id]
                elif col.col_type.is_array_type():
                    # arrays are returned as ndarrays, not in their stored byte form
                    assert slot_idx is not None
                    val = data_row.vals[slot_idx]
                else:
                    assert slot_idx is not None
                    val = data_row.get_stored_val(slot_idx, col.sa_col_type)
                if type(val) is null_type:
                    val = None
                if is_index_val:
                    row_index_values[display_name] = val
                else:
                    row_vals.append(val)
            data.append(tuple(row_vals))
            errors.append(row_errors)
            index_values.append(row_index_values)

        return RowBatch(data, self.row_batch_col_types, errors=errors, index_values=index_values)

    def create_store_table_row(
        self, data_row: DataRow, cols_with_excs: set[int] | None, pk: tuple[int | UUID, ...] | None
    ) -> tuple[list[Any], int]:
        """Create a store table row from the slots that have an output column assigned

        Raises if an input column gets an exception, which it can't record, or a NULL that its type doesn't allow. The
        store would accept both. Computed, index and iterator columns aren't checked.
        """
        from pixeltable.exprs.column_property_ref import ColumnPropertyRef

        if self._checked_input_cols is None:
            self._checked_input_cols = {
                col
                for col, slot_idx in self.table_columns.items()
                if slot_idx is not None and not col.is_computed and not col.is_system_col and not col.is_iterator_col
            }
        num_excs = 0
        table_row: list[Any] = list(pk) if pk is not None else []
        # Nulls in JSONB columns need to be stored as sql.sql.null(), otherwise it stores a json 'null'
        for col, slot_idx in self.table_columns.items():
            # a slot exception takes precedence over a materialized value (they can get generated out-of-order)
            if slot_idx is not None and data_row.has_exc(slot_idx):
                exc = data_row.get_exc(slot_idx)
                if not col.stores_cellmd and col in self._checked_input_cols:
                    self._raise_input_col_exc(col, slot_idx, exc)
                num_excs += 1
                if cols_with_excs is not None:
                    cols_with_excs.add(col.id)
                table_row.append(sql.sql.null() if col.col_type.is_json_type() else None)
                if col.stores_cellmd:
                    # exceptions get stored in the errortype/-msg properties of the cellmd column
                    table_row.append(ColumnPropertyRef.create_cellmd_exc(exc))
            elif col.id in data_row.cell_vals:
                if (
                    not col.col_type.nullable
                    and col in self._checked_input_cols
                    and _is_null(data_row.cell_vals[col.id])
                    and data_row.cell_md.get(col.id) is None
                ):
                    self._raise_input_col_null(col)
                table_row.append(data_row.cell_vals[col.id])
                if col.stores_cellmd:
                    if data_row.cell_md[col.id] is None:
                        table_row.append(sql.sql.null())
                    else:
                        # we want to minimize the size of the stored dict and use dict_factory to remove Nones
                        md = dataclasses.asdict(data_row.cell_md[col.id], dict_factory=non_none_dict_factory)
                        assert len(md) > 0
                        table_row.append(md)
            else:
                val = data_row.get_stored_val(slot_idx, col.sa_col_type)
                if _is_null(val) and not col.col_type.nullable and col in self._checked_input_cols:
                    self._raise_input_col_null(col)
                table_row.append(val)
                if col.stores_cellmd:
                    table_row.append(sql.sql.null())  # placeholder for cellmd column

        return table_row, num_excs

    def _raise_input_col_exc(self, col: catalog.Column, slot_idx: int, exc: Exception) -> NoReturn:
        expr = self.unique_exprs[slot_idx]
        msg = exc.message if isinstance(exc, excs.Error) else str(exc)
        exc_type = exc.errortype if isinstance(exc, StoredError) else type(exc).__name__
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'Error in column {col.name!r}: {expr!s} raised {exc_type}: {msg}\n'
            'An input column cannot record an error. Filter out the rows for which the expression fails, as with '
            '`where()`.',
            guide=exc.guide if isinstance(exc, excs.Error) else None,
        ) from exc

    def _raise_input_col_null(self, col: catalog.Column) -> NoReturn:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'Error in column {col.name}: expected non-None value. {NULLABLE_HINT}',
            guide='tables',
        )

    def store_column_names(self) -> list[str]:
        """
        Returns the list of store column names corresponding to the table_columns of this RowBuilder.
        The second tuple element of the return value is a dictionary containing all media columns in the
        table; it's the mapping {list_index: column}.
        """
        assert self.tbl is not None, self.table_columns
        store_col_names: list[str] = [pk_col.name for pk_col in self.tbl.store_tbl.pk_columns()]

        for col in self.table_columns:
            store_col_names.append(col.store_name())
            if col.stores_cellmd:
                store_col_names.append(col.cellmd_store_name())

        return store_col_names

    def make_row(self) -> exprs.DataRow:
        """Creates a new DataRow with the current row_builder's configuration."""
        return exprs.DataRow(
            size=self.num_materialized,
            img_slot_idxs=self.img_slot_idxs,
            media_slot_idxs=self.media_slot_idxs,
            array_slot_idxs=self.array_slot_idxs,
            json_slot_idxs=self.json_slot_idxs,
        )


def _is_null(val: Any) -> bool:
    """True if val is a NULL as the store receives it: None, or sql.null() for a JSON column"""
    return val is None or isinstance(val, sql.sql.elements.Null)
