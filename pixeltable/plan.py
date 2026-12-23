from __future__ import annotations

import copy
from textwrap import dedent
from typing import TYPE_CHECKING, Any, Iterable, Literal, NamedTuple, Sequence, cast
from uuid import UUID

import sqlalchemy as sql

import pixeltable as pxt
from pixeltable import catalog, exceptions as excs, exec, exprs
from pixeltable.catalog import Column, TableVersionHandle
from pixeltable.exec.sql_node import OrderByClause, OrderByItem, combine_order_by_clauses, print_order_by_clause
from pixeltable.func.iterator import GeneratingFunctionCall
from pixeltable.query_clauses import FromClause, SampleClause

if TYPE_CHECKING:
    from pixeltable.io.data_sources import SqlDataSource


def _ordering_str(ordering: OrderByClause) -> str:
    """Return ordering as its expressions, such as 'region, amount descending'."""
    return ', '.join(f'{item.expr!s}{" descending" if item.asc is False else ""}' for item in ordering)


def _is_std_agg_fn_call(e: exprs.Expr) -> bool:
    return isinstance(e, exprs.FunctionCall) and e.is_std_agg_fn_call


def _get_combined_ordering(
    o1: list[tuple[exprs.Expr, bool]], o2: list[tuple[exprs.Expr, bool]]
) -> list[tuple[exprs.Expr, bool]]:
    """Returns an ordering that's compatible with both o1 and o2, or an empty list if no such ordering exists"""
    result: list[tuple[exprs.Expr, bool]] = []
    for (e1, asc1), (e2, asc2) in zip(o1, o2):
        if e1._expr_id != e2._expr_id:
            return []
        if asc1 is not None and asc2 is not None and asc1 != asc2:
            return []
        asc = asc1 if asc1 is not None else asc2
        result.append((e1, asc))

    prefix_len = min(len(o1), len(o2))
    if len(o1) > prefix_len:
        result.extend(o1[prefix_len:])
    elif len(o2) > prefix_len:
        result.extend(o2[prefix_len:])
    return result


class UpdatePlan(NamedTuple):
    """A plan that produces the new values of the existing rows."""

    root: exec.ExecNode
    # For batch updates: the node of the root's tree that records which rows of the batch it matched.
    # None for other updates
    row_update_node: exec.RowUpdateNode | None
    # Data-versioned tables only: the rows to soft-delete before inserting their new versions
    # None for operational tables
    soft_delete_where_clause: sql.ColumnElement[bool] | None

    # The columns changed by the write operation, directly or transitively: the columns named in the update (assigned,
    # or recomputed on request), and every column of the table and its views that transitively depends on them through
    # a value expression or iterator arguments. Includes unstored columns and iterator columns.
    updated_cols: list[Column]

    # The stored, user-visible columns in updated_cols that the update doesn't assign.
    recomputed_cols: list[Column]

    # columns for which the plan produces new values
    set_cols: list[Column]


class Analyzer:
    """
    Performs semantic analysis of a query and stores the analysis state.
    """

    from_clause: FromClause
    all_exprs: list[exprs.Expr]  # union of all exprs, aside from sql_where_clause
    select_list: list[exprs.Expr]
    group_by_clause: list[exprs.Expr] | None  # None for non-aggregate queries; [] for agg query w/o grouping
    grouping_exprs: list[exprs.Expr]  # [] for non-aggregate queries or agg query w/o grouping
    order_by_clause: OrderByClause
    stratify_exprs: list[exprs.Expr]  # [] if no stratiifcation is required
    sample_clause: SampleClause | None  # None if no sampling clause is present

    sql_elements: exprs.SqlElementCache

    # Where clause of the Select stmt of the SQL scan
    sql_where_clause: exprs.Expr | None

    # filter predicate applied to output rows of the SQL scan
    filter: exprs.Expr | None

    agg_fn_calls: list[exprs.FunctionCall]  # grouping aggregation (ie, not window functions)
    window_fn_calls: list[exprs.FunctionCall]  # window functions with order_by; without order_by they run in SQL
    agg_order_by: list[exprs.Expr]

    def __init__(
        self,
        from_clause: FromClause,
        select_list: Sequence[exprs.Expr],
        where_clause: exprs.Expr | None = None,
        group_by_clause: list[exprs.Expr] | None = None,
        order_by_clause: list[tuple[exprs.Expr, bool]] | None = None,
        sample_clause: SampleClause | None = None,
    ):
        if order_by_clause is None:
            order_by_clause = []
        self.from_clause = from_clause
        self.sql_elements = exprs.SqlElementCache()

        # remove references to unstored computed cols
        self.select_list = [e.resolve_computed_cols() for e in select_list]
        if where_clause is not None:
            where_clause = where_clause.resolve_computed_cols()
        self.group_by_clause = (
            [e.resolve_computed_cols() for e in group_by_clause] if group_by_clause is not None else None
        )
        self.sample_clause = sample_clause
        if self.sample_clause is not None and self.sample_clause.is_stratified:
            self.stratify_exprs = [e.resolve_computed_cols() for e in sample_clause.stratify_exprs]
        else:
            self.stratify_exprs = []

        self.order_by_clause = []
        for orig_expr, asc in order_by_clause:
            e = orig_expr.resolve_computed_cols()
            # fix up ordering by on-read validated media cols: we order by the unvalidated stored value
            if isinstance(e, exprs.ColumnRef) and e.perform_validation:
                e = e.components[0]
            self._validate_order_by_expr(e, orig_expr)
            self.order_by_clause.append(OrderByItem(e, asc))

        self.sql_where_clause = None
        self.filter = None
        if where_clause is not None:
            where_clause_conjuncts, self.filter = where_clause.split_conjuncts(self.sql_elements.contains)
            self.sql_where_clause = exprs.CompoundPredicate.make_conjunction(where_clause_conjuncts)

        # all exprs that are evaluated in Python; not executable
        self.all_exprs = self.select_list.copy()
        for join_clause in from_clause.join_clauses:
            if join_clause.join_predicate is not None:
                self.all_exprs.append(join_clause.join_predicate)
        if self.group_by_clause is not None:
            self.all_exprs.extend(self.group_by_clause)
        self.all_exprs.extend(self.stratify_exprs)
        self.all_exprs.extend(e for e, _ in self.order_by_clause)
        if self.filter is not None:
            if sample_clause is not None:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Filter {self.filter!s} not expressible in SQL'
                )
            self.all_exprs.append(self.filter)

        self.agg_order_by = []
        self.agg_fn_calls = []
        self.window_fn_calls = []
        self._analyze_agg()
        self._analyze_window_fns(where_clause)
        self.grouping_exprs = self.group_by_clause if self.group_by_clause is not None else []

    def _analyze_agg(self) -> None:
        """Check semantic correctness of aggregation and fill in agg-specific fields of Analyzer"""
        candidates = self.select_list
        agg_fn_calls = exprs.ExprSet(
            exprs.Expr.list_subexprs(
                candidates, expr_class=exprs.FunctionCall, filter=lambda e: bool(e.is_std_agg_fn_call)
            )
        )
        self.agg_fn_calls = list(agg_fn_calls)
        if len(self.agg_fn_calls) == 0:
            # distinct() is group_by() over the select list and has no aggregate calls. The grouping
            # keys still have to be expressible in SQL; otherwise rows are not ordered and every input
            # row is emitted.
            self._validate_grouping_exprs()
            return
        # if we're doing grouping aggregation and don't have an explicit Group By clause, we're creating a single group
        if self.group_by_clause is None:
            self.group_by_clause = []

        # check that select list only contains aggregate output
        grouping_expr_ids = {e._expr_id for e in self.group_by_clause}
        is_agg_output = [self._determine_agg_status(e, grouping_expr_ids)[0] for e in self.select_list]
        if is_agg_output.count(False) > 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                'Invalid non-aggregate expression in aggregate query: '
                f'{self.select_list[is_agg_output.index(False)]!s}. Add it to group_by(), or pass it to an '
                'aggregate function, such as `pxtf.max()`.',
            )

        # check that Where clause and filter doesn't contain aggregates
        where_agg_hint = (
            'where() filters rows before aggregation; to filter groups by an aggregate, filter the collected rows of '
            'the group_by() query.'
        )
        if self.sql_where_clause is not None and any(
            _is_std_agg_fn_call(e) for e in self.sql_where_clause.subexprs(expr_class=exprs.FunctionCall)
        ):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                f'where() cannot contain aggregate functions: {self.sql_where_clause!s}. {where_agg_hint}',
            )
        if self.filter is not None and any(
            _is_std_agg_fn_call(e) for e in self.filter.subexprs(expr_class=exprs.FunctionCall)
        ):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                f'where() cannot contain aggregate functions: {self.filter!s}. {where_agg_hint}',
            )

        # sort-based aggregation relies on the SQL scan returning rows in group order
        self._validate_grouping_exprs()

    def _analyze_window_fns(self, where_clause: exprs.Expr | None) -> None:
        """Check where window functions may appear and fill in window_fn_calls.

        A window function without order_by computes its value over the entire partition in SQL, so it is only valid
        in a query whose rows SQL selects on its own: no aggregation, no sampling and no filter evaluated in Python.
        """

        def is_window_fn_call(e: exprs.Expr) -> bool:
            return isinstance(e, exprs.FunctionCall) and e.is_window_fn_call

        if where_clause is not None and where_clause.contains_(filter=is_window_fn_call):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_EXPRESSION,
                f'where() cannot contain window functions: {where_clause!s}. A window function is computed over the '
                'rows that pass where(); select the window function and filter the collected rows instead.',
                guide='queries',
            )

        for join_clause in self.from_clause.join_clauses:
            if join_clause.join_predicate is not None and join_clause.join_predicate.contains_(
                filter=is_window_fn_call
            ):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_EXPRESSION,
                    f'join() `on=` cannot contain window functions: {join_clause.join_predicate!s}. '
                    'Select the window function in the joined query and filter the collected rows.',
                    guide='queries',
                )

        self.window_fn_calls = list(
            exprs.ExprSet(
                exprs.Expr.list_subexprs(
                    self.select_list,
                    expr_class=exprs.FunctionCall,
                    filter=lambda e: bool(e.is_window_fn_call and not e.is_partition_window_fn_call),
                )
            )
        )

        partition_fn_calls = list(
            exprs.ExprSet(
                exprs.Expr.list_subexprs(
                    self.all_exprs, expr_class=exprs.FunctionCall, filter=lambda e: bool(e.is_partition_window_fn_call)
                )
            )
        )
        if len(partition_fn_calls) == 0:
            return

        first_call = partition_fn_calls[0]
        if self.group_by_clause is not None:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Window functions without order_by are not supported in group_by() or aggregate queries: '
                f'{first_call!s}. Compute the window function in a separate query.',
                guide='queries',
            )

        if self.sample_clause is not None:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Window functions without order_by are not supported with sample(): {first_call!s}. '
                'Compute the window function in a query without sample().',
                guide='queries',
            )

        for fn_call in partition_fn_calls:
            if not self.sql_elements.contains(fn_call):
                if self.sql_elements.contains_all(fn_call.components):
                    arg_types = ', '.join(f'`{fn_call.components[i].col_type}`' for i in fn_call.arg_idxs)
                    reason = f'{fn_call.fn.display_name}() has no SQL translation for arguments of type {arg_types}.'
                else:
                    reason = f'No SQL translation: {", ".join(self._no_sql_subexprs(fn_call))}.'

                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Window function without order_by needs to be expressible in SQL: {fn_call!s}. {reason} '
                    'Only the built-in functions sum(), count(), min() and max() are supported, with arguments and '
                    'group_by that contain no UDF calls or other window functions. Run a group_by() query instead '
                    'and look up its rows by key.',
                    guide='queries',
                )

        if self.filter is not None:
            if all(tbl.is_mutable() for tbl in self.from_clause.tbls):
                next_step = 'Add the condition as a stored computed column and use that column in where().'
            else:
                next_step = 'Select the window function without this condition and filter the collected rows.'

            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Window functions without order_by are not supported with this where() condition: {first_call!s}. '
                f'No SQL translation in where(): {", ".join(self._no_sql_subexprs(self.filter))}. {next_step}',
                guide='queries',
            )

    def _validate_grouping_exprs(self) -> None:
        """Reject grouping keys that the SQL scan cannot order by.

        Aggregation, including ``distinct()`` (which is ``group_by()`` over the select list), emits one
        row each time the grouping key changes. A key that is not expressible in SQL is never ordered, so
        the same value is returned once per input row.
        """
        if not self.group_by_clause:
            return
        for e in self.group_by_clause:
            if not self.sql_elements.contains(e):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_EXPRESSION,
                    f'Invalid grouping expression, needs to be expressible in SQL: {e!s}. '
                    f'No SQL translation: {", ".join(self._no_sql_subexprs(e))}. '
                    'Store the value in a computed column of a scalar type (cast with .astype() if needed) '
                    'and use that column with distinct() or group_by().',
                )
            if e.contains_(cls=exprs.FunctionCall, filter=lambda fn_call: bool(fn_call.is_agg_fn_call)):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_EXPRESSION, f'Grouping expression contains aggregate function: {e!s}'
                )

    def _validate_order_by_expr(self, e: exprs.Expr, orig_expr: exprs.Expr) -> None:
        """Raise if e, an order_by() expr after substitutions, has no SQL translation.

        orig_expr is the expr passed to order_by() and needed for the error message.
        """
        # SimilarityExpr is turned into SQL by as_order_by_clause()
        if isinstance(e, exprs.SimilarityExpr) or self.sql_elements.contains(e):
            return
        if e.contains_(cls=exprs.FunctionCall, filter=lambda fn_call: bool(fn_call.is_agg_fn_call)):
            # an aggregate cannot be a computed column
            workaround = 'As a workaround, you can sort the collected rows.'
        else:
            workaround = (
                'As a workaround, you can add the value as a stored computed column of a scalar type '
                '(cast with .astype() if needed) and use that column with order_by().'
            )
        raise excs.RequestError(
            excs.ErrorCode.INVALID_EXPRESSION,
            f'Invalid order_by() expression, needs to be expressible in SQL: {orig_expr!s}. '
            f'No SQL translation: {", ".join(self._no_sql_subexprs(e))}. {workaround}',
        )

    def _no_sql_subexprs(self, e: exprs.Expr) -> list[str]:
        """Return the printed form of the smallest subexprs of e without a SQL translation."""
        # a dict removes duplicate printed forms and keeps their order
        return list(
            dict.fromkeys(
                str(s)
                for s in e.subexprs()
                if not self.sql_elements.contains(s) and self.sql_elements.contains_all(s.components)
            )
        )

    def _determine_agg_status(self, e: exprs.Expr, grouping_expr_ids: set[int]) -> tuple[bool, bool]:
        """Determine whether expr is the input to or output of an aggregate function.
        Returns:
            (<is output>, <is input>)
        """
        if e._expr_id in grouping_expr_ids:
            return True, True
        elif _is_std_agg_fn_call(e):
            for c in e.components:
                _, is_input = self._determine_agg_status(c, grouping_expr_ids)
                if not is_input:
                    raise excs.RequestError(excs.ErrorCode.INVALID_EXPRESSION, f'Invalid nested aggregates: {e!s}')
            return True, False
        elif isinstance(e, (exprs.ColumnRef, exprs.RowidRef)):
            # we already know that this isn't a grouping expr
            return False, True
        elif len(e.components) == 0:
            # e does not reference a table column
            return True, True
        else:
            # an expression such as <grouping expr 1> + <grouping expr 2> can both be the output and input of agg
            statuses: list[tuple[bool, bool]] = [self._determine_agg_status(c, grouping_expr_ids) for c in e.components]
            is_output = all(out for out, _ in statuses)
            is_input = all(inp for _, inp in statuses)
            if not is_output and not is_input:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_EXPRESSION, f'Invalid expression, mixes aggregate with non-aggregate: {e!s}'
                )
            return is_output, is_input

    def finalize(self, row_builder: exprs.RowBuilder) -> None:
        """Make all exprs executable
        TODO: add EvalCtx for each expr list?
        """
        # maintain original composition of select list
        row_builder.set_slot_idxs(self.select_list, remove_duplicates=False)
        if self.group_by_clause is not None:
            row_builder.set_slot_idxs(self.group_by_clause)
        order_by_exprs = [e for e, _ in self.order_by_clause]
        row_builder.set_slot_idxs(order_by_exprs)
        row_builder.set_slot_idxs(self.all_exprs)
        if self.filter is not None:
            row_builder.set_slot_idxs([self.filter])
        row_builder.set_slot_idxs(self.agg_fn_calls)
        row_builder.set_slot_idxs(self.agg_order_by)

    def get_window_fn_orderings(self) -> list[tuple[str, OrderByClause]]:
        """Return each window function call, as a string, with its required ordering."""
        orderings: list[tuple[str, OrderByClause]] = []
        for fn_call in self.window_fn_calls:
            # window functions require ordering by the group_by/order_by clauses
            group_by_exprs, order_by_exprs = fn_call.get_window_sort_exprs()
            orderings.append(
                (
                    str(fn_call),
                    [OrderByItem(e, None) for e in group_by_exprs] + [OrderByItem(e, True) for e in order_by_exprs],
                )
            )
        return orderings

    def get_window_fn_ob_clause(self) -> OrderByClause | None:
        return combine_order_by_clauses(ordering for _, ordering in self.get_window_fn_orderings())

    def has_agg(self) -> bool:
        """True if there is any kind of aggregation in the query"""
        return self.group_by_clause is not None or len(self.agg_fn_calls) > 0 or len(self.window_fn_calls) > 0


class Planner:
    _ROW_BATCH_SIZE = 1024

    @classmethod
    def create_insert_plan(
        cls,
        tbl: catalog.TableVersion,
        source: Iterable[dict[str, Any]] | SqlDataSource,
        ignore_errors: bool,
        skip_existing_keys: bool = False,
    ) -> exec.ExecNode:
        """Creates a plan for TableVersion.insert() from either a stream of row dicts or a SqlDataSource.

        With skip_existing_keys, the plan drops each row whose primary key is already in tbl, before computing its
        computed columns.
        """
        assert not tbl.is_view
        output_cols = cls._compute_output_cols(tbl, for_insert=True)
        assert len(output_cols) > 0
        cls.__check_valid_columns(tbl, output_cols, 'inserted into')

        row_builder = exprs.RowBuilder([], output_cols, [], tbl)
        plan = cls._create_input_plan(tbl, source, row_builder, skip_existing_keys=skip_existing_keys)
        computed_exprs = row_builder.output_exprs - row_builder.input_exprs
        return cls._add_target_stage(plan, tbl, list(computed_exprs), plan.output_exprs, ignore_errors)

    @classmethod
    def _add_target_stage(
        cls,
        plan: exec.ExecNode,
        tbl: catalog.TableVersion,
        eval_exprs: list[exprs.Expr],
        input_exprs: Iterable[exprs.Expr],
        ignore_errors: bool,
        by_ref_cols: Iterable[Column] = (),
    ) -> exec.ExecNode:
        """Add the nodes that complete the new rows of tbl on top of plan, which materializes input_exprs.

        The nodes evaluate eval_exprs, materialize the cells and save the media files. A column in by_ref_cols gets
        no save step: its rows reference the files of their source.
        """
        if len(eval_exprs) > 0:
            plan = exec.ExprEvalNode(plan.row_builder, eval_exprs, input_exprs, input=plan, maintain_input_order=False)
        stored_cols = [c for c in tbl.cols_by_id.values() if c.is_stored]
        if any(c.col_type.needs_cell_materialization() for c in stored_cols):
            plan = exec.CellMaterializationNode(plan)
        plan.set_ctx(exec.ExecContext(plan.row_builder, batch_size=cls._ROW_BATCH_SIZE, ignore_errors=ignore_errors))
        return cls._add_save_node(plan, by_ref_cols)

    @classmethod
    def _compute_output_cols(cls, tbl: catalog.TableVersion, for_insert: bool) -> list[Column]:
        """Returns the columns of tbl to materialize when computing new rows for it.

        If for_insert == True, only stored columns, incl. index value columns.
        If for_insert == False, all columns except index value columns and undo columns.
        """
        if for_insert:
            return [c for c in tbl.cols_by_id.values() if c.is_stored]
        # for compute(), skip index val/undo cols
        skipped_col_ids = {c.id for idx_info in tbl.idxs.values() for c in idx_info.columns}
        return [c for c in tbl.cols_by_id.values() if c.id not in skipped_col_ids]

    @classmethod
    def _create_input_plan(
        cls,
        tbl: catalog.TableVersion,
        source: Iterable[dict[str, Any]] | SqlDataSource,
        row_builder: exprs.RowBuilder,
        set_pk: bool = False,
        skip_existing_keys: bool = False,
    ) -> exec.ExecNode:
        """
        Create the input stage shared by insert/compute plans from 'source' (a stream of row dicts or a
        SqlDataSource, containing values for the mutable columns of 'tbl'), plus a prefetch node for media
        inputs.
        """
        from pixeltable.io.data_sources import SqlDataSource

        plan: exec.ExecNode
        if isinstance(source, SqlDataSource):
            plan = exec.SqlDataNode(tbl.handle, source, row_builder)
        else:
            plan = exec.RowDataNode(tbl.handle, source, row_builder, set_pk=set_pk)

        if skip_existing_keys:
            # ahead of the prefetch node: a skipped row's media isn't fetched
            plan = exec.AntiJoinNode(tbl.handle, row_builder, plan)
        plan = cls._add_prefetch_node(tbl.id, row_builder.input_exprs, input_node=plan)
        return plan

    @classmethod
    def columns_to_compute(
        cls, path: catalog.TablePath, outputs: Iterable[catalog.ColumnVersionMd] | None
    ) -> list[catalog.ColumnVersionMd]:
        """Return the columns a compute of `outputs` has to materialize.

        These are the outputs themselves, every column their value expressions read, transitively, and the columns
        read by the filter and iterator arguments of every view in `path`. `outputs` defaults to all columns
        visible in `path`.
        """
        expr_dicts: list[dict[str, Any]] = []
        # Walk the path from the view down to the base table and collect each view's filter and iterator arguments.
        cur_path: catalog.TablePath | None = path
        while cur_path is not None:
            view_md = cur_path.view_md()
            if view_md is not None:
                if view_md.predicate is not None:
                    expr_dicts.append(view_md.predicate)
                if view_md.iterator_call is not None:
                    expr_dicts.extend(view_md.iterator_call['args'])
                    expr_dicts.extend(view_md.iterator_call['kwargs'].values())
            cur_path = cur_path.base
        refd_qcolids = sorted(
            {qcolid for d in expr_dicts for qcolid in exprs.Expr.get_refd_column_ids(d)},
            key=lambda qcolid: (qcolid.tbl_id, qcolid.col_id),
        )

        pending = list(path.column_md() if outputs is None else outputs)
        pending.extend(path.get_column_md(qcolid) for qcolid in refd_qcolids)
        result: dict[catalog.QColumnId, catalog.ColumnVersionMd] = {}
        while len(pending) > 0:
            col_md = pending.pop(0)
            if col_md.qcolid in result:
                continue
            result[col_md.qcolid] = col_md
            if col_md.schema_col.value_expr is not None:
                value_qcolids = sorted(
                    exprs.Expr.get_refd_column_ids(col_md.schema_col.value_expr),
                    key=lambda qcolid: (qcolid.tbl_id, qcolid.col_id),
                )
                pending.extend(path.get_column_md(qcolid) for qcolid in value_qcolids)
        return list(result.values())

    @classmethod
    def required_input_columns(
        cls, path: catalog.TablePath, outputs: Iterable[catalog.ColumnVersionMd] | None
    ) -> list[catalog.ColumnVersionMd]:
        """Return the root table's stored, non-nullable columns that computing `outputs` reads.

        These are the columns an input row must supply; `outputs` defaults to all columns visible in `path`.
        """
        root_id = path.root.tbl_id
        return [
            col_md
            for col_md in cls.columns_to_compute(path, outputs)
            if col_md.qcolid.tbl_id == root_id and not col_md.is_computed and not col_md.col_type.nullable
        ]

    @classmethod
    def check_required_input_columns(
        cls, path: catalog.TablePath, rows: Iterable[dict[str, Any]], outputs: Iterable[catalog.ColumnVersionMd] | None
    ) -> None:
        """Raise an error if a row lacks a value for one of the `required_input_columns()`."""
        required_col_names = [md.name for md in cls.required_input_columns(path, outputs)]
        for row in rows:
            missing_col_names = [name for name in required_col_names if name not in row]
            if len(missing_col_names) > 0:
                raise excs.RequestError(
                    excs.ErrorCode.MISSING_REQUIRED,
                    f'Missing required column(s) ({", ".join(missing_col_names)}) in row {row}',
                )

    @classmethod
    def create_compute_plan(
        cls,
        path: catalog.TableVersionPath,
        rows: list[dict[str, Any]],
        ignore_errors: bool,
        outputs: list[catalog.ColumnVersionMd] | None,
    ) -> exec.ExecNode:
        """Creates a plan for LocalTable.compute(): propagation of input rows along the entire view chain.

        The plan materializes 'outputs' (all columns if None) and the columns they read. Values in 'rows' for any
        other column are ignored.

        Plan shape:
        - the input rows are handled identically to insert:
            - RowDataNode
            - PrefetchNode
        - each table in 'path' adds its incremental nodes:
            - ExprEvalNode + FilterNode for view predicate enforcement
            - ComponentIterationNode for component views
            - ExprEvalNode to materialize computed columns, if any
        """
        tvs = list(reversed(path.get_tbl_versions()))  # base first
        base_tv = tvs[0].get()
        assert base_tv.is_insertable

        cls.check_required_input_columns(path, rows, outputs)

        # columns to materialize, base to target; each level's columns are computed at that level's stage
        compute_qids = {md.qcolid for md in cls.columns_to_compute(path, outputs)}
        per_tbl_output_cols: list[list[Column]] = []
        for tvh in tvs:
            tv = tvh.get()
            cols = [c for c in cls._compute_output_cols(tv, for_insert=False) if c.qid in compute_qids]
            cls.__check_valid_columns(tv, cols, 'computed for')
            cls.__check_valid_iterator(tv, tv.iterator_call, 'computed for')
            per_tbl_output_cols.append(cols)
        all_cols = [col for cols in per_tbl_output_cols for col in cols]

        # view predicates and iterator args aren't column values; they need to be recorded explicitly
        extra_exprs: list[exprs.Expr] = []
        for tvh in tvs[1:]:
            tv = tvh.get()
            if tv.predicate is not None:
                extra_exprs.append(tv.predicate)
            if tv.is_component_view:
                extra_exprs.append(tv.iterator_args_expr())
        row_builder = exprs.RowBuilder(extra_exprs, all_cols, [], path.tbl_version.get(), allow_unstored=True)

        resolve_cols = set(all_cols)

        def recorded(e: exprs.Expr) -> exprs.Expr:
            """Return the RowBuilder's recorded form of e."""
            result = row_builder.unique_exprs[e.copy().resolve_computed_cols(resolve_cols=resolve_cols)]
            assert result is not None
            return result

        # RowDataNode requires a slot for every value it is given, so drop values for columns the plan doesn't read
        input_col_names = {e.col_md.name for e in row_builder.input_exprs if isinstance(e, exprs.ColumnRef)}
        rows = [{name: val for name, val in row.items() if name in input_col_names} for row in rows]
        plan = cls._create_input_plan(base_tv, rows, row_builder, set_pk=True)
        # the plan preserves input row order (all ExprEvalNodes maintain input order), so output rows map
        # positionally to input rows; avail: exprs whose slots are materialized so far
        materialized = exprs.ExprSet(row_builder.input_exprs)
        for tvh, output_cols in zip(tvs, per_tbl_output_cols):
            tv = tvh.get()
            if tv.is_view:
                if tv.predicate is not None:
                    pred = recorded(tv.predicate)
                    if pred not in materialized:
                        plan = exec.ExprEvalNode(row_builder, [pred], list(materialized), input=plan)
                        materialized.add(pred)
                    plan = exec.FilterNode(row_builder, pred, plan)
                if tv.is_component_view:
                    iterator_args = cast(exprs.InlineDict, recorded(tv.iterator_args_expr()))
                    plan = exec.ComponentIterationNode(tvh, plan, iterator_args=iterator_args)

            output_col_exprs: list[exprs.Expr] = []
            for output_col in output_cols:
                slot_idx = row_builder.table_columns[output_col]
                output_col_exprs.append(row_builder.unique_exprs[slot_idx])
            assert all(e is not None for e in output_col_exprs)
            missing_output_exprs = exprs.ExprSet(e for e in output_col_exprs if e not in materialized)
            if len(missing_output_exprs) > 0:
                plan = exec.ExprEvalNode(row_builder, list(missing_output_exprs), list(materialized), input=plan)
                materialized.update(missing_output_exprs)

        plan.set_ctx(exec.ExecContext(row_builder, batch_size=0, ignore_errors=ignore_errors))
        return plan

    @classmethod
    def rowid_columns(cls, target: TableVersionHandle, num_rowid_cols: int | None = None) -> list[exprs.Expr]:
        """Return list of RowidRef for the given number of associated rowids"""
        if num_rowid_cols is None:
            num_rowid_cols = target.get().num_rowid_columns()
        return [exprs.RowidRef(target, i) for i in range(num_rowid_cols)]

    @classmethod
    def create_query_insert_plan(
        cls, tbl: catalog.TableVersion, query: 'pxt.Query', ignore_errors: bool, skip_existing_keys: bool = False
    ) -> exec.ExecNode:
        """Creates a plan for TableVersion.insert() from a query.

        The query plan materializes the select list. Its RowBuilder also records the computed-column and index exprs of
        tbl, which read the select list items in place of the columns they feed; the target stage evaluates them.

        Plan shape:
        - the query plan
        - AntiJoinNode, with skip_existing_keys
        - ExprEvalNode for the casts that _query_input_value() adds and that a MediaValidation reads, then a
          CachePrefetchNode for the files that the MediaValidations read, if the query plan doesn't download them
        - the target stage, which evaluates the MediaValidations and the computed-column and index exprs
        """
        assert not tbl.is_view
        stored_cols = [col for col in tbl.cols_by_id.values() if col.is_stored]
        cls.__check_valid_columns(tbl, stored_cols, 'inserted into')

        # for each input column in the select list: the value it stores and, for a media column, its validated value
        values: dict[Column, exprs.Expr] = {}
        validated_values: dict[Column, exprs.Expr] = {}
        # media columns fed by a stored media column with the same destination: the new rows reference its files
        by_ref_cols: set[Column] = set()
        for item, col_name in query._effective_select_list:
            col = tbl.cols_by_name[col_name]
            value = cls._query_input_value(item, col)
            if col.col_type.is_media_type():
                validated = value if cls._is_validated_media(value) else exprs.MediaValidation(value)
                validated_values[col] = validated
                if col.media_validation == catalog.MediaValidation.ON_WRITE:
                    value = validated
                if (
                    isinstance(item, exprs.ColumnRef)
                    and item.col_type.is_media_type()
                    and item.col.is_stored
                    and col.destination in (None, item.col.destination)
                ):
                    by_ref_cols.add(col)
            values[col] = value

        # a computed expr of tbl reads an input column with a ColumnRef, and an input media column validated on read
        # with a validating ColumnRef
        subst: exprs.ExprDict[exprs.Expr] = exprs.ExprDict()
        for col in stored_cols:
            if col.is_computed:
                continue
            null = exprs.Literal(None, col.col_type.copy(nullable=True))
            subst[exprs.ColumnRef(col.column_version_md())] = values.get(col, null)
            if col.col_type.is_media_type():
                subst[exprs.ColumnRef(col.column_version_md(), perform_validation=True)] = validated_values.get(
                    col, null
                )
        resolve_cols = set(stored_cols)
        col_exprs = [
            col.value_expr.copy().resolve_computed_cols(resolve_cols=resolve_cols).substitute(subst)
            if col.is_computed
            else subst[exprs.ColumnRef(col.column_version_md())]
            for col in stored_cols
        ]
        # the MediaValidations that a column reads, with that column; the CachePrefetchNode stores their files under it
        used_exprs = exprs.ExprSet(exprs.Expr.list_subexprs(col_exprs))
        validations = [(col, e) for col, e in validated_values.items() if isinstance(e, exprs.MediaValidation)]
        validations = [(col, e) for col, e in validations if e in used_exprs]

        # the plan updates extra_exprs in place
        extra_exprs = col_exprs + [e for _, e in validations]
        compiled = query._create_query_plan(extra_exprs=extra_exprs)
        col_exprs = extra_exprs[: len(col_exprs)]
        validations = [(col, e) for (col, _), e in zip(validations, extra_exprs[len(col_exprs) :])]
        plan: exec.ExecNode = compiled.exec_root
        row_builder = plan.row_builder
        # the query result can have an arbitrary number of rows; stream it so that it isn't held in memory at once
        sql_node = plan.get_node(exec.SqlNode)
        assert sql_node is not None
        sql_node.set_stream_results(True)
        row_builder.set_table_output(tbl, expr_cols=[(col, e.slot_idx) for col, e in zip(stored_cols, col_exprs)])
        if skip_existing_keys:
            # a primary key can't be a media column, so the select list holds the key values
            plan = exec.AntiJoinNode(tbl.handle, row_builder, plan)

        materialized = exprs.ExprSet(compiled.select_list_exprs)
        casts = exprs.ExprSet(e.components[0] for _, e in validations if e.components[0] not in materialized)
        if len(casts) > 0:
            plan = exec.ExprEvalNode(
                row_builder, list(casts), list(materialized), input=plan, maintain_input_order=False
            )
            materialized.update(casts)
        # the query plan downloads the files of media ColumnRefs only (PXT-1892)
        prefetch_info = {
            e.components[0].slot_idx: exprs.ColumnSlotIdx(col, e.components[0].slot_idx)
            for col, e in validations
            if not isinstance(e.components[0], exprs.ColumnRef)
        }
        if len(prefetch_info) > 0:
            plan = exec.CachePrefetchNode(tbl.id, list(prefetch_info.values()), plan)

        eval_exprs = [e for e in exprs.ExprSet(col_exprs) if e not in materialized]
        return cls._add_target_stage(plan, tbl, eval_exprs, list(materialized), ignore_errors, by_ref_cols)

    @classmethod
    def _query_input_value(cls, item: exprs.Expr, col: Column) -> exprs.Expr:
        """Return the expr that supplies the value of col from item, the select list item that feeds col.

        As in update(), a value of a type that the column type accepts is stored as it is, without a check. Exceptions:
        - a Bool for a numeric column is cast to a number, which Postgres doesn't do in an insert
        - a string for a media column and bytes for an image column, which a row insert accepts as well, are cast to
          the media type
        """
        col_type = col.col_type
        if col_type.is_numeric_type() and item.col_type.is_bool_type():
            return exprs.TypeCast(item, col_type.copy(nullable=item.col_type.nullable))
        if col_type.with_closed_dicts().is_supertype_of(item.col_type.with_closed_dicts(), ignore_nullable=True):
            return item
        if col_type.is_media_type() and (
            item.col_type.is_string_type() or (col_type.is_image_type() and item.col_type.is_binary_type())
        ):
            # nullable, so that the store reports a NULL for a non-nullable column, as for any other column
            return exprs.TypeCast(item, col_type.copy(nullable=True))
        raise excs.RequestError(
            excs.ErrorCode.TYPE_MISMATCH,
            f'Column {col.name!r}: the value {item!s} has type `{item.col_type}`, which is not compatible with the '
            f'column type `{col_type}`. Convert the value in the query, for example with `astype()`.',
        )

    @classmethod
    def _is_validated_media(cls, e: exprs.Expr) -> bool:
        """True if e is a media ColumnRef whose files are already validated.

        That is a validating ColumnRef, or a reference to an input column validated on write.
        """
        if not isinstance(e, exprs.ColumnRef):
            return False
        return e.perform_validation or (
            not e.col.is_computed and e.col.media_validation == catalog.MediaValidation.ON_WRITE
        )

    @classmethod
    def _build_update_columns(
        cls, target: catalog.TableVersion, assigned_cols: set[Column], recomputed_cols: set[Column], return_rows: bool
    ) -> tuple[list[Column], list[exprs.Expr], list[Column]]:
        """Classifies columns for an update plan and builds recomputed/remap expressions.

        Mutates `recomputed_cols` in-place (adds changed index val cols, removes non-stored).

        Args:
            return_rows: if True, the plan produces complete rows that will be returned to the user

        Returns:
            - evaluated_cols: recomputed + remap columns (parallel with select_list)
            - select_list: resolved exprs for evaluated_cols
            - identity_cols: stored columns the update doesn't change, whose current values the plan outputs:
                - for a data-versioned table, to copy them into the new row versions
                - if return_rows is True, to return complete rows
              Empty otherwise, ie, for an operational table without return_rows.
        """
        # Only a data-versioned table carries over index values, and it needs an undo column to do it.
        assert all(
            (info.undo_col is not None) == target.is_data_versioned
            for info in target.idxs.values()
            if info.val_col is not None
        )

        # We always need to update all indices on any assigned/recomputed column
        target_updated_cols = {c for c in assigned_cols | recomputed_cols if c.get_tbl().id == target.id}
        updated_val_cols = target.get_idx_val_columns(target_updated_cols)
        recomputed_cols |= updated_val_cols

        # Building exclude lists for non-identity cols
        unchanged_val_cols = target.idx_val_cols - updated_val_cols

        # we only need to recompute stored columns (unstored ones are substituted away)
        recomputed_cols -= {c for c in recomputed_cols if not c.is_stored}
        target_recomputed_cols = {col for col in recomputed_cols if col.get_tbl().id == target.id}

        # an unchanged val col is restored from its undo col if it has one, and otherwise keeps its value
        remapped_val_cols = {
            info.val_col
            for info in target.idxs.values()
            if info.val_col in unchanged_val_cols and info.undo_col is not None
        }
        excluded = assigned_cols | recomputed_cols | target.idx_undo_cols | remapped_val_cols
        identity_cols = (
            [col for col in target.cols_by_id.values() if col.is_stored and col not in excluded]
            if target.is_data_versioned or return_rows
            else []
        )

        evaluated_cols: list[Column] = []
        select_list: list[exprs.Expr] = []

        recomputed_exprs = [
            c.value_expr.copy().resolve_computed_cols(resolve_cols=target_recomputed_cols)
            for c in target_recomputed_cols
        ]
        # recomputed cols reference the new values of the assigned cols
        evaluated_cols.extend(target_recomputed_cols)
        select_list.extend(recomputed_exprs)

        # Mapping undo columns into corresponding value columns
        for info in target.idxs.values():
            if info.val_col in remapped_val_cols:
                evaluated_cols.append(info.val_col)
                select_list.append(exprs.ColumnRef(info.undo_col.column_version_md()))

        return evaluated_cols, select_list, identity_cols

    @classmethod
    def create_update_plan(
        cls,
        tbl: catalog.TableVersionPath,
        update_targets: dict[catalog.Column, exprs.Expr],
        recompute_targets: list[catalog.Column],
        where: exprs.Expr | None,
        return_rows: bool,
    ) -> UpdatePlan:
        """Creates a plan to materialize updated rows.

        The plan:
        - retrieves rows that are visible at the current version of the table
        - materializes all stored columns and the update targets
        - recomputes the recompute targets and all computed columns that transitively depend on the update or recompute
          targets, and copies the values of all other stored columns

        Args:
            where: restricts the update to the rows satisfying this predicate, which must be expressible in SQL
            return_rows: if True, the plan produces complete rows to be returned to the user
        """
        # retrieve all stored cols and all target exprs
        assert isinstance(tbl, catalog.TableVersionPath)
        # Either we are doing an update or recompute, but not both
        assert len(update_targets) == 0 or len(recompute_targets) == 0

        target = tbl.tbl_version.get()  # the one we need to update
        assigned_cols = set(update_targets.keys())
        target_cols = [*update_targets.keys(), *recompute_targets]
        # all transitively updated cols
        updated_cols = list(dict.fromkeys([*target_cols, *target.get_dependent_columns(target_cols)]))
        # a new set: _build_update_columns() mutates it
        recomputed_cols = set(updated_cols) - assigned_cols

        eval_cols, eval_exprs, identity_cols = cls._build_update_columns(
            target, assigned_cols, recomputed_cols, return_rows
        )

        cls.__check_valid_columns(target, recomputed_cols, 'updated in')

        # Substitute update target exprs into recomputed exprs before building select_list
        spec = exprs.ExprDict[exprs.Expr](
            (exprs.ColumnRef(col.column_version_md()), e) for col, e in update_targets.items()
        )
        exprs.Expr.list_substitute(eval_exprs, spec)
        evaluated_cols: list[Column] = list(update_targets.keys()) + eval_cols
        select_list: list[exprs.Expr] = list(update_targets.values()) + eval_exprs

        # A data-versioned table never modifies a row in place: the update "soft-deletes" the current versions of the
        # matching rows (sets their v_max to the new table version, which keeps them visible to older versions) and
        # inserts the plan's output as new row versions. An operational table updates its rows in place, so it needs
        # no soft-delete predicate and applies `where` in the query plan instead.
        soft_delete_where_clause: sql.ColumnElement[bool] | None = None
        if target.is_data_versioned:
            soft_delete_where_clause = sql.true() if where is None else where.sql_expr(exprs.SqlElementCache())
            # sql_expr() returns None only for a predicate that needs Python evaluation
            assert soft_delete_where_clause is not None
        plan = cls.create_query_plan(
            FromClause(tbls=[tbl]),
            select_list=select_list,
            columns=identity_cols,
            where_clause=None if target.is_data_versioned else where,
            ignore_errors=True,
            deleted_at_current_version=[tbl.tbl_version] if target.is_data_versioned else None,
        )

        # Register output columns with the row builder
        plan.row_builder.set_table_output(
            target,
            identity_cols=identity_cols,
            expr_cols=[(col, select_list[i].slot_idx) for i, col in enumerate(evaluated_cols)],
        )

        plan = cls._add_cell_materialization_node(plan)
        plan = cls._add_save_node(plan)

        recomputed_user_cols = [c for c in recomputed_cols if c.name is not None]
        return UpdatePlan(
            root=plan,
            soft_delete_where_clause=soft_delete_where_clause,
            updated_cols=updated_cols,
            recomputed_cols=recomputed_user_cols,
            set_cols=evaluated_cols,
            row_update_node=None,
        )

    @classmethod
    def __check_valid_columns(
        cls,
        tbl: catalog.TableVersion,
        cols: Iterable[Column],
        op_name: Literal['inserted into', 'updated in', 'computed for'],
    ) -> None:
        for col in cols:
            if col.value_expr is not None and not col.value_expr.is_valid:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_STATE,
                    dedent(
                        f"""
                        Data cannot be {op_name} the {tbl.display_str()},
                        because the column {col.name!r} is currently invalid:
                        {{validation_error}}
                        """
                    )
                    .strip()
                    .format(validation_error=col.value_expr.validation_error.catalog_error_msg())
                    + '\nMake the UDF importable again at the same module path, with a signature that matches the '
                    'stored call, or replace the column expression with `alter_computed_column()`.',
                    guide='udfs',
                )

    @classmethod
    def __check_valid_iterator(
        cls,
        tbl: catalog.TableVersion,
        iterator: GeneratingFunctionCall | None,
        op_name: Literal['updated in', 'computed for'],
    ) -> None:
        if iterator is None:
            return

        if not iterator.is_valid:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_STATE,
                dedent(
                    f"""
                    Data cannot be {op_name} the {tbl.display_str()},
                    because the iterator defined on {tbl.name!r} is currently invalid:
                    {{validation_error}}
                    """
                )
                .strip()
                .format(validation_error=iterator.validation_error.catalog_error_msg()),
            )

    @classmethod
    def _cell_md_col_refs(cls, expr_list: Iterable[exprs.Expr]) -> list[exprs.ColumnRef]:
        """Return list of ColumnRefs that need their cellmd values for reconstruction"""
        json_col_refs = list(
            exprs.Expr.list_subexprs(
                expr_list,
                expr_class=exprs.ColumnRef,
                filter=lambda e: cast(exprs.ColumnRef, e).col.col_type.is_json_type(),
                traverse_matches=False,
            )
        )

        def needs_reconstruction(e: exprs.Expr) -> bool:
            assert isinstance(e, exprs.ColumnRef)
            # Vector-typed array columns are used for vector indexes, and are stored in the db
            return e.col.col_type.is_array_type() and not e.col.has_sa_vector_type()

        array_col_refs = list(
            exprs.Expr.list_subexprs(
                expr_list, expr_class=exprs.ColumnRef, filter=needs_reconstruction, traverse_matches=False
            )
        )

        binary_col_refs = list(
            exprs.Expr.list_subexprs(
                expr_list,
                expr_class=exprs.ColumnRef,
                filter=lambda e: cast(exprs.ColumnRef, e).col.col_type.is_binary_type(),
                traverse_matches=False,
            )
        )

        return json_col_refs + array_col_refs + binary_col_refs

    @classmethod
    def _add_cell_materialization_node(cls, input: exec.ExecNode) -> exec.ExecNode:
        # we need a CellMaterializationNode if any of the evaluated output columns are json or array-typed
        has_target_cols = any(
            col.col_type.needs_cell_materialization()
            for col, slot_idx in input.row_builder.table_columns.items()
            if slot_idx is not None
        )
        if has_target_cols:
            return exec.CellMaterializationNode(input)
        else:
            return input

    @classmethod
    def _add_cell_reconstruction_node(
        cls, expr_list: list[exprs.Expr], sql_col_refs: exprs.ExprSet[exprs.ColumnRef], input: exec.ExecNode
    ) -> exec.ExecNode:
        """
        Add a CellReconstructionNode, if required by any of the exprs in expr_list.

        Cell reconstruction is required for
        1) all json-typed ColumnRefs that are not used as part of a JsonPath (the latter does its own reconstruction)
           or as part of a ColumnPropertyRef
        2) all array-typed ColumnRefs that are not used as part of a ColumnPropertyRef
        The json-typed ColumnRefs that JsonPaths are anchored on also need the node, which loads their objects that are
        stored in remote chunks.
        Only ColumnRefs whose slots the SQL scan populates (members of sql_col_refs) are reconstructed. A ColumnRef
        that appears only inside an expr computed in SQL, or only in an order-by or join clause, has no value in the
        row.
        """

        def json_filter(e: exprs.Expr) -> bool:
            if isinstance(e, exprs.JsonPath):
                return isinstance(e.anchor, exprs.ColumnRef)
            if isinstance(e, exprs.ColumnPropertyRef):
                return e.col_ref.col.col_type.is_json_type()
            return isinstance(e, exprs.ColumnRef) and e.col.col_type.is_json_type()

        def array_filter(e: exprs.Expr) -> bool:
            if isinstance(e, exprs.ColumnPropertyRef):
                return e.col_ref.col.col_type.is_array_type()
            if not isinstance(e, exprs.ColumnRef):
                return False
            # Vector-typed array columns are used for vector indexes, and are stored in the db
            return e.col.col_type.is_array_type() and not e.col.has_sa_vector_type()

        def binary_filter(e: exprs.Expr) -> bool:
            return isinstance(e, exprs.ColumnRef) and e.col.col_type.is_binary_type()

        json_candidates = list(exprs.Expr.list_subexprs(expr_list, filter=json_filter, traverse_matches=False))
        json_refs = [e for e in json_candidates if isinstance(e, exprs.ColumnRef) and e in sql_col_refs]
        json_ref_ids = {e._expr_id for e in json_refs}
        json_path_anchors = [
            e.anchor
            for e in json_candidates
            if isinstance(e, exprs.JsonPath)
            and isinstance(e.anchor, exprs.ColumnRef)
            and e.anchor in sql_col_refs
            and e.anchor._expr_id not in json_ref_ids
        ]
        array_candidates = exprs.Expr.list_subexprs(expr_list, filter=array_filter, traverse_matches=False)
        array_refs = [e for e in array_candidates if isinstance(e, exprs.ColumnRef) and e in sql_col_refs]
        binary_candidates = exprs.Expr.list_subexprs(
            expr_list, exprs.ColumnRef, filter=binary_filter, traverse_matches=False
        )
        binary_refs = [e for e in binary_candidates if e in sql_col_refs]
        if len(json_refs) > 0 or len(json_path_anchors) > 0 or len(array_refs) > 0 or len(binary_refs) > 0:
            return exec.CellReconstructionNode(
                json_refs, array_refs, binary_refs, json_path_anchors, input.row_builder, input=input
            )
        else:
            return input

    @classmethod
    def create_batch_update_plan(
        cls,
        tbl: catalog.TableVersionPath,
        batch: list[dict[catalog.Column, exprs.Expr]],
        rowids: list[tuple[int, ...]],
        return_rows: bool,
    ) -> UpdatePlan:
        """Creates a plan to materialize the rows updated by batch, recomputing all computed columns that transitively
        depend on the assigned columns.

        Args:
            return_rows: if True, the plan produces complete rows to be returned to the user
        """
        assert isinstance(tbl, catalog.TableVersionPath)
        target = tbl.tbl_version.get()  # the one we need to update
        sa_key_cols: list[sql.Column]
        key_vals: list[tuple]
        if len(rowids) > 0:
            sa_key_cols = target.store_tbl.rowid_columns()
            key_vals = rowids
        else:
            pk_cols = target.primary_key_columns()
            sa_key_cols = [c.sa_col for c in pk_cols]
            key_vals = [tuple(row[col].val for col in pk_cols) for row in batch]

        # retrieve all stored cols and all target exprs
        assigned_cols = batch[0].keys() - target.primary_key_columns()
        # Materialize as a list once for stable iteration order across parallel lists
        assigned_cols_list = list(assigned_cols)
        # all transitively updated cols
        updated_cols = [*assigned_cols_list, *target.get_dependent_columns(assigned_cols)]
        # a new set: _build_update_columns() mutates it
        recomputed_cols = set(updated_cols) - assigned_cols

        eval_cols, eval_exprs, identity_cols = cls._build_update_columns(
            target, assigned_cols, recomputed_cols, return_rows
        )

        # Prepend assigned cols as ColumnRefs (RowUpdateNode modifies them in-place; no further substitution needed)
        evaluated_cols: list[Column] = assigned_cols_list + eval_cols
        select_list: list[exprs.Expr] = [
            exprs.ColumnRef(col.column_version_md()) for col in assigned_cols_list
        ] + eval_exprs

        # ExecNode tree (from bottom to top):
        # - SqlLookupNode to retrieve the existing rows
        # - RowUpdateNode to update the retrieved rows
        # - ExprEvalNode to evaluate the remaining output exprs
        analyzer = Analyzer(FromClause(tbls=[tbl]), select_list)

        # SqlLookupNode reads the old row values, and RowUpdateNode then writes the new values of the assigned cols
        # into their ColumnRef slots. Anything else that reads an assigned col must therefore be evaluated by
        # ExprEvalNode; excluding it here makes the traversal descend into it and fetch its inputs instead.
        def is_sql_expr(e: exprs.Expr) -> bool:
            if not analyzer.sql_elements.contains(e):
                return False
            if isinstance(e, exprs.ColumnRef):
                return True
            return not any(ref.col in assigned_cols for ref in e.subexprs(expr_class=exprs.ColumnRef))

        sql_exprs = list(exprs.Expr.list_subexprs(analyzer.all_exprs, filter=is_sql_expr, traverse_matches=False))
        row_builder = exprs.RowBuilder(analyzer.all_exprs, [], sql_exprs)
        analyzer.finalize(row_builder)

        cell_md_col_refs = cls._cell_md_col_refs(sql_exprs)
        # when the batch is matched by primary key, RowUpdateNode reads the key from cell_vals, so the lookup must
        # fetch the primary key columns even if they aren't identity cols
        lookup_cols = identity_cols if len(rowids) > 0 else [*identity_cols, *target.primary_key_columns()]
        sql_lookup_node = exec.SqlLookupNode(
            tbl,
            row_builder,
            sql_exprs,
            columns=lookup_cols,
            sa_key_cols=sa_key_cols,
            key_vals=key_vals,
            cell_md_col_refs=cell_md_col_refs,
            deleted_at_current_version=[tbl.tbl_version] if target.is_data_versioned else None,
        )
        col_vals = [{col: row[col].val for col in assigned_cols} for row in batch]
        row_update_node = exec.RowUpdateNode(tbl, key_vals, len(rowids) > 0, col_vals, row_builder, sql_lookup_node)
        plan: exec.ExecNode = row_update_node
        if not cls._is_contained_in(analyzer.select_list, sql_exprs):
            # we need an ExprEvalNode to evaluate the remaining output exprs
            plan = exec.ExprEvalNode(row_builder, analyzer.select_list, sql_exprs, input=plan)

        # Register output columns with the row builder
        row_builder.set_slot_idxs(select_list, remove_duplicates=False)
        plan.row_builder.set_table_output(
            target,
            identity_cols=identity_cols,
            expr_cols=[(col, select_list[i].slot_idx) for i, col in enumerate(evaluated_cols)],
        )
        ctx = exec.ExecContext(row_builder)
        # TODO: correct batch size?
        ctx.batch_size = 0
        plan.set_ctx(ctx)

        plan = cls._add_cell_materialization_node(plan)
        plan = cls._add_save_node(plan)
        recomputed_user_cols = [c for c in recomputed_cols if c.name is not None]
        return UpdatePlan(
            root=plan,
            soft_delete_where_clause=sql_lookup_node.where_clause_element if target.is_data_versioned else None,
            updated_cols=updated_cols,
            recomputed_cols=recomputed_user_cols,
            set_cols=evaluated_cols,
            row_update_node=row_update_node,
        )

    @classmethod
    def create_view_update_plan(
        cls,
        view: catalog.TableVersionPath,
        recomputed_cols: list[catalog.Column],
        created_at_current_version: list[catalog.TableVersionHandle],
    ) -> exec.ExecNode:
        """Creates a plan to materialize updated rows for a view, given that the base table has been updated.
        The plan:
        - retrieves the view rows that were deleted at its current version and satisfy the view predicate
        - materializes all stored columns and recomputed_cols

        TODO: unify with create_view_load_plan()

        Args:
            created_at_current_version: bases restricted to the rows created at their current version; the plan
                reads every other base at its visible rows

        Returns:
            root node of the plan
        """
        assert isinstance(view, catalog.TableVersionPath)
        assert view.is_view
        target = view.tbl_version.get()
        eval_cols, select_list, identity_cols = cls._build_update_columns(
            target, set(), set(recomputed_cols), return_rows=False
        )
        # Read the just-expired rows (v_max == current_version) to copy stored column values
        plan = cls.create_query_plan(
            FromClause(tbls=[view]),
            select_list,
            columns=identity_cols,
            where_clause=target.predicate,
            ignore_errors=True,
            created_at_current_version=created_at_current_version,
            deleted_at_current_version=[view.tbl_version],
        )
        # Register output columns with the row builder
        plan.row_builder.set_table_output(
            target,
            identity_cols=identity_cols,
            expr_cols=[(col, select_list[i].slot_idx) for i, col in enumerate(eval_cols)],
        )
        plan = cls._add_cell_materialization_node(plan)
        plan = cls._add_save_node(plan)

        return plan

    @classmethod
    def create_view_load_plan(
        cls,
        view: catalog.TableVersionPath,
        created_at_current_version: list[catalog.TableVersionHandle] | None = None,
        exclude_existing_rows: bool = False,
        min_rowid: int | None = None,
        max_rowid: int | None = None,
    ) -> exec.ExecNode:
        """Creates a query plan for populating a view.

        Args:
            view: the view to populate
            created_at_current_version: bases restricted to the rows created at their current version; the plan
                reads every other base at its visible rows
            exclude_existing_rows: if True, skip base rows for which the view already has a row that was deleted at
                the view's current version
            min_rowid: if not None, read only rows whose base table rowid is at least min_rowid
            max_rowid: if not None, read only rows whose base table rowid is less than max_rowid

        Returns:
            - root node of the plan
        """
        assert isinstance(view, catalog.TableVersionPath)
        assert view.is_view
        # things we need to materialize as DataRows:
        # 1. stored computed cols
        # - iterator columns are effectively computed, just not with a value_expr
        # - we can ignore stored non-computed columns because they have a default value that is supplied directly by
        #   the store
        target = view.tbl_version.get()  # the one we need to populate
        stored_cols = [c for c in target.cols_by_id.values() if c.is_stored]
        cls.__check_valid_columns(target, stored_cols, 'updated in')
        cls.__check_valid_iterator(target, target.iterator_call, 'updated in')

        # 2. for component views: iterator args
        iterator_args = [target.iterator_args_expr()] if target.is_component_view else []

        from_clause = FromClause(tbls=[view.base])
        base_analyzer = Analyzer(
            from_clause, iterator_args, where_clause=target.predicate, sample_clause=target.sample_clause
        )
        row_builder = exprs.RowBuilder(base_analyzer.all_exprs, stored_cols, [], target, for_view_load=True)

        # execution plan:
        # 1. materialize exprs computed from the base that are needed for stored view columns
        # 2. if it's an iterator view, expand the base rows into component rows
        # 3. materialize stored view columns that haven't been produced by step 1
        base_output_exprs = exprs.ExprSet(
            # e.is_deterministic: we cannot evaluate calls to nondeterministic functions before the iterator
            # expansion, otherwise we'll see invalid duplicates
            [e for e in row_builder.default_eval_ctx.exprs if e.is_bound_by([view.base]) and e.is_deterministic]
        )
        view_output_exprs = [e for e in row_builder.default_eval_ctx.target_exprs if e not in base_output_exprs]

        # Create a new analyzer reflecting exactly what is required from the base table
        base_analyzer = Analyzer(
            from_clause, list(base_output_exprs), where_clause=target.predicate, sample_clause=target.sample_clause
        )
        base_analyzer.finalize(row_builder)
        base_eval_ctx = row_builder.create_eval_ctx(base_analyzer.all_exprs)
        plan = cls._create_query_plan(
            row_builder=row_builder,
            analyzer=base_analyzer,
            eval_ctx=base_eval_ctx,
            with_pk=True,
            created_at_current_version=created_at_current_version,
            exclude_deleted_at_current_version=view.tbl_version if exclude_existing_rows else None,
            min_rowid=min_rowid,
            max_rowid=max_rowid,
        )
        exec_ctx = plan.ctx
        if target.is_component_view:
            plan = exec.ComponentIterationNode(view.tbl_version, plan)
        if len(view_output_exprs) > 0:
            plan = exec.ExprEvalNode(
                row_builder, output_exprs=view_output_exprs, input_exprs=base_output_exprs, input=plan
            )

        # This scan reads every base row created at the current version, which is an arbitrary number of rows. Stream
        # it so that it isn't held in memory at once.
        sql_node = plan.get_node(exec.SqlNode)
        assert sql_node is not None
        sql_node.set_stream_results(True)
        exec_ctx.batch_size = cls._ROW_BATCH_SIZE
        exec_ctx.ignore_errors = True
        plan.set_ctx(exec_ctx)
        if any(c.col_type.needs_cell_materialization() for c in stored_cols):
            plan = exec.CellMaterializationNode(plan)
        plan = cls._add_save_node(plan)

        return plan

    @classmethod
    def _verify_join_clauses(cls, analyzer: Analyzer) -> None:
        """Verify that join clauses are expressible in SQL"""
        for join_clause in analyzer.from_clause.join_clauses:
            if join_clause.join_predicate is not None and analyzer.sql_elements.get(join_clause.join_predicate) is None:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Join predicate {join_clause.join_predicate!s} not expressible in SQL: join() evaluates its `on=` '
                    'condition in SQL, so the condition cannot contain an expression that runs in Python, such as a '
                    'UDF call. '
                    'Compute the join key in a stored computed column and join on that column.',
                )

    @classmethod
    def _combine_orderings(
        cls, order_by_clause: OrderByClause, orderings: list[tuple[str, OrderByClause]]
    ) -> OrderByClause:
        """Return an ordering that satisfies order_by_clause and every ordering in the (source, ordering) pairs,
        or raise if two of them conflict. Each source is a clause or function call, as a string.
        """
        combined_ordering = order_by_clause
        for i, (source, ordering) in enumerate(orderings):
            combined = combine_order_by_clauses([combined_ordering, ordering])
            if combined is not None:
                combined_ordering = combined
                continue
            required = _ordering_str(ordering)
            if combine_order_by_clauses([order_by_clause, ordering]) is None:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    'Incompatible ordering requirements: order_by() sorts the rows by '
                    f'{_ordering_str(order_by_clause)}, but {source} needs them sorted by {required}. Start order_by() '
                    f'with {required}, or leave out order_by() and sort the collected rows.',
                    guide='queries',
                )
            # combined_ordering merges the earlier orderings, and at least one of them conflicts with this one
            prior_source, prior_ordering = next(
                (s, o) for s, o in orderings[:i] if combine_order_by_clauses([o, ordering]) is None
            )
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Incompatible ordering requirements: {prior_source} sorts the rows by '
                f'{_ordering_str(prior_ordering)}, but {source} needs them sorted by {required}. Compute them in '
                'separate queries.',
                guide='queries',
            )
        return combined_ordering

    @classmethod
    def _create_agg_input_ordering(cls, analyzer: Analyzer) -> OrderByClause:
        """
        Combine the ordering requirements of the order_by() clause, the window functions, the grouping exprs and
        the aggregate functions into the ordering of the AggregationNode input.

        Raises if they conflict.
        """
        # AggregationNode only needs equal grouping values to be adjacent: order the grouping exprs like the
        # order_by() clause, followed by the remaining ones
        order_by_ids = [item.expr._expr_id for item in analyzer.order_by_clause]
        grouping_exprs_by_id = {e._expr_id: e for e in analyzer.group_by_clause}
        ordered_exprs = [grouping_exprs_by_id[expr_id] for expr_id in order_by_ids if expr_id in grouping_exprs_by_id]
        ordered_exprs.extend(e for e in analyzer.group_by_clause if e._expr_id not in order_by_ids)
        grouping_ordering = [OrderByItem(e, None) for e in ordered_exprs]
        if combine_order_by_clauses([analyzer.order_by_clause, grouping_ordering]) is None:
            # TODO(PXT-1827): sort the output of AggregationNode instead of raising
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Cannot order by {print_order_by_clause(analyzer.order_by_clause)}: '
                f'order_by() is limited to the grouping expressions '
                f'({", ".join(str(e) for e in analyzer.group_by_clause)}) when part of an aggregate query '
                'cannot run in SQL. As a workaround, you can sort the collected rows.',
            )
        orderings = [*analyzer.get_window_fn_orderings(), ('group_by()', grouping_ordering)]
        # agg functions with an ordering requirement are implicitly ascending
        orderings.extend(
            (str(fn_call), grouping_ordering + [OrderByItem(e, True) for e in fn_call.get_agg_order_by()])
            for fn_call in analyzer.agg_fn_calls
        )
        return cls._combine_orderings(analyzer.order_by_clause, orderings)

    @classmethod
    def _add_save_node(cls, input_node: exec.ExecNode, by_ref_cols: Iterable[Column] = ()) -> exec.ExecNode:
        """Add an ObjectStoreSaveNode for the media output columns that aren't in by_ref_cols, if there are any."""
        by_ref_cols = set(by_ref_cols)
        media_col_info = [info for info in input_node.row_builder.media_output_col_info if info.col not in by_ref_cols]
        if len(media_col_info) == 0:
            return input_node
        else:
            return exec.ObjectStoreSaveNode(media_col_info, input_node)

    @classmethod
    def _is_contained_in(cls, l1: Iterable[exprs.Expr], l2: Iterable[exprs.Expr]) -> bool:
        """Returns True if l1 is contained in l2"""
        return {e._expr_id for e in l1} <= {e._expr_id for e in l2}

    @classmethod
    def _add_prefetch_node(
        cls, tbl_id: UUID, expressions: Iterable[exprs.Expr], input_node: exec.ExecNode
    ) -> exec.ExecNode:
        """Add a CachePrefetch node, if needed."""
        # we prefetch external files for all media ColumnRefs, even those that aren't part of the dependencies
        # of output_exprs: if unstored iterator columns are present, we might need to materialize ColumnRefs that
        # aren't explicitly captured as dependencies
        media_col_refs = [e for e in expressions if isinstance(e, exprs.ColumnRef) and e.col_type.is_media_type()]
        if len(media_col_refs) == 0:
            return input_node
        # we need to prefetch external files for media column types
        file_col_info = [exprs.ColumnSlotIdx(e.col, e.slot_idx) for e in media_col_refs]
        prefetch_node = exec.CachePrefetchNode(tbl_id, file_col_info, input_node)
        return prefetch_node

    @classmethod
    def create_query_plan(
        cls,
        from_clause: FromClause,
        select_list: list[exprs.Expr] | None = None,
        columns: list[catalog.Column] | None = None,
        where_clause: exprs.Expr | None = None,
        group_by_clause: list[exprs.Expr] | None = None,
        order_by_clause: list[tuple[exprs.Expr, bool]] | None = None,
        limit: exprs.Expr | None = None,
        offset: exprs.Expr | None = None,
        sample_clause: SampleClause | None = None,
        ignore_errors: bool = False,
        created_at_current_version: list[catalog.TableVersionHandle] | None = None,
        deleted_at_current_version: list[catalog.TableVersionHandle] | None = None,
        extra_exprs: list[exprs.Expr] | None = None,
    ) -> exec.ExecNode:
        """
        Return plan for executing a query.

        The plan:
        - materializes the values of select_list exprs into their respective slots
        - materializes cell values of 'columns' (and their cellmd, if applicable) into DataRow.cell_vals/cell_md

        Updates 'select_list' in place to make it executable.

        Args:
            extra_exprs: exprs over the same tables that the plan's RowBuilder records, but that the plan doesn't
                evaluate; the caller evaluates them on top of the plan. Updated in place, like select_list.
        """
        if select_list is None:
            select_list = []
        if extra_exprs is None:
            extra_exprs = []
        if columns is None:
            columns = []
        if order_by_clause is None:
            order_by_clause = []
        if created_at_current_version is None:
            created_at_current_version = []
        if deleted_at_current_version is None:
            deleted_at_current_version = []

        # Plan compilation mutates expr state (slot_idx, bind_rel_paths). Deepcopy the inputs
        # so the planner mutates copies, not the caller's state. TVHs/TVPs nested inside are
        # thread-safe and structurally immutable (their __deepcopy__ returns self), so this is
        # cheap. select_list is updated in place at the end (clear/extend) so callers receive
        # the planned exprs.
        select_list[:] = [copy.deepcopy(e) for e in select_list]
        where_clause = copy.deepcopy(where_clause)
        group_by_clause = copy.deepcopy(group_by_clause)
        order_by_clause = copy.deepcopy(order_by_clause)
        limit = copy.deepcopy(limit)
        offset = copy.deepcopy(offset)
        sample_clause = copy.deepcopy(sample_clause)
        for item in select_list:
            item.bind_rel_paths()
        # resolved like the select list, so that the exprs they share get the same slots
        extra_exprs[:] = [copy.deepcopy(e).resolve_computed_cols() for e in extra_exprs]
        for e in extra_exprs:
            e.bind_rel_paths()

        analyzer = Analyzer(
            from_clause,
            select_list,
            where_clause=where_clause,
            group_by_clause=group_by_clause,
            order_by_clause=order_by_clause,
            sample_clause=sample_clause,
        )
        # Component views with unstored iterator columns need their (stored, live-versioned) iterator args retargeted
        # to the instances this query uses. Resolve each view against the from-clause path it is reached through, so
        # a base table appearing at different versions in different join branches binds correctly per branch.
        iter_args: dict[UUID, exprs.Expr] = {}
        for p in from_clause.tvps:
            for h in p.get_tbl_versions():
                args = h.get().iterator_args_expr()
                if args is not None:
                    iter_args[h.id] = args.retarget_path(p)
        row_builder = exprs.RowBuilder(analyzer.all_exprs + extra_exprs, [], [], iter_args=iter_args)

        analyzer.finalize(row_builder)
        row_builder.set_slot_idxs(extra_exprs, remove_duplicates=False)
        # select_list: we need to materialize everything that's been collected
        # with_pk: for now, we always retrieve the PK, because we need it for the file cache
        eval_ctx = row_builder.create_eval_ctx(analyzer.select_list)
        plan = cls._create_query_plan(
            row_builder=row_builder,
            analyzer=analyzer,
            eval_ctx=eval_ctx,
            columns=columns,
            limit=limit,
            offset=offset,
            with_pk=True,
            created_at_current_version=created_at_current_version,
            deleted_at_current_version=deleted_at_current_version,
        )
        plan.ctx.ignore_errors = ignore_errors
        select_list.clear()
        select_list.extend(analyzer.select_list)
        return plan

    @classmethod
    def _create_query_plan(
        cls,
        row_builder: exprs.RowBuilder,
        analyzer: Analyzer,
        eval_ctx: exprs.RowBuilder.EvalCtx,
        columns: list[catalog.Column] | None = None,
        limit: exprs.Expr | None = None,
        offset: exprs.Expr | None = None,
        with_pk: bool = False,
        created_at_current_version: list[catalog.TableVersionHandle] | None = None,
        deleted_at_current_version: list[catalog.TableVersionHandle] | None = None,
        exclude_deleted_at_current_version: catalog.TableVersionHandle | None = None,
        min_rowid: int | None = None,
        max_rowid: int | None = None,
    ) -> exec.ExecNode:
        """
        Create plan to materialize eval_ctx.

        Args:
            plan_target: if not None, generate a plan that materializes only expression that can be evaluted
                in the context of that table version (eg, if 'tbl' is a view, 'plan_target' might be the base)
        """
        if columns is None:
            columns = []
        if created_at_current_version is None:
            created_at_current_version = []
        if deleted_at_current_version is None:
            deleted_at_current_version = []
        sql_elements = analyzer.sql_elements
        ctx = exec.ExecContext(row_builder)

        # raises if the order_by() clause and the window functions require conflicting orderings
        _ = cls._combine_orderings(analyzer.order_by_clause, analyzer.get_window_fn_orderings())
        cls._verify_join_clauses(analyzer)

        # materialized in SQL, by the SqlScanNode or SqlJoinNode:
        # - Select list subexprs that contain no aggregates or window functions, except window functions without
        # order_by: those translate to agg(...) OVER (PARTITION BY ...), see FunctionCall.sql_expr(). The analyzer
        # only allows them when they translate entirely to SQL, so here they are just a regular SQL expression.
        # Window functions with order_by and grouping aggregates are evaluated in Python on the scan's output.
        # In a grouping aggregation, only the args of aggregate and window function calls; the rest of the analyzer's
        # select list is aggregate output, which is not allowed to be materialized in the inner scan.
        # - subexprs of Where clause conjuncts that can't be run in SQL
        # - all grouping exprs
        # - all stratify exprs
        select_list_inputs: list[exprs.Expr]
        if analyzer.group_by_clause is None:
            select_list_inputs = analyzer.select_list
        else:
            select_list_inputs = []
            for fn_call in analyzer.agg_fn_calls + analyzer.window_fn_calls:
                select_list_inputs.extend(fn_call.components)
        candidates = list(
            exprs.Expr.list_subexprs(
                select_list_inputs,
                filter=lambda e: (
                    sql_elements.contains(e)
                    and not e.contains_(
                        cls=exprs.FunctionCall,
                        filter=lambda e: bool(e.is_agg_fn_call and not e.is_partition_window_fn_call),
                    )
                ),
                traverse_matches=False,
            )
        )
        if analyzer.filter is not None:
            candidates.extend(
                exprs.Expr.subexprs(analyzer.filter, filter=sql_elements.contains, traverse_matches=False)
            )
        candidates.extend(
            exprs.Expr.list_subexprs(analyzer.grouping_exprs, filter=sql_elements.contains, traverse_matches=False)
        )
        candidates.extend(
            exprs.Expr.list_subexprs(analyzer.stratify_exprs, filter=sql_elements.contains, traverse_matches=False)
        )
        # not isinstance(...): we don't want to materialize Literals via a Select (some types, eg arrays,
        # don't round-trip cleanly through SQL parameter binding)
        sql_exprs = exprs.ExprSet(e for e in candidates if not isinstance(e, exprs.Literal))

        plan: exec.ExecNode
        tbl = analyzer.from_clause.tvps[-1]
        if len(analyzer.from_clause.join_clauses) > 0:
            # SqlJoinNode does not apply these arguments
            assert len(columns) == 0
            assert len(created_at_current_version) == 0 and len(deleted_at_current_version) == 0
            assert exclude_deleted_at_current_version is None
            assert min_rowid is None and max_rowid is None
            plan = exec.SqlJoinNode(
                row_builder,
                tbls=analyzer.from_clause.tvps,
                join_clauses=analyzer.from_clause.join_clauses,
                select_list=sql_exprs,
                cell_md_col_refs=cls._cell_md_col_refs(sql_exprs),
            )
        else:
            tbl_scan_exprs = exprs.ExprSet(
                exprs.Expr.list_subexprs(
                    sql_exprs,
                    filter=lambda e: e.is_bound_by([tbl]) and not isinstance(e, exprs.Literal),
                    traverse_matches=False,
                )
            )
            plan = exec.SqlScanNode(
                tbl,
                row_builder,
                select_list=tbl_scan_exprs,
                columns=[c for c in columns if c.get_tbl().id == tbl.tbl_id],
                set_pk=with_pk,
                cell_md_col_refs=cls._cell_md_col_refs(tbl_scan_exprs),
                created_at_current_version=created_at_current_version,
                deleted_at_current_version=deleted_at_current_version,
                exclude_deleted_at_current_version=exclude_deleted_at_current_version,
                min_rowid=min_rowid,
                max_rowid=max_rowid,
            )

        if analyzer.sql_where_clause is not None:
            plan.set_where(analyzer.sql_where_clause)
        if len(analyzer.window_fn_calls) > 0:
            # we need to order the input for window functions
            plan.set_order_by(analyzer.get_window_fn_ob_clause())

        if analyzer.sample_clause is not None:
            plan = exec.SqlSampleNode(
                row_builder,
                input=plan,
                select_list=tbl_scan_exprs,
                sample_clause=analyzer.sample_clause,
                stratify_exprs=analyzer.stratify_exprs,
            )

        plan = cls._add_prefetch_node(tbl.tbl_version.id, row_builder.unique_exprs, plan)
        sql_node = plan.get_node(exec.SqlNode)
        assert sql_node is not None
        # the SqlNode's select list also has the iterator args and outputs that it adds for unstored iterator columns
        sql_col_refs = exprs.ExprSet(e for e in sql_node.select_list if isinstance(e, exprs.ColumnRef))
        plan = cls._add_cell_reconstruction_node(analyzer.all_exprs, sql_col_refs, plan)

        if analyzer.filter is not None:
            plan = exec.ExprEvalNode(row_builder, [analyzer.filter], sql_exprs, input=plan)
            plan.set_gc(False)
            plan = exec.FilterNode(row_builder, analyzer.filter, input=plan)
            sql_exprs = exprs.ExprSet(sql_exprs)
            sql_exprs.add(analyzer.filter)

        if analyzer.group_by_clause is not None:
            # batch size for aggregation input: this could be the entire table, so we need to divide it into
            # smaller batches; at the same time, we need to make the batches large enough to amortize the
            # function call overhead
            ctx.batch_size = 16

            # do aggregation in SQL if all agg exprs can be translated
            if (
                sql_elements.contains_all(analyzer.select_list)
                and sql_elements.contains_all(analyzer.grouping_exprs)
                and isinstance(plan, exec.SqlNode)
            ):
                assert isinstance(plan, exec.SqlNode)
                plan = exec.SqlAggregationNode(
                    row_builder, input=plan, select_list=analyzer.select_list, group_by_items=analyzer.group_by_clause
                )

            else:
                # the input of the AggregationNode are the grouping exprs plus the args of the agg fn calls.
                agg_input = exprs.ExprSet(analyzer.grouping_exprs.copy())
                for fn_call in analyzer.agg_fn_calls:
                    agg_input.update(fn_call.components)
                if not sql_exprs.issuperset(agg_input):
                    # we need an ExprEvalNode
                    plan = exec.ExprEvalNode(row_builder, agg_input, sql_exprs, input=plan)
                    plan.set_gc(False)

                # AggregationNode starts a new group whenever the grouping exprs change value
                input_sql_node = plan.get_node(exec.SqlNode)
                input_sql_node.set_order_by(cls._create_agg_input_ordering(analyzer))
                plan = exec.AggregationNode(
                    tbl.tbl_version,
                    row_builder,
                    analyzer.group_by_clause,
                    analyzer.agg_fn_calls + analyzer.window_fn_calls,
                    agg_input,
                    input=plan,
                )
                typecheck_dummy = analyzer.grouping_exprs + analyzer.agg_fn_calls + analyzer.window_fn_calls
                agg_output = exprs.ExprSet(typecheck_dummy)
                if not agg_output.issuperset(exprs.ExprSet(eval_ctx.target_exprs)):
                    # we need an ExprEvalNode to evaluate the remaining output exprs
                    plan = exec.ExprEvalNode(row_builder, eval_ctx.target_exprs, agg_output, input=plan)
                    plan.set_gc(False)
                plan = cls._add_save_node(plan)

        else:
            if not exprs.ExprSet(sql_exprs).issuperset(exprs.ExprSet(eval_ctx.target_exprs)):
                # we need an ExprEvalNode to evaluate the remaining output exprs
                plan = exec.ExprEvalNode(row_builder, eval_ctx.target_exprs, sql_exprs, input=plan)
                plan.set_gc(False)
            # we're returning everything to the user, so we might as well do it in a single batch
            # TODO: return smaller batches in order to increase inter-ExecNode parallelism
            ctx.batch_size = 0

        expr_eval_node = plan.get_node(exec.ExprEvalNode)
        if expr_eval_node is not None:
            # we defer GC of intermediate slots until the last ExprEvalNode in the plan
            expr_eval_node.set_gc(True)

        sql_node = plan.get_node(exec.SqlNode)
        if len(analyzer.order_by_clause) > 0:
            # we have the last SqlNode we created produce the ordering
            assert sql_node is not None
            sql_node.set_order_by(analyzer.order_by_clause)

        # if we don't need an ordered result, tell the ExprEvalNode not to maintain input order (which allows us to
        # return batches earlier)
        if sql_node is not None and len(sql_node.order_by_clause) == 0:
            expr_eval_node = plan.get_node(exec.ExprEvalNode)
            if expr_eval_node is not None:
                expr_eval_node.set_input_order(False)

        if limit is not None:
            plan.set_limit(limit)

        if offset is not None:
            plan.set_offset(offset)

        plan.set_ctx(ctx)
        return plan

    @classmethod
    def analyze(cls, tbl: catalog.TableVersionPath, where_clause: exprs.Expr) -> Analyzer:
        return Analyzer(FromClause(tbls=[tbl]), [], where_clause=where_clause)

    @classmethod
    def create_add_column_plan(cls, tbl: catalog.TableVersionPath, col: catalog.Column) -> exec.ExecNode:
        """Creates a plan for InsertableTable.add_column()
        Returns:
            plan: the plan to execute
        """
        assert isinstance(tbl, catalog.TableVersionPath)
        row_builder = exprs.RowBuilder(output_exprs=[], columns=[col], input_exprs=[], tbl=tbl.tbl_version.get())
        analyzer = Analyzer(FromClause(tbls=[tbl]), row_builder.default_eval_ctx.target_exprs)
        analyzer.finalize(row_builder)
        plan = cls._create_query_plan(
            row_builder=row_builder, analyzer=analyzer, eval_ctx=row_builder.default_eval_ctx, with_pk=True
        )

        plan.ctx.batch_size = 16
        plan.ctx.ignore_errors = True
        plan = cls._add_cell_materialization_node(plan)
        plan = cls._add_save_node(plan)

        return plan
