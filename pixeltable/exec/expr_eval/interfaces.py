from __future__ import annotations

import abc
import asyncio
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Iterable, Protocol

import numpy as np

from pixeltable import exprs, func


@dataclass
class FnCallArgs:
    """Container for everything needed to execute a FunctionCall against one or more DataRows"""

    fn_call: exprs.FunctionCall
    rows: list[exprs.DataRow]
    # single call
    args: list[Any] | None = None
    kwargs: dict[str, Any] | None = None
    # batch call
    batch_args: list[list[Any | None]] | None = None
    batch_kwargs: dict[str, list[Any | None]] | None = None

    @property
    def pxt_fn(self) -> func.CallableFunction:
        assert isinstance(self.fn_call.fn, func.CallableFunction)
        return self.fn_call.fn

    @property
    def is_batched(self) -> bool:
        return self.batch_args is not None

    @property
    def row(self) -> exprs.DataRow:
        assert len(self.rows) == 1
        return self.rows[0]


class Scheduler(abc.ABC):
    """
    Base class for queueing schedulers. A scheduler executes FunctionCalls against a limited resource pool.

    Expected behavior:
    - all created tasks must be recorded in dispatcher.tasks
    - schedulers are responsible for aborting execution when a) the task is cancelled or b) when an exception occurred
      elsewhere (indicated by dispatcher.exc_event)
    """

    @dataclass(frozen=True)
    class QueueItem:
        """Container of work items for queueing schedulers"""

        request: FnCallArgs
        num_retries: int
        exec_ctx: ExprEvalCtx
        retry_after: float | None = None  # time.monotonic()

        def __lt__(self, other: Scheduler.QueueItem) -> bool:
            # prioritize by number of retries (more retries = higher priority)
            return self.num_retries > other.num_retries

    resource_pool: str
    queue: asyncio.PriorityQueue[QueueItem]  # prioritizes retries
    dispatcher: Dispatcher

    def __init__(self, resource_pool: str, dispatcher: Dispatcher):
        self.resource_pool = resource_pool
        self.queue = asyncio.PriorityQueue()
        self.dispatcher = dispatcher

    def submit(self, item: FnCallArgs, exec_ctx: ExprEvalCtx) -> None:
        self.queue.put_nowait(self.QueueItem(item, 0, exec_ctx))

    @classmethod
    @abc.abstractmethod
    def matches(cls, resource_pool: str) -> bool:
        """Returns True if the scheduler can handle the given resource pool"""
        pass


class Dispatcher(Protocol):
    """
    Row dispatcher used by Evaluators/Schedulers for post-processing after slot materialization and for task management.

    Task management: all tasks need to be registered via register_task()
    Exceptions: evaluators/schedulers need to check exc_event prior to starting long-running (non-interruptible)
        computations
    """

    row_builder: exprs.RowBuilder
    exc_event: asyncio.Event
    schedulers: dict[str, Scheduler]  # key: resource pool id

    # instrumentation state, set per execution
    col_names: dict[int, str]  # slot idx -> name of the table column it materializes; unnamed slots absent

    def dispatch(self, rows: list[exprs.DataRow], exec_ctx: Any) -> None:
        """Dispatches row slots to the appropriate schedulers; does not block"""
        ...

    def dispatch_exc(self, rows: list[exprs.DataRow], slot_with_exc: int, exc_tb: TracebackType, exec_ctx: Any) -> None:
        """Propagates exception in slot_with_exc to all dependent slots and dispatches the rest; does not block"""
        ...

    def register_task(self, f: asyncio.Task) -> None:
        """Register task with dispatcher for subsequent cleanup; does not block"""
        ...


class Evaluator(abc.ABC):
    """
    Base class for expression evaluators. Each DataRow slot is assigned an evaluator, which is responsible for the
    execution of the expression evaluation logic as well as the scheduling/task breakdown of that execution.

    Expected behavior:
    - all created tasks must be recorded in dispatcher.tasks
    - evaluators are responsible for aborting execution when a) the task is cancelled or b) when an exception occurred
      elsewhere (indicated by dispatcher.exc_event)
    """

    dispatcher: Dispatcher
    is_closed: bool
    eval_ctx: 'ExprEvalCtx'

    def __init__(self, dispatcher: Dispatcher, exec_ctx: 'ExprEvalCtx') -> None:
        self.dispatcher = dispatcher
        self.is_closed = False
        self.eval_ctx = exec_ctx

    @abc.abstractmethod
    def schedule(self, rows: list[exprs.DataRow], slot_idx: int) -> None:
        """Create tasks to evaluate the expression in the given slot for the given rows; must not block."""

    def reset(self) -> None:
        """Reset per-execution state so this evaluator can be reused for a fresh run.

        Evaluators are owned by ExprEvalCtx and outlive a single iteration, so anything created
        per-execution (queues, counters) must be cleared here. Default clears is_closed; subclasses
        override to clear their own state.
        """
        self.is_closed = False

    def _close(self) -> None:
        """Close the evaluator; must not block"""
        pass

    def close(self) -> None:
        """Indicates that there may not be any more rows getting scheduled"""
        self.is_closed = True
        self._close()


class ExprEvalCtx:
    """DataRow-specific state needed by ExprEvalNode"""

    row_builder: exprs.RowBuilder
    slot_evaluators: dict[int, Evaluator]  # key: slot idx
    gc_targets: np.ndarray  # bool per slot; True if this is an intermediate expr (ie, not part of our output)
    eval_ctx: np.ndarray  # bool per slot; EvalCtx.slot_idxs as a mask
    literals: dict[int, Any]  # key: slot idx; value: literal value for this slot; used to pre-populate rows
    all_exprs: list[exprs.Expr]  # all evaluated exprs; needed for cleanup
    image_decode_slot_idxs: list[int]  # stored image slots that an ImageLoadEvaluator decodes
    # RowBuilder.dependencies, without the dependencies of image_decode_slot_idxs: a decode reads the slot's file
    dependencies: np.ndarray
    num_dependencies: np.ndarray

    def __init__(
        self,
        dispatcher: Dispatcher,
        row_builder: exprs.RowBuilder,
        output_exprs: Iterable[exprs.Expr],
        input_exprs: Iterable[exprs.Expr],
    ):
        self.row_builder = row_builder
        self.slot_evaluators = {}

        output_ctx = self.row_builder.create_eval_ctx(output_exprs, exclude=input_exprs)
        self.all_exprs = output_ctx.exprs
        self.literals = {e.slot_idx: e.val for e in output_ctx.exprs if isinstance(e, exprs.Literal)}
        self.eval_ctx = np.zeros(self.row_builder.num_materialized, dtype=bool)
        non_literal_slot_idxs = [e.slot_idx for e in output_ctx.exprs if not isinstance(e, exprs.Literal)]
        self.eval_ctx[non_literal_slot_idxs] = True
        self.image_decode_slot_idxs = self._get_image_decode_slot_idxs()
        self.dependencies = self.row_builder.dependencies
        if self.row_builder.num_dependencies[self.image_decode_slot_idxs].any():
            self.dependencies = self.dependencies.copy()
            self.dependencies[self.image_decode_slot_idxs] = False
        self.num_dependencies = np.sum(self.dependencies, axis=1)
        # the decode of a stored image gets a slot in the dataflow, so that only the readers of the image wait for it
        self.eval_ctx[self.image_decode_slot_idxs] = True
        self._init_slot_evaluators(dispatcher, self.eval_ctx.nonzero()[0].tolist())
        self.set_gc(True)

    def _get_image_decode_slot_idxs(self) -> list[int]:
        """Return the slots of the stored image ColumnRefs that a UDF call or a validating ColumnRef reads.

        A UDF call that reads a MediaValidation reads the image of its operand: that slot is included as well, if it is
        an input.

        A validating ColumnRef and an unstored iterator column compute their own image and are left out. A slot that
        the args of an unstored iterator column read is also left out: RowBuilder.eval() evaluates those args outside
        the dispatch order, and it would overwrite an undecoded image with None.
        """
        image_refs: list[exprs.ColumnRef] = []
        validated_slot_idxs: set[int] = set()
        evaluated_slot_idxs = {e.slot_idx for e in self.all_exprs}
        iter_arg_slot_idxs: set[int] = set()
        for expr in self.all_exprs:
            if isinstance(expr, exprs.ColumnRef):
                if expr.perform_validation and expr.col_type.is_image_type():
                    # a validating ColumnRef reads the image of its unvalidated ColumnRef
                    unvalidated_ref = expr.components[0]
                    assert isinstance(unvalidated_ref, exprs.ColumnRef)
                    image_refs.append(unvalidated_ref)
                if expr.iter_arg_ctx is not None:
                    iter_arg_slot_idxs.update(expr.iter_arg_ctx.slot_idxs)
            elif isinstance(expr, exprs.FunctionCall) and isinstance(expr.fn, func.CallableFunction):
                for component_idx in [*expr.arg_idxs, *expr.kwarg_idxs.values()]:
                    arg = expr.components[component_idx]
                    if isinstance(arg, exprs.MediaValidation) and arg.col_type.is_image_type():
                        arg = arg.components[0]
                        if not isinstance(arg, exprs.ColumnRef) and arg.slot_idx not in evaluated_slot_idxs:
                            validated_slot_idxs.add(arg.slot_idx)
                    if isinstance(arg, exprs.ColumnRef) and arg.col_type.is_image_type():
                        image_refs.append(arg)
        stored_slot_idxs = {
            ref.slot_idx for ref in image_refs if not ref.perform_validation and not ref.needs_iterator_evaluation
        }
        return sorted((stored_slot_idxs | validated_slot_idxs) - iter_arg_slot_idxs)

    def set_gc(self, gc: bool) -> None:
        if gc:
            # gc_targets: intermediate slots that can be safely garbage-collected using the
            # transition-based GC (missing_dependents > 0 -> == 0) in dispatch().
            # Since missing_dependents only counts eval_ctx slots, we can only GC a slot if ALL
            # its dependents are within eval_ctx; otherwise the count would miss non-eval_ctx
            # dependents and trigger GC prematurely.
            output_slots = np.zeros(self.row_builder.num_materialized, dtype=bool)
            output_slots[[e.slot_idx for e in self.row_builder.output_exprs]] = True
            dependents = self.row_builder.dependents  # dependents[j, i] means slot i depends on slot j
            num_dependents = dependents.astype(np.int16).sum(axis=1)  # (num_slots,)
            num_dependents_in_ctx = dependents.astype(np.int16) @ self.eval_ctx.astype(np.int16)  # (num_slots,)
            all_dependents_tracked = (num_dependents == 0) | (num_dependents_in_ctx == num_dependents)
            self.gc_targets = ~output_slots & all_dependents_tracked
        else:
            self.gc_targets = np.zeros(self.row_builder.num_materialized, dtype=bool)

    def _init_slot_evaluators(self, dispatcher: Dispatcher, target_slot_idxs: list[int]) -> None:
        from .evaluators import DefaultExprEvaluator, FnCallEvaluator, ImageLoadEvaluator, JsonMapperDispatcher

        for slot_idx in target_slot_idxs:
            expr = self.row_builder.unique_exprs[slot_idx]
            if slot_idx in self.image_decode_slot_idxs:
                self.slot_evaluators[slot_idx] = ImageLoadEvaluator(expr, dispatcher, self)
            elif (
                isinstance(expr, exprs.FunctionCall)
                # ExprTemplateFunction and AggregateFunction calls are best handled by FunctionCall.eval()
                and not isinstance(expr.fn, func.ExprTemplateFunction)
                and not isinstance(expr.fn, func.AggregateFunction)
            ):
                self.slot_evaluators[slot_idx] = FnCallEvaluator(expr, dispatcher, self)
            elif isinstance(expr, exprs.JsonMapperDispatch):
                self.slot_evaluators[slot_idx] = JsonMapperDispatcher(expr, dispatcher, self)
            else:
                self.slot_evaluators[slot_idx] = DefaultExprEvaluator(expr, dispatcher, self)

    def init_rows(self, rows: list[exprs.DataRow]) -> None:
        """Pre-populate rows with literals and initialize execution state

        Uses 2D numpy arrays for vectorized computation of missing_dependents and missing_slots.
        """
        if len(rows) == 0:
            return

        # Set literals one row at a time, since each row has its own vals array
        for row in rows:
            for slot_idx, val in self.literals.items():
                row[slot_idx] = val

        # clear has_val of a stored image that is not decoded yet, so that dispatch() schedules the decode
        image_slot_idxs = self.image_decode_slot_idxs
        for row in rows:
            is_undecoded = (row.vals[image_slot_idxs] == None) & (row.file_paths[image_slot_idxs] != None)
            row.has_val[image_slot_idxs] &= ~is_undecoded
            # an earlier ExprEvalNode may have computed the slot, eg, a cast that a MediaValidation reads
            row.is_scheduled[image_slot_idxs] &= ~is_undecoded

        # Stack has_val for vectorized computation
        # Shape: (num_rows, num_slots)
        has_val = np.stack([r.has_val for r in rows], axis=0)

        # Vectorized missing_slots computation
        # missing_slots = eval_ctx slots that don't have values yet
        new_missing_slots = self.eval_ctx & (~has_val)  # (num_rows, num_slots)

        # Vectorized missing_dependents computation
        # missing_dependents[slot] = count of unevaluated eval_ctx slots that depend on 'slot'
        # Uses missing_slots, consistent with dispatch()
        dependencies = self.dependencies  # (num_slots, num_slots)
        new_missing_dependents = new_missing_slots.astype(np.int16) @ dependencies.astype(
            np.int16
        )  # (num_rows, num_slots)

        # Write back to individual rows
        for i, row in enumerate(rows):
            row.missing_dependents = new_missing_dependents[i]
            row.missing_slots = new_missing_slots[i]
