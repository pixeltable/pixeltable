from __future__ import annotations

import asyncio
import contextlib
import datetime
import functools
import itertools
import logging
import sys
from typing import Any, Callable, Iterator, cast

import PIL.Image

import pixeltable.utils.image as image_utils
from pixeltable import env, exceptions as excs, exprs, func, telemetry, telemetry_schemas

from .interfaces import Dispatcher, Evaluator, ExprEvalCtx, FnCallArgs
from .schedulers import ModalScheduler

_logger = logging.getLogger(__name__)


class DefaultExprEvaluator(Evaluator):
    """
    Standard expression evaluation using Expr.eval().

    Creates one task per set of rows handed to schedule().

    TODO:
    - parallelize via Ray
    """

    e: exprs.Expr

    def __init__(self, e: exprs.Expr, dispatcher: Dispatcher, exec_ctx: ExprEvalCtx):
        super().__init__(dispatcher, exec_ctx)
        self.e = e

    def schedule(self, rows: list[exprs.DataRow], slot_idx: int) -> None:
        assert self.e.slot_idx >= 0
        task = asyncio.create_task(self.eval(rows))
        self.dispatcher.register_task(task)

    async def eval(self, rows: list[exprs.DataRow]) -> None:
        rows_with_excs: set[int] = set()  # records idxs into rows
        for idx, row in enumerate(rows):
            assert not row.has_val[self.e.slot_idx] and not row.has_exc(self.e.slot_idx)
            if asyncio.current_task().cancelled() or self.dispatcher.exc_event.is_set():
                return
            try:
                self.e.eval(row, self.dispatcher.row_builder)
            except Exception as exc:
                _, _, exc_tb = sys.exc_info()
                row.set_exc(self.e.slot_idx, exc)
                rows_with_excs.add(idx)
                self.dispatcher.dispatch_exc([row], self.e.slot_idx, exc_tb, self.eval_ctx)
        self.dispatcher.dispatch([rows[i] for i in range(len(rows)) if i not in rows_with_excs], self.eval_ctx)


class ImageLoadEvaluator(Evaluator):
    """
    Decodes the image file of a ColumnRef or Literal slot on Env.cpu_pool.
    """

    default_evaluator: DefaultExprEvaluator

    def __init__(self, e: exprs.Expr, dispatcher: Dispatcher, exec_ctx: ExprEvalCtx):
        super().__init__(dispatcher, exec_ctx)
        self.default_evaluator = DefaultExprEvaluator(e, dispatcher, exec_ctx)

    def schedule(self, rows: list[exprs.DataRow], slot_idx: int) -> None:
        # A row can reach this slot with no value from the input. Example: a document_splitter view writes its image
        # output only to the validating ColumnRef, and ColumnRef.eval() gives the unvalidated slot None.
        rows_without_file = [row for row in rows if row.file_paths[slot_idx] is None]
        if len(rows_without_file) > 0:
            self.default_evaluator.schedule(rows_without_file, slot_idx)
        rows_with_file = [row for row in rows if row.file_paths[slot_idx] is not None]
        for row in rows_with_file:
            task = asyncio.create_task(self.eval(row, slot_idx))
            self.dispatcher.register_task(task)

    async def eval(self, row: exprs.DataRow, slot_idx: int) -> None:
        assert not row.has_val[slot_idx] and row.file_paths[slot_idx] is not None
        if asyncio.current_task().cancelled() or self.dispatcher.exc_event.is_set():
            return

        loop = asyncio.get_running_loop()
        load_fn = functools.partial(self._load, row.file_paths[slot_idx])
        # carry the ambient instrumentation span onto the worker thread, so that the load span nests under it
        thread_fn = functools.partial(telemetry.run_in_context, telemetry.capture_context(), load_fn)
        try:
            row.vals[slot_idx] = await loop.run_in_executor(env.Env.get().cpu_pool, thread_fn)
        except Exception:
            # The slot keeps its file and stays without a decoded value, because set_exc() would clear the file of the
            # image column itself. The expr that reads the slot repeats the decode and reports the error for its own
            # cell.
            pass
        row.has_val[slot_idx] = True
        self.dispatcher.dispatch([row], self.eval_ctx)

    @classmethod
    def _load(cls, path: str) -> PIL.Image.Image:
        with telemetry.span('pixeltable.media.load', level=telemetry.DEBUG):
            return image_utils.load(path)


class FnCallEvaluator(Evaluator):
    """
    Evaluates function calls:
    - with a resource pool: each batch/row goes to the pool's scheduler
    - batched functions (sync and async): one task per batch
    - async functions: one task per row
    - run_in_thread functions: one task per row; each call runs as one job on Env.cpu_pool
    - the rest: one task per set of rows handed to schedule()

    TODO:
    - adaptive batching: finding the optimal batch size based on observed execution times
    """

    fn_call: exprs.FunctionCall
    fn: func.CallableFunction
    scalar_py_fn: Callable | None  # only set for non-batching CallableFunctions
    resource_pool: str | None

    # only set if fn.is_batched
    call_args_queue: asyncio.Queue[FnCallArgs] | None  # FnCallArgs waiting for execution
    batch_size: int | None

    def __init__(self, fn_call: exprs.FunctionCall, dispatcher: Dispatcher, exec_ctx: ExprEvalCtx):
        super().__init__(dispatcher, exec_ctx)
        self.fn_call = fn_call
        self.fn = cast(func.CallableFunction, fn_call.fn)
        self_path = self.fn.self_path
        if self_path is not None and self_path in env.Env.get().udf_configs():
            self.resource_pool = ModalScheduler.get_resource_pool(self_path)
        else:
            self.resource_pool = fn_call.resource_pool
        if fn_call.resource_pool is not None and not self.fn.is_async:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{self.fn.display_name}: resource_pool requires an async function',
            )
        if isinstance(self.fn, func.CallableFunction) and self.fn.is_batched:
            self.call_args_queue = asyncio.Queue[FnCallArgs]()
            # we're not supplying sample arguments there, they're ignored anyway
            self.batch_size = self.fn.get_batch_size()
            self.scalar_py_fn = None
        else:
            self.call_args_queue = None
            self.batch_size = None
            if isinstance(self.fn, func.CallableFunction):
                self.scalar_py_fn = self.fn.py_fn
            else:
                self.scalar_py_fn = None

    def reset(self) -> None:
        super().reset()
        # discard any FnCallArgs left over from a previous run that was closed before the queue
        # drained (eg, cursor abandoned mid-iteration)
        if self.call_args_queue is not None:
            self.call_args_queue = asyncio.Queue[FnCallArgs]()

    def _cell_span(self, row: exprs.DataRow) -> contextlib.AbstractContextManager[telemetry.SpanHandle | None]:
        """Context manager, with telemetry.span() semantics, covering one row's UDF call.

        The span nests under the row's span; when the row has no span, returns a no-op nullcontext.
        """
        if row.span is None:
            return contextlib.nullcontext()
        # DEBUG so cell spans emit/suppress in lockstep with the row span they nest under.
        # Set this span current only when an operation span is active. Each task copies the context at
        # creation, so the ambient span is task-specific and concurrent UDF calls don't see each other's.
        return telemetry.span(
            f'pixeltable.udf.{self.fn.display_name}',
            level=telemetry.DEBUG,
            parent=row.span,
            set_current=telemetry.current_span() is not None,
            **telemetry_schemas.UdfCallAttrs(
                udf_path=self.fn.self_path, column=self.dispatcher.col_names.get(self.fn_call.slot_idx)
            ),
        )

    def schedule(self, rows: list[exprs.DataRow], slot_idx: int) -> None:
        assert self.fn_call.slot_idx >= 0

        # create FnCallArgs for incoming rows
        skip_rows: list[exprs.DataRow] = []  # skip rows with Nones in non-nullable parameters
        rows_call_args: list[FnCallArgs] = []
        for row in rows:
            try:
                args_kwargs = self.fn_call.make_args(row)
            except Exception as exc:
                # an argument that fails to load (eg, an image file that fails to decode) is an error of this cell
                _, _, exc_tb = sys.exc_info()
                row.set_exc(self.fn_call.slot_idx, exc)
                self.dispatcher.dispatch_exc([row], self.fn_call.slot_idx, exc_tb, self.eval_ctx)
                continue
            if args_kwargs is None:
                # nothing to do here
                row[self.fn_call.slot_idx] = None
                skip_rows.append(row)
            else:
                args, kwargs = args_kwargs
                rows_call_args.append(FnCallArgs(self.fn_call, [row], args=args, kwargs=kwargs))

        if len(skip_rows) > 0:
            self.dispatcher.dispatch(skip_rows, self.eval_ctx)

        if self.batch_size is not None:
            if not self.is_closed and (len(rows_call_args) + self.call_args_queue.qsize() < self.batch_size):
                # we don't have enough FnCallArgs for a batch, so add them to the queue
                for item in rows_call_args:
                    self.call_args_queue.put_nowait(item)
                return

            # create one task per batch
            combined_call_args = itertools.chain(self._queued_call_args_iter(), rows_call_args)
            while True:
                call_args_batch = list(itertools.islice(combined_call_args, self.batch_size))
                if len(call_args_batch) == 0:
                    break
                if len(call_args_batch) < self.batch_size and not self.is_closed:
                    # we don't have a full batch left: return the rest to the queue
                    assert self.call_args_queue.empty()  # we saw all queued items
                    for item in call_args_batch:
                        self.call_args_queue.put_nowait(item)
                    return

                # turn call_args_batch into a single batched FnCallArgs
                _logger.debug(f'Creating batch of size {len(call_args_batch)} for slot {slot_idx}')
                batched_call_args = self._create_batch_call_args(call_args_batch)
                self._submit_batch(batched_call_args)

        elif self.resource_pool is not None:
            scheduler = self.dispatcher.schedulers[self.resource_pool]
            for item in rows_call_args:
                scheduler.submit(item, self.eval_ctx)

        elif self.fn.is_async:
            # create one task per call
            for item in rows_call_args:
                task = asyncio.create_task(self.eval_async(item))
                self.dispatcher.register_task(task)

        elif self.fn.run_in_thread:
            for item in rows_call_args:
                task = asyncio.create_task(self.eval_in_thread(item))
                self.dispatcher.register_task(task)

        else:
            # create a single task for all rows
            task = asyncio.create_task(self.eval(rows_call_args))
            self.dispatcher.register_task(task)

    def _submit_batch(self, batched_call_args: FnCallArgs) -> None:
        if self.resource_pool is not None:
            self.dispatcher.schedulers[self.resource_pool].submit(batched_call_args, self.eval_ctx)
        else:
            task = asyncio.create_task(self.eval_batch(batched_call_args))
            self.dispatcher.register_task(task)

    def _queued_call_args_iter(self) -> Iterator[FnCallArgs]:
        while not self.call_args_queue.empty():
            yield self.call_args_queue.get_nowait()

    def _create_batch_call_args(self, call_args: list[FnCallArgs]) -> FnCallArgs:
        """Roll call_args into a single batched FnCallArgs"""
        batch_args: list[list[Any | None]] = [[None] * len(call_args) for _ in range(len(self.fn_call.arg_idxs))]
        batch_kwargs: dict[str, list[Any | None]] = {k: [None] * len(call_args) for k in self.fn_call.kwarg_idxs}
        assert isinstance(self.fn, func.CallableFunction)
        for i, item in enumerate(call_args):
            for j in range(len(item.args)):
                batch_args[j][i] = item.args[j]
            for k in item.kwargs:
                batch_kwargs[k][i] = item.kwargs[k]
        return FnCallArgs(
            self.fn_call, [item.row for item in call_args], batch_args=batch_args, batch_kwargs=batch_kwargs
        )

    async def eval_batch(self, batched_call_args: FnCallArgs) -> None:
        result_batch: list[Any]
        try:
            # Batched calls process many rows in one invocation, so they can't nest under a single row
            # span. Make the batch span current only when an operation span is active.
            with (
                telemetry.span(
                    f'pixeltable.udf.{self.fn.display_name}',
                    level=telemetry.DEBUG,
                    set_current=telemetry.current_span() is not None,
                    **telemetry_schemas.UdfCallAttrs(
                        udf_path=self.fn.self_path,
                        column=self.dispatcher.col_names.get(self.fn_call.slot_idx),
                        batch_size=len(batched_call_args.rows),
                    ),
                ),
                telemetry_schemas.udf_call(self.fn),
            ):
                if self.fn.is_async:
                    result_batch = await self.fn.aexec_batch(
                        *batched_call_args.batch_args, **batched_call_args.batch_kwargs
                    )
                else:
                    # check for cancellation before starting something potentially long-running
                    if asyncio.current_task().cancelled() or self.dispatcher.exc_event.is_set():
                        return
                    result_batch = self.fn.exec_batch(batched_call_args.batch_args, batched_call_args.batch_kwargs)
        except Exception as exc:
            _, _, exc_tb = sys.exc_info()
            for row in batched_call_args.rows:
                row.set_exc(self.fn_call.slot_idx, exc)
            self.dispatcher.dispatch_exc(batched_call_args.rows, self.fn_call.slot_idx, exc_tb, self.eval_ctx)
            return

        for i, row in enumerate(batched_call_args.rows):
            row[self.fn_call.slot_idx] = result_batch[i]
        self.dispatcher.dispatch(batched_call_args.rows, self.eval_ctx)

    async def eval_async(self, call_args: FnCallArgs) -> None:
        assert len(call_args.rows) == 1
        assert not call_args.row.has_val[self.fn_call.slot_idx]
        assert not call_args.row.has_exc(self.fn_call.slot_idx)

        try:
            start_ts = datetime.datetime.now()
            _logger.debug(f'Start evaluating slot {self.fn_call.slot_idx}')
            with self._cell_span(call_args.row), telemetry_schemas.udf_call(self.fn):
                call_args.row[self.fn_call.slot_idx] = await self.fn.aexec(*call_args.args, **call_args.kwargs)
            end_ts = datetime.datetime.now()
            _logger.debug(f'Evaluated slot {self.fn_call.slot_idx} in {end_ts - start_ts}')
            self.dispatcher.dispatch([call_args.row], self.eval_ctx)
        except Exception as exc:
            _, _, exc_tb = sys.exc_info()
            call_args.row.set_exc(self.fn_call.slot_idx, exc)
            self.dispatcher.dispatch_exc(call_args.rows, self.fn_call.slot_idx, exc_tb, self.eval_ctx)

    async def eval_in_thread(self, call_args: FnCallArgs) -> None:
        assert len(call_args.rows) == 1
        assert not call_args.row.has_val[self.fn_call.slot_idx]
        assert not call_args.row.has_exc(self.fn_call.slot_idx)
        if asyncio.current_task().cancelled() or self.dispatcher.exc_event.is_set():
            return

        try:
            loop = asyncio.get_running_loop()
            with self._cell_span(call_args.row):
                # the worker thread receives the argument values and never reads the DataRow
                call_fn = functools.partial(self._call_in_thread, call_args.args, call_args.kwargs)
                # run_in_executor() does not copy the context to the worker thread. The snapshot carries it there,
                # so that spans reported inside the UDF nest under the cell span.
                hooks_ctx = telemetry.capture_context()
                thread_fn = functools.partial(telemetry.run_in_context, hooks_ctx, call_fn)
                call_args.row[self.fn_call.slot_idx] = await loop.run_in_executor(env.Env.get().cpu_pool, thread_fn)
            self.dispatcher.dispatch([call_args.row], self.eval_ctx)
        except Exception as exc:
            _, _, exc_tb = sys.exc_info()
            call_args.row.set_exc(self.fn_call.slot_idx, exc)
            self.dispatcher.dispatch_exc(call_args.rows, self.fn_call.slot_idx, exc_tb, self.eval_ctx)

    def _call_in_thread(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        # udf_call() wraps only the call, so that udf_latency excludes the time the job waits in the queue of
        # Env.cpu_pool
        with telemetry_schemas.udf_call(self.fn):
            return self.scalar_py_fn(*args, **kwargs)

    async def eval(self, call_args_batch: list[FnCallArgs]) -> None:
        rows_with_excs: set[int] = set()  # records idxs into 'rows'
        for idx, item in enumerate(call_args_batch):
            assert len(item.rows) == 1
            assert not item.row.has_val[self.fn_call.slot_idx]
            assert not item.row.has_exc(self.fn_call.slot_idx)
            # check for cancellation before starting something potentially long-running
            if asyncio.current_task().cancelled() or self.dispatcher.exc_event.is_set():
                return
            try:
                with self._cell_span(item.row), telemetry_schemas.udf_call(self.fn):
                    item.row[self.fn_call.slot_idx] = self.scalar_py_fn(*item.args, **item.kwargs)
            except Exception as exc:
                _, _, exc_tb = sys.exc_info()
                item.row.set_exc(self.fn_call.slot_idx, exc)
                rows_with_excs.add(idx)
                self.dispatcher.dispatch_exc(item.rows, self.fn_call.slot_idx, exc_tb, self.eval_ctx)
        self.dispatcher.dispatch(
            [call_args_batch[i].row for i in range(len(call_args_batch)) if i not in rows_with_excs], self.eval_ctx
        )

    def _close(self) -> None:
        """Submit the incomplete batch of queued FnCallArgs, if any"""
        _logger.debug(f'FnCallEvaluator.close(): slot_idx={self.fn_call.slot_idx}')
        if self.call_args_queue is None or self.call_args_queue.empty():
            return
        self._submit_batch(self._create_batch_call_args(list(self._queued_call_args_iter())))


class NestedRowList:
    """
    A list of nested rows, used by JsonMapperDispatcher to store the rows corresponding to the elements of the
    JsonMapper source list and make completion awaitable.
    """

    rows: list[exprs.DataRow]
    num_completed: int
    completion: asyncio.Event
    target_slot_idx: int  # nested slot holding the target expr, evaluated per element
    element_slot_idx: int  # nested slot holding the source element (the scope anchor)

    def __init__(self, rows: list[exprs.DataRow], target_slot_idx: int, element_slot_idx: int):
        self.num_completed = 0
        self.rows = rows
        self.completion = asyncio.Event()
        self.target_slot_idx = target_slot_idx
        self.element_slot_idx = element_slot_idx
        if len(rows) == 0:
            # an empty source list produces no nested rows, so complete_row() is never called and we need to signal
            # completion here
            self.completion.set()

    def complete_row(self) -> None:
        self.num_completed += 1
        if self.num_completed == len(self.rows):
            self.completion.set()


class JsonMapperDispatcher(Evaluator):
    """
    The execution logic for materializing the nested DataRows of a JsonMapper/JsonMapperDispatch.

    The rows are stored in a NestedRowList, which itself is stored in the JsonMapperDispatch instance's slot.
    """

    e: exprs.JsonMapperDispatch
    target_expr: exprs.Expr
    scope_anchor: exprs.ObjectRef
    nested_eval_ctx: ExprEvalCtx  # ExprEvalCtx needed to evaluate the nested rows
    external_slot_map: dict[int, int]  # slot idx in parent row -> slot idx in nested row
    has_async_calls: bool  # True if any nested output expr contains async FunctionCalls
    target_slot_idx: int  # nested slot holding the target expr, evaluated per element
    element_slot_idx: int  # nested slot holding the source element (the scope anchor)

    def __init__(self, e: exprs.JsonMapperDispatch, dispatcher: Dispatcher, exec_ctx: ExprEvalCtx):
        super().__init__(dispatcher, exec_ctx)
        self.e = e
        # we need new slot idxs, so we operate on copies
        self.target_expr = e.target_expr.copy()
        self.scope_anchor = e.scope_anchor.copy()

        # the anchor always needs a slot so the target's relative paths resolve
        slot_exprs = [self.target_expr, self.scope_anchor]
        # a map's result is the target value; filter/sort reproduce the source element, so they keep the anchor
        # among the outputs (a non-output slot is garbage-collected once its dependents have run). a map omits it,
        # so a target that ignores the element (an outer scope) doesn't clash with the nested anchor in the
        # single-scope create_eval_ctx below
        if e.op == exprs.JsonMapper.Operator.MAP:
            output_exprs = [self.target_expr]
        else:
            output_exprs = slot_exprs
        nested_row_builder = exprs.RowBuilder(output_exprs=output_exprs, columns=[], input_exprs=[])
        nested_row_builder.set_slot_idxs(slot_exprs)
        nested_ctx = nested_row_builder.create_eval_ctx(output_exprs, limit_scope=True)
        self.has_async_calls = any(isinstance(e, exprs.FunctionCall) and e.is_async for e in nested_ctx.exprs)
        target_scope = self.scope_anchor.scope()

        # we need to pre-populated nested rows with slot values that are produced in an outer scope (literals excluded)
        parent_exprs = [e for e in nested_ctx.exprs if e.scope() != target_scope and not isinstance(e, exprs.Literal)]
        self.external_slot_map = {exec_ctx.row_builder.unique_exprs[e].slot_idx: e.slot_idx for e in parent_exprs}
        self.nested_eval_ctx = ExprEvalCtx(dispatcher, nested_row_builder, output_exprs, parent_exprs)
        self.target_slot_idx = self.target_expr.slot_idx
        self.element_slot_idx = self.scope_anchor.slot_idx

    def reset(self) -> None:
        super().reset()
        for evaluator in self.nested_eval_ctx.slot_evaluators.values():
            evaluator.reset()

    def schedule(self, rows: list[exprs.DataRow], slot_idx: int) -> None:
        """Create nested rows for all source list elements and dispatch them"""
        assert self.e.slot_idx >= 0
        all_nested_rows: list[exprs.DataRow] = []
        for row in rows:
            src = row[self.e.src_expr.slot_idx]
            if not isinstance(src, list):
                # invalid/non-list src path
                row[self.e.slot_idx] = None
                continue

            nested_rows = [
                exprs.DataRow(
                    size=self.nested_eval_ctx.row_builder.num_materialized,
                    img_slot_idxs=[],
                    media_slot_idxs=[],
                    array_slot_idxs=[],
                    json_slot_idxs=[],
                    parent_row=row,
                    parent_slot_idx=self.e.slot_idx,
                )
                for _ in src
            ]
            for nested_row, anchor_val in zip(nested_rows, src):
                # It's possible that self.scope_anchor.slot_idx is None; this corresponds to the case where the
                # mapper expression doesn't actually contain references to the relative root.
                if self.scope_anchor.slot_idx is not None:
                    nested_row[self.scope_anchor.slot_idx] = anchor_val
                for slot_idx_, nested_slot_idx in self.external_slot_map.items():
                    nested_row[nested_slot_idx] = row[slot_idx_]
            self.nested_eval_ctx.init_rows(nested_rows)

            # we modify DataRow.vals here directly, rather than going through __getitem__(), because we don't have
            # an official "value" yet (the nested rows are not yet materialized)
            row.vals[self.e.slot_idx] = NestedRowList(nested_rows, self.target_slot_idx, self.element_slot_idx)
            all_nested_rows.extend(nested_rows)

        self.dispatcher.dispatch(all_nested_rows, self.nested_eval_ctx)
        task = asyncio.create_task(self.gather(rows))
        self.dispatcher.register_task(task)

    async def gather(self, rows: list[exprs.DataRow]) -> None:
        """Wait for nested rows to complete, then signal completion to the parent rows"""
        if self.has_async_calls:
            # if our nested output exprs contain async FunctionCalls, they typically get completed out-of-order,
            # and it's more effective to dispatch them as they complete
            remaining = {
                asyncio.create_task(row.vals[self.e.slot_idx].completion.wait()): row
                for row in rows
                if not row.has_val[self.e.slot_idx]
            }
            while len(remaining) > 0:
                done, _ = await asyncio.wait(remaining.keys(), return_when=asyncio.FIRST_COMPLETED)
                done_rows = [remaining.pop(task) for task in done]
                for row in done_rows:
                    row.has_val[self.e.slot_idx] = True
                self.dispatcher.dispatch(done_rows, self.eval_ctx)

        else:
            # our nested output exprs don't contain async FunctionCalls, which means they will get completed in-order
            for row in rows:
                if row.has_val[self.e.slot_idx]:
                    # the source_expr's value is not a list
                    assert row.vals[self.e.slot_idx] is None
                    continue
                assert row.vals[self.e.slot_idx] is not None and isinstance(row.vals[self.e.slot_idx], NestedRowList)
                await row.vals[self.e.slot_idx].completion.wait()
                row.has_val[self.e.slot_idx] = True
            self.dispatcher.dispatch(rows, self.eval_ctx)
