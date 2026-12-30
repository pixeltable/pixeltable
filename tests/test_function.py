# ruff: noqa: RUF029
import builtins
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import typing
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent
from typing import Any

import numpy as np
import PIL.Image
import pytest

import __main__
import pixeltable as pxt
import pixeltable.functions as pxtf
import pixeltable.type_system as ts
from pixeltable import env, exceptions as excs, func, telemetry_schemas
from pixeltable.func import Batch, Function
from pixeltable.utils.app_module import load_app_module

from .utils import (
    SAMPLE_IMAGE_URL,
    DatabaseRoot,
    RecordingSubscriber,
    ReloadTester,
    assert_resultset_eq,
    assert_type_eq,
    get_image_files,
    get_video_files,
    pxt_raises,
    reload_catalog,
    skip_test_if_not_installed,
    validate_update_status,
)


# Module-level expr_udfs used by TestFunction.test_expr_udf_method_property.
# Defined at module scope so they have a clean self_path and register cleanly into the type-method registry.
@pxt.expr_udf(is_method=True)
def _expr_method_plus5(x: int) -> int:
    return x + 5


@pxt.expr_udf(is_property=True)
def _expr_property_double(x: int) -> int:
    return x * 2


@pxt.udf
def _checked(x: int) -> int:
    if x % 10 == 3:
        raise ValueError(f'unlucky {x}')
    return x


@pxt.expr_udf
def _checked_plus_one(x: int) -> int:
    return _checked(x) + 1  # type: ignore[return-value]


# Module-level udfs with non-JSON-serializable default arguments, used by TestFunction.test_constants.
# The timestamp default is timezone-aware so that building its Literal at import time does not require an
# initialized Env (a naive datetime would need Env.get().default_time_zone).
_epoch = datetime.fromtimestamp(0, tz=timezone.utc)


@pxt.udf
def udf_with_timestamp_constants(ts1: datetime, ts2: datetime = _epoch) -> float:
    return (ts1 - ts2).seconds


_ones_arr = np.ones(6, dtype=np.float32)


@pxt.udf
def udf_with_array_constants(
    a: pxt.Array[pxt.Float, (6,)], b: pxt.Array[pxt.Float, (6,)] = _ones_arr
) -> pxt.Array[pxt.Float, (6,)]:
    return a + b


@pxt.udf(batch_size=4)
def doubled(xs: Batch[int]) -> Batch[int]:
    return [x * 2 for x in xs]


@pxt.udf
def day_of(when: datetime) -> str:
    return when.strftime('%A')


@pxt.udf
def count_items(items: pxt.Json) -> int:
    return len(items)


@pxt.udf
def documented_tool(x: str) -> str:
    """Echo x."""
    return x


@pxt.udf
def show_optional_args(
    s: str | None = None,
    i: int | None = None,
    f: float | None = None,
    b: bool | None = None,
    u: uuid.UUID | None = None,
) -> str:
    return repr((s, i, f, b, u))


@pxt.udf
def failing_udf(x: int) -> int:
    raise ValueError(f'bad value: {x}')


@pxt.udf
def describe(text: str) -> str:
    return f'text {text}'


@describe.overload
def _(image: PIL.Image.Image) -> str:
    return f'image {image.width}x{image.height}'


@pxt.udf
async def shout(text: str) -> str:
    return text.upper()


@pxt.udf
def pop_max_tokens(prompt: str, model_kwargs: dict) -> str:
    return f'{prompt}:{model_kwargs.pop("max_tokens", None)}'


@pxt.udf(batch_size=2)
def pop_max_tokens_batched(prompt: Batch[str], model_kwargs: dict) -> Batch[str]:
    max_tokens = model_kwargs.pop('max_tokens', None)
    return [f'{p}:{max_tokens}' for p in prompt]


@pxt.udf
def modify_args(opts: dict, items: list, arr: pxt.Array[pxt.Int, (2,)], img: PIL.Image.Image) -> str:
    result = f'{opts["nested"].pop("n", None)}:{items.pop() if len(items) > 0 else None}:{arr[0]}:{img.width}'
    arr[0] += 1
    img.thumbnail((img.width // 2, img.height // 2))
    return result


@pxt.udf
def pop_embedding(text: str, opts: dict) -> pxt.Array[pxt.Float, (2,)]:
    return np.array([opts.pop('n', 0), 1.0], dtype=np.float32)


@pxt.udf
def count_rows(path: str) -> int:
    return pxt.get_table(path).count()


@pxt.uda(allows_window=True, requires_order_by=False)
class pop_n(pxt.Aggregator):
    def __init__(self, opts: dict) -> None:
        self.init_n = opts.pop('n', None)
        self.update_n = None

    def update(self, val: int, extra: dict) -> None:
        self.update_n = extra.pop('n', None)

    def value(self) -> str:
        return f'{self.init_n}:{self.update_n}'


# These udfs are defined at module level, because a udf needs a module path to be serialized by path or used in a
# computed column.
@pxt.udf(run_in_thread=True)
def udf_threaded(x: int) -> int:
    return x + 1


@pxt.udf(run_in_thread=True)
def threaded_thread_name(x: int) -> str:
    return threading.current_thread().name


@pxt.udf
def inline_thread_name(x: int) -> str:
    return threading.current_thread().name


@pxt.udf(run_in_thread=True)
def threaded_sleep_inv(x: int, n: int) -> int:
    # an earlier row sleeps longer, so that the calls do not finish in input order
    time.sleep((n - x) * 0.01)
    return x


@pxt.udf(run_in_thread=True)
def threaded_raise_on_2(x: int) -> int:
    if x == 2:
        raise ValueError(f'boom {x}')
    return x


@pxt.udf
def inline_raise_on_2(x: int) -> int:
    if x == 2:
        raise ValueError(f'boom {x}')
    return x


_two_call_barrier = threading.Barrier(2)


@pxt.udf(run_in_thread=True)
def threaded_barrier_wait(x: int) -> int:
    _two_call_barrier.wait(timeout=10)
    return x


T = typing.TypeVar('T')


class TestFunction:
    @staticmethod
    @pxt.udf
    def func(x: int) -> int:
        """A UDF."""
        assert x is not None
        return x + 1

    @pxt.uda
    class agg(pxt.Aggregator):
        """An aggregator."""

        def __init__(self) -> None:
            self.sum = 0

        def update(self, val: int) -> None:
            assert val is not None
            self.sum += val

        def value(self) -> int:
            return self.sum

    def test_serialize_anonymous(self, init_env: None) -> None:
        d = self.func.as_dict()
        assert 'signatures' in d and 'signature' not in d
        assert isinstance(d['signatures'], list) and len(d['signatures']) == 1
        deserialized = Function.from_dict(d)
        assert isinstance(deserialized, func.CallableFunction)
        # TODO: add Function.exec() and then use that
        assert deserialized.py_fn(1) == 2

    def test_run_in_thread(self, init_env: None) -> None:
        assert udf_threaded.run_in_thread
        assert not self.func.run_in_thread

        # module UDFs serialize by path; the flag is re-derived from the decorator on load
        deserialized = Function.from_dict(udf_threaded.as_dict())
        assert isinstance(deserialized, func.CallableFunction)
        assert deserialized.run_in_thread

        # a UDF with no module path (_force_stored stands in for a notebook-defined UDF) serializes by value; the flag
        # is stored with its pickled body
        @pxt.udf(run_in_thread=True, _force_stored=True)
        def local_threaded(x: int) -> int:
            return x + 1

        local_dict = local_threaded.as_dict()
        assert 'binary' in local_dict
        deserialized = Function.from_dict(local_dict)
        assert isinstance(deserialized, func.CallableFunction)
        assert deserialized.run_in_thread

        # a by-value UDF stored before run_in_thread existed has no entry and loads as inline
        del local_dict['store_md']['run_in_thread']
        deserialized = Function.from_dict(local_dict)
        assert isinstance(deserialized, func.CallableFunction)
        assert not deserialized.run_in_thread

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='run_in_thread cannot be combined with batch_size'):

            @pxt.udf(batch_size=4, run_in_thread=True)
            def batched_threaded(x: Batch[int]) -> Batch[int]:
                return x

        with pxt_raises(
            pxt.ErrorCode.INVALID_CONFIGURATION, match='run_in_thread cannot be combined with resource_pool'
        ):

            @pxt.udf(resource_pool='rate-limits:test', run_in_thread=True)
            def pooled_threaded(x: int) -> int:
                return x

        with pxt_raises(
            pxt.ErrorCode.INVALID_CONFIGURATION, match='run_in_thread cannot be combined with resource_pool'
        ):

            @udf_threaded.resource_pool
            def _(x: int) -> str:
                return 'rate-limits:test'

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='run_in_thread requires a synchronous function'):

            @pxt.udf(run_in_thread=True)
            async def async_threaded(x: int) -> int:
                return x

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='run_in_thread requires a synchronous function'):

            @udf_threaded.overload
            async def _(x: str) -> str:
                return x

    def test_run_in_thread_exec(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        n = 20
        path = p('test')
        t = pxt.create_table(path, {'c1': pxt.Int})
        t.add_computed_column(inserted=threaded_thread_name(t.c1))
        validate_update_status(t.insert({'c1': i} for i in range(n)), expected_rows=n)

        # a run_in_thread UDF runs on a thread of the cpu pool, in an insert and in a query. An unmarked UDF does not.
        res = t.select(t.inserted, queried=threaded_thread_name(t.c1), inline=inline_thread_name(t.c1)).collect()
        assert all(name.startswith('pxt-cpu') for name in [*res['inserted'], *res['queried']])
        assert not any(name.startswith('pxt-cpu') for name in res['inline'])

        # the results come back in input order, although the calls do not finish in that order
        res = t.order_by(t.c1).select(out=threaded_sleep_inv(t.c1, n)).collect()
        assert res['out'] == list(range(n))

        # the UDF of a computed column still runs on the cpu pool after a catalog reload
        reload_catalog()
        t = pxt.get_table(path)
        validate_update_status(t.insert({'c1': i} for i in range(n, 2 * n)), expected_rows=n)
        res = t.where(t.c1 >= n).select(t.inserted).collect()
        assert len(res) == n
        assert all(name.startswith('pxt-cpu') for name in res['inserted'])

        # a run_in_thread UDF that maps the elements of a json list also runs on the cpu pool
        t_json = pxt.create_table(p('json'), {'c1': pxt.Json})
        validate_update_status(t_json.insert([{'c1': [1, 2, 3]}]), expected_rows=1)
        res = t_json.select(out=pxtf.map(t_json.c1['*'], lambda x: threaded_thread_name(x))).collect()
        assert len(res['out'][0]) == 3
        assert all(name.startswith('pxt-cpu') for name in res['out'][0])

        # a failing run_in_thread UDF reports the same error for its cell as a failing unmarked UDF
        t = pxt.create_table(p('errors'), {'c1': pxt.Int})
        t.add_computed_column(threaded=threaded_raise_on_2(t.c1))
        t.add_computed_column(inline=inline_raise_on_2(t.c1))
        status = t.insert(({'c1': i} for i in range(4)), on_error='ignore')
        assert status.num_excs == 2
        res = t.where(t.c1 == 2).select(threaded_type=t.threaded.errortype, inline_type=t.inline.errortype).collect()
        assert res['threaded_type'] == res['inline_type'] == ['ValueError']
        res = t.where(t.c1 == 2).select(threaded_msg=t.threaded.errormsg, inline_msg=t.inline.errormsg).collect()
        assert res['threaded_msg'] == res['inline_msg'] == ['boom 2']

        # with on_error='abort', a failing run_in_thread UDF fails the query
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='encountered exception ValueError:\nboom 2'):
            t.select(out=threaded_raise_on_2(t.c1)).collect()

    @pytest.mark.db_roots('local', reason='uses a barrier and the telemetry recorder of the test process')
    def test_run_in_thread_local(self, db_root: DatabaseRoot, telemetry_recorder: RecordingSubscriber) -> None:
        p = db_root.make_catalog_path
        # two calls run at the same time: each call waits at the barrier until the other call arrives, and a call
        # that waits alone fails after the timeout
        _two_call_barrier.reset()
        t = pxt.create_table(p('parallel'), {'c1': pxt.Int})
        validate_update_status(t.insert([{'c1': 0}, {'c1': 1}]), expected_rows=2)
        res = t.select(out=threaded_barrier_wait(t.c1)).collect()
        assert sorted(res['out']) == [0, 1]

        # a run_in_thread UDF counts into the same call, latency and error metrics as an unmarked UDF:
        # 4 rows give 4 calls, 4 latency records and 1 error (row 2) for each
        t = pxt.create_table(p('metrics'), {'c1': pxt.Int})
        validate_update_status(t.insert({'c1': i} for i in range(4)), expected_rows=4)
        t.add_computed_column(threaded=threaded_raise_on_2(t.c1), on_error='ignore')
        t.add_computed_column(inline=inline_raise_on_2(t.c1), on_error='ignore')
        for udf_name in ('threaded_raise_on_2', 'inline_raise_on_2'):
            calls = sum(
                n
                for counter, n, attrs in telemetry_recorder.counter_adds
                if counter is telemetry_schemas.udf_calls and attrs['pxt.udf'] == udf_name
            )
            errors = sum(
                n
                for counter, n, attrs in telemetry_recorder.counter_adds
                if counter is telemetry_schemas.udf_errors and attrs['pxt.udf'] == udf_name
            )
            latencies = [
                value
                for histogram, value, attrs in telemetry_recorder.histogram_records
                if histogram is telemetry_schemas.udf_latency and attrs['pxt.udf'] == udf_name
            ]
            assert (calls, errors, len(latencies)) == (4, 1, 4), udf_name

    def test_display_name_fallback(self, init_env: None) -> None:
        # a CallableFunction with no name falls back to the base display_name rather than leaking None into
        # reprs and error messages (FunctionCall.display_str uses display_name)
        def f(x: int) -> int:
            return x

        cf = func.CallableFunction([func.Signature.create(f, None, None)], [f], self_path=None, self_name=None)
        assert cf.display_name == '<anonymous>'
        # an explicit display_name override still wins
        cf2 = func.CallableFunction([func.Signature.create(f, None, None)], [f], self_name='_f', display_name='f')
        assert cf2.display_name == 'f'

        # by-value ExprTemplateFunction (here from .using()
        tmpl = self.f1.using(c=2.0)
        assert isinstance(tmpl, func.ExprTemplateFunction)
        td = tmpl.as_dict()
        assert 'templates' in td and 'expr' not in td and 'signature' not in td
        assert isinstance(td['templates'], list) and len(td['templates']) == 1
        assert isinstance(Function.from_dict(td), func.ExprTemplateFunction)

    def test_list_functions(self, init_env: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def calls(functions: pxt.FunctionList) -> set[str]:
            return {info['call'] for info in functions}

        timestamp_methods = pxt.list_functions(on=pxt.Timestamp)
        assert {'pxt.Timestamp.hour -> pxt.Int', 'pxt.Timestamp.posix_timestamp() -> pxt.Float'} <= calls(
            timestamp_methods
        )
        assert all(info['kind'] == 'udf' for info in timestamp_methods)
        # an Int expression has the Float methods too
        assert 'pxt.Float.abs() -> pxt.Float' in calls(pxt.list_functions(on=pxt.Int))
        assert 'coalesce(*values) -> pxt.Json | None (depends on the arguments)' in calls(
            pxt.list_functions(search='coalesce')
        )

        # a phrase that wraps across lines of the docstring
        assert 'pixeltable.functions.timestamp.strptime' in {
            info['path'] for info in pxt.list_functions(search='default time zone')
        }

        detectors = pxt.list_functions(search='DETR')
        assert (
            'huggingface.detr_for_object_detection(image: pxt.Image, *, model_id: pxt.String, threshold: pxt.Float = '
            '0.5, revision: pxt.String | None = None) -> DetrForObjectDetectionResponse'
        ) in calls(detectors)

        video_iterators = pxt.list_functions('video', kind='iterator')
        frame_iterator = next(info for info in video_iterators if info['name'] == 'frame_iterator')
        assert frame_iterator['path'] == 'pixeltable.functions.video.frame_iterator'
        assert frame_iterator['outputs'] == {'frame': 'pxt.Image', 'frame_attrs': 'FrameAttrs'}
        assert frame_iterator['summary'] is not None and frame_iterator['summary'].startswith('Iterator over frames')
        document_iterators = pxt.list_functions('pixeltable.functions.document', kind='iterator')
        assert [info['outputs'] for info in document_iterators] == [None]
        assert document_iterators[0]['call'].endswith('-> (columns depend on the arguments)')

        aggregates = pxt.list_functions(kind='aggregate')
        count = next(info for info in aggregates if info['path'] == 'pixeltable.functions.count')
        assert len(count['signatures']) > 1
        assert f'[{len(count["signatures"])} signatures]' in repr(aggregates)

        module_functions = pxt.list_functions('tests.test_function')
        assert (
            "tests.test_function.mock_embed(content: pxt.String, model: pxt.String = 'default') "
            '-> pxt.Json[(Float, ...)]'
        ) in calls(module_functions)

        # the listing of an application module includes its query, but not an imported UDF
        (tmp_path / 'list_functions_app.py').write_text(
            dedent(
                """
                import pixeltable as pxt
                from pixeltable.functions.string import upper

                TableModel = pxt.model_base()


                class Notes(TableModel, name='notes'):
                    id = pxt.Column(type=pxt.Int, primary_key=True)
                    label: pxt.String
                    shouted = upper(label)


                @pxt.query
                def labels_after(id: int) -> pxt.Query:
                    '''The labels of the notes after id.'''
                    return Notes.where(Notes.id > id).select(Notes.label)
                """
            )
        )
        monkeypatch.syspath_prepend(tmp_path)
        app_functions = pxt.list_functions('list_functions_app')
        assert [info['path'] for info in app_functions] == ['list_functions_app.labels_after']
        assert app_functions[0]['kind'] == 'query'
        assert app_functions[0]['call'] == 'list_functions_app.labels_after(id: pxt.Int) -> pxt.Json[(String, ...)]'
        assert app_functions[0]['summary'] == 'The labels of the notes after id.'
        assert pxt.list_functions('list_functions_app', kind='udf') == []

        assert len(repr(video_iterators).splitlines()) == len(video_iterators)
        assert '<table>' in video_iterators._repr_html_()

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="No module named 'no_such_module'"):
            pxt.list_functions('no_such_module')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="No module named 'no_such_module.sub'"):
            pxt.list_functions('no_such_module.sub')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="`kind` must be one of .*; got 'udff'"):
            pxt.list_functions(kind='udff')  # type: ignore[arg-type]

        # a module that fails to import
        bad_udf_src = dedent(
            """
            import pixeltable as pxt


            @pxt.udf
            def f(x):
                return x
            """
        )
        broken_modules: dict[str, tuple[str, str, excs.GuideTopic | None]] = {
            'list_functions_missing_dep': (
                'import no_such_dependency',
                "ModuleNotFoundError: No module named 'no_such_dependency'",
                None,
            ),
            'list_functions_bad_udf': (bad_udf_src, "Cannot infer pixeltable type for parameter 'x'", 'udfs'),
            'list_functions_syntax': (
                'def f(:',
                r'SyntaxError: invalid syntax \(list_functions_syntax.py, line 1\)',
                None,
            ),
            'list_functions_raises': ("raise RuntimeError('no config')", 'RuntimeError: no config', None),
        }
        # a new sys.path entry: importlib cached the listing of tmp_path when it imported list_functions_app
        (tmp_path / 'broken').mkdir()
        for module, (src, _, _) in broken_modules.items():
            (tmp_path / 'broken' / f'{module}.py').write_text(f'{src}\n')
        monkeypatch.syspath_prepend(tmp_path / 'broken')
        for module, (_, reason, guide) in broken_modules.items():
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=f'error loading {module}: {reason}', guide=guide):
                pxt.list_functions(module)

    def test_eval_udf(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        assert pxt.eval_udf(pxtf.string.upper, 'abc') == 'ABC'
        # a None argument for a non-nullable parameter skips the call, as in a computed column
        assert pxt.eval_udf(pxtf.string.upper, None) is None
        assert pxt.eval_udf(pxtf.image.resize, PIL.Image.new('RGB', (10, 20)), (4, 6)).size == (4, 6)
        image_path = get_image_files()[0]
        assert pxt.eval_udf(pxtf.image.width, image_path) == PIL.Image.open(image_path).width
        assert pxt.eval_udf(pxtf.image.width, SAMPLE_IMAGE_URL) == 640
        assert pxt.eval_udf(pxtf.video.get_duration, video=get_video_files()[0]) > 0
        # a path for a parameter that is a string in one signature and an image in another stays a string
        assert pxt.eval_udf(describe, image_path) == f'text {image_path}'
        width, height = PIL.Image.open(image_path).size
        assert pxt.eval_udf(describe, image=image_path) == f'image {width}x{height}'
        assert pxt.eval_udf(doubled, 21) == 42
        assert pxt.eval_udf(shout, 'abc') == 'ABC'
        assert pxt.eval_udf(pxtf.image.resize.using(size=(3, 4)), PIL.Image.new('RGB', (10, 20))).size == (3, 4)
        with pytest.raises(ValueError, match='bad value: 1'):
            pxt.eval_udf(failing_udf, 1)

        t = pxt.create_table(p('test'), {'name': pxt.String, 'n': pxt.Int})
        t.insert([{'name': 'a', 'n': 1}, {'name': 'b', 'n': 5}])

        @pxt.query
        def names_above(n: int) -> pxt.Query:
            return t.where(t.n > n).select(t.name)

        assert pxt.eval_udf(names_above, 2) == ['b']

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='not columns'):
            pxt.eval_udf(pxtf.string.upper, t.name)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='aggregate function'):
            pxt.eval_udf(pxtf.sum, 1)  # type: ignore[arg-type]
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'frame_iterator\(\) is an iterator'):
            pxt.eval_udf(pxtf.video.frame_iterator, get_video_files()[0])  # type: ignore[arg-type]
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'expected a UDF, got `builtin_function_or_method`\.'):
            pxt.eval_udf(len, 'abc')  # type: ignore[arg-type]

    def test_stored_udf(self, db_root: DatabaseRoot) -> None:
        # a udf without a fully-qualified path (forced here via _force_stored) can't be persisted into a
        # computed column, but still works as a query expression
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int | None, 'c2': pxt.Float | None})
        rows = [{'c1': i, 'c2': i + 0.5} for i in range(100)]
        status = t.insert(rows)
        assert status.num_rows == len(rows)
        assert status.num_excs == 0

        @pxt.udf(_force_stored=True)
        def f1(a: int, b: float) -> float:
            return a + b

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r"Computed column 'f1' uses `f1\(\)`, which has no module path that Pixeltable can import",
            guide='udfs',
        ):
            t.add_computed_column(f1=f1(t.c1, t.c2))

        data = t.select(c1=t.c1, c2=t.c2, r=f1(t.c1, t.c2)).collect()
        assert all(row['r'] == row['c1'] + row['c2'] for row in data)

    def test_using_storable(self, db_root: DatabaseRoot) -> None:
        # .using() on a module UDF yields a storable template (its inlined expression references the function by
        # path), so it can back a computed column; .using() on a local UDF inlines a pickled function and cannot
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int | None, 'c2': pxt.Float | None})
        t.insert([{'c1': i, 'c2': i + 0.5} for i in range(10)])

        from_module = self.f1.using(c=2.0, d=3.0)
        assert from_module.is_storable
        t.add_computed_column(from_module=from_module(t.c1, t.c2))
        assert all(row['from_module'] == row['c1'] + row['c2'] + 5.0 for row in t.collect())

        @pxt.udf(_force_stored=True)
        def local_udf(a: int, b: float, c: float = 0.0) -> float:
            return a + b + c

        from_local = local_udf.using(c=2.0)
        assert not from_local.is_storable
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'which has no module path that Pixeltable can import',
            guide='udfs',
        ):
            t.add_computed_column(from_local=from_local(t.c1, t.c2))

    def test_query_storable(self, db_root: DatabaseRoot) -> None:
        # a @pxt.query is serialized by value, so it is storable only if its clauses embed no pickled function: one
        # built from storable exprs can back a computed column, one that filters with a local UDF cannot
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int | None, 'c2': pxt.Float | None})
        t.insert([{'c1': i, 'c2': i + 0.5} for i in range(10)])

        @pxt.query
        def storable_q(threshold: int) -> pxt.Query:
            return t.where(t.c1 >= threshold).select(t.c1)

        assert storable_q.is_storable
        t.add_computed_column(ok=storable_q(t.c1))

        @pxt.udf(_force_stored=True)
        def local_pred(x: int) -> bool:
            return x > 2

        @pxt.query
        def pickled_q(threshold: int) -> pxt.Query:
            return t.where(local_pred(t.c1)).select(t.c1)

        assert not pickled_q.is_storable
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'which has no module path that Pixeltable can import',
            guide='udfs',
        ):
            t.add_computed_column(bad=pickled_q(t.c1))

    @pytest.mark.db_roots('local', reason='inline __main__ UDF resolves only in the defining process')
    def test_inline_notebook_udf(self, db_root: DatabaseRoot, monkeypatch: pytest.MonkeyPatch) -> None:
        # a udf defined at the top level of module __main__, as in a notebook cell or a script
        def word_count(s: str) -> int:
            return len(s.split())

        word_count.__module__ = '__main__'
        word_count.__qualname__ = 'word_count'

        # outside an interactive session such a definition is treated as a script global and rejected
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='global namespace of a Python script'):
            pxt.udf(word_count)

        # in an interactive session (eg a notebook) it is assigned a __main__ path and can back a computed column
        monkeypatch.setattr(builtins, '__IPYTHON__', True, raising=False)
        wc = pxt.udf(word_count)
        monkeypatch.setattr(__main__, 'word_count', wc, raising=False)
        assert wc.self_path == '__main__.word_count'
        assert wc.is_storable

        p = db_root.make_catalog_path
        t = pxt.create_table(p('articles'), {'content': pxt.String | None})
        t.add_computed_column(word_count=wc(t.content))
        t.insert([{'content': 'a b c'}, {'content': 'one two three four'}])
        assert sorted(row['word_count'] for row in t.collect()) == [3, 4]

    @staticmethod
    @pxt.udf
    def f1(a: int, b: float, c: float = 0.0, d: float = 1.0) -> float:
        return a + b + c + d

    @staticmethod
    @pxt.udf
    def f2(a: int | None, b: float = 0.0, c: float | None = 1.0) -> float:
        return (0.0 if a is None else a) + b + (0.0 if c is None else c)

    def test_call(self, test_tbl: pxt.Table) -> None:
        t = test_tbl

        r0 = t.select(t.c2, t.c3).order_by(t.c2).collect().to_pandas()
        # positional params with default args
        r1 = t.select(self.f1(t.c2, t.c3)).order_by(t.c2).collect().to_pandas()['f1']
        assert np.all(r1 == r0.c2 + r0.c3 + 1.0)
        # kw args only
        r2 = t.select(self.f1(c=0.0, b=t.c3, a=t.c2)).order_by(t.c2).collect().to_pandas()['f1']
        assert np.all(r1 == r2)
        # overriding default args
        r3 = t.select(self.f1(d=0.0, c=1.0, b=t.c3, a=t.c2)).order_by(t.c2).collect().to_pandas()['f1']
        assert np.all(r2 == r3)
        # overriding default with positional arg
        r4 = t.select(self.f1(t.c2, t.c3, 0.0)).order_by(t.c2).collect().to_pandas()['f1']
        assert np.all(r3 == r4)
        # overriding default with positional arg and kw arg
        r5 = t.select(self.f1(t.c2, t.c3, 1.0, d=0.0)).order_by(t.c2).collect().to_pandas()['f1']
        assert np.all(r4 == r5)
        # d is kwarg
        r6 = t.select(self.f1(t.c2, d=1.0, b=t.c3)).order_by(t.c2).collect().to_pandas()['f1']
        assert np.all(r5 == r6)
        # d is Expr kwarg
        r6 = t.select(self.f1(1, d=t.c3, b=t.c3)).order_by(t.c2).collect().to_pandas()['f1']
        assert np.all(r5 == r6)

        # test handling of Nones
        r0 = t.select(self.f2(1, t.c3)).order_by(t.c2).collect().to_pandas()['f2']
        r1 = t.select(self.f2(None, t.c3, 2.0)).order_by(t.c2).collect().to_pandas()['f2']
        assert np.all(r0 == r1)
        r2 = t.select(self.f2(2, t.c3, None)).order_by(t.c2).collect().to_pandas()['f2']
        assert np.all(r1 == r2)
        # kwarg with None
        r3 = t.select(self.f2(c=None, a=t.c2)).order_by(t.c2).collect().to_pandas()['f2']
        # kwarg with Expr
        r4 = t.select(self.f2(c=t.c3, a=None)).order_by(t.c2).collect().to_pandas()['f2']
        assert np.all(r3 == r4)

    @staticmethod
    @pxt.udf()
    def udf_pos_only_params(a: int, b: int, /) -> int:
        raise AssertionError()

    @staticmethod
    @pxt.udf()
    def udf_kw_only_params(*, a: int, b: int) -> int:
        raise AssertionError()

    @staticmethod
    @pxt.udf()
    def udf_pos_or_kw_params(a: int, b: int) -> int:
        raise AssertionError()

    @staticmethod
    @pxt.udf()
    def udf_default_param_val(a: int, b: int = 0) -> int:
        raise AssertionError()

    @staticmethod
    @pxt.udf()
    def udf_default_param_none(a: int, b: str | None = None) -> int:
        raise AssertionError()

    @staticmethod
    @pxt.udf()
    def udf_variadic_pos(*args: Any) -> int:
        raise AssertionError()

    @staticmethod
    @pxt.udf()
    def udf_variadic_kw(**kwargs: Any) -> int:
        raise AssertionError()

    def test_invalid_call(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        # Note: the wording is different across Python versions
        missing_a = r"missing.+'a'"
        missing_b = r"missing.+'b'"
        pos_only_a = r"(?:'a'.+positional.only.+|.+positional.only.+'a')"
        pos_only_b = r"(?:'b'.+positional.only.+|.+positional.only.+'b')"
        multi_a = r"multiple values for argument 'a'"
        too_many_pos = r'too many positional arguments'
        exp_ab = r'expected \(a: pxt\.Int, b: pxt\.Int\)'
        exp_ab_pos_only = r'expected \(a: pxt\.Int, b: pxt\.Int, /\)'
        exp_ab_kw_only = r'expected \(\*, a: pxt\.Int, b: pxt\.Int\)'

        # udf with positional params only
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_a}; {exp_ab_pos_only}, got \(\)'):
            _ = t.select(self.udf_pos_only_params()).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_a}; {exp_ab_pos_only}, got \(x=Int\)'):
            _ = t.select(self.udf_pos_only_params(x=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_pos_only}, got \(Int\)'):
            _ = t.select(self.udf_pos_only_params(0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{pos_only_a}; {exp_ab_pos_only}, got \(a=Int\)'):
            _ = t.select(self.udf_pos_only_params(a=1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_pos_only}, got \(Int, a=Int\)'):
            _ = t.select(self.udf_pos_only_params(1, a=1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{pos_only_b}; {exp_ab_pos_only}, got \(Int, b=Int\)'):
            _ = t.select(self.udf_pos_only_params(1, b=1)).collect()

        # udf with keyword params only
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_a}; {exp_ab_kw_only}, got \(\)'):
            _ = t.select(self.udf_kw_only_params()).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=rf'{too_many_pos}; {exp_ab_kw_only}, got \(Int\)\. The parameters after `\*` are keyword-only',
        ):
            _ = t.select(self.udf_kw_only_params(0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_a}; {exp_ab_kw_only}, got \(x=Int\)'):
            _ = t.select(self.udf_kw_only_params(x=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_kw_only}, got \(a=Int\)'):
            _ = t.select(self.udf_kw_only_params(a=0)).collect()

        # udf with positional or kw params
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_a}; {exp_ab}, got \(x=Int\)'):
            _ = t.select(self.udf_pos_or_kw_params(x=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab}, got \(a=Int\)'):
            _ = t.select(self.udf_pos_or_kw_params(a=0)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab}, got \(a=Int, x=Int\)'):
            _ = t.select(self.udf_pos_or_kw_params(a=0, x=1)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{multi_a}; {exp_ab}, got \(Int, a=Int\)'):
            _ = t.select(self.udf_pos_or_kw_params(0, a=0)).collect()

        # udf with default param value
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_a}; {exp_ab}, got \(\)'):
            _ = t.select(self.udf_default_param_val()).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=rf'{missing_a}; expected \(a: pxt\.Int, b: pxt\.String \| None\), got \(\)',
        ):
            _ = t.select(self.udf_default_param_none()).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=rf'{missing_a}; expected \(a: pxt\.Int, b: pxt\.String \| None\), got \(b=None\)',
        ):
            _ = t.select(self.udf_default_param_none(b=None)).collect()

        # udf with variadic positional params
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=r"got an unexpected keyword argument 'x'; expected \(\*args\), got \(x=Int\)",
        ):
            _ = t.select(self.udf_variadic_pos(x=1)).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=r"got an unexpected keyword argument 'x'; expected \(\*args\), got \(Int, x=Int\)",
        ):
            _ = t.select(self.udf_variadic_pos(0, x=1)).collect()

        # udf with variadic kw params
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{too_many_pos}; expected \(\*\*kwargs\), got \(Int\)'):
            _ = t.select(self.udf_variadic_kw(1)).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{too_many_pos}; expected \(\*\*kwargs\), got \(Int, x=Int\)'
        ):
            _ = t.select(self.udf_variadic_kw(1, x=0)).collect()

        # column ref as an argument for udf
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_pos_only}, got \(Int\)'):
            _ = t.select(self.udf_pos_only_params(t.c2)).collect()

        # arbitrary expr as an argument
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_pos_only}, got \(Float\)'):
            _ = t.select(self.udf_pos_only_params(t.c2 + t.c3)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_kw_only}, got \(a=Float\)'):
            _ = t.select(self.udf_kw_only_params(a=t.c2 + t.c3)).collect()

        # function call as an argument
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_kw_only}, got \(a=Int\)'):
            _ = t.select(self.udf_kw_only_params(a=t.c2.increment())).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_kw_only}, got \(a=Int\)'):
            _ = t.select(self.udf_kw_only_params(a=t.c2.successor)).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=rf'{missing_b}; {exp_ab_kw_only}, got \(a=Int\)'):
            _ = t.select(self.udf_kw_only_params(a=self.udf_pos_only_params(0, 0))).collect()

    def test_bind_error_hints(self, test_tbl: pxt.Table, is_data_versioned: bool) -> None:
        t = test_tbl
        # count() on a column calls the String or Json method count(), not the aggregate
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=r"^count\(\): missing a required argument: 'pattern'.*use the aggregate `pxtf\.count\(t\.col\)`",
            guide='queries',
        ):
            _ = t.c1.count()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=r"missing a required argument: 'value'.*use the aggregate `pxtf\.count\(t\.col\)`",
            guide='queries',
        ):
            _ = t.c6.count()
        assert t.select(n=pxtf.count(t.c1)).collect()[0]['n'] == t.count()

        # a request option of a provider function goes in model_kwargs
        messages = [{'role': 'user', 'content': t.c1}]
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match=re.escape('Pass `temperature` in `model_kwargs`'), guide='providers'
        ):
            _ = pxtf.openai.chat_completions(messages, model='gpt-4o-mini', temperature=0.2)
        _ = pxtf.openai.chat_completions(messages, model='gpt-4o-mini', model_kwargs={'temperature': 0.2})

        # a misspelled parameter
        chat_kwargs: dict[str, Any]
        for chat_kwargs, misspelled, param in (
            ({'mdoel': 'gpt-4o-mini'}, 'mdoel', 'model'),
            ({'model': 'gpt-4o-mini', 'tool_choise': {}}, 'tool_choise', 'tool_choice'),
            ({'model': 'gpt-4o-mini', 'temperature': 0.2, 'Tools': []}, 'Tools', 'tools'),
        ):
            with pxt_raises(
                pxt.ErrorCode.INVALID_ARGUMENT,
                match=re.escape(
                    f'Did you mean `{param}` instead of `{misspelled}`? If `{misspelled}` is a model parameter, pass '
                    f"it in `model_kwargs`, as in `model_kwargs={{'{misspelled}': ...}}`."
                ),
                guide='providers',
            ):
                _ = pxtf.openai.chat_completions(messages, **chat_kwargs)
        # a parameter that is already set is not suggested
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match=r'closed=True\]\)\. Pass `tool_choise` in', guide='providers'
        ):
            _ = pxtf.openai.chat_completions(messages, model='gpt-4o-mini', tool_choice={}, tool_choise={})

        # without model_kwargs
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'Did you mean `suffix` instead of `sufix`\?$'):
            _ = t.c1.append(sufix='x')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'got \(String, other=String\)$'):
            _ = t.c1.append(other='x')

    @staticmethod
    @pxt.udf(is_method=True)
    def increment(n: int) -> int:
        return n + 1

    @staticmethod
    @pxt.udf(is_property=True)
    def successor(n: int) -> int:
        return n + 1

    @staticmethod
    @pxt.udf(is_method=True)
    def append(s: str, suffix: str) -> str:
        return s + suffix

    def test_member_access_udf(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.String | None, 'c2': pxt.Int | None})
        rows = [{'c1': 'a', 'c2': 1}, {'c1': 'b', 'c2': 2}]
        validate_update_status(t.insert(rows))
        result = t.select(t.c2.increment(), t.c2.successor, t.c1.append('x')).collect()
        # properties have a default column name; methods do not
        assert result[0] == {'increment': 2, 'successor': 2, 'append': 'ax'}
        assert result[1] == {'increment': 3, 'successor': 3, 'append': 'bx'}

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:

            @pxt.udf(is_method=True, is_property=True)
            def udf7(n: int) -> int:
                return n + 1

        assert 'Cannot specify both `is_method` and `is_property` (in function `udf7`)' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:

            @pxt.udf(is_property=True)
            def udf8(a: int, b: int) -> int:
                return a + b

        assert '`is_property=True` expects a UDF with exactly 1 parameter, but `udf8` has 2' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:

            @pxt.udf(is_method=True, _force_stored=True)
            def udf9(n: int) -> int:
                return n + 1

        assert 'Stored functions cannot be declared using `is_method` or `is_property`' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:

            @pxt.udf(is_property=True, _force_stored=True)
            def udf10(n: int) -> int:
                return n + 1

        assert 'Stored functions cannot be declared using `is_method` or `is_property`' in str(exc_info.value)

    def test_query(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        skip_test_if_not_installed('imagehash')

        name = p('test')
        t = pxt.create_table(name, {'c1': pxt.Int | None, 'c2': pxt.Float | None})
        rows = [{'c1': i, 'c2': i + 0.5} for i in range(100)]
        validate_update_status(t.insert(rows))

        @pxt.query
        def lt_x(x: int) -> pxt.Query:
            return t.where(t.c2 < x).select(t.c2, t.c1).order_by(t.c1)

        assert_type_eq(lt_x.signature.return_type, pxt.Json[[{'c2': pxt.Float | None, 'c1': pxt.Int | None}]])

        @pxt.query
        def lt_x_with_default(x: int, mult: int = 2) -> pxt.Query:
            return t.where(t.c2 < x * mult).select(t.c2, t.c1).order_by(t.c1)

        assert_type_eq(
            lt_x_with_default.signature.return_type, pxt.Json[[{'c2': pxt.Float | None, 'c1': pxt.Int | None}]]
        )

        @pxt.query
        def lt_x_with_unused_default(x: int, mult: int = 2) -> pxt.Query:
            return t.where(t.c2 < x).select(t.c2, t.c1).order_by(t.c1)

        assert_type_eq(
            lt_x_with_unused_default.signature.return_type, pxt.Json[[{'c2': pxt.Float | None, 'c1': pxt.Int | None}]]
        )

        res1 = reload_tester.run_query(t.select(out=lt_x(t.c1)).order_by(t.c1))
        for i in range(100):
            assert res1[i] == {'out': [{'c2': j + 0.5, 'c1': j} for j in range(i)]}

        res2 = reload_tester.run_query(t.select(out=lt_x_with_default(t.c1)).order_by(t.c1))
        for i in range(100):
            assert res2[i] == {'out': [{'c2': j + 0.5, 'c1': j} for j in range(min(i * 2, 100))]}

        res3 = reload_tester.run_query(t.select(out=lt_x_with_unused_default(t.c1)).order_by(t.c1))
        for i in range(100):
            assert res3[i] == {'out': [{'c2': j + 0.5, 'c1': j} for j in range(i)]}

        # As computed columns
        validate_update_status(t.add_computed_column(query1=lt_x(t.c1)))
        validate_update_status(t.add_computed_column(query2=lt_x_with_default(t.c1)))
        validate_update_status(t.add_computed_column(query3=lt_x_with_unused_default(t.c1)))
        assert t.query1.col_type == lt_x.signature.return_type.copy(nullable=True)
        assert t.query2.col_type == lt_x_with_default.signature.return_type.copy(nullable=True)
        assert t.query3.col_type == lt_x_with_unused_default.signature.return_type.copy(nullable=True)
        reload_tester.run_query(t.select(t.query1, t.query2, t.query3).order_by(t.c1))

        # query parameter applies to a Python-side expr in the inner select list
        img_tbl = pxt.create_table(p('img_test'), {'id': pxt.Int | None, 'img': pxt.Image | None})
        img_paths = get_image_files()[:5]
        img_tbl.insert([{'id': i, 'img': p} for i, p in enumerate(img_paths)])

        @pxt.query
        def rotated(id: int, angle: int) -> pxt.Query:
            return img_tbl.where(img_tbl.id == id).select(img_tbl.img.rotate(angle)).limit(1)

        result1 = img_tbl.select(r=rotated(img_tbl.id, 90)).order_by(img_tbl.id).collect()
        result2 = img_tbl.select(r=img_tbl.img.rotate(90)).order_by(img_tbl.id).collect()
        assert_resultset_eq(result1, result2, compare_col_types=False)

        reload_tester.run_reload_test()

        # insert more rows in order to verify that lt_x() is still executable after catalog reload
        t = pxt.get_table(name)
        validate_update_status(t.insert(rows))

    def test_query_result_shape(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int, 'c2': pxt.Float})
        t.insert([{'c1': i, 'c2': i + 0.5} for i in range(10)])

        @pxt.query
        def total_below(x: int) -> pxt.Query:
            return t.where(t.c1 < x).select(pxtf.sum(t.c2))

        @pxt.query
        def single_group_total_below(x: int) -> pxt.Query:
            return t.where(t.c1 < x).group_by().select(pxtf.sum(t.c2))

        @pxt.query
        def values_below(x: int) -> pxt.Query:
            return t.where(t.c1 < x).select(t.c2)

        @pxt.query
        def named_values_below(x: int) -> pxt.Query:
            return t.where(t.c1 < x).select(v=t.c2)

        @pxt.query
        def counts_below(x: int) -> pxt.Query:
            return t.where(t.c1 < x).group_by(t.c1).select(pxtf.count(t.c1))

        @pxt.query
        def value_at(x: int) -> pxt.Query:
            return t.where(t.c1 == x).select(t.c2).limit(1)

        @pxt.query
        def row_at(x: int) -> pxt.Query:
            return t.where(t.c1 == x).select(t.c1, t.c2).limit(1)

        @pxt.query
        def first_values(n: int) -> pxt.Query:
            return t.order_by(t.c1).select(t.c2).limit(n)

        @pxt.query
        def running_totals_below(x: int) -> pxt.Query:
            return t.where(t.c1 < x).select(pxtf.sum(t.c2, order_by=t.c1))

        assert_type_eq(total_below.signature.return_type, pxt.Float | None)
        assert_type_eq(single_group_total_below.signature.return_type, pxt.Float | None)
        assert_type_eq(values_below.signature.return_type, pxt.Json[[pxt.Float]])
        assert_type_eq(named_values_below.signature.return_type, pxt.Json[[{'v': pxt.Float}]])
        assert_type_eq(counts_below.signature.return_type, pxt.Json[[pxt.Int]])
        assert_type_eq(value_at.signature.return_type, pxt.Float | None)
        assert_type_eq(row_at.signature.return_type, pxt.Json[{'c1': pxt.Int, 'c2': pxt.Float}] | None)
        assert_type_eq(first_values.signature.return_type, pxt.Json[[pxt.Float]])
        # a window function returns a value per row, rather than aggregating the rows into one
        assert_type_eq(running_totals_below.signature.return_type, pxt.Json[[pxt.Float | None]])

        t.add_computed_column(total=total_below(t.c1))
        t.add_computed_column(values=values_below(t.c1))
        t.add_computed_column(named_values=named_values_below(t.c1))
        t.add_computed_column(next_value=value_at(t.c1 + 1))
        t.add_computed_column(next_row=row_at(t.c1 + 1))
        assert_type_eq(t.total.col_type, pxt.Float | None)
        assert_type_eq(t.next_row.col_type, pxt.Json[{'c1': pxt.Int, 'c2': pxt.Float}] | None)
        res = reload_tester.run_query(
            t.select(t.c1, t.total, t.values, t.named_values, t.next_value, t.next_row).order_by(t.c1)
        )
        # sum() over no rows is None
        assert res['total'] == [None, *[sum(j + 0.5 for j in range(i)) for i in range(1, 10)]]
        assert res['values'][3] == [0.5, 1.5, 2.5]
        assert res['named_values'][2] == [{'v': 0.5}, {'v': 1.5}]
        # a single-row query without a row returns None
        assert res['next_value'] == [*[i + 1.5 for i in range(9)], None]
        assert res['next_row'] == [*[{'c1': i + 1, 'c2': i + 1.5} for i in range(9)], None]
        assert t.select(n=counts_below(t.c1)).order_by(t.c1).collect()['n'][3] == [1, 1, 1]
        assert t.select(s=single_group_total_below(3)).limit(1).collect()['s'] == [4.5]
        assert t.select(v=first_values(2)).limit(1).collect()['v'] == [[0.5, 1.5]]
        assert sorted(t.select(r=running_totals_below(3)).limit(1).collect()['r'][0]) == [0.5, 2.0, 4.5]

        reload_tester.run_reload_test()
        t = pxt.get_table(p('test'))
        assert_type_eq(t.total.col_type, pxt.Float | None)
        t.insert([{'c1': 10, 'c2': 10.5}])
        res = t.where(t.c1 == 10).select(t.total, t.next_value, t.next_row).collect()
        assert res[0] == {'total': sum(j + 0.5 for j in range(10)), 'next_value': None, 'next_row': None}

    def test_query_bound_limit_offset(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int | None})
        t.insert([{'c1': i} for i in range(10)])

        @pxt.query
        def head(n: int) -> pxt.Query:
            return t.select(t.c1).limit(n)

        @pxt.query
        def skipped(off: int) -> pxt.Query:
            return t.select(t.c1).limit(1, offset=off)

        # bound limit < 0 raises RequestError
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="'limit'"):
            t.select(r=head(-1)).collect()

        # bound offset < 0 raises RequestError
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match="'offset'"):
            t.select(r=skipped(-1)).collect()

        # bound limit = 0 short-circuits to empty rows (Variable path)
        result = t.select(r=head(0)).collect()
        assert all(row['r'] == [] for row in result)

        # query UDF inside a computed column: on_error='abort' raises (re-wrapped as UNSUPPORTED_OPERATION
        # with the original message preserved)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="'limit'", guide='tables'):
            t.add_computed_column(c=head(-1), on_error='abort')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="'offset'", guide='tables'):
            t.add_computed_column(c=skipped(-1), on_error='abort')

        # query UDF inside a computed column: on_error='ignore' records per-cell error
        status = t.add_computed_column(c=head(-1), on_error='ignore')
        assert status.num_excs == 10
        assert t.where(t.c.errortype != None).count() == 10
        msgs = t.select(msg=t.c.errormsg).collect()['msg']
        assert all("'limit'" in m for m in msgs if m is not None)

        status = t.add_computed_column(c2=skipped(-1), on_error='ignore')
        assert status.num_excs == 10
        assert t.where(t.c2.errortype != None).count() == 10
        msgs = t.select(msg=t.c2.errormsg).collect()['msg']
        assert all("'offset'" in m for m in msgs if m is not None)

        # negative limit/offset coming from a column at runtime (Variable bound per-row from a row value)
        neg = pxt.create_table(p('test_neg'), {'c1': pxt.Int | None, 'n': pxt.Int | None})
        neg.insert([{'c1': i, 'n': -1 if i % 2 == 0 else 1} for i in range(10)])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="'limit'", guide='tables'):
            neg.add_computed_column(c=head(neg.n), on_error='abort')
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="'offset'", guide='tables'):
            neg.add_computed_column(c=skipped(neg.n), on_error='abort')

    def test_udf_modifies_args(self, db_root: DatabaseRoot) -> None:
        """A udf or uda that modifies a constant argument doesn't change that argument for other rows or groups."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'prompt': pxt.String, 'grp': pxt.Int})
        t.add_computed_column(out=pop_max_tokens(t.prompt, model_kwargs={'max_tokens': 5}))
        # an equal constant in another call of the same row
        t.add_computed_column(upper_out=pop_max_tokens(t.prompt.upper(), model_kwargs={'max_tokens': 5}))
        t.insert([{'prompt': 'a', 'grp': 0}, {'prompt': 'b', 'grp': 0}, {'prompt': 'c', 'grp': 1}])
        t.insert([{'prompt': 'd', 'grp': 1}])
        res = t.order_by(t.prompt).collect()
        assert [r['out'] for r in res] == ['a:5', 'b:5', 'c:5', 'd:5']
        assert [r['upper_out'] for r in res] == ['A:5', 'B:5', 'C:5', 'D:5']

        res = t.order_by(t.prompt).select(out=pop_max_tokens(t.prompt, model_kwargs={'max_tokens': 7})).collect()
        assert [r['out'] for r in res] == ['a:7', 'b:7', 'c:7', 'd:7']

        res = (
            t.order_by(t.prompt).select(out=pop_max_tokens_batched(t.prompt, model_kwargs={'max_tokens': 3})).collect()
        )
        assert [r['out'] for r in res] == ['a:3', 'b:3', 'c:3', 'd:3']
        # a value that differs between rows, for a parameter of a batched udf that is not a Batch
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'declare model_kwargs as `Batch\[\.\.\.\]`'):
            _ = t.select(out=pop_max_tokens_batched(t.prompt, model_kwargs={'max_tokens': t.grp})).collect()

        # a list, an array, an image, and a dict nested in a dict that isn't constant
        img = PIL.Image.new('RGB', (64, 64))
        res = (
            t.order_by(t.prompt)
            .select(out=modify_args({'p': t.prompt, 'nested': {'n': 1}}, [2], np.zeros(2, dtype=np.int64), img))
            .collect()
        )
        assert [r['out'] for r in res] == ['1:2:0:64'] * 4
        assert img.size == (64, 64)

        res = t.group_by(t.grp).order_by(t.grp).select(out=pop_n(t.grp, extra={'n': 2}, opts={'n': 1})).collect()
        assert [r['out'] for r in res] == ['1:2', '1:2']

        res = t.select(out=pop_n(t.grp, extra={'n': 2}, opts={'n': 1}, group_by=t.grp, order_by=t.prompt)).collect()
        assert [r['out'] for r in res] == ['1:2', '1:2', '1:2', '1:2']

        # an embedding udf with an argument bound by using()
        t.add_embedding_index('prompt', embedding=pop_embedding.using(opts={'n': 3}))
        sim = t.prompt.similarity(string='a')
        # running the same query multiple times still returns the correct result
        for _ in range(2):
            assert t.order_by(sim, asc=False).limit(4).select(sim=sim).collect()['sim'] == pytest.approx([1.0] * 4)

    @pytest.mark.db_roots('local', reason="the udf runs on the proxy daemon, where the client's path doesn't resolve")
    def test_udf_calls_get_table(self, db_root: DatabaseRoot) -> None:
        """A udf that calls pxt.get_table() fails with an error that points to @pxt.query."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('tbl'), {'x': pxt.Int})
        t.insert([{'x': 1}])
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Use a @pxt\.query UDF'):
            t.select(count_rows(p('tbl'))).collect()

        u = pxt.create_table(p('tbl2'), {'x': pxt.Int})
        u.add_computed_column(n=count_rows(p('tbl')))
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'Use a @pxt\.query UDF'):
            u.insert([{'x': 1}])

    @pytest.mark.db_roots('local', reason='loads an application file in process')
    def test_table_loads_after_failed_import_is_fixed(self, uses_db: None, project_env: pathlib.Path) -> None:
        """A table that uses a udf loads again once a module that failed to import partway is fixed."""
        source = dedent(
            """
            import pixeltable as pxt


            @pxt.udf
            def double(x: int) -> int:
                return 2 * x
            """
        )
        app_file = project_env / 'double_app.py'
        app_file.write_text(source, encoding='utf-8')
        module = load_app_module(str(app_file), subject='application file')
        t = pxt.create_table('nums', {'x': pxt.Int})
        t.add_computed_column(y=module.double(t.x))

        # the module raises after defining the udf
        app_file.write_text(source + 'undefined_name\n', encoding='utf-8')
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='NameError'):
            load_app_module(str(app_file), subject='application file')
        # loading the table imports the module again
        reload_catalog()
        with pytest.raises(NameError, match='undefined_name'):
            pxt.get_table('nums')

        app_file.write_text(source, encoding='utf-8')
        load_app_module(str(app_file), subject='application file')
        reload_catalog()
        t = pxt.get_table('nums')
        t.insert([{'x': 2}])
        assert t.select(t.y).collect()['y'] == [4]

    @pytest.mark.db_roots('local', reason='loads application files in process')
    def test_import_rollback(self, uses_db: None, project_env: pathlib.Path) -> None:
        """Loading a table keeps the udfs of each module that imported successfully, also when another import fails."""
        shout_source = dedent(
            """
            import pixeltable as pxt


            @pxt.udf(is_method=True)
            def shout(s: str) -> str:
                return s.upper()
            """
        )
        # a udf nested in a class, next to a method udf
        (project_env / 'nested_app.py').write_text(
            shout_source
            + dedent(
                """

                class Ops:
                    @pxt.udf
                    def double(x: int) -> int:
                        return 2 * x
                """
            ),
            encoding='utf-8',
        )
        # a module that imports a method udf from a helper module
        (project_env / 'helper_udfs.py').write_text(shout_source.replace('shout', 'whisper'), encoding='utf-8')
        app_source = dedent(
            """
            import pixeltable as pxt
            import helper_udfs


            @pxt.udf
            def triple(x: int) -> int:
                return 3 * x
            """
        )
        app_file = project_env / 'helper_app.py'
        app_file.write_text(app_source, encoding='utf-8')
        other_file = project_env / 'other_app.py'
        other_file.write_text('import pixeltable as pxt\n', encoding='utf-8')

        nested = load_app_module(str(project_env / 'nested_app.py'), subject='application file')
        t = pxt.create_table('nums', {'x': pxt.Int, 's': pxt.String})
        t.add_computed_column(y=nested.Ops.double(t.x))
        app = load_app_module(str(app_file), subject='application file')
        u = pxt.create_table('more_nums', {'x': pxt.Int, 's': pxt.String})
        u.add_computed_column(y=app.triple(u.x))

        # loading other_app unloads the other project modules, so the next table load imports them again
        load_app_module(str(other_file), subject='application file')
        reload_catalog()
        t = pxt.get_table('nums')
        t.insert([{'x': 2, 's': 'a'}])
        assert list(t.select(t.y, t.s.shout()).collect()) == [{'y': 4, 'shout': 'A'}]

        # helper_app raises after importing helper_udfs, which stays imported
        app_file.write_text(app_source + 'undefined_name\n', encoding='utf-8')
        load_app_module(str(other_file), subject='application file')
        reload_catalog()
        with pytest.raises(NameError, match='undefined_name'):
            pxt.get_table('more_nums')
        app_file.write_text(app_source, encoding='utf-8')
        reload_catalog()
        u = pxt.get_table('more_nums')
        u.insert([{'x': 2, 's': 'B'}])
        assert list(u.select(u.y, u.s.whisper()).collect()) == [{'y': 6, 'whisper': 'B'}]

    def test_query_param_in_aggregate(self, db_root: DatabaseRoot, is_data_versioned: bool) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'x': pxt.Int}, _is_data_versioned=is_data_versioned)
        t.insert({'x': i} for i in range(4))
        params = pxt.create_table(p('params'), {'k': pxt.Int}, _is_data_versioned=is_data_versioned)
        params.insert([{'k': 1}, {'k': 2}])

        @pxt.query
        def shifted_sum(k: int) -> pxt.Query:
            return t.select(pxtf.sum(t.x + k))

        res = params.order_by(params.k).select(r=shifted_sum(params.k)).collect()
        assert res['r'] == [10, 14]

        @pxt.query
        def sum_with_param(k: int) -> pxt.Query:
            return t.select(s=pxtf.sum(t.x), k=k)

        res = params.order_by(params.k).select(r=sum_with_param(params.k)).collect()
        assert res['r'] == [{'s': 6, 'k': 1}, {'s': 6, 'k': 2}]

        @pxt.query
        def sum_with_param_expr(k: int) -> pxt.Query:
            return t.select(s=pxtf.sum(t.x), adjusted=k + 1)

        res = params.order_by(params.k).select(r=sum_with_param_expr(params.k)).collect()
        assert res['r'] == [{'s': 6, 'adjusted': 2}, {'s': 6, 'adjusted': 3}]

        @pxt.query
        def grouped_sum_with_param_expr(k: int) -> pxt.Query:
            return t.group_by(t.x % 2).select(g=t.x % 2, s=pxtf.sum(t.x), scaled=k * 10).order_by(t.x % 2)

        res = params.order_by(params.k).select(r=grouped_sum_with_param_expr(params.k)).collect()
        assert res['r'] == [
            [{'g': 0, 's': 2, 'scaled': 10}, {'g': 1, 's': 4, 'scaled': 10}],
            [{'g': 0, 's': 2, 'scaled': 20}, {'g': 1, 's': 4, 'scaled': 20}],
        ]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_query2(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'query_text': pxt.String | None, 'i': pxt.Int | None}
        queries = pxt.create_table(p('queries'), schema)
        query_rows = [
            {'query_text': 'how much is the stock of AI companies up?', 'i': 1},
            {'query_text': 'what happened to the term machine learning?', 'i': 2},
        ]
        validate_update_status(queries.insert(query_rows), expected_rows=len(query_rows))

        chunks = pxt.create_table(p('test_doc_chunks'), {'text': pxt.String | None})
        chunks.insert(
            [
                {'text': 'the stock of artificial intelligence companies is up 1000%'},
                {
                    'text': (
                        'the term machine learning has fallen out of fashion now that AI has been '
                        'rehabilitated and is now the new hotness'
                    )
                },
                {'text': 'machine learning is a subset of artificial intelligence'},
                {'text': 'gas car companies are in danger of being left behind by electric car companies'},
            ]
        )

        @pxt.query
        def retrieval(s: str, n: int) -> pxt.Query:
            """simply returns 2 passages from the table"""
            return chunks.select(text=chunks.text).limit(2)

        assert_type_eq(retrieval.signature.return_type, pxt.Json[[{'text': pxt.String | None}]])

        res = queries.select(queries.i, out=retrieval(queries.query_text, queries.i)).collect()
        # a named select-list item: each row is a dict, not a bare string
        assert all(len(out) == 2 and all(isinstance(x, dict) for x in out) for out in res['out'])
        validate_update_status(queries.add_computed_column(chunks=retrieval(queries.query_text, queries.i)))
        assert queries.chunks.col_type == retrieval.signature.return_type.copy(nullable=True)
        res = queries.select(queries.i, queries.chunks).collect()
        assert all(len(c) == 2 and all(isinstance(x, dict) for x in c) for c in res['chunks'])

        reload_catalog()
        queries = pxt.get_table(p('queries'))
        res = queries.select(queries.chunks).collect()
        assert all(len(c) == 2 and all(isinstance(x, dict) for x in c) for c in res['chunks'])
        validate_update_status(queries.insert(query_rows), expected_rows=len(query_rows))
        res = queries.select(queries.chunks).collect()
        assert all(len(c) == 2 and all(isinstance(x, dict) for x in c) for c in res['chunks'])

        # an unnamed select-list item: each row is a bare string value
        @pxt.query
        def retrieval_scalar(s: str, n: int) -> pxt.Query:
            return chunks.select(chunks.text).limit(2)

        assert_type_eq(retrieval_scalar.signature.return_type, pxt.Json[[pxt.String | None]])
        res = queries.select(queries.i, out=retrieval_scalar(queries.query_text, queries.i)).collect()
        assert all(len(out) == 2 and all(isinstance(x, str) for x in out) for out in res['out'])

    # This tests a specific edge case where calling drop_dir() as the first action after a catalog reload can lead
    # to a circular initialization failure.
    # It is currently broken, because it depends on the order in which tables are being dropped, which in turn
    # depends on the order in which table ids are being returned by the query that identifies which tables to drop.
    # If 'tbl' is dropped before 'retrieval', we get an error when trying to drop 'retrieval' (it tries to load
    # the required TableVersion, which requires deserializing the value expr for the 'result' column, which
    # references 'view', which no longer exists).
    # TODO: find a general solution
    @pytest.mark.filterwarnings("ignore:The computed column 'result' in table 'retrieval' is no longer valid")
    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_query_over_view(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pxt.create_dir(p('test'))
        t = pxt.create_table(p('test/tbl'), {'a': pxt.String | None})
        v = pxt.create_view(p('test/view'), t, additional_columns={'text': pxt.String | None})

        @pxt.query
        def retrieve() -> pxt.Query:
            return v.select(v.text).limit(20)

        assert_type_eq(retrieve.signature.return_type, pxt.Json[[pxt.String | None]])

        retrieval = pxt.create_table(p('test/retrieval'), {'n': pxt.Int | None})
        retrieval.add_computed_column(result=retrieve())
        assert retrieval.result.col_type == retrieve.signature.return_type

        # Populate t (and hence v) with more rows than the limit, then verify that limit(20)
        # inside the query UDF is enforced when it runs as a view-column computation.
        t.insert([{'a': f's_{i}'} for i in range(30)])
        retrieval.insert(n=1)
        res = retrieval.select(retrieval.result).collect()
        assert len(res) == 1
        assert len(res[0]['result']) == 20

        reload_catalog()
        pxt.drop_dir(p('test'), force=True)

    def test_query_with_limit(self, test_tbl: pxt.Table) -> None:
        """@pxt.query bodies that use limit() with differently-shaped limit arguments."""
        t = test_tbl

        # limit(n) where n is a plain int parameter
        @pxt.query
        def q1(n: int) -> pxt.Query:
            return t.select(t.c4).limit(n)

        res = t.select(t.c4, result=q1(2)).collect()
        assert res[0]['result'] == [False, True]

        # array-valued rows
        @pxt.query
        def q4(n: int) -> pxt.Query:
            return t.select([2, 3, n]).limit(2)

        res = t.select(t.c4, result=q4(4)).limit(2).collect()
        assert res[0]['result'][0] == [2, 3, 4]

    def test_query_with_limit_errors(self, test_tbl: pxt.Table) -> None:
        """limit()/offset() reject non-(int constant | query parameter) arguments."""
        t = test_tbl

        # arithmetic on a query parameter is not allowed for limit
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='limit'):

            @pxt.query
            def q_arith(n: int) -> pxt.Query:
                return t.select(t.c4).limit(n + 1)

        # cast on a query parameter is not allowed for limit
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='limit'):

            @pxt.query
            def q_cast(n: bool) -> pxt.Query:
                return t.select(t.c4).limit(n.astype(pxt.Int | None))  # type: ignore[attr-defined]

        # column reference is not allowed for limit
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='limit'):
            t.select(t.c4).limit(t.c2)  # type: ignore[arg-type]

        # arithmetic on a query parameter is not allowed for offset
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='offset'):

            @pxt.query
            def q_off_arith(n: int) -> pxt.Query:
                return t.select(t.c4).limit(10, offset=n * 2)

        # cast on a query parameter is not allowed for offset
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='offset'):

            @pxt.query
            def q_off_cast(n: bool) -> pxt.Query:
                return t.select(t.c4).limit(10, offset=n.astype(pxt.Int | None))  # type: ignore[attr-defined]

        # column reference is not allowed for offset
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='offset'):
            t.select(t.c4).limit(10, offset=t.c2)  # type: ignore[arg-type]

        # negative int literal is rejected for offset
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='offset'):
            t.select(t.c4).limit(10, offset=-1)

        # non-int-typed query parameter is rejected for limit
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='limit'):

            @pxt.query
            def q_str_limit(n: str) -> pxt.Query:
                return t.select(t.c4).limit(n)  # type: ignore[arg-type]

        # non-int-typed query parameter is rejected for offset
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match='offset'):

            @pxt.query
            def q_str_offset(n: str) -> pxt.Query:
                return t.select(t.c4).limit(10, offset=n)  # type: ignore[arg-type]

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_query_json_mapper(self, db_root: DatabaseRoot, reload_tester: ReloadTester) -> None:
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'c1': pxt.Int | None, 'c2': pxt.Float | None})
        t_rows = [{'c1': i, 'c2': i + 0.5} for i in range(100)]
        validate_update_status(t.insert(t_rows), 100)

        @pxt.query
        def lt_x(x: int) -> pxt.Query:
            return t.where(t.c2 < x).select(t.c2, t.c1).order_by(t.c1)

        assert_type_eq(lt_x.signature.return_type, pxt.Json[[{'c2': pxt.Float | None, 'c1': pxt.Int | None}]])

        u = pxt.create_table(p('test2'), {'c': pxt.Json | None})
        u.add_computed_column(out=pxtf.map(u.c['*'], lambda x: lt_x(x)))
        u_rows = [{'c': [i, i + 1, i + 2]} for i in range(10)]
        validate_update_status(u.insert(u_rows), len(u_rows))
        _ = u.select(u.out).collect()

    def test_query_errors(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        schema: dict[str, Any] = {'a': pxt.Int | None, 'b': pxt.Int | None}
        t = pxt.create_table(p('test'), schema)
        rows = [{'a': i, 'b': i + 1} for i in range(100)]
        validate_update_status(t.insert(rows), expected_rows=len(rows))

        @pxt.query
        def c(x: int, y: int) -> pxt.Query:
            return t.order_by(t.a).where(t.a > x).select(c=t.a + y).limit(10)

        assert_type_eq(c.signature.return_type, pxt.Json[[{'c': pxt.Int | None}]])

        @pxt.query
        def num_matches(x: int) -> pxt.Query:
            return t.where(t.a > x).select(pxtf.count(t.a))

        @pxt.query
        def matches(x: int) -> pxt.Query:
            return t.where(t.a > x).select(t.a)

        # a call is an expression that evaluates to the query's result, not a query
        for method in ('collect', 'cursor', 'head'):
            with pxt_raises(
                pxt.ErrorCode.INVALID_EXPRESSION,
                match=re.escape(
                    f'c(...).{method}(): in an expression, a call to the `@pxt.query` function `c()` returns the '
                    "query's result, not a query."
                ),
                guide='queries',
            ):
                getattr(c(1, 2), method)()
            for fn in (num_matches, matches):
                with pytest.raises(AttributeError, match=rf'function `{fn.name}\(\)` returns the query.s result'):
                    getattr(fn(1), method)()
                assert not hasattr(fn(1), method)
        for fn in (num_matches, matches):
            assert not hasattr(fn(1), 'no_such_field')
        assert pxt.eval_udf(c, 1, 2) == [{'c': a + 2} for a in range(2, 12)]

        # a result field with the name of a Query method is accessible as an attribute
        @pxt.query
        def named_head(x: int) -> pxt.Query:
            return t.where(t.a == x).select(head=t.b)

        assert hasattr(named_head(1), 'head')
        assert t.where(t.a < 2).order_by(t.a).select(h=named_head(t.a).head).collect()['h'] == [[1], [2]]
        with pxt_raises(pxt.ErrorCode.INVALID_EXPRESSION, match=r'named_head\(\.\.\.\)\.head\(\):', guide='queries'):
            named_head(1).head()

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'retrieval_udf\(\): Parameter list cannot be empty\.'):
            pxt.retrieval_udf(t, parameters=[])
        assert pxt.eval_udf(pxt.retrieval_udf(t, parameters=['a']), 3) == [{'a': 3, 'b': 4}]

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match=r'unknown argument\(s\): params\.'):
            pxt.query(params=[pxt.Int])  # type: ignore[call-overload]

        # a Json argument is converted to the parameter's type when the query runs
        u = pxt.create_table(p('test_json'), {'j': pxt.Json})
        u.insert([{'j': 'abc'}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r"Query parameter 'x' takes a value of type Int:"):
            u.select(c(u.j, 2)).collect()

    # PXT-1343: a @pxt.query UDF's table is not in the operation's lock set
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    def test_query_udf_after_drop(self, db_root: DatabaseRoot) -> None:
        """Stored computed columns whose value_expr contains a @pxt.query UDF must remain loadable
        after the UDF's referenced column or table is dropped. The reload path must deserialize the
        stored Query without raising; affected columns become invalid, but the host table and views over it must still
        load."""
        p = db_root.make_catalog_path
        src = pxt.create_table(p('src'), {'id': pxt.Int, 'val': pxt.Int, 'extra': pxt.Int | None})
        validate_update_status(src.insert([{'id': i, 'val': i * 10, 'extra': i} for i in range(5)]), expected_rows=5)

        # Three query UDFs over src, each with a different stored Query shape:
        # - q_col: ColumnRef into a specific column that will be dropped
        # - q_tbl: ColumnRefs into columns of src; entire table will be dropped
        # - q_select_star: no ColumnRefs anywhere; only the from-clause references src
        @pxt.query
        def q_col(lower: int) -> pxt.Query:
            return src.where(src.val >= lower).select(src.extra)

        @pxt.query
        def q_tbl(lower: int) -> pxt.Query:
            return src.where(src.val >= lower).select(src.id, src.val)

        @pxt.query
        def q_select_star(n: int) -> pxt.Query:
            return src.select().limit(n)

        host = pxt.create_table(p('host'), {'threshold': pxt.Int})
        host.add_computed_column(rows_col=q_col(host.threshold))
        host.add_computed_column(rows_tbl=q_tbl(host.threshold))
        host.add_computed_column(rows_star=q_select_star(5))
        validate_update_status(host.insert([{'threshold': 20}]), expected_rows=1)

        host_view = pxt.create_view(p('host_view'), host)
        host_view.add_computed_column(rows_view=q_tbl(host_view.threshold))

        expected_rows_col = [2, 3, 4]
        expected_rows_tbl = [{'id': 2, 'val': 20}, {'id': 3, 'val': 30}, {'id': 4, 'val': 40}]
        expected_rows_star = [{'id': i, 'val': i * 10, 'extra': i} for i in range(5)]
        expected_host_row = {
            'threshold': 20,
            'rows_col': expected_rows_col,
            'rows_tbl': expected_rows_tbl,
            'rows_star': expected_rows_star,
        }
        expected_view_row = {**expected_host_row, 'rows_view': expected_rows_tbl}

        def assert_loads_and_is_invalid() -> None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', pxt.PixeltableWarning)
                host = pxt.get_table(p('host'))
                host_view = pxt.get_table(p('host_view'))
            # materialized values were stored on host/host_view at insert time and survive drops of src
            assert list(host.head()) == [expected_host_row]
            assert list(host_view.head()) == [expected_view_row]

            # new inserts fail because at least one computed column's UDF can no longer be evaluated
            # - local catalog: marks the column invalid when the catalog reloads and rejects the insert
            # - proxy: surfaces the dropped dependency at insert time
            with pytest.raises(pxt.Error) as exc_info:
                host.insert([{'threshold': 30}])
            msg = str(exc_info.value)
            assert 'currently invalid' in msg or 'was dropped' in msg, msg

        # phase 1: drop a column referenced by one of the UDFs; src itself remains
        src.drop_column('extra')
        reload_catalog()
        assert_loads_and_is_invalid()

        # phase 2: drop the entire table referenced by all three UDFs
        pxt.drop_table(p('src'), force=True)
        reload_catalog()
        assert_loads_and_is_invalid()

    @staticmethod
    @pxt.udf
    def binding_test_udf(p1: str, p2: str, p3: str, p4: str = 'default') -> str:
        return f'{p1} {p2} {p3} {p4}'

    def test_partial_binding(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pb1 = self.binding_test_udf.using(p2='y')
        pb2 = self.binding_test_udf.using(p1='x', p3='z')
        pb3 = self.binding_test_udf.using(p1='x', p2='y', p3='z')
        assert pb1.arity == 3
        assert pb2.arity == 2
        assert pb3.arity == 1
        assert len(pb1.signatures[0].required_parameters) == 2
        assert len(pb2.signatures[0].required_parameters) == 1
        assert len(pb3.signatures[0].required_parameters) == 0
        assert pb2.signatures[0].required_parameters[0].name == 'p2'

        t = pxt.create_table(p('test'), {'c1': pxt.String | None, 'c2': pxt.String | None, 'c3': pxt.String | None})
        t.insert(c1='a', c2='b', c3='c')
        t.add_computed_column(pb1=pb1(t.c1, t.c3))
        t.add_computed_column(pb2=pb2(t.c2))
        t.add_computed_column(pb3=pb3(p4='changed'))
        res = t.select(t.pb1, t.pb2, t.pb3).collect()
        assert res[0] == {'pb1': 'a y c default', 'pb2': 'x b z default', 'pb3': 'x y z changed'}

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            self.binding_test_udf.using(non_param='a')
        assert 'Unknown parameter: non_param' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION) as exc_info:
            self.binding_test_udf.using(p1=t.c1)
        assert "Expected a constant value for parameter 'p1' in call to .using()" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH) as exc_info:
            self.binding_test_udf.using(p1=5)
        assert "Expected type `String` for parameter 'p1'; got `Int`" in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='missing a required argument'):
            _ = pb1(p1='a')

    def test_nested_partial_binding(self, db_root: DatabaseRoot) -> None:
        p = db_root.make_catalog_path
        pb1 = self.binding_test_udf.using(p2='y')
        pb2 = pb1.using(p1='x')
        pb3 = pb2.using(p3='z')
        assert pb1.arity == 3
        assert pb2.arity == 2
        assert pb3.arity == 1
        assert len(pb1.signatures[0].required_parameters) == 2
        assert len(pb2.signatures[0].required_parameters) == 1
        assert len(pb3.signatures[0].required_parameters) == 0
        assert pb2.signatures[0].required_parameters[0].name == 'p3'

        t = pxt.create_table(p('test'), {'c1': pxt.String | None, 'c2': pxt.String | None, 'c3': pxt.String | None})
        t.insert(c1='a', c2='b', c3='c')
        t.add_computed_column(pb1=pb1(t.c1, t.c3))
        t.add_computed_column(pb2=pb2(t.c3))
        t.add_computed_column(pb3=pb3(p4='changed'))
        res = t.select(t.pb1, t.pb2, t.pb3).collect()
        assert res[0] == {'pb1': 'a y c default', 'pb2': 'x y c default', 'pb3': 'x y z changed'}

    @staticmethod
    @pxt.udf
    def crt_test_udf(a: int, b: int, c: int = 5) -> pxt.Array[pxt.Int]:
        return np.ones((b, c)) * a

    @pytest.mark.db_roots(
        'local', reason='exercises a UDF conditional_return_type defined as a client-process-local class attribute'
    )
    def test_conditional_return_type(self, uses_db: None) -> None:
        f = self.crt_test_udf

        @f.conditional_return_type
        def _(b: int, c: int) -> ts.ColumnType:
            return ts.ArrayType(shape=(b, c), dtype=ts.IntType())

        assert f.signature.return_type == ts.ArrayType(dtype=ts.IntType())
        assert f(3, 7).col_type == ts.ArrayType(shape=(7, 5), dtype=ts.IntType())
        assert f(3, 7, 2).col_type == ts.ArrayType(shape=(7, 2), dtype=ts.IntType())

        g = f.using(b=7)
        assert g.signature.return_type == ts.ArrayType(dtype=ts.IntType())
        assert g(3).col_type == ts.ArrayType(shape=(7, 5), dtype=ts.IntType())
        assert g(3, 2).col_type == ts.ArrayType(shape=(7, 2), dtype=ts.IntType())

        h = g.using(c=2)
        assert h.signature.return_type == ts.ArrayType(shape=(7, 2), dtype=ts.IntType())
        assert h(3).col_type == ts.ArrayType(shape=(7, 2), dtype=ts.IntType())

    @staticmethod
    @pxt.expr_udf
    def add1(x: int) -> int:
        return x + 1

    @staticmethod
    @pxt.expr_udf
    def add2(x: int, y: int) -> int:
        return x + y

    @staticmethod
    @pxt.expr_udf
    def add2_with_default(x: int, y: int = 1) -> int:
        return x + y

    def test_expr_udf(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        t.add_computed_column(other_int=t.c2 + 5)

        res1 = t.select(out=self.add1(t.c2)).order_by(t.c2).collect()
        res2 = t.select(t.c2 + 1).order_by(t.c2).collect()
        assert_resultset_eq(res1, res2)

        # return type inferred from expression
        res1 = t.select(out=self.add2(t.c2, t.c2)).order_by(t.c2).collect()
        res2 = t.select(t.c2 * 2).order_by(t.c2).collect()
        assert_resultset_eq(res1, res2)

        # multiple evaluations of the same expr_udf in the same computation
        res1 = t.select(out1=self.add1(t.c2), out2=self.add1(t.other_int)).order_by(t.c2).collect()
        res2 = t.select(t.c2 + 1, t.other_int + 1).order_by(t.c2).collect()
        assert_resultset_eq(res1, res2)

        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='missing a required argument'):
            _ = t.select(self.add1(y=t.c2)).collect()

        with pxt_raises(pxt.ErrorCode.INVALID_TYPE, guide='udfs') as exc_info:
            # parameter types cannot be inferred
            @pxt.expr_udf
            def add1(x, y) -> int:  # type: ignore[no-untyped-def]
                return x + y

        assert 'cannot infer pixeltable type' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED) as exc_info:
            # missing param types
            @pxt.expr_udf(param_types=[ts.IntType()])
            def add1(x, y) -> int:  # type: ignore[no-untyped-def]
                return x + y

        assert "missing type for parameter 'y'" in str(exc_info.value).lower()

        with pytest.raises(TypeError, match='takes 0 positional arguments'):
            # signature has correct parameter kind
            @pxt.expr_udf
            def add1(*, x: int) -> int:
                return x

            _ = t.select(add1(t.c2)).collect()

        res1 = t.select(out=self.add2_with_default(t.c2)).order_by(t.c2).collect()
        res2 = t.select(out=self.add2(t.c2, 1)).order_by(t.c2).collect()
        assert_resultset_eq(res1, res2)

    def test_expr_udf_method_property(self, test_tbl: pxt.Table) -> None:
        t = test_tbl

        # is_method: receiver-form `t.c2._expr_method_plus5()` matches function-form
        res_recv = t.select(out=t.c2._expr_method_plus5()).order_by(t.c2).collect()
        res_func = t.select(out=_expr_method_plus5(t.c2)).order_by(t.c2).collect()
        res_inline = t.select(out=t.c2 + 5).order_by(t.c2).collect()
        assert_resultset_eq(res_recv, res_func)
        assert_resultset_eq(res_recv, res_inline)

        # is_property: receiver-form `t.c2._expr_property_double` (no parens) matches function-form
        res_prop = t.select(out=t.c2._expr_property_double).order_by(t.c2).collect()
        res_inline2 = t.select(out=t.c2 * 2).order_by(t.c2).collect()
        assert_resultset_eq(res_prop, res_inline2)

    def test_expr_udf_error(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        # a failure inside an expr_udf reports the exception that failed
        status = t.add_computed_column(out=_checked_plus_one(t.c2), on_error='ignore')
        assert status.num_excs == 10
        res = t.where(t.c2 == 3).select(t.out, errortype=t.out.errortype, errormsg=t.out.errormsg).collect()
        assert res[0] == {'out': None, 'errortype': 'ValueError', 'errormsg': 'unlucky 3'}
        assert pxt.eval_udf(_checked_plus_one, 4) == 5
        with pytest.raises(ValueError, match='unlucky 13'):
            pxt.eval_udf(_checked_plus_one, 13)

    def test_expr_udf_method_errors(self) -> None:
        # is_method and is_property are mutually exclusive
        with pytest.raises(pxt.Error, match='Cannot specify both `is_method` and `is_property`'):

            @pxt.expr_udf(is_method=True, is_property=True)
            def bad1(x: int) -> int:
                return x

        # is_method requires the function to live in a module (has self_path)
        with pytest.raises(pxt.Error, match='must live in a module'):
            pxt.expr_udf(is_method=True)(lambda x: x)

        # unknown kwargs are rejected
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match=r'Invalid @expr_udf decorator kwargs: bogus\.'):

            @pxt.expr_udf(bogus=True)  # type: ignore[call-overload]
            def bad2(x: int) -> int:
                return x

    # Test that various invalid udf definitions generate
    # correct error messages.
    def test_invalid_udfs(self) -> None:
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:

            @pxt.udf
            def udf1(name: Batch[str]) -> str:
                return ''

        assert 'batched parameters in udf, but no `batch_size` given' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION) as exc_info:

            @pxt.udf(batch_size=32)
            def udf2(name: Batch[str]) -> str:
                return ''

        assert 'batch_size is specified; Python return type must be a `Batch`' in str(exc_info.value)

        with pxt_raises(pxt.ErrorCode.INVALID_TYPE, guide='udfs') as exc_info:

            @pxt.udf
            def udf3(name: str) -> np.ndarray | None:
                return None

        assert 'cannot infer pixeltable return type' in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.INVALID_TYPE, guide='udfs') as exc_info:

            @pxt.udf
            def udf4(array: np.ndarray) -> str:
                return ''

        assert "cannot infer pixeltable type for parameter 'array'" in str(exc_info.value).lower()

        with pxt_raises(pxt.ErrorCode.INVALID_TYPE, guide='udfs') as exc_info:

            @pxt.udf
            def udf5(name: str, untyped) -> str:  # type: ignore[no-untyped-def]
                return ''

        assert "cannot infer pixeltable type for parameter 'untyped'" in str(exc_info.value).lower()

        with pytest.raises(ValueError) as v_exc_info:

            @udf6.conditional_return_type
            def _(wrong_param: str) -> ts.ColumnType:
                return ts.StringType()

        assert '`wrong_param` that is not in a signature' in str(v_exc_info.value).lower()

        with pxt_raises(
            pxt.ErrorCode.FUNCTION_ALREADY_EXISTS,
            match=re.escape('A UDF with that name already exists: tests.module_with_duplicate_udf.duplicate_udf'),
        ):
            from .module_with_duplicate_udf import duplicate_udf  # noqa: F401

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match=r'Invalid @udf decorator kwargs: batchsize\.'):

            @pxt.udf(batchsize=16)  # type: ignore[call-overload]
            def udf11(name: str) -> str:
                return name

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match=r'Unexpected @udf decorator arguments\.'):

            @pxt.udf(16)  # type: ignore[call-overload]
            def udf12(name: str) -> str:
                return name

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match=r'Invalid @uda decorator kwargs: window\.'):

            @pxt.uda(window=True)  # type: ignore[call-overload]
            class uda1(pxt.Aggregator):
                def update(self, val: int) -> None:
                    pass

                def value(self) -> int:
                    return 0

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match=r'Unexpected @uda decorator arguments\.'):

            @pxt.uda(16)  # type: ignore[call-overload]
            class uda2(pxt.Aggregator):
                def update(self, val: int) -> None:
                    pass

                def value(self) -> int:
                    return 0

        # bad default value
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Default value for parameter 'c' has type `String`, which is not of type `Float`: ''",
        ):

            @pxt.udf
            def f1(a: int, b: float, c: float = '') -> float:  # type: ignore[assignment]
                return a + b + c

        # missing param type
        with pxt_raises(
            pxt.ErrorCode.INVALID_TYPE, match="Cannot infer pixeltable type for parameter 'c'", guide='udfs'
        ):

            @pxt.udf
            def f1(a: int, b: float, c='') -> float:  # type: ignore[no-untyped-def]
                return a + b + c

        # bad parameter name
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="'group_by' is a reserved parameter name"):

            @pxt.udf
            def f1(group_by: int) -> int:
                return group_by

        # bad parameter name
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="'order_by' is a reserved parameter name"):

            @pxt.udf
            def f1(order_by: int) -> int:
                return order_by

        # bad parameter name
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match="'_int_param': parameters starting with '_' are reserved"
        ):

            @pxt.udf
            def f1(_int_param: int) -> int:
                return _int_param

    def test_udf_docstring(self) -> None:
        assert self.func.__doc__ == 'A UDF.'
        assert self.agg.__doc__ == 'An aggregator.'

    @pxt.udf
    def overloaded_udf(x: str, y: str, z: str = 'a') -> str:  # noqa: N805
        return x + y

    @staticmethod
    @overloaded_udf.overload
    def _(x: int, y: int, z: str = 'a') -> int:
        return x + y + 1

    @staticmethod
    @overloaded_udf.overload
    def _(x: float, y: float) -> float:
        return x + y + 2.0

    @staticmethod
    @pxt.udf(type_substitutions=({T: str}, {T: int}, {T: float}))
    def typevar_udf(x: T, y: T, z: str = 'a') -> T:
        return x + y  # type: ignore[operator]

    def test_overloaded_udf(self, test_tbl: pxt.Table, reload_tester: ReloadTester) -> None:
        t = test_tbl
        fc_str = self.overloaded_udf(t.c1, t.c1)
        fc_int = self.overloaded_udf(t.c2, t.c2)
        fc_float = self.overloaded_udf(t.c3, t.c3)

        # Check that the correct signature is selected for various argument types
        assert len(self.overloaded_udf.signatures) == 3
        assert fc_str.fn.signature == self.overloaded_udf.signatures[0]
        assert fc_str.col_type.is_string_type()
        assert fc_int.fn.signature == self.overloaded_udf.signatures[1]
        assert fc_int.col_type.is_int_type()
        assert fc_float.fn.signature == self.overloaded_udf.signatures[2]
        assert fc_float.col_type.is_float_type()

        from pixeltable.functions.string import format

        # Check that the correct Python function is invoked for each signature
        res = t.select(fc_str, fc_int, fc_float).order_by(t.c2).collect()
        res_direct = t.select(format('{0}{1}', t.c1, t.c1), t.c2 + t.c2 + 1, t.c3 + t.c3 + 2.0).order_by(t.c2).collect()
        assert_resultset_eq(res, res_direct)

        validate_update_status(t.add_computed_column(fc_str=fc_str))
        validate_update_status(t.add_computed_column(fc_int=fc_int))
        validate_update_status(t.add_computed_column(fc_float=fc_float))
        res_cc = reload_tester.run_query(t.select(t.fc_str, t.fc_int, t.fc_float).order_by(t.c2))
        assert_resultset_eq(res_cc, res_direct)

        # Check that .using() works correctly with overloaded UDFs: it should keep only the
        # signatures for which the substitution is valid
        fn = self.overloaded_udf.using(z='b')
        fc_str2 = fn(t.c1, t.c1)
        fc_int2 = fn(t.c2, t.c2)

        assert len(fn.signatures) == 2
        assert fc_str2.fn.signature == fn.signatures[0]
        assert fc_str2.col_type.is_string_type()
        assert fc_int2.fn.signature == fn.signatures[1]
        assert fc_int2.col_type.is_int_type()

        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='has no matching signature'):
            fn(t.c3, t.c3)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'has no matching signature for arguments to using\(\) \(z\); expected one of',
        ):
            self.overloaded_udf.using(z=17)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'has no matching signature for arguments to using\(\) \(z, api_key\); expected one of',
        ):
            self.overloaded_udf.using(z='b', api_key='sk-123')

        res = t.select(fc_str2, fc_int2).order_by(t.c2).collect()
        res_direct = t.select(format('{0}{1}', t.c1, t.c1), t.c2 + t.c2 + 1).order_by(t.c2).collect()
        assert_resultset_eq(res, res_direct)

        validate_update_status(t.add_computed_column(fc_str2=fc_str2))
        validate_update_status(t.add_computed_column(fc_int2=fc_int2))
        res_cc = reload_tester.run_query(t.select(t.fc_str2, t.fc_int2).order_by(t.c2))
        assert_resultset_eq(res_cc, res_direct)

        fc_str3 = self.typevar_udf(t.c1, t.c1)
        fc_int3 = self.typevar_udf(t.c2, t.c2)
        fc_float3 = self.typevar_udf(t.c3, t.c3)

        assert len(self.typevar_udf.signatures) == 3
        assert fc_str3.fn.signature == self.typevar_udf.signatures[0]
        assert fc_str3.col_type.is_string_type()
        assert fc_int3.fn.signature == self.typevar_udf.signatures[1]
        assert fc_int3.col_type.is_int_type()
        assert fc_float3.fn.signature == self.typevar_udf.signatures[2]
        assert fc_float3.col_type.is_float_type()

        res = t.select(fc_str3, fc_int3, fc_float3).order_by(t.c2).collect()
        res_direct = t.select(format('{0}{1}', t.c1, t.c1), t.c2 + t.c2, t.c3 + t.c3).order_by(t.c2).collect()
        assert_resultset_eq(res, res_direct)

        validate_update_status(t.add_computed_column(fc_str3=fc_str3))
        validate_update_status(t.add_computed_column(fc_int3=fc_int3))
        validate_update_status(t.add_computed_column(fc_float3=fc_float3))
        res_cc = reload_tester.run_query(t.select(t.fc_str3, t.fc_int3, t.fc_float3).order_by(t.c2))
        assert_resultset_eq(res_cc, res_direct)

        reload_tester.run_reload_test()

    @pxt.uda
    class overloaded_uda(pxt.Aggregator):
        def __init__(self) -> None:
            self.sum = ''

        def update(self, x: str) -> None:
            self.sum += x

        def value(self) -> str:
            return self.sum

    @overloaded_uda.overload
    class _(pxt.Aggregator):  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.sum = 0

        def update(self, x: int) -> None:
            self.sum += x + 1

        def value(self) -> int:
            return self.sum

    @overloaded_uda.overload
    class _(pxt.Aggregator):  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.sum = 0.0

        def update(self, x: float) -> None:
            self.sum += x + 2.0

        def value(self) -> float:
            return self.sum

    @pxt.uda(type_substitutions=({T: str}, {T: int}, {T: float}))  # type: ignore[misc]
    class typevar_uda(pxt.Aggregator, typing.Generic[T]):
        max: T | None

        def __init__(self) -> None:
            self.max = None

        def update(self, x: T) -> None:
            if self.max is None or x > self.max:  # type: ignore[operator]
                self.max = x

        def value(self) -> T:
            return self.max

    def test_overloaded_uda(self, test_tbl: pxt.Table) -> None:
        t = test_tbl
        fc_str = self.overloaded_uda(t.c1)
        fc_int = self.overloaded_uda(t.c2)
        fc_float = self.overloaded_uda(t.c3)

        # Check that the correct signature is selected for various argument types
        assert len(self.overloaded_uda.signatures) == 3
        assert fc_str.fn.signature == self.overloaded_uda.signatures[0]
        assert fc_str.col_type.is_string_type()
        assert fc_int.fn.signature == self.overloaded_uda.signatures[1]
        assert fc_int.col_type.is_int_type()
        assert fc_float.fn.signature == self.overloaded_uda.signatures[2]
        assert fc_float.col_type.is_float_type()

        res = t.order_by(t.c2).select(c1=fc_str, c2=fc_int, c3=fc_float).collect()
        res_direct = t.order_by(t.c2).select(t.c1, t.c2, t.c3).collect()
        assert len(res) == 1
        assert res[0] == {
            'c1': ''.join(res_direct['c1']),
            'c2': sum(res_direct['c2']) + len(res_direct['c2']),
            'c3': sum(res_direct['c3']) + 2.0 * len(res_direct['c3']),
        }

        fc_str2 = self.typevar_uda(t.c1)
        fc_int2 = self.typevar_uda(t.c2)
        fc_float2 = self.typevar_uda(t.c3)

        assert len(self.typevar_uda.signatures) == 3
        assert fc_str2.fn.signature == self.typevar_uda.signatures[0]
        assert fc_str2.col_type.is_string_type()
        assert fc_int2.fn.signature == self.typevar_uda.signatures[1]
        assert fc_int2.col_type.is_int_type()
        assert fc_float2.fn.signature == self.typevar_uda.signatures[2]
        assert fc_float2.col_type.is_float_type()

        res = t.order_by(t.c2).select(c1=fc_str2, c2=fc_int2, c3=fc_float2).collect()
        res_direct = t.order_by(t.c2).select(t.c1, t.c2, t.c3).collect()
        assert len(res) == 1
        assert res[0] == {'c1': max(res_direct['c1']), 'c2': max(res_direct['c2']), 'c3': max(res_direct['c3'])}

    def test_constants(self, db_root: DatabaseRoot) -> None:
        """
        Test UDFs with default values and/or constant arguments that are not JSON serializable.
        """
        p = db_root.make_catalog_path

        t = pxt.create_table(p('test1'), {'ts1': pxt.Timestamp | None})
        t.add_computed_column(seconds_since_epoch=udf_with_timestamp_constants(t.ts1))
        t.add_computed_column(seconds_since_2000=udf_with_timestamp_constants(t.ts1, ts2=datetime(2000, 1, 1)))

        t = pxt.create_table(p('test2'), {'a': pxt.Array[pxt.Float, (6,)] | None})
        t.add_computed_column(add_one=udf_with_array_constants(t.a))
        t.add_computed_column(add_zeros=udf_with_array_constants(t.a, b=np.zeros(6, dtype=np.float32)))

        reload_catalog()

    @pytest.mark.db_roots(
        'local', reason='swaps UDF code in the client process across catalog reloads; not visible to the daemon'
    )
    @pytest.mark.parametrize('as_kwarg', [False, True])
    def test_udf_evolution(self, as_kwarg: bool, uses_db: None) -> None:
        """
        Tests that code changes to UDFs that are backward-compatible with the code pattern in a stored computed
        column are accepted by Pixeltable.

        The test operates by instantiating a computed column with the UDF `evolving_udf`, then repeatedly
        monkey-patching `evolving_udf` with different signatures and checking that they new signatures are
        accepted by Pixeltable.

        The test runs two ways:
        - with the UDF invoked using a positional argument: `evolving_udf(t.c1)`
        - with the UDF invoked using a keyword argument: `evolving_udf(a=t.c1)`

        We also test that backward-incompatible changes raise appropriate warnings and errors. Because the
        error messages are lengthy and complex, we match against the entire fully-baked error string, to ensure
        that they remain comprehensible after future refactorings.
        """
        import tests.test_function  # noqa: PLW0406

        t = pxt.create_table('test', {'c1': pxt.String | None})
        t.insert(c1='xyz')

        def mimic(fn: func.CallableFunction) -> None:
            """Monkey-patches `tests.test_function.evolving_udf` with the given function."""
            tests.test_function.evolving_udf = func.CallableFunction(
                fn.signatures, fn.py_fns, 'tests.test_function.evolving_udf'
            )

        def reload_and_validate_table(validation_error: str | None = None, has_result_column: bool = True) -> None:
            reload_catalog()

            t: pxt.Table
            # Ensure a warning is generated when the table is accessed, if appropriate
            if validation_error is None:
                with warnings.catch_warnings():  # Ensure no warning is displayed
                    warnings.simplefilter('error', pxt.PixeltableWarning)
                    t = pxt.get_table('test')
            else:
                with pytest.warns(pxt.PixeltableWarning, match=warning_regex(validation_error)):
                    t = pxt.get_table('test')
                with warnings.catch_warnings():  # Ensure the warning is only displayed once
                    warnings.simplefilter('error', pxt.PixeltableWarning)
                    _ = pxt.get_table('test')

            # Ensure the table can be queried even if there are invalid columns
            if has_result_column:
                assert list(t.head()) == [{'c1': 'xyz', 'result': None}]
            else:
                assert list(t.head()) == [{'c1': 'xyz'}]

            # Ensure that inserting or updating raises an error if there is an invalid column
            if validation_error is None:
                with warnings.catch_warnings():
                    warnings.simplefilter('error', pxt.PixeltableWarning)
                    t.insert(c1='abc')
                    t.where(t.c1 == 'abc').update({'c1': 'def'})
                    t.where(t.c1 == 'def').delete()
            else:
                with pxt_raises(pxt.ErrorCode.INVALID_STATE, match=insert_error_regex(validation_error), guide='udfs'):
                    t.insert(c1='abc')
                with pxt_raises(pxt.ErrorCode.INVALID_STATE, match=update_error_regex(validation_error), guide='udfs'):
                    t.where(t.c1 == 'xyz').update({'c1': 'def'})

        def warning_regex(msg: str) -> str:
            regex = '\n'.join(
                [
                    re.escape("The computed column 'result' in table 'test' is no longer valid."),
                    re.escape(msg),
                    re.escape(
                        'You can continue to query existing data from this column, '
                        'but evaluating it on new data will raise an error.'
                    ),
                ]
            )
            return '(?s)' + regex

        def insert_error_regex(msg: str) -> str:
            regex = '\n'.join(
                [
                    re.escape(
                        "Data cannot be inserted into the Table 'test',\n"
                        "because the column 'result' is currently invalid:"
                    ),
                    re.escape(msg),
                ]
            )
            return '(?s)' + regex

        def update_error_regex(msg: str) -> str:
            regex = '.*'.join(
                [
                    re.escape(
                        "Data cannot be updated in the Table 'test',\nbecause the column 'result' is currently invalid:"
                    ),
                    re.escape(msg),
                ]
            )
            return '(?s)' + regex

        db_params = '(a: pxt.String | None)' if as_kwarg else '(pxt.String | None)'
        signature_error = dedent(
            f"""
            The signature stored in the database for a UDF call to `tests.test_function.evolving_udf` no longer
            matches its signature as currently defined in the code. This probably means that the
            code for `tests.test_function.evolving_udf` has changed in a backward-incompatible way.
            Signature of UDF call in the database: {db_params} -> pxt.Array[float32] | None
            Signature of UDF as currently defined in code: {{params}} -> pxt.Array[float32] | None
            """
        ).strip()
        return_type_error = dedent(
            """
            The return type stored in the database for a UDF call to `tests.test_function.evolving_udf` no longer
            matches its return type as currently defined in the code. This probably means that the
            code for `tests.test_function.evolving_udf` has changed in a backward-incompatible way.
            Return type of UDF call in the database: Array[float32] | None
            Return type of UDF as currently defined in code: {return_type}
            """
        ).strip()

        @pxt.udf(_force_stored=True)
        def udf_base_version(a: str, b: int = 3) -> pxt.Array[pxt.Float] | None:
            return None

        mimic(udf_base_version)
        if as_kwarg:
            t.add_computed_column(result=tests.test_function.evolving_udf(a=t.c1))
        else:
            t.add_computed_column(result=tests.test_function.evolving_udf(t.c1))

        # Change type of an unused optional parameter; this works in all cases
        @pxt.udf(_force_stored=True)
        def udf_version_2(a: str, b: str = 'x') -> pxt.Array[pxt.Float] | None:
            return None

        mimic(udf_version_2)
        reload_and_validate_table()

        # Rename the parameter; this works only if the UDF was invoked with a positional argument
        @pxt.udf(_force_stored=True)
        def udf_version_3(c: str, b: str = 'x') -> pxt.Array[pxt.Float] | None:
            return None

        mimic(udf_version_3)
        if as_kwarg:
            reload_and_validate_table(validation_error=signature_error.format(params='(c: pxt.String, b: pxt.String)'))
        else:
            reload_and_validate_table()

        # Change the parameter from fixed to variadic; this works only if the UDF was invoked with a positional
        # argument
        @pxt.udf(_force_stored=True)
        def udf_version_4(*a: str) -> pxt.Array[pxt.Float] | None:
            return None

        mimic(udf_version_4)
        if as_kwarg:
            reload_and_validate_table(validation_error=signature_error.format(params='(*a)'))
        else:
            reload_and_validate_table()

        # Narrow the return type; this works in all cases
        @pxt.udf(_force_stored=True)
        def udf_version_5(a: str, b: int = 3) -> pxt.Array[pxt.Float, (512,)] | None:
            return None

        mimic(udf_version_5)
        reload_and_validate_table()

        # Change the type of the parameter to something incompatible; this fails in all cases
        @pxt.udf(_force_stored=True)
        def udf_version_6(a: float, b: int = 3) -> pxt.Array[pxt.Float] | None:
            return None

        mimic(udf_version_6)
        reload_and_validate_table(validation_error=signature_error.format(params='(a: pxt.Float, b: pxt.Int)'))

        # Widen the return type; this fails in all cases
        @pxt.udf(_force_stored=True)
        def udf_version_7(a: str, b: int = 3) -> pxt.Array | None:
            return None

        mimic(udf_version_7)
        reload_and_validate_table(validation_error=return_type_error.format(return_type='Array | None'))

        # Add a poison parameter; this works only if the UDF was invoked with a keyword argument
        @pxt.udf(_force_stored=True)
        def udf_version_8(c: float = 5.0, a: str = '', b: int = 3) -> pxt.Array[pxt.Float] | None:
            return None

        mimic(udf_version_8)
        if as_kwarg:
            reload_and_validate_table()
        else:
            reload_and_validate_table(
                validation_error=signature_error.format(params='(c: pxt.Float, a: pxt.String, b: pxt.Int)')
            )

        # Widen a parameter type; this works in all cases
        # (This also tests scalar -> JSON parameter widening)
        @pxt.udf(_force_stored=True)
        def udf_version_9(a: pxt.Json, b: int = 3) -> pxt.Array[pxt.Float] | None:
            return None

        mimic(udf_version_9)
        reload_and_validate_table()

        # Make the function into a non-UDF
        tests.test_function.evolving_udf = lambda x: x  # type: ignore[assignment]
        validation_error = (
            'The UDF `tests.test_function.evolving_udf` cannot be located, because\n'
            'the symbol `tests.test_function.evolving_udf` is no longer a UDF. (Was the `@pxt.udf` decorator removed?)'
        )
        reload_and_validate_table(validation_error=validation_error)

        # Remove the function entirely
        del tests.test_function.evolving_udf
        validation_error = (
            'The UDF `tests.test_function.evolving_udf` cannot be located, because\n'
            'the symbol `tests.test_function.evolving_udf` no longer exists. (Was the UDF moved or renamed?)'
        )
        reload_and_validate_table(validation_error=validation_error)

        # Now drop the column that references the invalid UDF
        t.drop_column('result')
        reload_and_validate_table(has_result_column=False)

        # Test that we get the same warnings when the computed column is on a view.
        # TODO: These do not currently work.
        # pxt.drop_table('test')
        # t = pxt.create_table('test', {'c1': pxt.String})
        # t.insert(c1='xyz')
        # v = pxt.create_view('view', t)
        # mimic(udf_base_version)
        # if as_kwarg:
        #     v.add_computed_column(result=tests.test_function.evolving_udf(a=t.c1))
        # else:
        #     v.add_computed_column(result=tests.test_function.evolving_udf(t.c1))

        # mimic(udf_version_6)
        # reload_and_validate_table(validation_error=signature_error.format(params='(a: pxt.Float, b: pxt.Int)'))

        # mimic(udf_version_7)
        # reload_and_validate_table(validation_error=return_type_error.format(return_type='Array | None'))

    @pytest.mark.db_roots(
        'local',
        reason='patches a UDF signature in the client process across catalog reloads; not visible to the daemon',
    )
    def test_typed_dict_return_type_evolution(self, uses_db: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        A computed column stays valid when the TypedDict return type of its UDF gains an optional key (as when a
        provider SDK adds a field to a response): dict schemas are open, so the stored return type is still a
        supertype of the one in the code.
        """
        udf = udf_with_typed_dict_result
        stored_type = ts.JsonType(ts.JsonType.TypeSchema({'label': ts.StringType()}))
        t = pxt.create_table('test', {'label': pxt.String})
        with monkeypatch.context() as m:
            # create the column with the return type that the UDF had before it gained the 'score' key
            m.setattr(udf.signature, 'return_type', stored_type)
            t.add_computed_column(result=udf(t.label))
        assert t.result.col_type.matches(stored_type)

        reload_catalog()
        with warnings.catch_warnings():
            warnings.simplefilter('error', pxt.PixeltableWarning)
            t = pxt.get_table('test')
        assert t.result.col_type.matches(stored_type)
        t.insert(label='a')
        res = t.select(t.result, score=t.result.score).collect()
        assert res['result'] == [{'label': 'a', 'score': 0.5}]
        assert res['score'] == [0.5]

    def test_typed_dict_param_literals(self, db_root: DatabaseRoot) -> None:
        # a literal default that omits an optional key conforms to the parameter type
        @pxt.udf(_force_stored=True)
        def transform(x: int, options: TypedDictOptions = {'offset': 1}) -> int:  # noqa: B006
            return x * options.get('scale', 1) + options['offset']

        t = pxt.create_table(db_root.make_catalog_path('test'), {'x': pxt.Int})
        t.insert(x=2)
        assert t.select(out=transform(t.x)).collect()['out'] == [3]

        # so does a literal passed to .using(), including one with keys that the parameter type doesn't declare
        assert t.select(out=transform.using(options={'offset': 5})(t.x)).collect()['out'] == [7]
        scaled = transform.using(options={'offset': 5, 'scale': 3, 'note': 'x'})
        assert t.select(out=scaled(t.x)).collect()['out'] == [11]

        # a literal that lacks a required key does not
        with pxt_raises(pxt.ErrorCode.TYPE_MISMATCH, match="Expected type .* for parameter 'options'"):
            transform.using(options={'scale': 3})
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Default value for parameter 'options'"):

            @pxt.udf
            def bad_default(x: int, options: TypedDictOptions = {'scale': 3}) -> int:  # type: ignore[typeddict-item]  # noqa: B006
                return x

    @pytest.mark.db_roots(
        'local', reason='patches a client-process-local UDF to raise on catalog load; not visible to the daemon'
    )
    def test_udf_import_error(self, uses_db: None) -> None:
        """
        Tests that the Pixeltable catalog loads successfully when a function's conditional_return_type() method
        raises an ImportError. (The affected UDF will be unusable for new inserts, but the table will be loadable
        and queryable as with any other evolution error.)
        """
        import tests.test_function  # noqa: PLW0406

        def mimic(fn: func.CallableFunction) -> None:
            """Monkey-patches `tests.test_function.evolving_udf` with the given function."""
            tests.test_function.evolving_udf = func.CallableFunction(
                fn.signatures, fn.py_fns, 'tests.test_function.evolving_udf'
            )
            tests.test_function.evolving_udf._conditional_return_type = fn._conditional_return_type

        @pxt.udf(_force_stored=True)
        def udf_base_version(a: str, b: str) -> pxt.Array[(None,), pxt.Float]:
            return np.ones((1024,), dtype=np.float32)

        mimic(udf_base_version)

        @udf_base_version.conditional_return_type
        def _(b: str) -> ts.ColumnType:
            return ts.ArrayType(shape=(1024,), dtype=ts.FloatType())

        @pxt.udf(_force_stored=True)
        def udf_import_error(a: str, b: str) -> pxt.Array[(None,), pxt.Float]:
            return np.ones((1024,), dtype=np.float32)

        @udf_import_error.conditional_return_type
        def _(b: str) -> ts.ColumnType:
            raise ImportError('This is a mock ImportError.')

        t = pxt.create_table('test', {'c1': pxt.String | None})
        t.insert(c1='xyz')
        t.add_computed_column(result=tests.test_function.evolving_udf(t.c1, 'constant'))

        data = t.head()

        mimic(udf_import_error)
        reload_catalog()
        regex = 'A UDF call to .* could not be fully resolved, because a module .*\n.*\n.*This is a mock ImportError.'
        with pytest.warns(pxt.PixeltableWarning, match=regex):
            t = pxt.get_table('test')
        assert_resultset_eq(data, t.head())

        # Now try using it as an embedding index.
        mimic(udf_base_version)
        t = pxt.create_table('test', {'c1': pxt.String | None}, if_exists='replace')
        t.add_embedding_index('c1', embedding=tests.test_function.evolving_udf.using(b='constant'))
        t.insert(c1='xyz')

        mimic(udf_import_error)
        reload_catalog()
        with pytest.warns(pxt.PixeltableWarning, match=regex):
            t = pxt.get_table('test')

    @pytest.mark.db_roots('local', reason='breaks a client-process-local UDF module on disk; not visible to the daemon')
    def test_udf_module_import_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uses_db: None) -> None:
        # Regression test for PXT-1426: a stored UDF whose module fails to import must surface the import
        # failure, not just 'no longer exists'.
        # `from broken_helper import missing_name` fails with the helper module's file path in the error text;
        # that path is stripped so the message stays safe to show remote callers.
        (tmp_path / 'broken_helper.py').write_text('')
        (tmp_path / 'broken_udf_mod.py').write_text('from broken_helper import missing_name\n')
        # written before syspath_prepend() and its cache refresh: on Windows, imports can miss a module written later
        (tmp_path / 'stored_udf_mod.py').write_text(
            'import pixeltable as pxt\n\n@pxt.udf\ndef f(s: str) -> str:\n    return s\n'
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        d = {
            '_classpath': 'pixeltable.func.callable_function.CallableFunction',
            'path': 'broken_udf_mod.f',
            'signatures': [],
        }
        fn = Function.from_dict(d)
        assert isinstance(fn, func.InvalidFunction)
        assert 'could not be imported' in fn.error_msg
        assert "cannot import name 'missing_name' from 'broken_helper'" in fn.error_msg
        assert str(tmp_path) not in fn.error_msg

        # the cause also has to reach the protocol error shown to remote callers
        from pixeltable.exprs.function_call import FunctionValidationError

        validation_error = FunctionValidationError(function_path='broken_udf_mod.f', error_msg=fn.error_msg)
        assert "cannot import name 'missing_name' from 'broken_helper'" in validation_error.protocol_error_msg()
        assert str(tmp_path) not in validation_error.protocol_error_msg()

        # the same cause on the user-visible path: a stored UDF whose module breaks warns on get_table
        import stored_udf_mod  # type: ignore[import-not-found]

        t = pxt.create_table('test', {'s': pxt.String})
        t.add_computed_column(r=stored_udf_mod.f(t.s))

        (tmp_path / 'stored_udf_mod.py').write_text('import this_module_does_not_exist\n')
        monkeypatch.delitem(sys.modules, 'stored_udf_mod')
        reload_catalog()
        with pytest.warns(
            pxt.PixeltableWarning, match="could not be imported: No module named 'this_module_does_not_exist'"
        ):
            pxt.get_table('test')

    def test_tool_description_fallback(self) -> None:
        tools = pxt.tools(count_items, documented_tool, pxt.tool(count_items, name='renamed'))
        serialized = tools.model_dump()
        assert isinstance(serialized, list)
        assert [t['description'] for t in serialized] == ['count_items', 'Echo x.', 'renamed']

    def test_tool_errors(self) -> None:
        # pxt.tool(), pxt.tools() and direct pxt.Tool() construction all get the same checks
        msg = 'Aggregator UDFs cannot be used as tools'
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=msg):
            pxt.tools(pxt.functions.sum)  # type: ignore[arg-type]
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=msg):
            pxt.Tool(fn=pxt.functions.sum)

        msg = r"Tool 'day_of': parameter 'when' has unsupported type `Timestamp`; supported types are String, Int"
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=msg):
            pxt.tool(day_of)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=msg):
            pxt.tools(day_of)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=msg):
            pxt.Tool(fn=day_of)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Tool 'weekday': parameter 'when'"):
            pxt.tool(day_of, name='weekday')

        msg = "Tool 'overloaded_udf': a function with overloads cannot be a tool"
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match=msg):
            pxt.tool(TestFunction.overloaded_udf)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Tool 'describe': a function with overloads"):
            pxt.tools(describe)
        with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match="Tool 'describe': a function with overloads"):
            pxt.Tool(fn=describe)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match="Tool 'udf_variadic_kw': variadic parameter 'kwargs' is not supported",
        ):
            pxt.tool(TestFunction.udf_variadic_kw)

        # a Json parameter and an optional parameter with a None default stay accepted
        for fn in (pop_max_tokens, TestFunction.udf_default_param_none):
            pxt.tools(pxt.tool(fn)).model_dump()

    def test_tool_json_param(self, db_root: DatabaseRoot) -> None:
        from pixeltable.functions import anthropic, openai

        tools = pxt.tools(count_items)
        t = pxt.create_table(
            db_root.make_catalog_path('tool_json'), {'id': pxt.Int, 'anthropic_resp': pxt.Json, 'openai_resp': pxt.Json}
        )
        t.add_computed_column(anthropic_calls=anthropic.invoke_tools(tools, t.anthropic_resp))
        t.add_computed_column(openai_calls=openai.invoke_tools(tools, t.openai_resp))

        def anthropic_resp(args: dict) -> dict:
            return {'content': [{'type': 'tool_use', 'name': 'count_items', 'input': args}]}

        def openai_resp(args: str) -> dict:
            tool_call = {'function': {'name': 'count_items', 'arguments': args}}
            return {'choices': [{'message': {'tool_calls': [tool_call]}}]}

        t.insert(
            [
                {
                    'id': 1,
                    'anthropic_resp': anthropic_resp({'items': [1, 2, 3]}),
                    'openai_resp': openai_resp('{"items": [1]}'),
                },
                {
                    'id': 2,
                    'anthropic_resp': anthropic_resp({'items': 'abcd'}),
                    'openai_resp': openai_resp('{"items": {"a": 1}}'),
                },
            ]
        )
        res = t.order_by(t.id).select(t.anthropic_calls, t.openai_calls).collect()
        assert res['anthropic_calls'] == [{'count_items': [3]}, {'count_items': [4]}]
        assert res['openai_calls'] == [{'count_items': [1]}, {'count_items': [1]}]

    def test_tool_null_args(self, db_root: DatabaseRoot) -> None:
        from pixeltable.functions import anthropic

        tools = pxt.tools(show_optional_args)
        t = pxt.create_table(db_root.make_catalog_path('tool_null'), {'resp': pxt.Json})
        t.add_computed_column(calls=anthropic.invoke_tools(tools, t.resp))
        args = {'s': None, 'i': None, 'f': None, 'b': None, 'u': None}
        t.insert([{'resp': {'content': [{'type': 'tool_use', 'name': 'show_optional_args', 'input': args}]}}])
        res = t.select(t.calls).collect()
        assert res['calls'] == [{'show_optional_args': [repr((None, None, None, None, None))]}]

    # the table a retrieval UDF reads is not in the lock set of the operation that evaluates it
    @pytest.mark.filterwarnings('ignore:.*was not locked for read:pixeltable.exceptions.PixeltableWarning')
    @pytest.mark.db_roots('local', reason='builds a retrieval tool from a table')
    def test_retrieval_tool(self, uses_db: None) -> None:
        t = pxt.create_table('customers', {'customer_id': pxt.String, 'name': pxt.String, 'sales': pxt.Int | None})
        t.insert(
            [{'customer_id': 'Q371A', 'name': 'Aaron Siegel'}, {'customer_id': 'B117F', 'name': 'Marcel Kornacker'}]
        )
        t.add_computed_column(ref_id=pxtf.string.format('PXT-{0}', t.customer_id))

        expected_return_type = pxt.Json[
            [{'customer_id': pxt.String, 'name': pxt.String, 'sales': pxt.Int | None, 'ref_id': pxt.String}]
        ]

        fn1 = pxt.retrieval_udf(t)
        assert fn1.name == 'customers'
        assert list(fn1.signature.parameters.keys()) == ['customer_id', 'name', 'sales']
        assert [p.col_type for p in fn1.signature.parameters.values()] == [
            ts.StringType(),
            ts.StringType(),
            ts.IntType(nullable=True),
        ]
        assert_type_eq(fn1.signature.return_type, expected_return_type)
        assert fn1.comment() == dedent(
            """
            Retrieves an entry from the dataset 'customers' that matches the given parameters.

            Parameters:
                customer_id: of type `String`
                name: of type `String`
                sales: of type `Int`
            """
        ).strip()  # fmt: skip

        fn2 = pxt.retrieval_udf(t, parameters=['customer_id'], limit=None)
        assert fn2.name == 'customers'
        assert list(fn2.signature.parameters.keys()) == ['customer_id']
        assert [p.col_type for p in fn2.signature.parameters.values()] == [ts.StringType()]
        assert_type_eq(fn2.signature.return_type, expected_return_type)
        assert fn2.comment() == dedent(
            """
            Retrieves an entry from the dataset 'customers' that matches the given parameters.

            Parameters:
                customer_id: of type `String`
            """
        ).strip()  # fmt: skip

        res = t.select(fn2(customer_id='Q371A')).collect()
        assert res[0]['customers'] == [
            {'customer_id': 'Q371A', 'name': 'Aaron Siegel', 'ref_id': 'PXT-Q371A', 'sales': None}
        ]

        fn3 = pxt.retrieval_udf(
            t,
            name='my_customers',
            description="I'm a tool that LLMs can use to do stuff.",
            parameters=['customer_id'],
            limit=1,
        )
        assert fn3.name == 'my_customers'
        assert list(fn3.signature.parameters.keys()) == ['customer_id']
        assert [p.col_type for p in fn3.signature.parameters.values()] == [ts.StringType()]
        # limit=1: the one matching row, or None
        assert_type_eq(
            fn3.signature.return_type,
            pxt.Json[{'customer_id': pxt.String, 'name': pxt.String, 'sales': pxt.Int | None, 'ref_id': pxt.String}]
            | None,
        )
        assert fn3.comment() == "I'm a tool that LLMs can use to do stuff."
        res = t.select(found=fn3(customer_id='Q371A'), missing=fn3(customer_id='X')).collect()
        assert res[0] == {
            'found': {'customer_id': 'Q371A', 'name': 'Aaron Siegel', 'ref_id': 'PXT-Q371A', 'sales': None},
            'missing': None,
        }

        # use the retrieval UDF to define a computed column, and verify its type
        lookup = pxt.create_table('lookup', {'lookup_id': pxt.String})
        lookup.add_computed_column(matching=fn2(customer_id=lookup.lookup_id))
        assert lookup.matching.col_type == fn2.signature.return_type

        table_model = pxt.model_base()

        class Items(table_model, name='items'):
            item_id: pxt.String
            name: pxt.String

        item_by_id = pxt.retrieval_udf(Items, parameters=[Items.item_id], limit=1)
        assert item_by_id.name == 'items'
        assert list(item_by_id.signature.parameters.keys()) == ['item_id']

        class Orders(table_model, name='orders'):
            order_id: pxt.Int
            item_id: pxt.String
            item = item_by_id(item_id)  # noqa: F821

        table_model.create_all('')
        Items.insert([{'item_id': 'A1', 'name': 'apple'}, {'item_id': 'B2', 'name': 'banana'}])
        Orders.insert([{'order_id': 1, 'item_id': 'B2'}, {'order_id': 2, 'item_id': 'X'}])
        res = Orders.order_by(Orders.order_id).select(Orders.item).collect()  # type: ignore[arg-type]
        assert res['item'] == [{'item_id': 'B2', 'name': 'banana'}, None]

        fn4 = pxt.retrieval_udf(Items, parameters=['item_id'], limit=1)
        res = Items.select(found=fn4(item_id='B2')).limit(1).collect()
        assert res[0] == {'found': {'item_id': 'B2', 'name': 'banana'}}

    @pytest.mark.db_roots('local', reason='builds a query function from a table via Function.from_table')
    def test_from_table(self, uses_db: None) -> None:
        schema: dict[str, Any] = {'in1': pxt.Int, 'in2': pxt.String, 'in3': pxt.Float | None, 'in4': pxt.Image | None}
        t = pxt.create_table('test', schema)
        t.add_computed_column(out1=(t.in1 + 5))
        t.add_computed_column(out2=(t.in3 + t.out1))
        t.add_computed_column(out3=pxtf.string.format('xyz {0}', t.in2))
        t.add_computed_column(out4=pxtf.string.format('{0} {1}', t.in1, t.out3))

        fn = pxt.udf(t)
        assert fn.arity == 4
        assert len(fn.signature.required_parameters) == 2
        assert list(fn.signature.parameters.keys()) == ['in1', 'in2', 'in3', 'in4']
        assert fn.__doc__ == dedent(
            """
            UDF for table 'test'

            Args:
                in1: of type `Int`
                in2: of type `String`
                in3: of type `Float | None`
                in4: of type `Image | None`
            """
        ).strip()  # fmt: skip

        u = pxt.create_table('udf_test', {'a': pxt.String | None, 'b': pxt.Image | None})
        u.insert(a='grapefruit')
        u.insert(a='canteloupe')
        u.add_computed_column(result=fn(19, u.a, in3=11.0))
        res = u.select(u.result).order_by(u.a, asc=False).collect()['result']
        assert res == [
            {
                'in1': 19,
                'in2': 'grapefruit',
                'in3': 11.0,
                'in4': None,
                'out1': 24,
                'out2': 35.0,
                'out3': 'xyz grapefruit',
                'out4': '19 xyz grapefruit',
            },
            {
                'in1': 19,
                'in2': 'canteloupe',
                'in3': 11.0,
                'in4': None,
                'out1': 24,
                'out2': 35.0,
                'out3': 'xyz canteloupe',
                'out4': '19 xyz canteloupe',
            },
        ]

        # table_as_udf on a view
        v = pxt.create_view('test_view', t)
        v.add_column(in5=pxt.Json | None)
        v.add_computed_column(out5=(v.out1 + v.in3 + v.in5.number))

        vv = pxt.create_view('test_subview', v, comment='This is an example table comment.')
        vv.add_column(in6=pxt.Json | None)
        vv.add_computed_column(out6=(vv.out5 + v.out1 + t.in3 + vv.in6.number))

        fn2 = pxt.udf(vv)
        res = u.select(result=fn2(22, 'jackfruit', in3=28.0, in5={'number': 33})).collect()['result']
        assert res == [
            {
                'in1': 22,
                'in2': 'jackfruit',
                'in3': 28.0,
                'in4': None,
                'out1': 27,
                'out2': 55.0,
                'out3': 'xyz jackfruit',
                'out4': '22 xyz jackfruit',
                'in5': {'number': 33},
                'out5': 88.0,
                'in6': None,
                'out6': None,
            },
            {
                'in1': 22,
                'in2': 'jackfruit',
                'in3': 28.0,
                'in4': None,
                'out1': 27,
                'out2': 55.0,
                'out3': 'xyz jackfruit',
                'out4': '22 xyz jackfruit',
                'in5': {'number': 33},
                'out5': 88.0,
                'in6': None,
                'out6': None,
            },
        ]
        assert fn2.__doc__ == dedent(
            """
            This is an example table comment.

            Args:
                in1: of type `Int`
                in2: of type `String`
                in3: of type `Float | None`
                in4: of type `Image | None`
                in5: of type `Json | None`
                in6: of type `Json | None`
            """
        ).strip()  # fmt: skip

        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match=r'Invalid udf kwargs: desc\.'):
            pxt.udf(t, desc='A UDF description.')  # type: ignore[call-overload]

        # Explicit return_value and description
        fn3 = pxt.udf(t, return_value=t.out3.upper(), description='An overriden UDF description.')
        res = u.select(result=fn3(22, u.a)).order_by(u.a, asc=False).collect()['result']
        assert res == ['XYZ GRAPEFRUIT', 'XYZ CANTELOUPE']
        assert fn3.__doc__ == dedent(
            """
            An overriden UDF description.

            Args:
                in1: of type `Int`
                in2: of type `String`
                in3: of type `Float | None`
                in4: of type `Image | None`
            """
        ).strip()  # fmt: skip

        # return_value is a direct ColumnRef
        fn4 = pxt.udf(t, return_value=t.out3)
        res = u.select(result=fn4(22, u.a)).order_by(u.a, asc=False).collect()['result']
        assert res == ['xyz grapefruit', 'xyz canteloupe']

        # return value is a custom dict
        fn5 = pxt.udf(
            t, return_value={'plus_five': t.out1, 'xyz': t.out3, 'abcxyz': pxtf.string.format('abc {0}', t.out3)}
        )
        res = u.select(result=fn5(22, u.a)).order_by(u.a, asc=False).collect()['result']
        assert res == [
            {'plus_five': 27, 'xyz': 'xyz grapefruit', 'abcxyz': 'abc xyz grapefruit'},
            {'plus_five': 27, 'xyz': 'xyz canteloupe', 'abcxyz': 'abc xyz canteloupe'},
        ]

        fn6 = pxt.udf(t, return_value=t.in4.rotate(t.in1))
        u.select(fn6(22, 'starfruit', in4=u.b)).collect()

    def test_required_parameter_missing(self, db_root: DatabaseRoot) -> None:
        """Tests scenarios in which a required input parameter for a UDF or UDA is missing."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test'), {'col_0': pxt.Int | None, 'col_1': pxt.Int | None, 'col_2': pxt.String | None})
        t.insert(
            [
                {'col_0': 1, 'col_1': 1, 'col_2': 'abc'},
                {'col_0': None, 'col_1': 2, 'col_2': 'def'},
                {'col_0': 3, 'col_1': None, 'col_2': None},
            ]
        )

        res = t.select(sum_col_0=self.agg(t.col_0)).collect()
        assert res[0]['sum_col_0'] == 4

        res = t.select(plus_one=self.func(t.col_1)).collect()
        assert set(res['plus_one']) == {2, 3, None}

        assert len(t.where(t.col_2.match('def')).collect()) == 1

    @pytest.mark.db_roots('local', reason='runs a UDF-definition script in a subprocess')
    def test_udf_in_global_namespace(self, uses_db: None) -> None:
        # PYTHONSAFEPATH keeps the script's directory off sys.path; tests/pixeltable_cli sits there and
        # shadows the real pixeltable_cli, which is imported by pixeltable
        process = subprocess.run(
            ('python', 'tests/script_with_udf.py'),
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, 'PYTHONSAFEPATH': '1'},
        )
        assert process.returncode != 0  # The script should fail with an appropriate error message
        assert "Defining the UDF 'inline_udf' directly in the global namespace of a Python script" in process.stderr

    def test_resource_estimator_polymorphic(self, db_root: DatabaseRoot) -> None:
        """resource_estimator with _param_types works for valid overloads and fails for mismatched ones."""
        p = db_root.make_catalog_path

        # Text overload: estimator param 'content' matches the resolved signature
        t_text = pxt.create_table(p('test_est_text'), {'content': pxt.String | None})
        t_text.add_computed_column(emb=mock_embed(t_text.content))
        validate_update_status(t_text.insert([{'content': 'hello world'}, {'content': 'foo bar'}]))

        # Image overload: estimator param 'content' matches the resolved signature
        images = get_image_files()[:2]
        t_img = pxt.create_table(p('test_est_img'), {'content': pxt.Image | None})
        t_img.add_computed_column(emb=mock_embed(t_img.content))
        validate_update_status(t_img.insert([{'content': img} for img in images]))

        # Video overload: estimator param 'content' does NOT exist in the resolved signature
        # (the video overload uses 'video', not 'content')
        videos = get_video_files()[:2]
        t_vid = pxt.create_table(p('test_est_vid'), {'video': pxt.Video | None})
        t_vid.add_computed_column(emb=mock_embed(t_vid.video))
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='not in the resolved function signature'):
            t_vid.insert([{'video': v} for v in videos])

    def test_resource_estimator_non_polymorphic(self, db_root: DatabaseRoot) -> None:
        """resource_estimator works for a plain (non-polymorphic) UDF."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_est_plain'), {'content': pxt.String | None})
        t.add_computed_column(emb=mock_embed_plain(t.content))
        validate_update_status(t.insert([{'content': 'hello world'}, {'content': 'foo bar'}]))

        # a failing estimator doesn't fail the request
        t = pxt.create_table(p('test_est_failing'), {'content': pxt.String | None})
        t.add_computed_column(emb=mock_embed_failing_estimate(t.content))
        validate_update_status(t.insert([{'content': 'hello world'}, {'content': 'foo bar'}, {'content': 'baz'}]))
        assert t.select(t.emb).collect()['emb'] == [[0.1, 0.2, 0.3]] * 3

    def test_resource_estimator_batch(self, db_root: DatabaseRoot) -> None:
        """resource_estimator works for a batched UDF."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_est_batch'), {'content': pxt.String | None})
        t.add_computed_column(emb=mock_embed_batch(t.content))
        validate_update_status(t.insert([{'content': 'hello world'}, {'content': 'foo bar'}, {'content': 'baz qux'}]))

    def test_sync_udf_with_resource_pool(self, db_root: DatabaseRoot) -> None:
        """A sync UDF with a resource_pool must raise an error (scalar, batched, and polymorphic)."""
        p = db_root.make_catalog_path
        # scalar
        t1 = pxt.create_table(p('test_sync_rp'), {'text': pxt.String | None})
        t1.add_computed_column(result=sync_udf_with_rp(t1.text))
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='resource_pool requires an async function'):
            t1.insert([{'text': 'hello'}])

        # batched
        t2 = pxt.create_table(p('test_sync_batch_rp'), {'text': pxt.String | None})
        t2.add_computed_column(result=sync_batched_udf_with_rp(t2.text))
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='resource_pool requires an async function'):
            t2.insert([{'text': f'hello {i}'} for i in range(8)])

        # polymorphic resolved to a sync overload
        t3 = pxt.create_table(p('test_sync_poly_rp'), {'num': pxt.Int | None})
        t3.add_computed_column(result=sync_poly_udf_with_rp(t3.num))
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='resource_pool requires an async function'):
            t3.insert([{'num': 1}])

    def test_resource_pool_in_json_mapper(self, db_root: DatabaseRoot) -> None:
        """A UDF with a resource_pool runs when a JsonMapper calls it per element, as invoke_tools() does."""
        p = db_root.make_catalog_path
        t = pxt.create_table(p('test_mapped_rp'), {'id': pxt.Int | None, 'words': pxt.Json | None})
        t.add_computed_column(shouted=pxtf.map(t.words, lambda w: mapped_udf_with_rp(w)))
        validate_update_status(t.insert([{'id': 0, 'words': ['a', 'b']}, {'id': 1, 'words': ['c']}]))
        assert [row['shouted'] for row in t.order_by(t.id).collect()] == [['A', 'B'], ['C']]

    def test_future_annotations_udf(self, db_root: DatabaseRoot) -> None:
        """Tests that UDFs can be defined in modules with `from __future__ import annotations`."""
        p = db_root.make_catalog_path
        from .module_with_future_annotations import future_annotations_udf

        t = pxt.create_table(p('test_future_annotations'), {'a': pxt.Int | None})
        t.add_computed_column(col=future_annotations_udf(t.a))
        t.insert(a=1)
        res = t.select(t.col).collect()
        assert res[0]['col'] == 2


def init_test_pool(pool_name: str) -> None:
    pool_info = env.Env.get().get_resource_pool_info(pool_name, env.RateLimitsInfo)
    now = datetime.now(tz=timezone.utc)
    pool_info.record(now, requests=(100, 99, now))


# Ruff ignore: async is required for the rate-limits scheduler path since we disallow non-async functions
# from declaring a resource estimator in the FnCallEvaluator. An alternative would be to put some trivial
# await (wait 0 seconds), but regardless it would be a hack to trigger the rate limited path.
@pxt.udf(is_deterministic=False, resource_pool='rate-limits:test-embed')
async def mock_embed(content: str, model: str = 'default') -> list[float]:
    init_test_pool('rate-limits:test-embed')
    return [0.1, 0.2, 0.3]


@mock_embed.overload
async def _(content: pxt.Image, model: str = 'default') -> list[float]:
    init_test_pool('rate-limits:test-embed')
    return [0.4, 0.5, 0.6]


# Third overload: param is named 'video', not 'content' thus will fail the estimator at runtime
@mock_embed.overload
async def _(video: pxt.Video, model: str = 'default') -> list[float]:
    init_test_pool('rate-limits:test-embed')
    return [0.7, 0.8, 0.9]


@mock_embed.resource_estimator
def _(content: str, _param_types: dict) -> dict[str, int]:
    if isinstance(_param_types.get('content'), ts.ImageType):
        return {'requests': 1, 'tokens': 1000}
    assert isinstance(_param_types.get('content'), ts.StringType)
    return {'requests': 1, 'tokens': len(content) // 4}


# Non-polymorphic UDF with resource estimator
@pxt.udf(is_deterministic=False, resource_pool='rate-limits:test-embed-plain')
async def mock_embed_plain(content: str, model: str = 'default') -> list[float]:
    init_test_pool('rate-limits:test-embed-plain')
    return [0.1, 0.2, 0.3]


@mock_embed_plain.resource_estimator
def _(content: str) -> dict[str, int]:
    assert isinstance(content, str), f'expected str, got {type(content)}'
    return {'requests': 1, 'tokens': len(content) // 4}


@pxt.udf(is_deterministic=False, resource_pool='rate-limits:test-embed-failing-estimate')
async def mock_embed_failing_estimate(content: str) -> list[float]:
    init_test_pool('rate-limits:test-embed-failing-estimate')
    return [0.1, 0.2, 0.3]


@mock_embed_failing_estimate.resource_estimator
def _(content: str) -> dict[str, int]:
    raise ValueError(f'cannot estimate {content!r}')


# Batch UDF with resource estimator
@pxt.udf(is_deterministic=False, resource_pool='rate-limits:test-embed-batch', batch_size=2)
async def mock_embed_batch(content: Batch[str], model: str = 'default') -> Batch[list[float]]:
    init_test_pool('rate-limits:test-embed-batch')
    return [[0.1, 0.2, 0.3] for _ in content]


@mock_embed_batch.resource_estimator
def _(content: list[str]) -> dict[str, int]:
    assert isinstance(content, list), f'expected list, got {type(content)}'
    assert all(isinstance(c, str) for c in content), f'expected list[str], got types {[type(c) for c in content]}'
    return {'requests': len(content), 'tokens': sum(len(c) // 4 for c in content)}


@pxt.udf
def udf6(name: str) -> str:
    return ''


class TypedDictResult(typing.TypedDict):
    label: str
    score: typing.NotRequired[float]


# Used by TestFunction.test_typed_dict_return_type_evolution, which patches its return type.
@pxt.udf
def udf_with_typed_dict_result(label: str) -> TypedDictResult:
    return {'label': label, 'score': 0.5}


class TypedDictOptions(typing.TypedDict):
    offset: int
    scale: typing.NotRequired[int]


@pxt.udf(is_deterministic=False, resource_pool='request-rate:test-sync')
def sync_udf_with_rp(text: str) -> str:
    return text.upper()


@pxt.udf(batch_size=4, resource_pool='request-rate:test-sync-batch')
def sync_batched_udf_with_rp(texts: Batch[str]) -> Batch[str]:
    return [t.upper() for t in texts]


@pxt.udf(is_deterministic=False, resource_pool='request-rate:test-mapped')
async def mapped_udf_with_rp(text: str) -> str:
    return text.upper()


@pxt.udf(is_deterministic=False, resource_pool='request-rate:test-sync-poly')
async def sync_poly_udf_with_rp(x: str) -> str:
    return x.upper()


@sync_poly_udf_with_rp.overload
def _(x: int) -> int:
    return x + 1


evolving_udf: func.CallableFunction | None = None
