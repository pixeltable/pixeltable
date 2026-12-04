import asyncio
import contextlib
import ctypes
import faulthandler
import functools
import gc
import hashlib
import http.server
import inspect
import json
import logging
import os
import pathlib
import platform
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
from types import FrameType
from typing import Any, Callable, Generator, Iterator, NoReturn, get_args

import psutil
import pytest
import requests
import sqlalchemy as sql
import tenacity
from _pytest.config import Config as PytestConfig, argparsing
from _pytest.faulthandler import fault_handler_stderr_fd_key
from filelock import FileLock
from sqlalchemy import text

import pixeltable as pxt
import pixeltable.utils.fault_injection as prod_fault_injection
import tests.fault_injection as test_fault_injection
from pixeltable import exprs, functions as pxtf
from pixeltable.config import Config
from pixeltable.env import LOG_FMT_STR, Env
from pixeltable.functions.huggingface import clip, sentence_transformer
from pixeltable.metadata.schema import base_metadata
from pixeltable.runtime import get_runtime, reset_runtime
from pixeltable.service import proxy_daemon
from pixeltable.utils.filecache import FileCache
from pixeltable.utils.local_store import LocalStore, TempStore
from pixeltable.utils.sql import add_option_to_db_url

from .notebook_markers import NOTEBOOK_MARKERS
from .utils import (
    CLOUD_DB_ROOT_URIS,
    IN_CI,
    TESTS_DIR,
    DatabaseRoot,
    DbRootId,
    RecordingSubscriber,
    ReloadTester,
    cloud_env_configured,
    create_all_datatypes_tbl,
    create_img_tbl,
    create_test_tbl,
    local_embedding,
    new_db_uri,
    record_telemetry,
    reload_catalog,
    skip_test_if_not_installed,
    validate_async_teardown,
)

_logger = logging.getLogger('pixeltable_test')


DO_RERUN: bool = True


def pytest_addoption(parser: argparsing.Parser) -> None:
    parser.addoption('--no-rerun', action='store_true', default=False, help='Do not rerun any failed tests.')


def pytest_configure(config: PytestConfig) -> None:
    global DO_RERUN  # noqa: PLW0603
    DO_RERUN = not config.getoption('--no-rerun')
    if not hasattr(config, 'workerinput'):
        config.stash[_TIMED_OUT_DIR] = tempfile.mkdtemp(prefix='pxt-timed-out-')
    if hasattr(signal, 'SIGUSR1'):
        # CI sends SIGUSR1 to the pytest controller and its xdist workers shortly before the test step's timeout, for a
        # stack dump of a hang outside any test, where faulthandler_timeout has no effect. The dump goes to a dup of
        # stderr, as with pytest's faulthandler plugin, since output capture redirects fd 2 during a test.
        fd = os.dup(2)
        signal.signal(signal.SIGUSR1, lambda signum, frame: _dump_asyncio_tasks(fd))
        faulthandler.register(signal.SIGUSR1, file=fd, all_threads=True, chain=True)


def pytest_unconfigure(config: PytestConfig) -> None:
    if _TIMED_OUT_DIR in config.stash:
        shutil.rmtree(config.stash[_TIMED_OUT_DIR], ignore_errors=True)


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: Any) -> None:
    """Give each xdist worker the directory where _on_test_timeout() records the tests that ran past
    faulthandler_timeout."""
    node.workerinput[_TIMED_OUT_DIR_KEY] = node.config.stash[_TIMED_OUT_DIR]


_TIMED_OUT_DIR = pytest.StashKey[str]()
_TIMED_OUT_DIR_KEY = 'pxt_timed_out_dir'


def _timed_out_marker(item: pytest.Item) -> pathlib.Path | None:
    timed_out_dir = getattr(item.config, 'workerinput', {}).get(_TIMED_OUT_DIR_KEY)
    if timed_out_dir is None:
        return None
    return pathlib.Path(timed_out_dir) / hashlib.sha256(item.nodeid.encode()).hexdigest()


# Fixtures that download a Hugging Face model. Any test requesting one of these is implicitly a
# Hugging Face test, in the 'large_model' xdist group.
_HF_FIXTURES = frozenset({'clip_embed', 'e5_embed', 'all_mpnet_embed'})


def _xdist_group_names(item: pytest.Item) -> set[str]:
    return {str(m.args[0] if m.args else m.kwargs.get('name', 'default')) for m in item.iter_markers('xdist_group')}


def _xdist_group(item: pytest.Item) -> str | None:
    """The group --dist loadgroup schedules the item in: its xdist_group names, sorted and joined, as xdist does."""
    names = _xdist_group_names(item)
    return '_'.join(sorted(names)) if names else None


# the workers that ran each xdist group's tests, as the xdist controller sees them
_GROUP_WORKERS: dict[str, set[str]] = {}


# tryfirst: xdist's worker reads the xdist_group marks in its own pytest_collection_modifyitems, which is registered
# after this conftest and so otherwise runs first
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: PytestConfig, items: list[pytest.Item]) -> None:
    for item in items:
        if _HF_FIXTURES.intersection(getattr(item, 'fixturenames', ())):
            item.add_marker(pytest.mark.xdist_group('large_model'))

    for item in items:
        if item.path.suffix == '.ipynb':
            marker_names, reason = NOTEBOOK_MARKERS.get(item.path.stem, ((), None))
            for marker_name in marker_names:
                item.add_marker(marker_name if reason is None else getattr(pytest.mark, marker_name)(reason=reason))

    # an xdist worker gets dist='no', with loadgroup set to whether the controller runs --dist loadgroup
    if getattr(config.option, 'loadgroup', False):
        # each report carries its item's group to the controller, which checks that the group stayed on one worker
        for item in items:
            group = _xdist_group(item)
            if group is not None:
                item.user_properties.append(('xdist_group', group))

    offenders: list[str] = []
    for item in items:
        if 'uses_db' in getattr(item, 'fixturenames', ()):
            marker = item.get_closest_marker('db_roots')
            if marker is None or marker.args != ('local',):
                offenders.append(item.nodeid)
    if len(offenders) > 0:
        raise pytest.UsageError(
            "tests using the 'uses_db' fixture must be marked @pytest.mark.db_roots('local', reason='...'):\n  "
            + '\n  '.join(offenders)
        )

    offenders = [
        item.nodeid
        for item in items
        if 'large_model' in _xdist_group_names(item) and item.get_closest_marker('resource_intensive') is None
    ]
    if len(offenders) > 0:
        raise pytest.UsageError(
            "tests in the 'large_model' xdist group must be marked @pytest.mark.resource_intensive, so that they run "
            'only on the large runner:\n  ' + '\n  '.join(offenders)
        )


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    # the xdist controller sets report.node to the worker that sent the report
    node = getattr(report, 'node', None)
    if node is None:
        return
    for name, value in report.user_properties:
        if name == 'xdist_group':
            _GROUP_WORKERS.setdefault(str(value), set()).add(node.gateway.id)


def pytest_sessionfinish(session: pytest.Session) -> None:
    split = {group: sorted(workers) for group, workers in _GROUP_WORKERS.items() if len(workers) > 1}
    if len(split) == 0:
        return
    # pytest-xdist 3.8.0 marks a group through Node._nodeid, gone in pytest 9.2
    lines = [f'  {group}: {", ".join(workers)}' for group, workers in sorted(split.items())]
    reporter = session.config.pluginmanager.get_plugin('terminalreporter')
    if reporter is not None:
        reporter.write_sep('=', 'xdist groups split across workers', red=True)
        reporter.write_line('--dist loadgroup ran these groups on more than one worker:\n' + '\n'.join(lines))
    if session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@contextlib.contextmanager
def _requires_init_env(item: pytest.Item) -> Iterator[None]:
    """Fails a test that reaches Env.get() on its own thread without requesting init_env.

    Such a test uses whatever environment an earlier test on its worker set up, or the developer's real home and
    database when it runs first, so CI catches it only when it happens to run first.
    """
    if not isinstance(item, pytest.Function) or 'init_env' in item.fixturenames:
        yield
        return
    get = Env.__dict__['get'].__func__
    test_thread = threading.current_thread()

    def guarded_get(cls: type[Env]) -> Env:
        if threading.current_thread() is test_thread:
            pytest.fail(f'{item.nodeid} reaches Env.get() without requesting the init_env fixture')
        return get(cls)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Env, 'get', classmethod(guarded_get))
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    marker = _timed_out_marker(item)
    if marker is not None and marker.exists():
        pytest.skip('ran past faulthandler_timeout in an earlier xdist worker, which reported it as crashed')
    current_test = os.environ.get('PYTEST_CURRENT_TEST')
    _logger.info(f'Running Pixeltable test: {current_test}')
    _clear_model_caches()
    with _requires_init_env(item):
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, None, None]:
    with _requires_init_env(item):
        yield


def _clear_model_caches() -> None:
    """Drop the models that earlier tests loaded and return their memory to the OS, so that the xdist worker that
    runs the 'large_model' group doesn't accumulate them."""
    caches: list[dict[Any, Any]] = [
        pxtf.huggingface._model_cache,
        pxtf.huggingface._processor_cache,
        pxtf.llama_cpp._model_cache,
        pxtf.vllm._model_cache,
        pxtf.whisper._model_cache,
        pxtf.whisperx._model_cache,
        pxtf.whisperx._alignment_model_cache,
        pxtf.whisperx._diarization_model_cache,
        pxtf.yolox._model_cache,
        pxtf.yolox._processor_cache,
    ]
    if not any(caches):
        return
    for cache in caches:
        cache.clear()
    gc.collect()
    if platform.libc_ver()[0] == 'glibc':
        # glibc keeps freed memory in the process's heap unless asked to return it
        ctypes.CDLL('libc.so.6').malloc_trim(0)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, object, object]:
    """At faulthandler_timeout, after pytest's stack dump, a dump of this process's child processes and pending asyncio
    tasks; then an xdist worker exits.

    A main thread blocked on a subprocess looks the same in the stack dump whether the child is spinning, blocked, or
    gone while another process holds its pipes. The SIGUSR1 dump in CI also skips Windows.

    A hung test can't be interrupted reliably, and it would otherwise hold its worker, and the CI step, until the
    step's timeout. When a worker exits, xdist fails its current test as crashed and starts a replacement worker. With
    --dist loadgroup, xdist also puts the crashed test back on the queue, so the worker first records it, and
    pytest_runtest_setup() skips a recorded test. Without xdist, the test keeps running, eg in a debugger.

    The lock makes the test's completion and the worker's exit mutually exclusive: a timer that fires as the test
    finishes can't end the worker during the next test.
    """
    timer: threading.Timer | None = None
    finished = threading.Event()
    lock = threading.Lock()
    timeout = float(item.config.getini('faulthandler_timeout') or 0)
    if timeout > 0:
        fd = item.config.stash[fault_handler_stderr_fd_key]
        timer = threading.Timer(timeout, _on_test_timeout, args=(item, fd, timeout, finished, lock))
        timer.daemon = True
        timer.start()
    try:
        return (yield)  # noqa: B901
    finally:
        with lock:
            finished.set()
        if timer is not None:
            timer.cancel()


def _on_test_timeout(
    item: pytest.Item, fd: int, timeout: float, finished: threading.Event, lock: threading.Lock
) -> None:
    try:
        try:
            _dump_child_processes(item, fd)
        except Exception as e:
            _write_dump(fd, [f'Child process dump of pid {os.getpid()} failed: {e!r}'])
        _dump_asyncio_tasks(fd)
    finally:
        marker = _timed_out_marker(item)
        if marker is not None:
            with lock:
                if not finished.is_set():
                    _end_worker(item, fd, timeout, marker)


def _end_worker(item: pytest.Item, fd: int, timeout: float, marker: pathlib.Path) -> NoReturn:
    """Record item as timed out, kill this worker's child processes, whose fixture cleanup won't run, and exit."""
    with contextlib.suppress(OSError):
        marker.touch()
    worker = os.environ.get('PYTEST_XDIST_WORKER')
    _write_dump(fd, [f'Ending xdist worker {worker}: {item.nodeid} ran for more than {timeout:.0f}s'])
    with contextlib.suppress(Exception):
        for child in psutil.Process().children(recursive=True):
            with contextlib.suppress(psutil.Error):
                if not child.name().startswith('postgres'):
                    child.kill()
    os._exit(1)


def _write_dump(fd: int, lines: list[str]) -> None:
    with contextlib.suppress(OSError):
        os.write(fd, ('\n'.join(lines) + '\n').encode(errors='backslashreplace'))


_MAX_DUMPED_TASKS = 50


def _dump_asyncio_tasks(fd: int) -> None:
    """Write the await chain of each pending task of each running event loop in this process to fd.

    Task.print_stack() shows only a suspended task's outermost coroutine; the await chain shows where the task waits,
    eg in an HTTP client's connect or read. A link without a frame, such as the async_generator_asend object of
    ExecNode.__iter__()'s step, exposes the generator it wraps only to gc.get_referents(). Safe to call from any thread:
    it only reads the tasks' state. The scan checks each object's type rather than isinstance(), which raises
    ReferenceError for a dead weakref.proxy.
    """
    lines = [f'Pending asyncio tasks of pid {os.getpid()}:']
    try:
        loops = [o for o in gc.get_objects() if issubclass(type(o), asyncio.AbstractEventLoop) and o.is_running()]
        tasks = [task for loop in loops for task in asyncio.all_tasks(loop)]
        for task in tasks[:_MAX_DUMPED_TASKS]:
            lines.append(f'  {task!r}')
            frames: list[tuple[FrameType, int]] = []
            awaitable: Any = task.get_coro()
            visited: set[int] = set()
            while awaitable is not None and id(awaitable) not in visited:
                visited.add(id(awaitable))
                frame = getattr(awaitable, 'cr_frame', None) or getattr(awaitable, 'ag_frame', None)
                frame = frame or getattr(awaitable, 'gi_frame', None)
                if frame is None:
                    wrapped = [
                        r for r in gc.get_referents(awaitable) if inspect.isasyncgen(r) or inspect.iscoroutine(r)
                    ]
                    if len(wrapped) != 1:
                        break
                    awaitable = wrapped[0]
                    continue
                frames.append((frame, frame.f_lineno))
                next_awaitable = getattr(awaitable, 'cr_await', None) or getattr(awaitable, 'ag_await', None)
                awaitable = next_awaitable or getattr(awaitable, 'gi_yieldfrom', None)
            lines.extend(
                '    ' + line for s in traceback.StackSummary.extract(frames).format() for line in s.splitlines()
            )
            waiter = getattr(task, '_fut_waiter', None)
            if waiter is not None or awaitable is not None:
                lines.append(f'    awaiting {waiter if waiter is not None else awaitable!r}')
        if len(tasks) > _MAX_DUMPED_TASKS:
            lines.append(f'  ... and {len(tasks) - _MAX_DUMPED_TASKS} more')
        if len(tasks) == 0:
            lines.append('  none')
    except Exception as e:
        lines.append(f'  {e!r}')
    _write_dump(fd, lines)


def _dump_child_processes(item: pytest.Item, fd: int) -> None:
    children = psutil.Process().children(recursive=True)
    cpu_before: dict[int, float] = {}
    for child in children:
        with contextlib.suppress(psutil.Error):
            cpu_before[child.pid] = sum(child.cpu_times()[:2])
    # CPU time rising over the interval means a busy child; flat means a blocked one
    time.sleep(10)
    lines = [f'Child processes of pid {os.getpid()} in {item.nodeid}:']
    for child in children:
        try:
            with child.oneshot():
                cpu = f'{cpu_before.get(child.pid, float("nan")):.1f}s -> {sum(child.cpu_times()[:2]):.1f}s'
                lines.append(
                    f'  pid {child.pid} {child.status()}, cpu {cpu}, {child.num_threads()} threads: '
                    + ' '.join(child.cmdline())
                )
        except psutil.Error as e:
            lines.append(f'  pid {child.pid}: {e!r}')
    if len(children) == 0:
        lines.append('  none')
    _write_dump(fd, lines)


def pytest_runtest_teardown(item: pytest.Item) -> None:
    if IN_CI:
        _free_disk_space()
    current_test = os.environ.get('PYTEST_CURRENT_TEST')
    _logger.info(f'Finished Pixeltable test: {current_test}')


_PHASE_REPORTS = pytest.StashKey[dict[str, pytest.TestReport]]()


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Keep each phase's report on the item, for a fixture whose teardown depends on how the test went.

    A wrapper=True hook hands back the report by returning it from the generator.
    """
    report = yield
    item.stash.setdefault(_PHASE_REPORTS, {})[report.when] = report
    return report  # noqa: B901


def _set_up_external_db_schema(worker_id: int | str) -> str:
    schema_name = f'test_{worker_id}_{uuid.uuid4().hex[:16]}'
    original_connect_str = os.environ['PIXELTABLE_DB_CONNECT_STR']

    # Create schema first
    engine = sql.create_engine(original_connect_str)
    try:
        with engine.connect() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema_name}"'))
            conn.commit()
    finally:
        engine.dispose()

    # Modify connection string with search_path for THIS worker process
    # Each worker process has its own os.environ, so this is process-safe
    modified_url = add_option_to_db_url(original_connect_str, f'-c search_path={schema_name},public')
    os.environ['PIXELTABLE_DB_CONNECT_STR'] = modified_url.render_as_string(hide_password=False)
    _logger.info(f'Created schema and configured connection string with search_path: {schema_name}')
    return schema_name


# separates the test dbs of checkouts that share one PIXELTABLE_PGDATA
_CHECKOUT_HASH = hashlib.sha256(str(pathlib.Path(__file__).resolve().parents[1]).encode()).hexdigest()[:8]


def _worker_db_name(worker_id: int | str) -> str:
    """The db name used by both the pytest process and its proxy daemon."""
    return f'test_{_CHECKOUT_HASH}_{worker_id}'


@pytest.fixture
def telemetry_recorder() -> Iterator[RecordingSubscriber]:
    """Record the telemetry emitted during the whole test; use record_telemetry() to record only part of it."""
    with record_telemetry() as s:
        yield s


@pytest.fixture
def project_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    """A directory that is a project root, for a test that writes an application or schema file into it.

    A file is imported under a module path relative to its project root, so it has to sit under one.
    """
    (tmp_path / 'pixeltable.toml').write_text('', encoding='utf-8')
    return tmp_path


@pytest.fixture
def project_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """A project root for a test that loads an application file in process.

    Config resolves one project root when it starts and holds it for the life of the process, so a test that
    needs a different one sets the resolved value rather than starting over: reinitializing would also
    rebuild the file cache and the catalog that other tests in the session depend on.
    """
    from pixeltable.config import Config

    (tmp_path / 'pixeltable.toml').write_text('', encoding='utf-8')
    monkeypatch.setattr(sys, 'path', [*sys.path, str(tmp_path)])
    original = Config.get().project_root
    Config.init(reinit=True, project_root=tmp_path)
    yield tmp_path
    Config.init(reinit=True, project_root=original)


@pytest.fixture
def private_home(tmp_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """A Pixeltable home and config file of the test's own, with no API key in the environment.

    Config reads the home when it starts, so it is reinitialized here, and again afterwards with the
    environment and project root it had before.
    """
    from pixeltable.config import Config

    project_root = Config.get().project_root
    home = tmp_path / 'pxt-home'
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv('PIXELTABLE_HOME', str(home))
        mp.setenv('PIXELTABLE_CONFIG', str(home / 'config.toml'))
        mp.delenv('PIXELTABLE_API_KEY', raising=False)
        Config.init(reinit=True, project_root=project_root)
        yield home
    Config.init(reinit=True, project_root=project_root)


@pytest.fixture(scope='session')
def init_env(tmp_path_factory: pytest.TempPathFactory, worker_id: int) -> None:  # type: ignore[misc]
    os.chdir(os.path.dirname(os.path.dirname(__file__)))  # Project root directory

    # Set the relevant env vars for the test db.
    # We use a single shared pgserver instance, running in $PIXELTABLE_PGDATA or else the "true" home directory
    # ($PIXELTABLE_HOME/pgdata).
    # Each worker gets its own test db in this instance, along with its own home directory for everything else
    # (file cache, media store, etc).
    # an empty variable counts as unset, as in Config.lookup_env()
    home_var = os.environ.get('PIXELTABLE_HOME', '')
    shared_home = pathlib.Path(home_var) if home_var != '' else pathlib.Path.home() / '.pixeltable'
    home_dir = str(tmp_path_factory.mktemp('base') / '.pixeltable')
    os.environ['PIXELTABLE_HOME'] = home_dir
    os.environ['PIXELTABLE_CONFIG'] = str(shared_home / 'config.toml')
    os.environ['PIXELTABLE_DB'] = _worker_db_name(worker_id)
    pgdata_var = os.environ.get('PIXELTABLE_PGDATA', '')
    os.environ['PIXELTABLE_PGDATA'] = pgdata_var if pgdata_var != '' else str(shared_home / 'pgdata')
    os.environ['FIFTYONE_DATABASE_DIR'] = f'{home_dir}/.fiftyone'
    # Verbose logging, for this process and for every pixeltable process it spawns (the proxy daemon, the pxt CLI
    # daemon)
    os.environ['PIXELTABLE_LOG_LEVEL'] = 'DEBUG'
    os.environ['PIXELTABLE_SQL_LOG_LEVEL'] = 'INFO'
    if IN_CI:
        # In CI, we use a separate Hugging Face cache directory for each worker since _clear_hf_caches()
        # deletes the cache between tests.
        os.environ['HF_HOME'] = f'{home_dir}/huggingface'
    reinit_db = True
    schema_name = None
    if os.environ.get('PIXELTABLE_DB_CONNECT_STR') is not None:
        print('Using external database connection for test configuration')
        reinit_db = False
        schema_name = _set_up_external_db_schema(worker_id)

    for var in (
        'PIXELTABLE_HOME',
        'PIXELTABLE_CONFIG',
        'PIXELTABLE_DB',
        'PIXELTABLE_PGDATA',
        'FIFTYONE_DATABASE_DIR',
        'HF_HOME',
        'PIXELTABLE_DB_CONNECT_STR',
        'PIXELTABLE_LOG_LEVEL',
        'PIXELTABLE_SQL_LOG_LEVEL',
    ):
        print(f'{var:25} = {os.environ.get(var)}')

    # Ensure the shared home directory exists.
    shared_home.mkdir(parents=True, exist_ok=True)

    # Initialize Pixeltable. If using multiple workers, they need to be initialized synchronously to ensure we
    # don't have several processes trying to initialize pgserver in parallel.
    root_tmp_dir = tmp_path_factory.getbasetemp().parent
    with FileLock(str(root_tmp_dir / 'pxt-init.lock')):
        # Config caches the home directory on first use, and Env._set_up() reads it from there. A test that
        # reached Config before this fixture ran would have cached the user's real home, which the Env rebuild
        # below would then adopt; re-read it now that PIXELTABLE_HOME points at this worker's directory.
        Config.init(reinit=True, project_root=Config.get().project_root)
        # We need to call `Env._init_env()` with `reinit_db=True`. This is because if a previous test run was
        # interrupted (e.g., by an inopportune Ctrl-C), there may be residual DB artifacts that interfere with
        # initialization.
        Env._init_env(reinit_db=reinit_db)
        pxt.init()

    stdout_handler = logging.StreamHandler(stream=sys.stdout)
    stdout_handler.setFormatter(logging.Formatter(LOG_FMT_STR))
    pxt_logger = logging.getLogger('pixeltable')
    pxt_logger.addHandler(stdout_handler)
    test_logger = logging.getLogger('pixeltable_test')
    test_logger.setLevel(logging.DEBUG)
    test_logger.addHandler(stdout_handler)

    yield
    FileCache.get().validate()

    # Cleanup: Drop schema on fixture teardown
    if schema_name:
        try:
            db_connect_str = os.environ.get('PIXELTABLE_DB_CONNECT_STR')
            if db_connect_str:
                engine = sql.create_engine(db_connect_str)
                try:
                    with engine.connect() as conn:
                        conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
                        conn.commit()
                    _logger.info(f'Dropped test schema: {schema_name}')
                finally:
                    engine.dispose()
        except Exception as e:
            _logger.warning(f'Failed to cleanup test schema {schema_name}: {e}')

    validate_async_teardown()


@pytest.fixture()
def fault_injection() -> Iterator[None]:
    """Enables fault injection"""
    orig_process_fault = prod_fault_injection.process_fault
    orig_create_fault_manager = prod_fault_injection.create_fault_manager

    # Monkey patch fault injection to product
    prod_fault_injection.process_fault = test_fault_injection.process_fault
    prod_fault_injection.create_fault_manager = test_fault_injection.create_fault_manager

    # Recreate runtime to pick up a fault manager
    reset_runtime()

    try:
        yield
    finally:
        prod_fault_injection.process_fault = orig_process_fault
        prod_fault_injection.create_fault_manager = orig_create_fault_manager
        reset_runtime()


def _reset_catalog_state() -> None:
    """Clean and reinitialize the store/catalog before a test. Shared by the db-backed fixtures."""
    # Clean the DB *before* reloading. This is because some tests
    # (such as test_migration.py) may leave the DB in a broken state.
    clean_db()
    Config.init(reinit=True, project_root=Config.get().project_root)
    Env.get().default_time_zone = None
    Env.get().user = None
    reload_catalog()
    FileCache.get().validate()
    FileCache.get().set_capacity(10 << 30)  # 10 GiB
    FileCache.get().set_lease_seconds(Env.get()._file_cache_lease_s)  # reset any per-test override
    # evictions under an earlier test's capacity override would otherwise cause re-download warnings in this test
    FileCache.get().reset_session_stats()


def _validate_catalog_state() -> None:
    """Validate the store after a test. Shared by the db-backed fixtures."""
    Env.get().user = None
    get_runtime().catalog.validate_store()


@pytest.fixture(scope='function')
def uses_db(init_env: None, request: pytest.FixtureRequest) -> Iterator[None]:
    """Fixture for tests that interact with the underlying store (PosgreSQL or CockroachDB).
    Cleans up the database before the test, and validates it after the test.
    """
    _reset_catalog_state()
    yield
    _validate_catalog_state()


@pytest.fixture(scope='session')
def proxy_daemon_db(init_env: None, worker_id: str) -> Iterator[str]:
    """A per-worker local proxy daemon, started once for the session and reused across tests.

    The daemon deliberately runs against the same database as the pytest process (_worker_db_name). This way, the
    post-test _validate_catalog_state() actually validates the store state at the end of the test.

    The db name is worker-scoped so parallel xdist workers don't share a catalog. start() is idempotent,
    so the per-test db_root fixture only reloads the daemon's catalog rather than restarting the process.
    """
    # the proxy daemon serves over HTTP via fastapi/uvicorn (the serve extra); a minimal install omits them
    skip_test_if_not_installed('fastapi', 'uvicorn')

    db = _worker_db_name(worker_id)
    proxy_daemon.start(db, test_mode=True)
    try:
        yield db
    finally:
        # stop() rather than delete(): delete() would remove the daemon's logs, making it hard to debug CI failures.
        # The database will be cleared before the next test run.
        proxy_daemon.stop(db)


_CLI_TESTS_DIR = pathlib.Path(__file__).parent / 'pixeltable_cli'


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Drive the catalog-backend and data-versioning axes.

    db_root: any test that (transitively) reaches db_root runs against 'local', 'proxy', and its package's
    hosted database; a db_roots marker overrides that list. The hosted roots are dropped unless the three
    PIXELTABLE_ variables are set.

    is_data_versioned: any test that (transitively) reaches is_data_versioned runs against both a
    data-versioned and an operational table.

    metafunc.fixturenames is the transitive fixture closure, so a test reaching db_root (directly
    or via an adapted fixture like test_tbl) or is_data_versioned auto-forks with no per-test boilerplate.
    Tests that touch neither axis run once.
    """
    if 'is_data_versioned' in metafunc.fixturenames:
        metafunc.parametrize('is_data_versioned', [True, False], ids=['data_versioned', 'operational'])

    if 'db_root' in metafunc.fixturenames:
        db_roots_marker = metafunc.definition.get_closest_marker('db_roots')
        if db_roots_marker is not None:
            params = db_roots_marker.args
            if not set(params) <= set(get_args(DbRootId)):
                raise pytest.UsageError(
                    f'Invalid db_roots marker args. Must be a nonempty subset of {get_args(DbRootId)}; got: {params!r}'
                )
            if (
                not isinstance(db_roots_marker.kwargs.get('reason'), str)
                or not db_roots_marker.kwargs['reason'].strip()
            ):
                raise pytest.UsageError("db_roots marker must include a nonempty 'reason' kwarg")

        else:
            # each package's udfs live in a different project, so an unmarked test gets its own
            # package's database
            in_cli_package = metafunc.definition.path.is_relative_to(_CLI_TESTS_DIR)
            params = ('local', 'proxy', 'cloud-cli' if in_cli_package else 'cloud')

        if not cloud_env_configured():
            # We short-circuit here rather than later via pytest.skip(), for performance reasons.
            params = tuple(p for p in params if not p.startswith('cloud'))

        if params != ('local',):
            # If the only target is 'local', then don't parameterize at all; just leave the nodeid alone.
            # Otherwise, use the db_root_id as a temporary value; it will get resolved into a proper
            # DatabaseRoot when the fixture instantiates.
            metafunc.parametrize('db_root', params, indirect=True)


@pytest.fixture
def served_project() -> pathlib.Path | None:
    """The project a daemon should serve; the CLI package overrides this with its session project."""
    return None


@pytest.fixture(scope='session')
def cloud_serving_db_uri() -> str:
    """A disposable URI for the 'cloud-serving' tests in pixeltable_cli."""
    return new_db_uri()


@pytest.fixture(scope='function')
def db_root(
    init_env: None, served_project: pathlib.Path | None, request: pytest.FixtureRequest
) -> Iterator[DatabaseRoot]:
    """
    Parameterized variant of uses_db: runs a test against any or all of:
    - the in-process catalog
    - a local proxy daemon instance
    - a hosted database

    Yields a path-builder mapping a bare path to the active catalog: the identity for local, and the bare
    path prefixed with the daemon's pxt:// uri for proxy (with an empty path mapping to the catalog root).
    """
    _reset_catalog_state()

    db_root_id = getattr(request, 'param', 'local')

    match db_root_id:
        case 'local':
            yield DatabaseRoot('local', '', '')

        case 'proxy':
            # the daemon is handed the project Config holds when it starts, and never re-reads it
            if served_project is not None and Config.get().project_root != served_project:
                Config.init(reinit=True, project_root=served_project)
            db = request.getfixturevalue('proxy_daemon_db')
            # the daemon resolves udf module paths against the one project it was started with, and tests in
            # different packages serve different projects; start() reuses a daemon serving this test's project and
            # replaces one serving another, so a test never inherits the project of whichever test ran before it
            proxy_daemon.start(db, test_mode=True)
            proxy_daemon.reinitialize(db)
            base_uri = f'pxt://local:{db}'
            yield DatabaseRoot('proxy', base_uri, base_uri)
            reports = request.node.stash.get(_PHASE_REPORTS, {}).values()
            if any(r.failed or (r.skipped and hasattr(r, 'wasxfail')) for r in reports):
                # a request the client gave up on keeps running in the daemon, against the database that the next
                # test's clean_db() truncates; stopping the daemon ends it, and the next proxy test starts another
                proxy_daemon.stop(db)

        case 'cloud' | 'cloud-cli' | 'cloud-serving':
            base_uri = CLOUD_DB_ROOT_URIS.get(db_root_id)
            if base_uri is None:
                # fetched here rather than as a fixture parameter, so only a 'cloud-serving' test runs
                # the CodeBuild that creates this database
                base_uri = request.getfixturevalue('cloud_service_db')
            test_dir = uuid.uuid4().hex
            prefix = f'{base_uri}/test_{test_dir}'
            _logger.info('Creating test directory in cloud catalog: %s', prefix)
            pxt.create_dir(prefix)
            try:
                yield DatabaseRoot(db_root_id, base_uri, prefix)
            finally:
                pxt.drop_dir(prefix, force=True)

    _validate_catalog_state()


def _free_disk_space() -> None:
    assert IN_CI

    # In CI, we sometimes run into disk space issues. We try to mitigate this by clearing out various caches between
    # tests.

    if Env._instance is None:
        # Pixeltable was never initialized in this process, so there's nothing to clean up.
        return

    # Clear the temp store and media dir
    try:
        TempStore.clear()
        LocalStore(Env.get().media_dir).clear()
        _logger.info('Cleared TempStore and media dir.')
    except PermissionError:
        # Sometimes this happens on Windows if a file is held open by a concurrent process.
        _logger.info('PermissionError trying to clear TempStore and media dir.')

    try:
        _clear_hf_caches()
    except ImportError:
        pass  # huggingface_hub not installed in this CI environment


def _clear_hf_caches() -> None:
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.constants import HF_HOME, HUGGINGFACE_HUB_CACHE

    assert IN_CI

    if pathlib.Path(HUGGINGFACE_HUB_CACHE).exists():
        try:
            # Scan the cache directory for all revisions of all models
            cache_info = scan_cache_dir()
            revisions_to_delete = [
                revision.commit_hash
                for repo in cache_info.repos
                # Keep around models that are used by multiple tests
                if repo.repo_id
                not in (
                    'openai/clip-vit-base-patch32',
                    'intfloat/e5-large-v2',
                    'sentence-transformers/all-mpnet-base-v2',
                    'sentence-transformers/all-MiniLM-L6-v2',
                )
                for revision in repo.revisions
            ]
            cache_info.delete_revisions(*revisions_to_delete).execute()
            _logger.info(f'Deleted {len(revisions_to_delete)} revision(s) from huggingface hub cache directory.')
        except (OSError, PermissionError) as exc:
            _logger.info(
                f'{type(exc).__name__} trying to clear huggingface hub cache directory: {HUGGINGFACE_HUB_CACHE}'
            )

    huggingface_xet_cache = pathlib.Path(HF_HOME) / 'xet'
    if huggingface_xet_cache.exists():
        try:
            shutil.rmtree(huggingface_xet_cache)
            huggingface_xet_cache.mkdir()
            _logger.info(f'Deleted xet cache directory: {huggingface_xet_cache}')
        except (OSError, PermissionError) as exc:
            _logger.info(
                f'{type(exc).__name__} trying to clear huggingface xet cache directory: {huggingface_xet_cache}'
            )


# Get all known metadata table names and cache them
_MD_TABLE_NAMES = set(base_metadata.tables.keys())


def clean_db(drop_md_tables: bool = False) -> None:
    engine = Env.get().engine
    inspector = sql.inspect(engine)
    all_table_names = set(inspector.get_table_names())
    data_table_names = all_table_names - _MD_TABLE_NAMES
    existing_md_names = all_table_names & _MD_TABLE_NAMES

    with engine.connect() as conn:
        # Drop data tables
        if data_table_names:
            table_names = ', '.join(f'"{t}"' for t in data_table_names)
            conn.execute(text(f'DROP TABLE IF EXISTS {table_names} CASCADE'))

        if existing_md_names:
            table_names = ', '.join(f'"{t}"' for t in existing_md_names)
            if drop_md_tables:
                # Drop existing metadata tables
                conn.execute(text(f'DROP TABLE IF EXISTS {table_names} CASCADE'))
            else:
                # Truncate existing metadata tables
                conn.execute(text(f'TRUNCATE TABLE {table_names} CASCADE'))
        conn.commit()


def _requested_is_data_versioned(request: pytest.FixtureRequest) -> bool:
    """The `is_data_versioned` value requested by a dependent test, or True if it doesn't declare the axis.

    Shared by the table-building fixtures below (`test_tbl` and friends): none of them request
    `is_data_versioned` directly, since that would put it in every dependent test's fixture closure and fork
    the entire suite. A test that also declares `is_data_versioned` gets the variant that parameter calls for;
    every other test gets a data-versioned table.
    """
    return request.getfixturevalue('is_data_versioned') if 'is_data_versioned' in request.fixturenames else True


@pytest.fixture(scope='function')
def test_tbl(db_root: DatabaseRoot, request: pytest.FixtureRequest) -> pxt.Table:
    """The standard test table."""
    return create_test_tbl(
        db_root.make_catalog_path('test_tbl'), is_data_versioned=_requested_is_data_versioned(request)
    )


@pytest.fixture(scope='function')
def reload_tester(init_env: None) -> ReloadTester:
    return ReloadTester()


_SERVED_DIR = TESTS_DIR.parent  # repo root


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


class SampleFileServer:
    """Handle on the HTTP server started by the `sample_file_server` fixture, which serves the repo tree."""

    base_url: str

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url

    def url(self, path: str | pathlib.Path, db_root: DatabaseRoot | None = None) -> str:
        """Return the http:// URL of `path`, given either as an absolute path in the repo or relative to its root."""
        rel_path = pathlib.Path(path)
        if rel_path.is_absolute():
            assert rel_path.is_relative_to(_SERVED_DIR)
            rel_path = rel_path.relative_to(_SERVED_DIR)

        if db_root is not None and db_root.is_cloud:
            # For cloud tests, we need to send an actual URL; Pixeltable cloud obviously can't see 127.0.0.1
            base_url = 'https://raw.githubusercontent.com/pixeltable/pixeltable/main/'
        else:
            base_url = self.base_url

        return base_url + urllib.parse.quote(rel_path.as_posix())


@pytest.fixture
def sample_file_server() -> Iterator[SampleFileServer]:
    """Serve the local sample files (`tests/data`, `docs/resources`, ...) over a localhost HTTP server.

    Tests that need a file reachable by http:// URL (rather than a local path or file:// URL) can get one with
    `sample_file_server.url(<path of the file>)`, exercising the same download path as an internet URL without the
    latency and flakiness of fetching one. Requesting a path that isn't in the tree yields a genuine 404.
    """
    handler = functools.partial(_QuietHandler, directory=str(_SERVED_DIR))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SampleFileServer(f'http://127.0.0.1:{server.server_address[1]}/')
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope='function')
def test_tbl_exprs(test_tbl: pxt.Table) -> list[exprs.Expr]:
    t = test_tbl
    return [
        t.c1,
        t.c7['*'].f1,
        exprs.Literal('test'),
        exprs.InlineDict(
            {'a': t.c1, 'b': t.c6.f1, 'c': 17, 'd': exprs.InlineDict({'e': t.c2}), 'f': exprs.InlineList([t.c3, t.c3])}
        ),
        exprs.InlineList([[t.c2, t.c2], [t.c2, t.c2]]),
        t.c2 > 5,
        t.c2 == None,
        ~(t.c2 > 5),
        (t.c2 > 5) & (t.c1 == 'test'),
        (t.c2 > 5) | (t.c1 == 'test'),
        pxtf.map(t.c7['*'].f5, lambda x: [x[3], x[2], x[1], x[0]]),
        t.c8[0, 1:],
        t.c2.isin([1, 2, 3]),
        t.c2.isin(t.c6.f5),
        t.c2.astype(pxt.Float | None),
        (t.c2 + 1).astype(pxt.Float | None),
        t.c2.apply(str),
        (t.c2 + 1).apply(str),
        t.c3.apply(str),
        t.c4.apply(str),
        t.c5.apply(str),
        t.c6.apply(str),
        t.c1.apply(json.loads),
        t.c8.errortype,
        t.c8.errormsg,
        pxtf.sum(t.c2, group_by=t.c4, order_by=t.c3),
    ]


@pytest.fixture(scope='function')
def all_datatypes_tbl(db_root: DatabaseRoot, request: pytest.FixtureRequest) -> pxt.Table:
    return create_all_datatypes_tbl(
        name=db_root.make_catalog_path('all_datatype_tbl'), is_data_versioned=_requested_is_data_versioned(request)
    )


@pytest.fixture(scope='function')
def img_tbl(db_root: DatabaseRoot, request: pytest.FixtureRequest) -> pxt.Table:
    # on cloud/proxy, limit the number of rows so that we're not sending a massive image set on every test that uses
    # img_tbl. For local, use the full image set.
    num_rows = 0 if db_root.id == 'local' else 20
    return create_img_tbl(db_root.make_catalog_path('test_img_tbl'), num_rows, _requested_is_data_versioned(request))


@pytest.fixture(scope='function')
def img_tbl_exprs(indexed_img_tbl: pxt.Table) -> list[exprs.Expr]:
    t = indexed_img_tbl
    return [
        t.img.width,
        t.img.rotate(90),
        # we're using a list here, not a tuple; the latter turns into a list during the back/forth conversion
        t.img.rotate(90).resize([224, 224]),
        t.img.fileurl,
        t.img.localpath,
        t.img.similarity(string='red truck', idx='img_idx0'),
    ]


@pytest.fixture(scope='function')
def multi_img_tbl_exprs(multi_idx_img_tbl: pxt.Table) -> list[exprs.Expr]:
    t = multi_idx_img_tbl
    return [t.img.similarity(string='red truck', idx='img_idx1'), t.img.similarity(string='red truck', idx='img_idx2')]


@pytest.fixture(scope='function')
def small_img_tbl(db_root: DatabaseRoot, request: pytest.FixtureRequest) -> pxt.Table:
    return create_img_tbl(
        db_root.make_catalog_path('small_img_tbl'), num_rows=40, is_data_versioned=_requested_is_data_versioned(request)
    )


@pytest.fixture(scope='function')
def indexed_img_tbl(db_root: DatabaseRoot, local_embed: pxt.Function, request: pytest.FixtureRequest) -> pxt.Table:
    t = create_img_tbl(
        db_root.make_catalog_path('indexed_img_tbl'),
        num_rows=40,
        is_data_versioned=_requested_is_data_versioned(request),
    )
    t.add_embedding_index(
        'img', idx_name='img_idx0', metric='cosine', image_embed=local_embed, string_embed=local_embed
    )
    return t


@pytest.fixture(scope='function')
def multi_idx_img_tbl(db_root: DatabaseRoot, local_embed: pxt.Function, request: pytest.FixtureRequest) -> pxt.Table:
    t = create_img_tbl(
        db_root.make_catalog_path('multi_idx_img_tbl'),
        num_rows=4,
        is_data_versioned=_requested_is_data_versioned(request),
    )
    t.add_embedding_index(
        'img', idx_name='img_idx1', metric='cosine', image_embed=local_embed, string_embed=local_embed
    )
    t.add_embedding_index(
        'img', idx_name='img_idx2', metric='cosine', image_embed=local_embed, string_embed=local_embed
    )
    return t


# Deterministic, download-free embedding (see tests.utils.local_embedding). Same shape as clip. Use this instead
# of HF models fixtures, unless you intend to test the HF models specifically.
@pytest.fixture
def local_embed() -> pxt.Function:
    return local_embedding.using(dim=512)


# Parametrized embedding selectors for tests that assert real-model semantics:
# - the 'local_embed' param runs the full test body against the download-free embedding
# - the real-model param is marked 'resource_intensive', in the 'large_model' xdist group
# Each fixture returns (embedding, is_dummy_model); skip model-dependent assertions when is_dummy_model.
@pytest.fixture(
    params=[
        pytest.param(False, id='local_embed'),
        pytest.param(
            True, id='clip_embed', marks=[pytest.mark.resource_intensive, pytest.mark.xdist_group('large_model')]
        ),
    ]
)
def clip_or_local(request: pytest.FixtureRequest) -> tuple[pxt.Function, bool]:
    if request.param:
        return request.getfixturevalue('clip_embed'), False
    return local_embedding.using(dim=512), True


@pytest.fixture(
    params=[
        pytest.param(False, id='local_embed'),
        pytest.param(
            True, id='mpnet_embed', marks=[pytest.mark.resource_intensive, pytest.mark.xdist_group('large_model')]
        ),
    ]
)
def mpnet_or_local(request: pytest.FixtureRequest) -> tuple[pxt.Function, bool]:
    if request.param:
        # before requesting all_mpnet_embed, whose setup fails without the package
        skip_test_if_not_installed('sentence_transformers')
        return request.getfixturevalue('all_mpnet_embed'), False
    return local_embedding.using(dim=512), True


# Fixtures for various reusable Huggingface models. We build in retries to guard against network issues.


def _retry_hf(fn: Callable) -> Callable:
    return tenacity.retry(
        stop=tenacity.stop_after_attempt(3),
        wait=tenacity.wait_exponential(multiplier=2, min=5, max=60),
        retry=tenacity.retry_if_exception_type(requests.ReadTimeout),
        reraise=True,
    )(fn)


@pytest.fixture(scope='session')
@_retry_hf
def clip_embed() -> pxt.Function:
    try:
        return clip.using(model_id='openai/clip-vit-base-patch32')
    except ImportError:
        return None  # Any time this happens, the test wil be skipped anyway.


@pytest.fixture(scope='session')
@_retry_hf
def e5_embed() -> pxt.Function:
    if IN_CI and platform.system() == 'Windows':
        pytest.skip('`sentence-transformers` crashes on Windows CI (memory pressure?)')
    try:
        return sentence_transformer.using(model_id='intfloat/e5-large-v2')
    except ImportError:
        return None


@pytest.fixture(scope='session')
@_retry_hf
def all_mpnet_embed() -> pxt.Function:
    try:
        return sentence_transformer.using(model_id='all-mpnet-base-v2')
    except ImportError:
        return None
