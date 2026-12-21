"""Client-only support: daemon orchestration (probe /api/health, spawn/kill/restart the daemon, read the
pidfile, tail the log on failed startup), the stdlib HTTP client (get/post), and CLI path and output
helpers. Kept to the
stdlib plus psutil, so importing this on every `pxt` invocation stays cheap."""

import contextlib
import errno
import functools
import http.client
import io
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NoReturn

import psutil
import pydantic

from pixeltable_cli import types
from pixeltable_cli.process import find_process, terminate_and_wait
from pixeltable_cli.utils import (
    _IDENTITY_KEYS,
    _resolve_pixeltable_home,
    env_fingerprint,
    get_port,
    identity,
    pidfile_path,
    project_root,
    validate_path_shape,
)

_IS_WINDOWS = platform.system() == 'Windows'

# Set by coding agents in the environment of the commands they run, as @vercel/detect-agent reads
# them: variable -> agent. Left out: CURSOR_TRACE_ID and REPL_ID, which every Cursor terminal and
# Replit shell carries, and the COPILOT_* settings, which a person's shell profile can export.
AGENT_MARKERS = {
    'CURSOR_AGENT': 'cursor',
    'GEMINI_CLI': 'gemini',
    'CODEX_SANDBOX': 'codex',
    'CODEX_CI': 'codex',
    'CODEX_THREAD_ID': 'codex',
    'ANTIGRAVITY_AGENT': 'antigravity',
    'AUGMENT_AGENT': 'augment',
    'OPENCODE_CLIENT': 'opencode',
    'CLAUDECODE': 'claude',
    'CLAUDE_CODE': 'claude',
}


def coding_agent() -> str | None:
    """Return the name of the coding agent whose marker is set in the environment, if any."""
    if os.environ.get('CURSOR_EXTENSION_HOST_ROLE') == 'agent-exec':
        return 'cursor'
    return next((agent for marker, agent in AGENT_MARKERS.items() if os.environ.get(marker, '') != ''), None)


# shared exit codes for all commands
EXIT_IN_AGREEMENT = 0
EXIT_ERROR = 1
EXIT_CHANGES_PENDING = 2
EXIT_REFUSED = 3

# management_client.USER_ACTION_CODES; this module does not import pixeltable
USER_ACTION_CODES = frozenset(('PAYMENT_REQUIRED', 'PLAN_LIMIT', 'STORE_FULL'))


def session_key() -> str:
    """Stable per-terminal session id: the invoking shell's pid plus its creation time.

    The creation time distinguishes a recycled pid, so a stale working directory can't bleed into an unrelated
    shell that the OS later assigns the same pid.

    On POSIX the `pxt` console script is exec'd in place, so the parent process is the shell itself. On Windows
    the console-script entry point is an .exe trampoline that launches the interpreter as a child and stays its
    parent: a distinct pid for every `pxt` invocation, which would give each command its own session and defeat
    the working directory. Step up to the trampoline's own parent to recover the shell that all of a terminal's
    commands share, falling back to the trampoline if that can't be resolved.
    """
    proc = psutil.Process(os.getppid())
    if _IS_WINDOWS:
        proc = proc.parent() or proc
    return process_key(proc)


def session_is_live(session: str) -> bool:
    """Whether session, a session_key() value, identifies a running shell."""
    return _process_with_key(session) is not None


def process_key(proc: psutil.Process) -> str:
    """Return proc's pid and creation time as a key that still identifies proc after the OS reuses its pid."""
    return f'{proc.pid}:{proc.create_time()}'


def _process_with_key(key: str) -> psutil.Process | None:
    """Return the running process with this process_key() value, or None."""
    pid, sep, started_at = key.partition(':')
    if sep == '':
        return None  # a pid alone, from before keys recorded the creation time, identifies no process
    try:
        return find_process(int(pid), float(started_at))
    except ValueError:
        return None


def base_url() -> str:
    return f'http://127.0.0.1:{get_port()}'


def health_url() -> str:
    return f'{base_url()}/api/health'


def _daemon_log_path() -> str:
    """Per-port log path, matching the per-port pidfile."""
    return os.path.join(_resolve_pixeltable_home(), 'logs', f'pxt-daemon-{get_port()}.log')


def read_pidfile() -> psutil.Process | None:
    """Return the daemon that wrote the pidfile, or None if the file is missing or unusable or that daemon is gone."""
    try:
        with open(pidfile_path(), encoding='utf-8') as f:
            return _process_with_key(f.read().strip())
    except OSError:
        return None


def fetch_health(timeout: float = 0.3) -> dict[str, Any] | None:
    """What the daemon reports about itself, or None if nothing usable answered within timeout."""
    return _probe_health(timeout)[0]


def _probe_health(timeout: float) -> tuple[dict[str, Any] | None, str | None]:
    """fetch_health(), and the reason nothing usable answered (None when something did)."""
    try:
        with urllib.request.urlopen(health_url(), timeout=timeout) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return None, str(e)
    except urllib.error.URLError as e:
        return None, str(e.reason)
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
        return None, str(e) or type(e).__name__
    # Verify this is actually our daemon and not some other service on the same port that
    # happens to return a JSON object with an ok=true field. Require both the pxt service
    # marker and the full set of identity fields the mismatch / kill logic relies on.
    if not isinstance(body, dict) or body.get('service') != 'pxt' or not body.get('ok'):
        return None, 'the responder is not a pxt daemon'
    required = ('pid', 'started_at', *_IDENTITY_KEYS)
    if not all(k in body for k in required):
        return None, 'the responder did not report its identity'
    return body, None


def is_running(timeout: float = 0.3) -> bool:
    return fetch_health(timeout) is not None


def port_is_open(timeout: float = 0.3) -> bool:
    """Report whether something accepts a connection on the daemon's port.

    A daemon busy with a request answers the connection but not the request, which tells 'still there, working'
    apart from 'gone'.
    """
    return _connect_error(timeout) == 0


def _connect_error(timeout: float) -> int:
    """The error number of a connection to the daemon's port, 0 if it connects."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex(('127.0.0.1', get_port()))


def _identity_diff(client: dict[str, Any], daemon: dict[str, Any]) -> list[str]:
    """Return the list of identity keys whose values differ."""
    return [k for k in _IDENTITY_KEYS if client.get(k) != daemon.get(k)]


def _serves_another_project(daemon: dict[str, Any]) -> bool:
    """Report whether the daemon's project root differs from the one the working directory establishes.

    A working directory that establishes no project asks for nothing, and leaves the daemon as it is.
    """
    root = project_root()
    return root is not None and daemon.get('project_root') != root


_TAIL_BYTES = 64 * 1024  # plenty of headroom for n_lines while bounding memory on huge logs


def _tail_daemon_log(n_lines: int = 10) -> str:
    try:
        with open(_daemon_log_path(), 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - _TAIL_BYTES))
            data = f.read()
    except OSError:
        return ''
    lines = data.decode('utf-8', errors='replace').splitlines()
    return '\n'.join(lines[-n_lines:]).rstrip()


def _await_health(timeout: float) -> dict[str, Any] | None:
    """Poll /api/health until it responds or the timeout elapses. Returns what it reported, if anything."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        health = fetch_health()
        if health is not None:
            return health
        time.sleep(0.1)
    return None


# A freshly-spawned daemon doesn't serve /api/health until it finishes importing pixeltable, which on a
# cold, loaded machine (no warm filesystem cache, e.g. the first spawn on a CI runner) can take far longer
# than a warm import: on macOS CI runners, longer than 45s. This bounds how long the client waits for that first
# response; it returns as soon as /api/health answers or the daemon fails, so a generous value only adds headroom for
# the slow case and never delays a warm start or a failed one.
_STARTUP_HEALTH_TIMEOUT_SECS = 120.0


@functools.cache  # once per command
def _announce_startup() -> None:
    """Tell a user at a terminal why the command is waiting."""
    if sys.stderr.isatty():
        print('pxt: Starting the Pixeltable daemon. This can take a minute the first time...', file=sys.stderr)


def start_daemon(timeout: float = _STARTUP_HEALTH_TIMEOUT_SECS) -> dict[str, Any]:
    """Start a daemon, wait for it to serve /api/health, and return what it reported.

    The new daemon exits instead of serving when another daemon holds the port, which then answers in its place.
    Raises when the new daemon fails with nothing listening on the port, or when nothing answers within timeout.
    """
    log_path = _daemon_log_path()
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        # POSIX: setsid() detaches from the controlling terminal; Windows: a new process
        # group + DETACHED_PROCESS gives the same "survive the parent shell" property.
        popen_kwargs: dict[str, Any] = {'stdin': subprocess.DEVNULL}
        if _IS_WINDOWS:
            popen_kwargs['creationflags'] = (
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
            )
        else:
            popen_kwargs['start_new_session'] = True

        # `python -m` puts the daemon's working directory at the front of sys.path. If pxt is
        # invoked from a directory that contains a pixeltable/ or pixeltable_cli/ folder, that
        # folder shadows the installed package and the daemon imports the wrong code. Anchor the
        # daemon's cwd to the pixeltable home (which holds no importable packages) and set
        # PYTHONSAFEPATH so the working directory is not prepended to sys.path at all (3.11+).
        env = {**os.environ, 'PYTHONSAFEPATH': '1'}
        # a daemon starts in the Pixeltable home, which marks no project, so its command line carries the
        # project it serves
        root = project_root()
        args = [sys.executable, '-m', 'pixeltable_cli.server.daemon']
        if root is not None:
            args += ['--project-root', root]
        with open(log_path, 'a', encoding='utf-8') as log:
            daemon = subprocess.Popen(
                args, stdout=log, stderr=log, cwd=_resolve_pixeltable_home(), env=env, **popen_kwargs
            )
    except OSError as e:
        reason = e.strerror or e.__class__.__name__
        raise RuntimeError(f'pxt daemon log unavailable ({log_path}): {reason}') from None

    start = time.monotonic()
    deadline = start + timeout
    listening = failed = False
    while True:
        health, failure = _probe_health(0.3)
        if health is not None:
            return health
        if time.monotonic() - start > 2:
            _announce_startup()
        exit_code = daemon.poll()
        if exit_code not in (None, 0) and not listening:
            # A daemon that loses the race for the port to another one starting at the same time exits with an error,
            # possibly before the winner's first answer. Only a refused connection shows that nothing holds the port:
            # one that times out can be waiting in the full accept queue of a winner still in its startup. The timeout
            # leaves room for Windows, which takes about 2s to report a refused connection.
            error = _connect_error(3.0)
            listening = error == 0
            failed = error == errno.ECONNREFUSED
        if failed or time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    if failed:
        msg = f'pxt daemon exited with code {exit_code} before it came up'
    else:
        state = f'pid {daemon.pid} still running' if exit_code is None else f'pid {daemon.pid} exited ({exit_code})'
        msg = f'pxt daemon did not come up within {timeout:.0f}s ({state}; last health check: {failure})'
    tail = _tail_daemon_log()
    if tail != '':
        msg += f'\n--- daemon log tail ---\n{tail}'
    raise RuntimeError(msg)


# A daemon that is starting up has already written its pidfile (the bind precedes the write) but
# does not serve /api/health until it finishes importing pixeltable. Before treating a live-but-silent daemon as hung,
# give it this long to come up so we don't kill one that a concurrent pxt invocation just spawned.
_STARTUP_GRACE_PERIOD_SECS = 10.0


# how long a stopped daemon gets to exit before it is killed: the next daemon needs its port
DAEMON_STOP_TIMEOUT_SECS = 5.0


class DaemonBusyError(RuntimeError):
    """The daemon has to restart, but it is serving requests."""


def describe_in_flight_requests(in_flight_requests: list[Any]) -> str:
    """Describe each request in in_flight_requests by method, path and age."""
    now = time.time()
    return ', '.join(
        f'{r["method"]} {r["path"]} ({now - r["started_at"]:.0f}s)' for r in in_flight_requests if isinstance(r, dict)
    )


def _restart_if_mismatched(health: dict[str, Any]) -> None:
    """Replace the daemon that reported health if it belongs to another install, environment or project."""
    diff = _identity_diff(identity(), health)
    if _serves_another_project(health):
        diff = [*diff, 'project_root']
    if len(diff) > 0:
        # Identity mismatch: the daemon was launched against a different install or env snapshot than the
        # client now sees (eg, after pip install -U pixeltable, or after installing another package).
        _replace_daemon(health)


def _replace_daemon(health: dict[str, Any]) -> None:
    """Stop the daemon that reported health and start a new one. Raises DaemonBusyError if it is serving requests."""
    in_flight = health.get('in_flight', [])
    if len(in_flight) > 0:
        raise DaemonBusyError(
            f'the daemon has to restart, but it is serving {plural(len(in_flight), "request")}: '
            f'{describe_in_flight_requests(in_flight)}.\n'
            'Retry when the daemon is idle, or run `pxt daemon restart -f`, which stops every request in progress.'
        )
    # Restart it ourselves rather than making the user do it: a non-None health response means fetch_health()
    # already verified the responder is our daemon.
    reported_pid = health.get('pid')
    # Refuse to target the process if its pid doesn't look real
    if not isinstance(reported_pid, int) or isinstance(reported_pid, bool) or reported_pid <= 0:
        raise RuntimeError(f'daemon on port {get_port()} reported an invalid pid ({reported_pid!r}); not restarting it')
    daemon = find_process(reported_pid, None)
    if daemon is not None:
        terminate_and_wait(daemon, DAEMON_STOP_TIMEOUT_SECS)
    new_health = start_daemon()
    # Cross-verify: the new responder must have a fresh PID and an identity that matches the client's.
    # Anything else means the restart did not actually swap in a daemon belonging to this install/env.
    if new_health.get('pid') == reported_pid:
        reason = f'new daemon kept the killed PID {reported_pid}'
    else:
        # an install that overlaps the restart does not make the restart a failure
        new_diff = [k for k in _identity_diff(identity(), new_health) if k != 'packages_fingerprint']
        if _serves_another_project(new_health):
            new_diff = [*new_diff, 'project_root']
        if len(new_diff) > 0:
            reason = f'new daemon still differs in: {", ".join(new_diff)}'
        else:
            reason = ''
    if reason != '':
        raise RuntimeError(f'pxt daemon restart did not produce a matching responder on port {get_port()}: {reason}')


def ensure_running() -> str:
    health = fetch_health()
    if health is None:
        # Nothing is answering /api/health. Either no daemon is up, or one we started bound the
        # port and then wedged before serving health.
        daemon = read_pidfile()
        if daemon is not None:
            # It may just be slow to answer, so give it a grace window before concluding it is hung;
            # a daemon that comes up in the meantime goes through the same checks as one that
            # answered right away.
            _announce_startup()
            health = _await_health(_STARTUP_GRACE_PERIOD_SECS)
            if health is None:
                terminate_and_wait(daemon, DAEMON_STOP_TIMEOUT_SECS)
        if health is None:
            # the daemon we spawn defers to one that already holds the port, so the responder is not
            # necessarily the process we started
            health = start_daemon()
    _restart_if_mismatched(health)
    return base_url()


class RequestFailedError(Exception):
    """A daemon request that failed; status is None when no response came back."""

    status: int | None
    retryable: bool | None
    server_tb: str | None
    # the daemon's error_code; without one, DAEMON_UNREACHABLE when no daemon answered, HTTP_<status> for a 4xx from its
    # HTTP layer, and INTERNAL_ERROR otherwise
    error_code: str
    detail: str  # the reason, without the status
    as_written: bool  # the message is the control plane's reason, printed without a prefix
    retry_after: float | None  # seconds after which resending may succeed, when the daemon knows
    guide: str | None  # the topic of the agent guide that explains the error, such as 'tables'
    missing_package: str | None  # pip's name for the Pixeltable optional package whose absence caused the error

    def __init__(
        self,
        message: str,
        status: int | None = None,
        retryable: bool | None = None,
        server_tb: str | None = None,
        *,
        error_code: str = 'INTERNAL_ERROR',
        detail: str | None = None,
        as_written: bool = False,
        retry_after: float | None = None,
        guide: str | None = None,
        missing_package: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.server_tb = server_tb
        self.error_code = error_code
        self.detail = detail or message
        self.as_written = as_written
        self.retry_after = retry_after
        self.guide = guide
        self.missing_package = missing_package

    @classmethod
    def from_response(cls, e: urllib.error.HTTPError) -> 'RequestFailedError':
        """The error for a daemon's error response, from the fields of its JSON body."""
        try:
            parsed = json.loads(e.read() or b'null')
        except ValueError:
            parsed = None
        body = parsed if isinstance(parsed, dict) else {}
        detail = str(body.get('detail') or e.reason)
        retryable = body.get('retryable')
        error_code = body.get('error_code')
        retry_after = body.get('retry_after')
        guide = body.get('guide')
        missing_package = body.get('missing_package')
        if not isinstance(error_code, str):
            # the daemon's HTTP layer answers an unknown route, a refused host or an oversized body with no code
            error_code = 'INTERNAL_ERROR' if e.code >= 500 else f'HTTP_{e.code}'
        # a refusal only the user can lift: its reason is printed as the control plane wrote it
        as_written = error_code in USER_ACTION_CODES
        return cls(
            detail if as_written else f'{e.code} {detail}',
            e.code,
            retryable=retryable if isinstance(retryable, bool) else None,
            server_tb=body.get('traceback'),
            error_code=error_code,
            detail=detail,
            as_written=as_written,
            retry_after=retry_after if isinstance(retry_after, (int, float)) else None,
            guide=guide if isinstance(guide, str) else None,
            missing_package=missing_package if isinstance(missing_package, str) else None,
        )

    @property
    def transient(self) -> bool:
        """Whether resending the request may succeed.

        The daemon's retryable flag when it gave one; otherwise True when no response came back, or for a server error.
        """
        if self.retryable is not None:
            return self.retryable
        return self.status is None or self.status >= 500

    def report(self) -> None:
        if json_requested():
            print_error_document(
                self.error_code, self.detail, retryable=self.transient, retry_after=self.retry_after, guide=self.guide
            )
            sys.stdout.flush()
        if self.as_written:
            line = str(self)
        else:
            # a message that ends in a snippet to paste, such as a TOML entry, keeps its last line clean
            line = f'pxt: {self}' + ('\n' if '\n' in str(self) else ' ') + f'[{self.error_code}]'
        print(line, file=sys.stderr)
        if self.server_tb is not None:
            # an unexpected daemon failure carries its traceback; show it so the user can report the error
            print(f'\n--- daemon traceback ---\n{self.server_tb}', file=sys.stderr)
            print_next(
                "pxt feedback --kind bug 'WHAT YOU RAN AND WHAT HAPPENED'",
                'previews a report for the Pixeltable team; send it with --send once the user agrees',
            )


def _request(method: str, path: str, body: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> Any:
    try:
        return _send(method, path, body, params)
    except RequestFailedError as e:
        e.report()
        sys.exit(1)


def _send(method: str, path: str, body: dict[str, Any] | None, params: dict[str, Any] | None) -> Any:
    try:
        return _send_once(method, path, body, params)
    except RequestFailedError as e:
        if e.error_code != 'STALE_CONFIG':
            raise
        stale_config = e.detail
    # the daemon answers STALE_CONFIG before it runs the request, so the request runs once
    health = fetch_health()
    if health is not None:
        with _daemon_failures():
            try:
                _replace_daemon(health)
            except DaemonBusyError as busy:
                raise DaemonBusyError(f'{stale_config}\n\n{busy}') from None
    return _send_once(method, path, body, params)


@contextlib.contextmanager
def _daemon_failures() -> Iterator[None]:
    """Raise a failure to start or replace the daemon as a RequestFailedError."""
    try:
        yield
    except DaemonBusyError as e:
        raise RequestFailedError(str(e), retryable=True, error_code='DAEMON_BUSY') from e
    except RuntimeError as e:
        # resending cannot start a daemon that just failed to
        raise RequestFailedError(str(e), retryable=False, error_code='DAEMON_UNREACHABLE') from e


def _send_once(method: str, path: str, body: dict[str, Any] | None, params: dict[str, Any] | None) -> Any:
    with _daemon_failures():
        base = ensure_running()

    url = f'{base}{path}'
    if params is not None:
        # Drop unset values so the daemon sees its default; coerce bool to '1'/'0' to
        # match the server's query_bool parser.
        filtered = {k: ('1' if v is True else '0' if v is False else v) for k, v in params.items() if v is not None}
        if len(filtered) > 0:
            # doseq=True expands list values into repeated params (?pk=a&pk=b).
            url += '?' + urllib.parse.urlencode(filtered, doseq=True)

    # the daemon compares the env fingerprint with its own and returns an error if the env has changed
    headers: dict[str, str] = {'X-Pxt-Session': session_key(), 'X-Pxt-Env-Fingerprint': json.dumps(env_fingerprint())}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode()
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    # No timeout: localhost call, legitimate operations have no defensible upper bound.
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read() or b'null')
    except urllib.error.HTTPError as e:
        raise RequestFailedError.from_response(e) from e
    except urllib.error.URLError as e:
        raise RequestFailedError(f'cannot reach daemon at {url}: {e.reason}', error_code='DAEMON_UNREACHABLE') from e
    except http.client.HTTPException as e:
        # a truncated or malformed response, eg. the daemon writing headers and then dropping the connection
        raise RequestFailedError(f'bad response from daemon at {url}: {type(e).__name__}: {e}') from e


def get_request(path: str, params: dict[str, Any] | None = None, *, raise_on_error: bool = False) -> Any:
    """GET path from the daemon and return its response; on an error, exit 1 unless raise_on_error is set."""
    if raise_on_error:
        return _send('GET', path, None, params)
    return _request('GET', path, params=params)


def post_request(
    path: str, body: dict[str, Any], *, raise_on_error: bool = False, install_packages: bool = False
) -> Any:
    """POST body to the daemon and return its response; on an error, exit 1 unless raise_on_error is set.

    raise_on_error: raise RequestFailedError instead of exiting.
    install_packages: in the environment that the TypeScript SDK set up, install a Pixeltable optional package that the
        daemon reports missing, then send the request again.
    """
    install_packages = install_packages and in_ts_sdk_environment()
    installed: set[str] = set()
    package: str | None = None
    while True:
        try:
            if package is not None:
                # A schema can need several packages, which the daemon reports one at a time. The next request restarts
                # the daemon, whose packages have changed since it started.
                install_into_ts_sdk_environment(package)
                installed.add(package)
            return _send('POST', path, body, None)
        except RequestFailedError as e:
            package = e.missing_package
            # a package that is still missing once installed is not one that installing it again provides
            if not install_packages or package is None or package in installed:
                if raise_on_error:
                    raise
                e.report()
                sys.exit(1)


# written by the TypeScript SDK's `npx pxt install` into the environment it sets up: the one environment that pxt
# installs packages into on its own
_TS_SDK_MARKER = 'pixeltable-ts-sdk.json'
# torch from here runs on the CPU, which is all a schema's type checks need, and is a fraction of the size of the build
# for CUDA that PyPI serves on Linux
_TORCH_CPU_INDEX = 'https://download.pytorch.org/whl/cpu'


def in_ts_sdk_environment() -> bool:
    """Whether pxt runs in the environment that the TypeScript SDK's `npx pxt install` set up."""
    return (Path(sys.prefix) / _TS_SDK_MARKER).is_file()


def install_into_ts_sdk_environment(package: str) -> None:
    """pip-installs package into this environment, with pip's errors on stderr."""
    print(
        f'pxt: This schema uses a function that needs the `{package}` package. Installing it (first time only)...',
        file=sys.stderr,
    )
    pip = [sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', '--no-input']
    if subprocess.run(
        [*pip, '--extra-index-url', _TORCH_CPU_INDEX, package], stdout=sys.stderr, check=False
    ).returncode:
        raise RequestFailedError(f'Could not install the `{package}` package. See the output of pip above.')


def check_file(route: str, field: str, file: str, *, verb: str, as_json: bool, install_packages: bool = False) -> None:
    """Print what the daemon at route reports about file, and exit 0 when it reports the file valid.

    Sends the absolute path under field, since the daemon reads the file itself. Exit 1 is the error status
    of every verb that takes a file.
    """
    path = Path(file)
    if not path.is_file():
        print(f'pxt {verb}: file not found: {file}', file=sys.stderr)
        sys.exit(1)
    report = types.CheckReport.model_validate(
        post_request(route, {field: str(path.resolve())}, install_packages=install_packages)
    )
    if as_json:
        print(report.model_dump_json(indent=2))
    else:
        for warning in report.warnings:
            print(f'warning: {warning}')
        for error in report.errors:
            print(f'error: {error}', file=sys.stderr)
        if report.valid:
            print(f'{report.file}: valid')
    sys.exit(0 if report.valid else 1)


def validate_path_arg(path: str) -> str:
    """Validate a pxt path's shape and return it unchanged. Paths travel as query params or body fields,
    which the transport URL-encodes, so no encoding happens here. A bad shape (a dotted component other than
    '.' or '..', trailing '/', '//') exits 2 with a clear message before any network round-trip."""
    err = validate_path_shape(path)
    if err is not None:
        print(f'pxt: {err}', file=sys.stderr)
        sys.exit(2)
    return path


def display_path(path: str) -> str:
    """Render a catalog path for human-readable output in the CLI's absolute form: a local path gets a
    leading '/' (matching how an absolute path is typed), a pxt:// URI is shown as-is, and the root is '/'."""
    if path.startswith('pxt://') or path.startswith('/'):
        return path
    return '/' + path


def print_aligned(headers: list[str], rows: list[list[str]], right_align: set[int], indent: str = '') -> None:
    """Print a table whose column widths fit the widest cell, headers included. Prints nothing if rows is empty.

    right_align holds the indices of the columns to right-justify; the rest are left-justified.
    """
    if len(rows) == 0:
        return
    widths = [max(len(c) for c in col) for col in zip(headers, *rows)]

    def fmt(r: list[str]) -> str:
        cells = [c.rjust(w) if i in right_align else c.ljust(w) for i, (c, w) in enumerate(zip(r, widths))]
        return (indent + '  '.join(cells)).rstrip()

    print(fmt(headers))
    for r in rows:
        print(fmt(r))


def stdin_is_a_tty() -> bool:
    """Like `sys.stdin.isatty()`, but on Windows distinguishes real consoles from NUL/other
    character devices. msvcrt's `isatty` returns nonzero for any char device, so `subprocess.DEVNULL`
    (which maps to NUL) is misreported as a TTY; GetConsoleMode() succeeds only on real consoles.
    """
    if not sys.stdin.isatty():
        return False
    if sys.platform != 'win32':
        return True
    import ctypes
    from ctypes import wintypes

    handle = ctypes.windll.msvcrt._get_osfhandle(sys.stdin.fileno())
    mode = wintypes.DWORD()
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))


def plural(n: int, noun: str) -> str:
    """Count and noun, with an s on the noun for every count but one."""
    return f'{n} {noun}' if n == 1 else f'{n} {noun}s'


# the command being run, as main.dispatch() received it, so a refusal can name the command that finishes the job
invocation: list[str] | None = None


def rerun_command(*flags: str) -> str | None:
    """The command being run, with flags added before any '--', as a shell command line; None outside dispatch()."""
    if invocation is None:
        return None
    end = invocation.index('--') if '--' in invocation else len(invocation)
    return shlex.join(['pxt', *invocation[:end], *flags, *invocation[end:]])


def print_next(command: str, effect: str) -> None:
    print(f'next: {command}  # {effect}', file=sys.stderr)


def json_requested() -> bool:
    """Whether the command being run asked for --json output."""
    return invocation is not None and '--json' in invocation


def error_document(
    error_code: str,
    message: str,
    *,
    retryable: bool,
    next_steps: list[dict[str, str]] | None = None,
    retry_after: float | None = None,
    guide: str | None = None,
) -> dict[str, Any]:
    """A failure's --json fields: error_code, message, retryable, retry_after, guide, next."""
    doc: dict[str, Any] = {'error_code': error_code, 'message': message, 'retryable': retryable}
    if retry_after is not None:
        doc['retry_after'] = retry_after
    if guide is not None:
        doc['guide'] = guide
    if next_steps is not None:
        doc['next'] = next_steps
    return doc


def print_error_document(
    error_code: str,
    message: str,
    *,
    retryable: bool,
    next_steps: list[dict[str, str]] | None = None,
    retry_after: float | None = None,
    guide: str | None = None,
) -> None:
    """Prints a failure as the one --json document on stdout."""
    doc = error_document(
        error_code, message, retryable=retryable, next_steps=next_steps, retry_after=retry_after, guide=guide
    )
    print(json.dumps(doc, indent=2))


def print_json(document: dict[str, Any], error: dict[str, Any] | None) -> None:
    """Prints a command's --json document, with a failure's fields (see error_document()) at its top level."""
    print(json.dumps(document if error is None else {**document, **error}, indent=2))


def blocked_document(descriptions: list[str], commands: list[str]) -> dict[str, Any]:
    """The failure of a plan that operations block until the database changes; next runs each command they name."""
    steps = [{'command': c, 'effect': 'clears what blocks the plan'} for c in dict.fromkeys(commands)]
    return error_document('PLAN_BLOCKED', '; '.join(descriptions), retryable=False, next_steps=steps)


def print_blocked(error: dict[str, Any]) -> None:
    """Names, on next: lines, the commands that clear a blocked plan."""
    flush_stdout()
    for step in error['next']:
        print_next(step['command'], step['effect'])


# reports a refusal itself, given its error_document(); a plan command prints the plan with those fields
OnRefusal = Callable[[dict[str, Any]], None]


def confirm_or_exit(prompt: str, force: bool, *, on_refusal: OnRefusal | None = None) -> None:
    """Prompt for yes/no on stdin unless --force; exit with EXIT_REFUSED on anything but yes, or without a TTY.

    See _refuse_unanswered() for the refusal without a TTY.
    """
    if force:
        return
    if not stdin_is_a_tty():
        _refuse_unanswered(prompt, on_refusal=on_refusal)
    sys.stderr.write(f'{prompt} [y/N] ')
    sys.stderr.flush()
    ans = sys.stdin.readline().strip().lower()
    if ans not in ('y', 'yes'):
        # a person said no, so no command is named to get past it
        doc = error_document('CONFIRMATION_DECLINED', f'declined: {prompt}', retryable=False)
        if on_refusal is not None:
            on_refusal(doc)
        elif json_requested():
            print(json.dumps(doc, indent=2))
        flush_stdout()
        print('aborted', file=sys.stderr)
        sys.exit(EXIT_REFUSED)


def _refuse_unanswered(prompt: str, *, on_refusal: OnRefusal | None) -> NoReturn:
    """Refuse a prompt no one can answer, with no TTY, naming the command to rerun with -f.

    on_refusal runs first, for a caller that reports the refusal itself; otherwise, with --json, the refusal is an
    error document on stdout.
    """
    message = f'refusing to proceed without --force/-f (no TTY for confirmation): {prompt}'
    command = rerun_command('-f')
    # the question says what the command does; what follows it, such as 'This is irreversible.', does not
    effect = prompt.partition('?')[0]
    steps = [] if command is None else [{'command': command, 'effect': effect}]
    doc = error_document('CONFIRMATION_REQUIRED', message, retryable=False, next_steps=steps)
    if on_refusal is not None:
        on_refusal(doc)
    elif json_requested():
        print(json.dumps(doc, indent=2))
    flush_stdout()
    print(f'pxt: {message}', file=sys.stderr)
    if command is not None:
        print_next(command, effect)
    sys.exit(EXIT_REFUSED)


def refuse_destructive(prog: str, destructive: int, *, force: bool, on_refusal: OnRefusal) -> NoReturn:
    """Refuse a plan whose destructive operations --allow-destructive did not permit, naming the command that does.

    on_refusal reports the refused plan first.
    """
    message = f'refusing to apply {destructive} destructive operation(s) without --allow-destructive'
    # add -f too when the confirmation that follows would refuse in turn
    flags = ('--allow-destructive',) if force or stdin_is_a_tty() else ('--allow-destructive', '-f')
    command = rerun_command(*flags)
    effect = f'applies {destructive} destructive operation(s)'
    steps = [] if command is None else [{'command': command, 'effect': effect}]
    on_refusal(error_document('DESTRUCTIVE_SCHEMA_CHANGE', message, retryable=False, next_steps=steps))
    flush_stdout()
    print(f'{prog}: {message}', file=sys.stderr)
    if command is not None:
        print_next(command, effect)
    sys.exit(EXIT_REFUSED)


def fail(
    prog: str,
    message: str,
    error_code: str,
    as_json: bool,
    *,
    retryable: bool = False,
    retry_after: int | None = None,
    guide: str | None = None,
    exit_code: int = EXIT_ERROR,
) -> NoReturn:
    """Report a failure of prog on stderr, and with as_json also as the --json document on stdout; then exit."""
    if as_json:
        print_error_document(error_code, message, retryable=retryable, retry_after=retry_after, guide=guide)
    flush_stdout()
    print(f'{prog}: {message}', file=sys.stderr)
    sys.exit(exit_code)


def flush_stdout() -> None:
    # stdout is block-buffered on a pipe; flush it before stderr emits the refusal line
    try:
        sys.stdout.flush()
    except OSError:
        pass


def escape_unencodable_stdout() -> None:
    # on Windows, stdout to a pipe uses the locale's code page, which lacks most characters
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors='backslashreplace')


def print_json_schema(adapter: pydantic.TypeAdapter) -> None:
    # mode='serialization' for computed fields
    print(json.dumps(adapter.json_schema(mode='serialization'), indent=2))
