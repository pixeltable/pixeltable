import dataclasses
import json
import os
import pathlib
import re
import shlex
import shutil
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent
from types import SimpleNamespace
from typing import Any, Callable, Iterator
from unittest.mock import Mock, call, patch

import httpx
import pytest

import pixeltable as pxt
from pixeltable.config import Config, DatabaseConfig
from pixeltable.service import management_client, receipts
from pixeltable.service.db import DbRelease
from pixeltable.service.management_protocol import (
    BlobUpload,
    DatabaseReport,
    DefaultImage,
    ExpectedGenerations,
    GetReceiptsRequest,
    GetReceiptsResponse,
    ListServiceInstancesRequest,
    PrepareUpdateRequest,
    PrepareUpdateResponse,
    RestartServiceInstanceRequest,
    ServiceGeneration,
    ServiceMutation,
    SubmitUpdateRequest,
    SubmitUpdateResponse,
)
from pixeltable.service.resources import ServiceResources
from pixeltable.service.service_md import LocalServiceInstanceRecord, ServiceInstanceRecord
from pixeltable.serving import service as serving_service
from pixeltable.serving.service_instance import ServiceInstance
from pixeltable.serving.service_manager import ServiceManager
from pixeltable.serving.service_manager_proxy import ServiceManagerProxy
from pixeltable.utils.app_module import module_name
from pixeltable.utils.project import ProjectFingerprint
from pixeltable_cli.client.commands import service as service_cmd
from pixeltable_cli.types import (
    GenerationReceipt,
    ReceiptError,
    ReceiptOutcome,
    Resolution,
    ResourcePhase,
    ServiceChangeOp,
    ServiceDiff,
    ServicePlan,
    ServiceSpec,
    ServiceState,
)
from pixeltable_cli.utils import PxtPath

from ..conftest import SampleFileServer
from ..utils import (
    DatabaseRoot,
    assert_image_bytes,
    aux_db_name,
    fetch_presigned,
    free_port,
    get_audio_files,
    get_documents,
    get_video_files,
    home_bucket_uri,
    new_db_uri,
    no_local_db_env,
    pxt_raises,
    skip_test_if_not_installed,
)
from .conftest import (
    BUILD_TIMEOUT,
    EXIT_CHANGES_PENDING,
    EXIT_ERROR,
    INPUT_MEDIA_PREFIX,
    BackgroundPxt,
    PxtRunner,
    assert_in_agreement,
    daemon_pid,
    db_diff,
    db_update,
    disposable_db,
    read_logs_until,
)
from .hosted import (
    APP_FILE,
    await_service_available,
    current_db,
    edit_app,
    project,
    schema_update,
    service_diff,
    service_list,
    service_update,
)

__all__ = ['current_db', 'project']  # fixtures TestCloudService reaches, directly or through another

_REQUEST_TIMEOUT = 30.0

_DEFAULT_IMAGE = DefaultImage(pixeltable_version='0.7.24', python_version='3.12')


@pytest.fixture(scope='module')
def hosted_db(session_cli: PxtRunner, session_project: pathlib.Path) -> Iterator[str]:
    """A database for TestCloudService alone.

    Its scenarios publish their own project with `pxt db update`, which replaces what the database serves,
    so no other test can use it. Creating one runs CodeBuild, hence the module scope.
    """
    with disposable_db(session_cli, new_db_uri(), session_project) as uri:
        yield uri


@pytest.fixture
def authenticated_http(db_root: DatabaseRoot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Send the caller's API key with every request to a hosted service.

    A local service answers whatever reaches its port. A hosted one sits behind the gateway, which
    authenticates every request and reads the key from X-api-key. Patching the verbs rather than the
    call sites keeps a test's request identical whichever target serves it.
    """
    if not db_root.is_cloud:
        return
    import httpx

    key = os.environ['PIXELTABLE_API_KEY']
    for verb in ('get', 'post'):
        original = getattr(httpx, verb)

        def _send(url: Any, *args: Any, _original: Any = original, **kwargs: Any) -> Any:
            headers = {**(kwargs.pop('headers', None) or {}), 'X-api-key': key}
            return _original(url, *args, headers=headers, **kwargs)

        monkeypatch.setattr(httpx, verb, _send)


@pytest.fixture
def no_hosted_services(db_root: DatabaseRoot) -> Iterator[None]:
    """Leave a hosted database holding no service instances.

    The hosted database outlives every test that runs against it, so a service one test leaves behind is
    still deployed while the next one runs, and a recursive list finds it.
    """
    if not db_root.is_cloud:
        yield
        return
    from pixeltable.serving.service_manager import get_manager

    def _clear() -> None:
        manager = get_manager(db_root.prefix)
        for instance in manager.list(recursive=True):
            manager.delete(instance)

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def stop_services(cli: PxtRunner) -> Iterator[None]:
    """Leave nothing running: a service outlives the test that started it, and the next one would see it."""
    yield
    for service in cli('service', 'list', '--json').json:
        cli('service', 'stop', f'{service["catalog_path"]}/{service["name"]}')


def get_services(cli: PxtRunner, target: str | None = None) -> dict[str, dict[str, Any]]:
    """What is running, keyed by service name."""
    args = ['service', 'list', '--json'] if target is None else ['service', 'list', target, '--json']
    return {s['name']: s for s in cli(*args).json}


def deploy(cli: PxtRunner, app: str, target: str, port: int | None = None, schema_file: str | None = None) -> None:
    """Create the tables the models declare, then serve the file's services against them.

    port: the port for the file's one service; None lets the OS choose.
    schema_file: the file with the model base, if it is not app.
    """
    cli('schema', 'update', app if schema_file is None else schema_file, target)
    cli('service', 'update', app, target, '-f', *([] if port is None else ['--port', str(port)]))


def _restart_port(db_root: DatabaseRoot) -> int | None:
    """The port for a service the test restarts, or None for a hosted service, which takes no port.

    A restart binds the service's port again once the new process has started up, and a port the OS chose can be
    handed to another socket in the meantime.
    """
    return None if db_root.is_cloud else free_port()


def _db_update(cli: PxtRunner, db_root: DatabaseRoot) -> None:
    if not db_root.is_cloud:
        return
    cli('db', 'update', db_root.base_uri, '-f', timeout=BUILD_TIMEOUT)


def assert_serving(cli: PxtRunner, app: str, target: str, *names: str) -> dict[str, dict[str, Any]]:
    """Assert that what runs at the target is what's in the file, and that it answers."""
    # rc 2 is 'changes pending', so the runner must not treat it as a failed command
    r = cli('service', 'diff', app, target, '--json', check=False)
    assert r.returncode == 0, r.stdout
    assert r.json['in_agreement'], r.json

    # the expected services are listed
    running = get_services(cli, target)
    assert sorted(running) == sorted(names), running

    for name in names:
        service = running[name]
        served = httpx.get(f'{service["endpoint"]}/openapi.json', timeout=_REQUEST_TIMEOUT)
        assert served.status_code == 200, served.text
        listed_paths = {route['path'] for route in service['spec']['routes']}
        listed_paths |= set(service['spec']['app_paths'])
        served_paths = set(served.json()['paths'])
        # the listed paths are being served, as per the docs endpoint
        assert listed_paths <= served_paths, (listed_paths, sorted(served_paths))
        # of the internal paths, only the routes that poll background jobs are exposed, one per router that has some
        internal_paths = [path for path in served_paths if '/_pxt/' in path]
        assert all(re.search(r'/_pxt/jobs(/[\w-]+)?/\{job_id\}$', path) for path in internal_paths), sorted(
            served_paths
        )
    return running


def _post(endpoint: str, path: str, **body: Any) -> httpx.Response:
    resp = httpx.post(f'{endpoint}{path}', json=body, timeout=_REQUEST_TIMEOUT)
    assert resp.status_code == 200, resp.text
    return resp


def _fetch_media(url: str, db_root: DatabaseRoot) -> bytes:
    """The bytes behind a media url of a response: a hosted service signs a home bucket url, a local one serves the
    file itself."""
    if db_root.is_cloud:
        return fetch_presigned(url, expires_s=3600, host_suffix=f'usercontent.{os.environ["PIXELTABLE_CLOUD_HOST"]}')
    assert '/media/' in url, url
    resp = httpx.get(url, timeout=_REQUEST_TIMEOUT)
    assert resp.status_code == 200, resp.text
    return resp.content


def _await_job(job_url: str, timeout: float = 120.0) -> Any:
    """Poll a background job until it stops being pending, and return what it produced."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = httpx.get(job_url, timeout=_REQUEST_TIMEOUT).json()
        if status['status'] != 'pending':
            assert status['status'] == 'done', status
            return status['result']
        time.sleep(0.2)
    raise AssertionError(f'the job at {job_url} was still pending after {timeout:.0f}s')


# proxy is excluded because get_manager() hands any non-local path to ServiceManagerProxy, so a
# 'pxt://local:db' target reaches the cloud management API, which knows no org named 'local'.
@pytest.mark.db_roots('local', 'cloud-serving', reason='a proxy-daemon database has no service manager of its own')
@pytest.mark.usefixtures('authenticated_http', 'no_hosted_services')
class TestService:
    @pytest.mark.db_roots('local', reason='the schema is generated from the models, so no catalog is read')
    def test_json_schema(self, cli: PxtRunner, db_root: DatabaseRoot) -> None:
        """Both verbs that emit JSON describe it: a plan as an object, a listing as an array."""
        plan = json.loads(cli('service', 'diff', '--json-schema').stdout)
        assert plan['title'] == 'ServicePlan'
        # computed fields reach the output, so they have to reach the schema too
        assert 'in_agreement' in plan['properties']
        assert 'summary' in plan['properties']
        assert plan['$defs']['ServicePlanSummary']['properties']['restarts']['description'] != ''

        listing = json.loads(cli('service', 'list', '--json-schema').stdout)
        assert listing['type'] == 'array'
        assert 'ServiceInstance' in listing['$defs']

    def test_differing_config(
        self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot, session_project: pathlib.Path
    ) -> None:
        """A service inherits the daemon's config values, so a caller with other values restarts the daemon first.

        A secret in the config file of a project with a pixeltable.udf setting is refused.
        """
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('app')
        cli('schema', 'update', app, target)
        differing = {'OPENAI_API_KEY': 'sk-not-the-one-the-daemon-has'}

        pid = daemon_pid(cli)

        # the plan restarts the daemon with the caller's value; rc 2 is 'changes pending'
        r = cli('service', 'diff', app, target, env_overrides=differing, check=False)
        assert r.returncode == 2, r.stderr
        restarted_pid = daemon_pid(cli)
        assert restarted_pid != pid

        # the update runs on that daemon
        cli('service', 'update', app, target, '-f', env_overrides=differing)
        assert daemon_pid(cli) == restarted_pid
        running = cli('service', 'list', target, '--json', env_overrides=differing).json
        assert [s['name'] for s in running] == ['ingest']

        # the same commands run for a caller without the variable
        deploy(cli, app, target)
        assert_serving(cli, app, target, 'ingest')

        # a secret in the config file of a project with a pixeltable.udf setting
        config_file = session_project / 'pixeltable.toml'
        config = config_file.read_text(encoding='utf-8')
        config_file.write_text(
            f"{config}\n[openai]\napi_key = 'sk-project'\n\n[pixeltable.udf.'pixeltable.functions.video.clip']\n",
            encoding='utf-8',
        )
        try:
            r = cli('service', 'diff', app, target, check=False)
            assert r.returncode == 1
            assert "'openai.api_key' in" in r.stderr and 'is a secret' in r.stderr, r.stderr
        finally:
            config_file.write_text(config, encoding='utf-8')

    def test_basic(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """The first service: declare, see what is pending, apply it, use it, take it down."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('app')
        cli('schema', 'update', app, target)

        # nothing is deployed yet, and diff says so in its exit status
        r = cli('service', 'diff', app, target, '--json', check=False)
        assert r.returncode == 2
        assert [(s['name'], s['resolution']) for s in r.json['services']] == [('ingest', 'create')]
        assert [(s['exists'], s['is_local']) for s in r.json['services']] == [(False, not db_root.is_cloud)]
        assert {op['name'] for op in r.json['services'][0]['ops']} == {
            'POST /docs',
            'POST /preview',
            'POST /docs/update',
            'POST /docs/delete',
        }
        assert get_services(cli, target) == {}

        # starting a service interrupts nothing, so it needs no -f, even without a terminal
        r = cli('service', 'update', app, target, '--json')
        assert [(s['exists'], s['is_local']) for s in r.json['services']] == [(True, not db_root.is_cloud)]
        running = assert_serving(cli, app, target, 'ingest')
        assert running['ingest']['app_module'] == 'apps.basic'  # the app corpus sits at <project>/apps
        assert running['ingest']['catalog_path'] == target
        # list reports what each service serves, in Pixeltable's own terms
        routes = {r['path']: r for r in running['ingest']['spec']['routes']}
        assert routes['/docs']['route_type'] == 'insert'
        assert routes['/docs']['inputs'] == ['doc_id', 'title', 'body', 'published']
        assert routes['/docs/delete']['route_type'] == 'delete'

        endpoint = running['ingest']['endpoint']
        resp = _post(endpoint, '/docs', doc_id=1, title='a long enough title', body=None, published=True)
        assert resp.json() == {'title_upper': 'A LONG ENOUGH TITLE', 'summary': 'a long enoug...'}
        docs = pxt.get_table(f'{target}/docs')
        assert docs.where(docs.doc_id == 1).count() == 1

        # a compute route answers without storing a row
        resp = _post(endpoint, '/preview', doc_id=2, title='unstored', published=False)
        assert resp.json() == {'summary': 'unstored'}
        assert docs.count() == 1

        # an update route identifies the row by its primary key, and a delete route removes it
        resp = _post(endpoint, '/docs/update', doc_id=1, title='renamed')
        assert resp.json() == {'title_upper': 'RENAMED'}
        resp = _post(endpoint, '/docs/delete', doc_id=1)
        assert resp.status_code == 200, resp.text
        assert docs.count() == 0

        # a second update has nothing to do, and leaves the process alone
        pid = running['ingest']['pid']
        r = cli('service', 'update', app, target, '-f', '--json')
        assert [s['status'] for s in r.json['services']] == ['skipped']
        assert get_services(cli, target)['ingest']['pid'] == pid

        cli('service', 'stop', f'{target}/ingest'.lstrip('/'))
        # TODO: assert the instance is listed STOPPED, once a local stop keeps its record like a hosted one does
        # assert services(cli, target)['ingest']['state'] == 'STOPPED'

    def test_restart(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """A restart cycles a service onto what it already runs, keeping its endpoint."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('restart')
        deploy(cli, app, target, _restart_port(db_root))
        before = assert_serving(cli, app, target, 'ingest')['ingest']

        uri = f'{target}/ingest'.lstrip('/')
        r = cli('service', 'restart', uri, '--json')
        assert [(op['name'], op['status']) for op in r.json] == [(uri, 'applied')]

        after = assert_serving(cli, app, target, 'ingest')['ingest']
        assert after['endpoint'] == before['endpoint']
        if not db_root.is_cloud:
            # a local instance is one process, and a restart replaces it
            assert after['pid'] != before['pid']
        resp = _post(after['endpoint'], '/docs', doc_id=1, title='a long enough title', body=None, published=True)
        assert resp.json() == {'title_upper': 'A LONG ENOUGH TITLE', 'summary': 'a long enoug...'}

        # restarting something that is not running is reported, not an error
        r = cli('service', 'restart', 'nosuch', '--json')
        assert [(op['name'], op['status']) for op in r.json] == [('nosuch', 'skipped')]

        cli('service', 'stop', uri)

    @pytest.mark.db_roots('local', reason='a hosted service answers on its own hostname and takes no port')
    def test_busy_port(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """A service refuses a port that something else listens on, rather than share it."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('busy')
        cli('schema', 'update', app, target)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(('127.0.0.1', 0))
            holder.listen()
            port = holder.getsockname()[1]
            r = cli('service', 'update', app, target, '-f', '--port', str(port), check=False)

        assert r.returncode == 1
        assert f"Cannot serve 'ingest' on port {port}" in r.stderr, r.stderr
        assert get_services(cli, target) == {}, 'a refused update started nothing'

    def test_iteration(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """Make edits to a source file."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        target = db_root.make_catalog_path('app')

        # a copy of basic.py, which declares one service named 'ingest', for this test to edit
        app_file = pathlib.Path(apps('basic.py')).parent / 'iteration_2_app.py'
        shutil.copy(apps('basic.py'), app_file)

        _db_update(cli, db_root)
        deploy(cli, str(app_file), target, _restart_port(db_root))
        before = assert_serving(cli, str(app_file), target, 'ingest')['ingest']

        # add one route to the file: additive, because what is already served keeps being served
        app_file.write_text(
            app_file.read_text(encoding='utf-8')
            + dedent("""
                ingest.add_compute_route(
                    Docs,
                    path='/shout',
                    inputs=[Docs.doc_id, Docs.title, Docs.published],
                    outputs=[Docs.title_upper],
                )
                """),
            encoding='utf-8',
        )
        _db_update(cli, db_root)
        r = cli('service', 'diff', str(app_file), target, '--json', check=False)
        assert [s['resolution'] for s in r.json['services']] == ['update_additive']
        # the edit that added the route also changed the project's runtime env
        assert [(op['target'], op['op']) for s in r.json['services'] for op in s['ops']] == [
            ('route', 'add'),
            ('project', 'alter'),
        ], r.stdout
        assert r.json['summary']['restarts'] == (0 if db_root.is_cloud else 1)

        # a dry run reports the same and changes nothing
        r = cli('service', 'update', str(app_file), target, '-n', check=False)
        assert r.returncode == 2
        if not db_root.is_cloud:
            # pid is only available for local
            assert get_services(cli, target)['ingest']['pid'] == before['pid']

        if db_root.is_cloud:
            # a hosted service keeps serving until its new pods are ready, so the update needs no -f
            r = cli('service', 'update', str(app_file), target, '--json')
        else:
            # restarting a running local service interrupts its callers, so without a terminal it needs -f
            r = cli('service', 'update', str(app_file), target, '--json', check=False)
            assert r.returncode == 3
            next_command = shlex.join(['pxt', 'service', 'update', str(app_file), target, '--json', '-f'])
            assert [n['command'] for n in r.json['next']] == [next_command]
            assert get_services(cli, target)['ingest']['pid'] == before['pid']
            r = cli('service', 'update', str(app_file), target, '-f', '--json')
        assert [s['status'] for s in r.json['services']] == ['applied']
        after = assert_serving(cli, str(app_file), target, 'ingest')['ingest']
        if not db_root.is_cloud:
            # pid and port are only available for local
            assert after['pid'] != before['pid'], 'a changed declaration is applied by replacing the process'
            assert after['port'] == before['port'], 'a restart serves on the port callers were given'
        assert after['endpoint'] == before['endpoint']

        # the added route serves, and so do the routes that were already there
        assert _post(after['endpoint'], '/shout', doc_id=3, title='new route', published=True).json() == {
            'title_upper': 'NEW ROUTE'
        }
        assert _post(after['endpoint'], '/preview', doc_id=4, title='still here', published=True).status_code == 200

    def test_custom_app_edits(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """Editing a served application: a path it adds is applied by restarting the service."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        target = db_root.make_catalog_path('app')

        # create a copy of served_app.py so we can make edits
        app_file = pathlib.Path(apps('served_app.py')).parent / 'notes_app.py'
        shutil.copy(apps('served_app.py'), app_file)

        _db_update(cli, db_root)
        deploy(cli, str(app_file), target, _restart_port(db_root))

        running = assert_serving(cli, str(app_file), target, 'notes_app')['notes_app']
        assert running['spec']['app_paths'] == ['/notes', '/notes/count']

        assert _post(running['endpoint'], '/notes?note_id=1&text=hello').json() == {'rows': 1}
        counted = httpx.get(f'{running["endpoint"]}/notes/count', timeout=_REQUEST_TIMEOUT)
        assert counted.json() == {'count': 1}, counted.text
        assert pxt.get_table(f'{target}/notes').select().collect()['text_upper'] == ['HELLO']

        # we're adding a route
        app_file.write_text(
            app_file.read_text(encoding='utf-8')
            + dedent("""
                @scribe.get('/notes/upper')
                def upper_notes() -> dict[str, list[str]]:
                    return {'upper': [row['text_upper'] for row in Notes.select(Notes.text_upper).collect()]}
                """),
            encoding='utf-8',
        )
        _db_update(cli, db_root)
        r = cli('service', 'diff', str(app_file), target, '--json', check=False)
        assert [s['resolution'] for s in r.json['services']] == ['update_additive']
        assert [(op['op'], op['name']) for s in r.json['services'] for op in s['ops']] == [
            ('add', '/notes/upper'),
            ('alter', 'project'),
        ]

        cli('service', 'update', str(app_file), target, '-f')
        after = assert_serving(cli, str(app_file), target, 'notes_app')['notes_app']
        if not db_root.is_cloud:
            # pid is only available for local
            assert after['pid'] != running['pid'], 'a changed application is applied by replacing the process'
        upper = httpx.get(f'{after["endpoint"]}/notes/upper', timeout=_REQUEST_TIMEOUT)
        assert upper.json() == {'upper': ['HELLO']}, upper.text

    def test_source_change(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """An edited udf body restarts the service and the plan names the file."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        target = db_root.make_catalog_path('app')
        app_file = pathlib.Path(apps('basic.py')).parent / 'source_change_app.py'
        shutil.copy(apps('basic.py'), app_file)
        app_file.write_text(
            app_file.read_text(encoding='utf-8').replace(
                'from apps.udfs import excerpt',
                '@pxt.udf\ndef excerpt(text: str, n: int = 12) -> str:\n'
                "    return text if len(text) <= n else f'{text[:n]}...'",
            ),
            encoding='utf-8',
        )
        _db_update(cli, db_root)
        deploy(cli, str(app_file), target, _restart_port(db_root))

        # the archive is the whole project, so adding any file needs a db update
        (app_file.parent / f'unimported_{db_root.id}.py').write_text('unused = 1\n', encoding='utf-8')
        r = cli('service', 'diff', str(app_file), target, '--json', check=False)
        assert r.returncode == 2, r.stdout
        _db_update(cli, db_root)
        cli('service', 'update', str(app_file), target, '-f')
        before = assert_serving(cli, str(app_file), target, 'ingest')['ingest']

        # we're doing an in-place edit of a udf
        app_file.write_text(
            app_file.read_text(encoding='utf-8').replace(
                "return text if len(text) <= n else f'{text[:n]}...'", 'return text.upper()'
            ),
            encoding='utf-8',
        )

        if db_root.is_cloud:
            # this needs a db update
            r = cli('service', 'diff', str(app_file), target, '--json', check=False)
            assert r.returncode == 2, r.stdout
            assert [s['resolution'] for s in r.json['services']] == ['blocked'], r.stdout
            [op] = [op for s in r.json['services'] for op in s['ops'] if op['target'] == 'project']
            assert f'pxt db update {db_root.base_uri}' in op['description'], op['description']
            _db_update(cli, db_root)

        r = cli('service', 'diff', str(app_file), target, '--json', check=False)
        assert r.returncode == 2
        assert [s['resolution'] for s in r.json['services']] == ['update_additive']
        ops = [op for s in r.json['services'] for op in s['ops']]
        assert [(op['target'], op['op'], op['severity']) for op in ops] == [('project', 'alter', 'additive')]
        assert 'apps/source_change_app.py changed' in ops[0]['description'], ops[0]['description']

        cli('service', 'update', str(app_file), target, '-f')
        after = assert_serving(cli, str(app_file), target, 'ingest')['ingest']
        if not db_root.is_cloud:
            # pid is only available for local
            assert after['pid'] != before['pid'], 'the new source is served by a new process'
        assert _post(after['endpoint'], '/preview', doc_id=1, title='hello', published=True).json() == {
            'summary': 'HELLO'
        }

    @pytest.mark.db_roots('cloud-serving', reason='cloud-specific behavior')
    def test_db_update_handoff(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """A db update doesn't move services onto its code, nor does a restart; a service update does."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        target = db_root.make_catalog_path('handoff')
        app_file = pathlib.Path(apps('basic.py')).parent / 'handoff_app.py'
        shutil.copy(apps('basic.py'), app_file)
        _db_update(cli, db_root)
        deploy(cli, str(app_file), target)
        endpoint = assert_serving(cli, str(app_file), target, 'ingest')['ingest']['endpoint']

        def summary() -> Any:
            return _post(endpoint, '/preview', doc_id=1, title='hello', published=True).json()['summary']

        assert summary() == 'hello'

        # an edit to a udf body changes the archive but not the image
        app_file.write_text(
            app_file.read_text(encoding='utf-8').replace(
                "return text if len(text) <= n else f'{text[:n]}...'", 'return text.upper()'
            ),
            encoding='utf-8',
        )
        _db_update(cli, db_root)

        pending = get_services(cli, target)['ingest']
        assert pending['state'] == 'AVAILABLE', pending
        assert pending['update_pending'] is True, pending
        assert summary() == 'hello', 'the pods still serve their own project'

        # a restart keeps the service's release
        cli('service', 'restart', f'{target}/ingest')
        restarted = get_services(cli, target)['ingest']
        assert restarted['update_pending'] is True, restarted
        assert summary() == 'hello'

        cli('service', 'update', str(app_file), target, '-f')
        updated = assert_serving(cli, str(app_file), target, 'ingest')['ingest']
        assert updated['update_pending'] is False, updated
        assert summary() == 'HELLO'

    @pytest.mark.db_roots('cloud-serving', reason='resources apply only to a hosted service')
    def test_resources(
        self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot, session_project: pathlib.Path
    ) -> None:
        """pixeltable.toml sets a hosted service's resources, and pxt service update applies a change."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('resources')
        base_path = target.removeprefix(f'{db_root.base_uri}/')
        config_file = session_project / 'pixeltable.toml'
        config = config_file.read_text(encoding='utf-8')

        def declare(name: str, resources: str) -> None:
            config_file.write_text(
                f"{config}\n[pixeltable.database.services.'{base_path}/{name}']\n{resources}\n", encoding='utf-8'
            )

        def resources_of(service: dict[str, Any]) -> tuple[float, int, int, float]:
            return service['cpu'], service['memory_mb'], service['workers'], service['file_cache_gb']

        try:
            deploy(cli, app, target)
            # nothing declared: the control plane's defaults
            assert resources_of(assert_serving(cli, app, target, 'ingest')['ingest']) == (1.0, 2048, 1, 2.0)

            declare('ingest', 'memory_mb = 3072\nworkers = 2\nfile_cache_gb = 4.0')
            # resources are not in the fingerprint, so the database needs no update
            r = cli('service', 'diff', app, target, '--json', check=False)
            [diff] = r.json['services']
            assert [(op['name'], op['details']) for op in diff['ops'] if op['target'] == 'resources'] == [
                ('memory_mb', {'from': '2048', 'to': '3072'}),
                ('workers', {'from': '1', 'to': '2'}),
                ('file_cache_gb', {'from': '2.0', 'to': '4.0'}),
            ]
            # a hosted service keeps serving until its new pods are ready, so the update needs no -f
            assert r.json['summary']['restarts'] == 0
            cli('service', 'update', app, target)
            assert resources_of(assert_serving(cli, app, target, 'ingest')['ingest']) == (1.0, 3072, 2, 4.0)

            # a workers change alone scales the service without a restart
            declare('ingest', 'memory_mb = 3072\nworkers = 3\nfile_cache_gb = 4.0')
            [diff] = cli('service', 'diff', app, target, '--json', check=False).json['services']
            [op] = diff['ops']
            assert (op['target'], op['name'], op['requires_restart']) == ('resources', 'workers', False)
            assert op['details'] == {'from': '2', 'to': '3'}
            cli('service', 'update', app, target)
            assert resources_of(assert_serving(cli, app, target, 'ingest')['ingest']) == (1.0, 3072, 3, 4.0)

            # an entry for another file's service, or for no service at all, leaves the plan unchanged
            declare('nosuch', 'workers = 2')
            assert resources_of(assert_serving(cli, app, target, 'ingest')['ingest']) == (1.0, 3072, 3, 4.0)
        finally:
            config_file.write_text(config, encoding='utf-8')
            cli('service', 'stop', f'{target}/ingest', check=False)

    @pytest.mark.db_roots('cloud-serving', reason='a local service runs one instance')
    @pytest.mark.parametrize(
        ('app_file', 'service', 'insert_paths', 'headers'),
        [
            ('background.py', 'jobs', ('/naps',), {}),
            # the custom app has two routers under one prefix, and checks its header on every request to them,
            # forwarded polls included
            ('background_app.py', 'background_app', ('/api/naps', '/api/more-naps'), {'X-Tenant': 'acme'}),
        ],
        ids=['router', 'custom-app'],
    )
    def test_background_jobs(
        self,
        cli: PxtRunner,
        apps: Callable[[str], str],
        db_root: DatabaseRoot,
        session_project: pathlib.Path,
        app_file: str,
        service: str,
        insert_paths: tuple[str, ...],
        headers: dict[str, str],
    ) -> None:
        """Every background job of a service with 2 workers finishes, also when the service restarts meanwhile."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps(app_file), db_root.make_catalog_path('background')
        base_path = target.removeprefix(f'{db_root.base_uri}/')
        config_file = session_project / 'pixeltable.toml'
        config = config_file.read_text(encoding='utf-8')
        # 2 instances, so a poll can reach the instance that did not run the job
        config_file.write_text(
            f"{config}\n[pixeltable.database.services.'{base_path}/{service}']\nworkers = 2\n", encoding='utf-8'
        )
        # keyed by nap_id: the accepted jobs, and the results of the finished ones
        jobs: dict[int, dict[str, Any]] = {}
        results: dict[int, Any] = {}

        def insert_path(nap_id: int) -> str:
            # the jobs alternate between the routers
            return insert_paths[nap_id % len(insert_paths)]

        def submit(nap_id: int) -> None:
            resp = httpx.post(
                f'{endpoint}{insert_path(nap_id)}',
                json={'nap_id': nap_id, 'secs': 1.0},
                headers=headers,
                timeout=_REQUEST_TIMEOUT,
            )
            # 503: the instance is at its job limit or shutting down
            if resp.status_code != 503:
                assert resp.status_code == 200, resp.text
                jobs[nap_id] = resp.json()

        def poll() -> None:
            for nap_id, job in jobs.items():
                if nap_id in results:
                    continue
                resp = httpx.get(job['job_url'], headers=headers, timeout=_REQUEST_TIMEOUT)
                # 503: the instance that ran the job did not answer in time
                if resp.status_code == 503:
                    continue
                assert resp.status_code == 200, resp.text
                status = resp.json()
                if status['status'] != 'pending':
                    assert status['status'] == 'done', status
                    results[nap_id] = status['result']

        def await_jobs(timeout: float) -> None:
            deadline = time.monotonic() + timeout
            while len(results) < len(jobs):
                assert time.monotonic() < deadline, f'{len(jobs) - len(results)} jobs unfinished after {timeout:.0f}s'
                poll()
                time.sleep(0.5)

        try:
            # background_app.py imports its router from background.py, which has the model base
            deploy(cli, app, target, schema_file=apps('background.py'))
            endpoint = assert_serving(cli, app, target, service)[service]['endpoint']
            # a submit or a poll can reach either instance
            for nap_id in range(40):
                submit(nap_id)
            await_jobs(120.0)
            # the id is opaque to users; its first part shows that both instances ran each router's jobs, so polls
            # were forwarded
            for path in insert_paths:
                instances = {job['id'].split('.')[0] for nap_id, job in jobs.items() if insert_path(nap_id) == path}
                assert len(instances) == 2, (path, list(jobs.values()))

            # submit and poll during a restart: each stopping instance refuses new jobs and drains its own
            submitted = len(jobs)
            with ThreadPoolExecutor(max_workers=1) as pool:
                restart = pool.submit(cli, 'service', 'restart', f'{target}/{service}')
                while not restart.done():
                    submit(len(jobs))
                    poll()
                    time.sleep(1.0)
                restart.result()
            assert len(jobs) > submitted
            # every accepted job finished, including the ones whose instance stopped before they were polled
            await_jobs(120.0)
            assert results == {nap_id: {'nap_id': nap_id, 'slept': 1.0} for nap_id in jobs}
        finally:
            # the other tests share the session project: restore its config without the workers setting
            config_file.write_text(config, encoding='utf-8')
            cli('service', 'stop', f'{target}/{service}', check=False)

    def test_prune(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """The same prune, driven by editing the served file rather than by serving another one."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        target = db_root.make_catalog_path('app')

        # a copy of basic.py, which declares one service named 'ingest', for this test to edit
        app_file = pathlib.Path(apps('basic.py')).parent / 'prune_2_app.py'
        shutil.copy(apps('basic.py'), app_file)

        _db_update(cli, db_root)
        deploy(cli, str(app_file), target)

        # rename the service the file declares; the models stay, so 'ingest' is left serving nothing the file asks for
        app_file.write_text(
            app_file.read_text(encoding='utf-8').replace(
                "FastAPIRouter(name='ingest')", "FastAPIRouter(name='reader')"
            ),
            encoding='utf-8',
        )
        _db_update(cli, db_root)
        r = cli('service', 'diff', str(app_file), target, '--json', check=False)
        assert r.json['extras'] == ['ingest']

        r = cli('service', 'prune', str(app_file), target, '-n', check=False)
        assert r.returncode == 2
        # the dry run reports the plan that -f applies
        assert 'would stop: 1 service(s)' in r.stdout
        # so does a prune that no terminal confirms
        r = cli('service', 'prune', str(app_file), target, check=False)
        assert r.returncode == 3
        assert 'would stop: 1 service(s)' in r.stdout
        assert 'ingest' in get_services(cli, target)
        # with --json, the error document, whose ops are the ones refused, since the list cannot carry its fields
        r = cli('service', 'prune', str(app_file), target, '--json', check=False)
        assert r.returncode == 3
        assert r.json['error_code'] == 'CONFIRMATION_REQUIRED'
        assert [(op['name'], op['status']) for op in r.json['ops']] == [('ingest', 'refused')]
        assert [step['command'] for step in r.json['next']] == [
            shlex.join(next_command) for next_command in r.next_commands
        ]

        r = cli('service', 'prune', str(app_file), target, '-f', '--json')
        assert [(op['name'], op['status']) for op in r.json] == [('ingest', 'applied')]
        assert 'ingest' not in get_services(cli, target)

        # pruning is not destructive: naming it again in the file brings it back
        app_file.write_text(
            app_file.read_text(encoding='utf-8').replace(
                "FastAPIRouter(name='reader')", "FastAPIRouter(name='ingest')"
            ),
            encoding='utf-8',
        )
        _db_update(cli, db_root)
        cli('service', 'update', str(app_file), target, '-f')
        assert_serving(cli, str(app_file), target, 'ingest')

    @pytest.mark.db_roots('local', reason='run serves from the calling process, which a hosted pod never does')
    def test_run_foreground(
        self, cli: PxtRunner, cli_bg: Callable[..., BackgroundPxt], apps: Callable[[str], str], db_root: DatabaseRoot
    ) -> None:
        """run serves from the calling process and records nothing; update is the background form."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('app')
        cli('schema', 'update', app, target)

        served = cli_bg('service', 'run', app, target)
        served.wait_until_serving()
        assert (
            _post(served.endpoint, '/docs', doc_id=7, title='foreground', body=None, published=True).status_code == 200
        )
        docs = pxt.get_table(f'{target}/docs')
        assert docs.where(docs.doc_id == 7).count() == 1
        assert get_services(cli, target) == {}, 'run records nothing'

        served.proc.terminate()
        served.proc.wait(timeout=30)

        # the same file, served the other way
        cli('service', 'update', app, target, '-f')
        assert_serving(cli, app, target, 'ingest')

    def test_blocked_on_database(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """A service whose tables do not exist is blocked until the schema is applied."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('app')

        r = cli('service', 'diff', app, target, '--json', check=False)
        assert r.returncode == 2
        assert [s['resolution'] for s in r.json['services']] == ['blocked']
        commands = {op['details'].get('command') for s in r.json['services'] for op in s['ops']}
        assert any(c is not None and 'schema update' in c for c in commands), commands

        r = cli('service', 'update', app, target, '-f', '--json', check=False)
        assert r.returncode == EXIT_ERROR
        assert [s['status'] for s in r.json['services']] == ['refused']
        assert get_services(cli, target) == {}

        # applying the schema unblocks the service, and the new tables accept rows
        cli('schema', 'update', app, target)
        docs = pxt.get_table(f'{target}/docs')
        docs.insert([{'doc_id': 1, 'title': 'hello', 'body': 'world', 'published': True}])
        assert docs.select(docs.summary).collect()['summary'] == ['hello']
        assert [
            s['resolution'] for s in cli('service', 'diff', app, target, '--json', check=False).json['services']
        ] == ['create']

        cli('schema', 'update', app, target)
        cli('service', 'update', app, target, '-f')
        assert_serving(cli, app, target, 'ingest')

    def test_custom_endpoint_model_reference(
        self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot
    ) -> None:
        """A model an application reaches from a handler blocks the service until its table exists."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        # served_app.py declares no route against its model: its handlers reach the table through the model
        app, target = apps('served_app.py'), db_root.make_catalog_path('app')

        r = cli('service', 'diff', app, target, '--json', check=False)
        assert r.returncode == 2
        assert [s['resolution'] for s in r.json['services']] == ['blocked']
        blocked = [op for s in r.json['services'] for op in s['ops'] if op['severity'] == 'blocked']
        # shell-quoted, since it is run as given; a Windows path's backslashes are quoted too
        assert [op['details']['command'] for op in blocked] == [shlex.join(['pxt', 'schema', 'update', app, target])]
        assert "'notes'" in blocked[0]['description'], blocked[0]['description']

        r = cli('service', 'update', app, target, '-f', '--json', check=False)
        assert r.returncode == EXIT_ERROR
        assert [s['status'] for s in r.json['services']] == ['refused']
        assert get_services(cli, target) == {}
        # the plan carries PLAN_BLOCKED, and stdout and stderr name the same command
        assert r.json['error_code'] == 'PLAN_BLOCKED'
        assert (
            r.next_commands
            == [shlex.split(step['command']) for step in r.json['next']]
            == [['pxt', 'schema', 'update', app, target]]
        )

        # the command it names unblocks it
        cli(*r.next_commands[0][1:])
        r = cli('service', 'diff', app, target, '--json', check=False)
        assert [s['resolution'] for s in r.json['services']] == ['create']

    def test_inspection(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """list inspects what a service serves, for every service or for one named by its catalog path."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        target = db_root.make_catalog_path('app')
        deploy(cli, apps('media.py'), target)
        assert_serving(cli, apps('media.py'), target, 'clips', 'frames', 'recordings')

        # a listing carries what each service serves, in Pixeltable's terms rather than OpenAPI's: a video
        # arrives as an upload, which a JSON schema would render as an indistinguishable string
        clips = get_services(cli, target)['clips']['spec']
        upload = next(r for r in clips['routes'] if r['path'] == '/clips')
        # every field the route accepts is an input; uploadfile_inputs marks the ones that arrive as files
        assert upload['inputs'] == ['clip_id', 'caption', 'video']
        assert upload['uploadfile_inputs'] == ['video']
        poster = next(r for r in clips['routes'] if r['path'] == '/poster')
        assert poster['route_type'] == 'compute'
        assert poster['return_fileresponse']

        # the argument narrows the listing to one service, the way `describe` inspects one table
        assert sorted(get_services(cli, f'{target}/clips')) == ['clips']
        assert sorted(get_services(cli, target)) == ['clips', 'frames', 'recordings']

        # the plain rendering shows the routes under each service
        out = cli('service', 'list', f'{target}/clips').stdout
        assert '/clips' in out and 'video (file)' in out, out
        # upload inputs must appear exactly once, as 'name (file)', not also as a plain name before it
        assert 'video, video' not in out, out

    def test_media(
        self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot, sample_file_server: SampleFileServer
    ) -> None:
        """The routes whose request or response is not JSON: file uploads, a file response, a background job."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        skip_test_if_not_installed('mistune')
        app, target = apps('media.py'), db_root.make_catalog_path('app')
        deploy(cli, app, target)
        running = assert_serving(cli, app, target, 'clips', 'frames', 'recordings')

        video = get_video_files()[0]
        with open(video, 'rb') as f:
            resp = httpx.post(
                f'{running["clips"]["endpoint"]}/clips',
                data={'clip_id': 1, 'caption': 'a clip'},
                files={'video': ('clip.mp4', f, 'video/mp4')},
                timeout=_REQUEST_TIMEOUT,
            )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body['clip_id'] == 1, body
        assert pxt.get_table(f'{target}/frames').count() > 0
        clips = pxt.get_table(f'{target}/clips')
        video_url = clips.select(clips.video.fileurl).collect()['video_fileurl'][0]
        expected_prefix = (
            f'{home_bucket_uri(db_root.base_uri)}/{INPUT_MEDIA_PREFIX}/' if db_root.is_cloud else 'file://'
        )
        assert video_url.startswith(expected_prefix), video_url
        # the persisted poster comes back as a url
        assert_image_bytes(_fetch_media(body['poster'], db_root))
        # so does media a query makes on the fly, which no row stores
        thumb_url = _post(running['clips']['endpoint'], '/poster-thumb', clip_id=1).json()['thumb']
        assert_image_bytes(_fetch_media(thumb_url, db_root), size=(32, 32))

        # a URL the pod can fetch, in place of a local path it cannot read
        video_url = sample_file_server.url(video, db_root)

        # a single media value comes back as the image itself
        resp = _post(running['clips']['endpoint'], '/poster', clip_id=2, video=video_url)
        assert resp.headers['content-type'].startswith('image/'), resp.headers
        assert_image_bytes(resp.content)

        # a route over the iterator view answers with a row per frame, media rendered as urls; nothing is stored
        rows = _post(running['frames']['endpoint'], '/frames', clip_id=3, video=video_url).json()
        assert len(rows) > 1, rows
        assert_image_bytes(_fetch_media(rows[0]['thumb'], db_root), size=(32, 32))

        # a background route answers with a job to poll, and the two uploads arrive in one request
        audio = get_audio_files()[0]
        transcript = next(d for d in get_documents() if d.endswith('simple.md'))
        with open(audio, 'rb') as af, open(transcript, 'rb') as tf:
            resp = httpx.post(
                f'{running["recordings"]["endpoint"]}/recordings',
                data={'recording_id': 1},
                files={'audio': ('take.flac', af, 'audio/flac'), 'transcript': ('notes.md', tf, 'text/markdown')},
                timeout=_REQUEST_TIMEOUT,
            )
        assert resp.status_code == 200, resp.text
        result = _await_job(resp.json()['job_url'])
        assert result['recording_id'] == 1, result
        assert result['audio_metadata']['streams'][0]['codec_context']['name'] == 'flac', result
        recordings = pxt.get_table(f'{target}/recordings')
        assert recordings.where(recordings.recording_id == 1).count() == 1
        # the uploaded audio is persisted in the home bucket for a hosted table, in the media dir for a local one
        audio_url = recordings.select(recordings.audio.fileurl).collect()['audio_fileurl'][0]
        expected_prefix = f'{home_bucket_uri(db_root.base_uri)}/' if db_root.is_cloud else 'file://'
        assert audio_url.startswith(expected_prefix), audio_url

        # stopping one service of a file leaves the others serving
        cli('service', 'stop', f'{target}/frames')
        listed = get_services(cli, target)
        # TODO: assert frames is listed STOPPED, once a local stop keeps its record like a hosted one does
        assert listed['clips']['state'] == 'AVAILABLE'
        assert _post(running['clips']['endpoint'], '/poster', clip_id=4, video=video_url).status_code == 200

    def test_search(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """An iterator view and an embedding index over the column the iterator produces."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        skip_test_if_not_installed('spacy')  # the view's iterator splits on sentences
        app, target = apps('search.py'), db_root.make_catalog_path('app')
        deploy(cli, app, target)
        endpoint = assert_serving(cli, app, target, 'search')['search']['endpoint']

        body = 'The cat dozed on the sill. Volcanoes reshape a coastline. An espresso machine builds pressure.'
        _post(endpoint, '/articles', article_id=1, body=body)

        # the iterator produced a chunk per sentence, and the index ranks them against a search string
        chunks = pxt.get_table(f'{target}/chunks')
        assert chunks.count() == 3
        sim = chunks.text.similarity(string='volcano')
        assert len(chunks.order_by(sim, asc=False).limit(2).collect()) == 2
        # the query routes run the query the application file declares, against the same index
        sentences = {text.strip() for text in chunks.select(chunks.text).collect()['text']}
        rows = _post(endpoint, '/similar', needle='volcano', limit=2).json()['rows']
        assert len(rows) == 2 and {row['text'].strip() for row in rows} <= sentences, rows
        # a query with limit(1) over one unnamed item returns the value itself
        resp = httpx.get(f'{endpoint}/similar-one', params={'needle': 'volcano'}, timeout=_REQUEST_TIMEOUT)
        assert resp.status_code == 200, resp.text
        assert resp.json().strip() in sentences, resp.json()

    def test_custom_app(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """A file supplying its own application: the router it includes is part of it, not a second service."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('custom.py'), db_root.make_catalog_path('app')
        cli('schema', 'update', app, target)

        r = cli('service', 'diff', app, target, '--json', check=False)
        assert [(s['name'], s['kind'], s['resolution']) for s in r.json['services']] == [('custom', 'custom', 'create')]

        cli('service', 'update', app, target, '-f')
        running = assert_serving(cli, app, target, 'custom')['custom']
        # the spec holds the route declarations of the router, and the paths the application publishes
        assert [(r['method'], r['path'], r['route_type']) for r in running['spec']['routes']] == [
            ('POST', '/notes', 'insert')
        ]
        assert running['spec']['app_paths'] == ['/hand-written']

        # the application serves both the route written by hand and the routes of the router it includes
        endpoint = running['endpoint']
        assert httpx.get(f'{endpoint}/hand-written', timeout=_REQUEST_TIMEOUT).json() == {'written': 'by hand'}
        assert _post(endpoint, '/notes', note_id=1, text='hello').status_code == 200
        assert pxt.get_table(f'{target}/notes').select().collect()['text_upper'] == ['HELLO']

        # an app cannot include two unnamed routers with background routes, which would share their job route
        unnamed_file = pathlib.Path(app).parent / 'unnamed_routers_app.py'
        unnamed_file.write_text(
            dedent("""
                import fastapi

                from apps.background import Naps
                from pixeltable.serving import FastAPIRouter

                first, second = FastAPIRouter(), FastAPIRouter()
                first.add_insert_route(Naps, path='/naps', inputs=[Naps.nap_id, Naps.secs], background=True)
                second.add_insert_route(Naps, path='/more-naps', inputs=[Naps.nap_id, Naps.secs], background=True)
                app = fastapi.FastAPI()
                app.include_router(first)
                app.include_router(second)
                """),
            encoding='utf-8',
        )
        try:
            r = cli('service', 'diff', str(unnamed_file), target, check=False)
            assert r.returncode == 1, r.stdout
            assert "the routers 'first', 'second' have background routes but no name" in r.stderr, r.stderr
        finally:
            # the other tests share the session project
            unnamed_file.unlink()

    def test_custom_app_prefixed_router(
        self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot
    ) -> None:
        """A router included under a prefix is part of the application, and its paths are not app_paths."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('prefixed_app.py'), db_root.make_catalog_path('app')
        cli('schema', 'update', app, target)
        cli('service', 'update', app, target, '-f')

        running = get_services(cli, target)['prefixed_app']
        # the prefix is part of what the router serves, so the spec records it in the path
        assert [(r['method'], r['path']) for r in running['spec']['routes']] == [('POST', '/v1/notes')]
        assert running['spec']['app_paths'] == ['/hand-written']

        endpoint = running['endpoint']
        assert httpx.get(f'{endpoint}/hand-written', timeout=_REQUEST_TIMEOUT).json() == {'written': 'by hand'}
        assert _post(endpoint, '/v1/notes', note_id=1, text='hello').status_code == 200
        assert pxt.get_table(f'{target}/notes').select().collect()['text_upper'] == ['HELLO']

    def test_addressing(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        """One name at two targets: a bare name is ambiguous, a qualified one is not."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app = apps('basic.py')
        first, second = db_root.make_catalog_path('one'), db_root.make_catalog_path('two')
        deploy(cli, app, first)
        deploy(cli, app, second)
        assert_serving(cli, app, first, 'ingest')
        assert_serving(cli, app, second, 'ingest')

        # a listing narrows to one target
        assert sorted(get_services(cli, first)) == ['ingest']

        if not db_root.is_cloud:
            # a bare name reaches local services only: a project config may name several databases, so an
            # un-targeted command has no one hosted database to read
            assert len(cli('service', 'list', '--json').json) == 2

            # the same name at two targets cannot be addressed by name alone
            for verb in ('stop', 'restart'):
                r = cli('service', verb, 'ingest', check=False)
                assert r.returncode == 1
                assert 'ambiguous' in r.stderr
                assert f'{first}/ingest' in r.stderr and f'{second}/ingest' in r.stderr

        # the catalog path says which one
        cli('service', 'stop', f'{first}/ingest')
        # TODO: assert first's instance is gone or listed STOPPED, once a local stop keeps its record like
        # a hosted one does
        assert_serving(cli, app, second, 'ingest')

    @pytest.mark.db_roots('cloud-serving', reason='a local service logs to a file')
    def test_logs(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app = apps('basic.py')
        plain, nested = db_root.make_catalog_path('app'), db_root.make_catalog_path('outer/inner')
        deploy(cli, app, plain)
        deploy(cli, app, nested)
        running = assert_serving(cli, app, plain, 'ingest')
        assert_serving(cli, app, nested, 'ingest')

        # the request line is logged under the router's name, the probes are dropped unless asked for, and the
        # text output is the lines
        _post(running['ingest']['endpoint'], '/preview', doc_id=1, title='logged', published=False)
        # the route, not the whole request line: a hosted service is reached under its base path, which the
        # pod is given as its root_path and logs along with the route
        records = read_logs_until(cli, 'service', 'logs', f'{plain}/ingest', contains='/ingest/preview')
        assert any('POST' in rec['line'] for rec in records), records[-5:]
        assert not any('/ingest/health' in rec['line'] for rec in records)
        read_logs_until(cli, 'service', 'logs', f'{plain}/ingest', '--include-health', contains='/ingest/health')
        assert '/ingest/preview' in cli('service', 'logs', f'{plain}/ingest').stdout

        # two services with the same name at different paths have separate logs
        nested_records = cli('service', 'logs', f'{nested}/ingest', '--json').json
        assert not any('/ingest/preview' in rec['line'] for rec in nested_records), nested_records[-5:]
        marker = '/only-nested'
        endpoint = get_services(cli, nested)['ingest']['endpoint']
        assert httpx.get(f'{endpoint}{marker}', timeout=_REQUEST_TIMEOUT).status_code == 404
        read_logs_until(cli, 'service', 'logs', f'{nested}/ingest', contains=marker)

        # stopping removes the pod; the lines it wrote stay readable
        cli('service', 'stop', f'{plain}/ingest')
        stopped = cli('service', 'logs', f'{plain}/ingest', '--json').json
        assert any('/ingest/preview' in rec['line'] for rec in stopped), stopped[-5:]

        # a service that fails during startup leaves its traceback in the log
        failing = db_root.make_catalog_path('failing')
        pxt.create_dir(failing)
        result = cli('service', 'update', apps('failed_startup.py'), failing, '-f', check=False, timeout=600)
        assert result.returncode == 1, result.stdout
        records = read_logs_until(
            cli, 'service', 'logs', f'{failing}/failed_startup', contains='RuntimeError: intentional startup failure'
        )
        assert any('Traceback (most recent call last)' in rec['line'] for rec in records), records[-10:]
        assert records == sorted(records, key=lambda rec: rec['ts_ms'])

    def test_logs_errors(self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot) -> None:
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app, target = apps('basic.py'), db_root.make_catalog_path('app')
        deploy(cli, app, target)
        assert_serving(cli, app, target, 'ingest')

        # the daemon validates --since, --tail and --trace before resolving the service
        for verb in ('logs', 'spans'):
            r = cli('service', verb, f'{target}/ingest', '--since', 'bogus', check=False)
            assert r.returncode == 1 and 'must be a duration' in r.stderr, r.stderr
            r = cli('service', verb, f'{target}/ingest', '--tail', '50000', check=False)
            assert r.returncode == 1 and "'limit' must be <= 10000" in r.stderr, r.stderr
            r = cli('service', verb, f'{target}/nosuch', check=False)
            assert r.returncode == 1 and 'No service' in r.stderr, r.stderr
        r = cli('service', 'spans', f'{target}/ingest', '--trace', 'ABC', check=False)
        assert r.returncode == 1 and 'must be 32 lowercase hex digits' in r.stderr, r.stderr

        if db_root.is_cloud:
            # a bare name reaches local services only
            for verb in ('logs', 'spans'):
                r = cli('service', verb, 'ingest', check=False)
                assert r.returncode == 1 and "No service 'ingest' is running" in r.stderr, r.stderr
            return

        # a local service logs to a file, and the error gives the path of that file and points to the cloud, for a
        # qualified name and a bare one alike
        log_file = Config.get().home.joinpath('logs', 'services', target, 'ingest.log')
        for name in (f'{target}/ingest', 'ingest'):
            r = cli('service', 'logs', name, check=False)
            assert r.returncode == 1, r.stderr
            assert f'writes its log to {log_file}' in r.stderr, r.stderr
            assert 'Pixeltable Cloud database' in r.stderr and 'pxt new' in r.stderr, r.stderr
            # a service update on a hosted database needs the db update and the schema update before it
            deploy_steps = "'pxt db update pxt://org:db', then 'pxt schema update app.py pxt://org:db', then "
            assert deploy_steps in r.stderr, r.stderr
            assert "'pxt service update app.py pxt://org:db'" in r.stderr, r.stderr
            # a local service writes its spans to the span_dump file, if one is set
            r = cli('service', 'spans', name, check=False)
            assert r.returncode == 1 and 'not supported. Start it with --otel' in r.stderr, r.stderr
        assert log_file.is_file()

        # the same name at a second target makes the bare name ambiguous
        other = db_root.make_catalog_path('other')
        deploy(cli, app, other)
        r = cli('service', 'logs', 'ingest', check=False)
        assert r.returncode == 1 and 'ambiguous' in r.stderr, r.stderr
        assert f'{target}/ingest' in r.stderr and f'{other}/ingest' in r.stderr

    @pytest.mark.db_roots('local', reason='drives the local proxy daemon directly, so the other roots add nothing')
    def test_proxy_daemon_project_handoff(self, cli: PxtRunner, tmp_path: pathlib.Path) -> None:
        """A running proxy daemon is reused for its own project, and replaced for another."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        import httpx

        from pixeltable.service import proxy_daemon

        db = aux_db_name('handoff')
        original = Config.get().project_root
        assert original is not None
        try:
            endpoint = proxy_daemon.start(db, test_mode=True)
            first_pid = proxy_daemon.read_port_lock(db)['pid']

            # the daemon reports the project it was handed
            health = httpx.get(f'{endpoint}/health', timeout=10.0).json()
            assert health['project_root'] == str(original)

            # a caller in the same project reuses it
            assert proxy_daemon.start(db, test_mode=True) == endpoint
            assert proxy_daemon.read_port_lock(db)['pid'] == first_pid

            # a caller in another project gets a daemon for that one instead
            other = tmp_path / 'other_project'
            other.mkdir()
            (other / 'pixeltable.toml').write_text('', encoding='utf-8')
            Config.init(reinit=True, project_root=other)
            proxy_daemon.start(db, test_mode=True)
            assert proxy_daemon.read_port_lock(db)['pid'] != first_pid
            replaced = httpx.get(f'{proxy_daemon.endpoint(db)}/health', timeout=10.0).json()
            assert replaced['project_root'] == str(other)
        finally:
            proxy_daemon.stop(db)
            Config.init(reinit=True, project_root=original)

    @pytest.mark.db_roots('local', reason='check reads no catalog, so the other roots add nothing')
    def test_check(self, cli: PxtRunner, apps: Callable[[str], str], project_dir: pathlib.Path) -> None:
        """check validates an application file on its own: it imports and declares a service."""
        skip_test_if_not_installed('fastapi')
        r = cli('service', 'check', apps('basic.py'))
        assert r.returncode == 0
        assert 'valid' in r.stdout

        report = cli('service', 'check', apps('basic.py'), '--json').json
        assert (report['valid'], report['errors']) == (True, [])

        # a file that declares models but no service
        no_service = project_dir / 'no_service.py'
        no_service.write_text(
            'from __future__ import annotations\n\nimport pixeltable as pxt\n\n'
            'TableModel = pxt.model_base()\n\n\n'
            "class Docs(TableModel, name='docs'):\n    title: pxt.String\n",
            encoding='utf-8',
        )
        r = cli('service', 'check', str(no_service), check=False)
        assert r.returncode == 1
        assert 'at least one FastAPIRouter' in r.stderr

        # a router over models from another file, so this one declares no model base
        (project_dir / 'schema.py').write_text(
            dedent(
                """
                from __future__ import annotations

                import pixeltable as pxt

                TableModel = pxt.model_base()


                class Docs(TableModel, name='docs'):
                    doc_id = pxt.Column(type=pxt.Int, primary_key=True)
                    title: pxt.String
                """
            ),
            encoding='utf-8',
        )
        routes_only = project_dir / 'routes_only.py'
        routes_only.write_text(
            dedent(
                f"""
                from __future__ import annotations

                from pixeltable.serving import FastAPIRouter

                from {project_dir.name}.schema import Docs

                api = FastAPIRouter(name='reader')
                api.add_insert_route(Docs, path='/docs', inputs=[Docs.doc_id, Docs.title])
                """
            ),
            encoding='utf-8',
        )
        report = cli('service', 'check', str(routes_only), '--json').json
        assert (report['valid'], report['errors'], report['warnings']) == (True, [], []), report

    def test_errors(
        self, cli: PxtRunner, apps: Callable[[str], str], db_root: DatabaseRoot, project_dir: pathlib.Path
    ) -> None:
        """What the verbs do with a file that is missing, unimportable, or doesn't contain services."""
        target = db_root.make_catalog_path('app')

        r = cli('service', 'diff', str(project_dir / 'nosuch.py'), target, check=False)
        assert r.returncode == 1
        assert 'not found' in r.stderr

        broken = project_dir / 'broken.py'
        broken.write_text('import pixeltable as pxt\n\nthis is not python\n', encoding='utf-8')
        r = cli('service', 'diff', str(broken), target, check=False)
        assert r.returncode == 1
        assert 'error loading' in r.stderr

        empty = project_dir / 'empty.py'
        empty.write_text('x = 1\n', encoding='utf-8')
        r = cli('service', 'diff', str(empty), target, check=False)
        assert r.returncode == 1
        assert 'at least one FastAPIRouter' in r.stderr
        assert 'See: pxt guide serving' in r.stderr
        r = cli('service', 'diff', str(empty), target, '--json', check=False)
        assert r.returncode == 1
        assert r.json['guide'] == 'serving'

        # stopping something that is not running is reported, not an error
        r = cli('service', 'stop', 'nosuch', '--json')
        assert [(op['name'], op['status']) for op in r.json] == [('nosuch', 'skipped')]
        assert r.json[0]['details']['reason'] == 'not found'
        r = cli('service', 'stop', 'nosuch')
        assert 'skipped' in r.stdout and 'not found' in r.stdout

        # a hosted target requires a database
        r = cli('service', 'list', 'pxt://acme', check=False)
        assert r.returncode != 0
        assert 'names no database' in r.stderr, r.stderr

        # 'run' doesn't work for hosted uris
        r = cli('service', 'run', apps('basic.py'), 'pxt://acme:main/app', check=False)
        assert r.returncode != 0
        assert 'serves from this process' in r.stderr, r.stderr

    def test_named_service(self, cli: PxtRunner, db_root: DatabaseRoot, project_dir: pathlib.Path) -> None:
        """Name one service of a file that defines two, and pin its port."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        target = db_root.make_catalog_path('app')

        # --port names one port, and two_services.py defines two
        two = project_dir / 'two_services.py'
        two.write_text(
            dedent("""
            import pixeltable as pxt
            from pixeltable.serving import FastAPIRouter

            TableModel = pxt.model_base()


            class Notes(TableModel, name='notes'):
                s: pxt.String


            first = FastAPIRouter(name='first')
            first.add_insert_route(Notes, path='/a', inputs=[Notes.s], outputs=[Notes.s])
            second = FastAPIRouter(name='second')
            second.add_insert_route(Notes, path='/b', inputs=[Notes.s], outputs=[Notes.s])
            """),
            encoding='utf-8',
        )
        cli('schema', 'update', str(two), target)
        _db_update(cli, db_root)
        r = cli('service', 'update', str(two), target, '-f', '--port', '8123', check=False)
        assert r.returncode == 1
        assert '--port takes one port' in r.stderr, r.stderr
        assert get_services(cli, target) == {}, 'a refused update started nothing'

        r = cli('service', 'update', str(two), target, 'third', '-f', check=False)
        assert r.returncode == 1
        assert "no service named 'third'" in r.stderr, r.stderr
        assert get_services(cli, target) == {}, 'a refused update started nothing'

        # naming one service leaves the other alone, and makes --port unambiguous
        port = free_port()
        if db_root.is_cloud:
            # naming one service leaves only the hosted rule to refuse --port: a hosted service answers
            # on its own hostname
            r = cli('service', 'update', str(two), target, 'second', '-f', '--port', str(port), check=False)
            assert r.returncode == 1
            assert 'not a port' in r.stderr, r.stderr

        port_args = [] if db_root.is_cloud else ['--port', str(port)]
        r = cli('service', 'update', str(two), target, 'second', '-f', *port_args, '--json')
        assert [d['name'] for d in r.json['services']] == ['second'], r.json
        running = get_services(cli, target)
        assert sorted(running) == ['second'], running
        if not db_root.is_cloud:
            assert running['second']['port'] == port
            assert running['second']['endpoint'].endswith(f':{port}')

        # diff takes the same name, and reports only that service
        r = cli('service', 'diff', str(two), target, 'second', '--json')
        assert [d['name'] for d in r.json['services']] == ['second'], r.json
        r = cli('service', 'diff', str(two), target, '--json', check=False)
        assert r.returncode == 2, r.stdout
        assert sorted(d['name'] for d in r.json['services']) == ['first', 'second'], r.json
        r = cli('service', 'diff', str(two), target, 'third', check=False)
        assert r.returncode == 1
        assert "no service named 'third'" in r.stderr, r.stderr

    @pytest.mark.db_roots(
        'local', reason='TODO: re-evaluate whether we require a pxt db update for this to work against hosted services'
    )
    def test_example(self, cli: PxtRunner, db_root: DatabaseRoot, project_dir: pathlib.Path) -> None:
        """The file `example` writes declares both the tables and the services, and serves."""
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app_file = project_dir / 'app.py'
        cli('service', 'example', '--out', str(app_file))
        target = db_root.make_catalog_path('example')

        deploy(cli, str(app_file), target)
        endpoint = assert_serving(cli, str(app_file), target, 'ingest')['ingest']['endpoint']
        # summary comes from the udf the file defines, computed in the service's own process
        created = _post(endpoint, '/docs', title='a long enough title', body=None).json()
        assert created['title_upper'] == 'A LONG ENOUGH TITLE'
        assert created['summary'] == 'a long enoug...'

        # the update route matches rows by the key the insert generated
        updated = _post(endpoint, '/docs/update', id=created['id'], title='renamed').json()
        assert updated == {'id': created['id'], 'title_upper': 'RENAMED'}


@pytest.mark.db_roots('local', reason='pxt service acts on a hosted database, not on the catalog a test runs against')
@pytest.mark.usefixtures('hosted_environment')
class TestCloudService:
    """`pxt service` against a hosted database."""

    def test_service_lifecycle(
        self, cli: PxtRunner, project: pathlib.Path, current_db: str, daemon_port: int, tmp_path: pathlib.Path
    ) -> None:
        app_file = str(project / APP_FILE)
        schema_update(cli, project, app_file, current_db)
        # the database is shared, so it serves whatever routes the run before this one left registered
        service_update(cli, project, app_file, current_db, '--allow-destructive')

        instance = service_list(cli, project, current_db)['ingest']
        assert instance['state'] == 'AVAILABLE', instance
        assert instance['catalog_path'] == current_db
        schema_response = httpx.get(
            f'{instance["endpoint"]}/openapi.json',
            headers={'X-api-key': os.environ['PIXELTABLE_API_KEY']},
            timeout=_REQUEST_TIMEOUT,
        )
        assert schema_response.status_code == 200, schema_response.text
        assert 'PixeltableGatewayApiKey' in schema_response.json()['components']['securitySchemes']

        # a new route requires a db update
        edit_app(project, "ingest.add_delete_route(Docs, path='/docs/purge')")
        [blocked] = service_diff(cli, project, app_file, current_db)['services']
        assert blocked['resolution'] == 'blocked'
        [op] = [op for op in blocked['ops'] if op['target'] == 'project']
        assert f'pxt db update {current_db}' in op['description'], op['description']

        # after the db update we can restart the service
        db_update(cli, project, current_db)
        await_service_available(cli, project, current_db, 'ingest')
        [added] = service_diff(cli, project, app_file, current_db)['services']
        assert added['resolution'] == 'update_additive', added['ops']
        service_update(cli, project, app_file, current_db)
        reconciled = service_diff(cli, project, app_file, current_db)
        assert reconciled['in_agreement'], reconciled['services']
        # a daemon of its own, started without a local database, finds the services in agreement too
        no_local_db = {**no_local_db_env('embedded', tmp_path), 'PXT_PORT': str(daemon_port)}
        assert service_diff(cli, project, app_file, current_db, env_overrides=no_local_db)['in_agreement']

        # stopping keeps the registration, so an update starts it again
        cli('service', 'stop', f'{current_db}/ingest', cwd=project)
        stopped = service_list(cli, project, current_db)['ingest']
        assert stopped['state'] == 'STOPPED', stopped
        repeated = cli('service', 'stop', f'{current_db}/ingest', '--json', cwd=project)
        assert repeated.json[0]['status'] == 'skipped'
        assert repeated.json[0]['details']['reason'] == 'already stopped'
        assert not service_diff(cli, project, app_file, current_db)['in_agreement']

    def test_settings_edit(self, cli: PxtRunner, project: pathlib.Path, current_db: str) -> None:
        """A settings edit restarts the database and its services without an upload.

        An edit to a comment or to another database's entry changes nothing.
        """
        app_file = str(project / APP_FILE)
        schema_update(cli, project, app_file, current_db)
        service_update(cli, project, app_file, current_db, '--allow-destructive')
        assert service_diff(cli, project, app_file, current_db)['in_agreement']

        # edits outside this database's entry
        config_file = project / 'pixeltable.toml'
        entry = config_file.read_text(encoding='utf-8')
        config_file.write_text(
            f"{entry}\n# unrelated\n[[pixeltable.database]]\nname = 'pxt://acme:other'\nvars.dest = 'other'\n",
            encoding='utf-8',
        )
        assert_in_agreement(cli, project, current_db)
        assert service_diff(cli, project, app_file, current_db)['in_agreement']

        media_dest = f'{home_bucket_uri(current_db)}/settings-edit/'
        config_file.write_text(
            f"{entry}vars.dest = 'settings-edit'\ndb_output_media_dest = {json.dumps(media_dest)}\n\n"
            '[openai]\nrate_limits = { gpt-4o = 100 }\n',
            encoding='utf-8',
        )
        # the local daemon refuses a changed provider setting until it restarts
        cli('daemon', 'restart', cwd=project)
        changes = ['db_output_media_dest changed', 'openai.rate_limits changed', 'var dest changed']
        plan = db_diff(cli, project, current_db)
        assert plan['returncode'] == EXIT_CHANGES_PENDING
        [op] = plan['ops']
        assert (op['target'], op['requires_restart']) == ('config', True)
        assert op['details']['changes'].split('; ') == changes
        assert not plan['summary']['rebuild']

        applied = db_update(cli, project, current_db)
        assert [(op['target'], op['status']) for op in applied['ops']] == [('config', 'applied')]
        await_service_available(cli, project, current_db, 'ingest')
        assert service_list(cli, project, current_db)['ingest']['update_pending']
        [pending] = service_diff(cli, project, app_file, current_db)['services']
        [op] = pending['ops']
        assert (op['target'], op['requires_restart']) == ('project', True)
        assert op['details']['changes'].split('; ') == changes

        service_update(cli, project, app_file, current_db)
        await_service_available(cli, project, current_db, 'ingest')
        assert not service_list(cli, project, current_db)['ingest']['update_pending']
        assert service_diff(cli, project, app_file, current_db)['in_agreement']


class _ControlPlane:
    """The management API of a hosted database holding one service instance.

    A submission or a restart is accepted as the next generation of the instance, and its receipt settles on the
    first read, failed with error or else observed, so that ServiceManagerProxy's wait ends on its first poll. The
    instance's desired resources (4 cpus, 8 GiB) differ from the ones it was last observed with, as during a resize.
    """

    record: ServiceInstanceRecord
    sent: list[Any]

    def __init__(self, record: ServiceInstanceRecord, *, error: ReceiptError | None = None) -> None:
        self.record = record
        self.sent = []
        self.generation = 3
        self.error = error

    def _receipt(self) -> GenerationReceipt:
        return GenerationReceipt(
            kind='service',
            resource_id='svc-uuid',
            generation=self.generation,
            db='main',
            service_name=self.record.service_name,
            base_path=self.record.base_path,
        )

    def api_call(self, request: Any) -> dict[str, Any]:
        if isinstance(request, ListServiceInstancesRequest):
            return {'instances': [self.record.model_dump(mode='json')]}
        self.sent.append(request)
        if isinstance(request, PrepareUpdateRequest):
            generations = ExpectedGenerations(
                services=[ServiceGeneration(service_name=self.record.service_name, generation=self.generation)]
            )
            desired = ServiceMutation(
                service_name=self.record.service_name,
                spec=self.record.spec,
                app_module=self.record.app_module,
                resources=ServiceResources(cpu=4.0, memory_mb=8192),
                description='resized',
            )
            return PrepareUpdateResponse(
                generations=generations, report=DatabaseReport(db='main'), services=[desired]
            ).model_dump(mode='json')
        if isinstance(request, GetReceiptsRequest):
            settled = self._receipt().model_copy(
                update={'outcome': None if self.error is not None else ReceiptOutcome.OBSERVED, 'error': self.error}
            )
            if self.error is None:
                self.record = self.record.model_copy(update={'state': ServiceState.AVAILABLE})
            return GetReceiptsResponse(receipts=[settled]).model_dump(mode='json')
        self.generation += 1
        if isinstance(request, SubmitUpdateRequest):
            (mutation,) = request.service_mutations
            self.record = self.record.model_copy(
                update={
                    'spec': mutation.spec,
                    'app_module': mutation.app_module,
                    'otel': mutation.otel,
                    'resources': mutation.resources,
                }
            )
            return SubmitUpdateResponse(receipts=[self._receipt()]).model_dump(mode='json')
        assert isinstance(request, RestartServiceInstanceRequest), type(request).__name__
        return {'instance': self.record.model_dump(mode='json'), 'receipt': self._receipt().model_dump(mode='json')}


def _plan(
    app_file: str, target: str, state: ServiceState, *ops: ServiceChangeOp, generation: int | None = None
) -> ServicePlan:
    """What service_diff reports for an instance of 'ingest' in state, with ops pending, planned at generation."""
    return ServicePlan(
        app_file=app_file,
        target=PxtPath(target),
        services=[
            ServiceDiff(
                name='ingest',
                exists=True,
                generation=generation,
                state=state,
                endpoint=None,
                is_local=target == '',
                catalog_path=PxtPath(target),
                kind='declarative',
                # a registered instance that is not serving is started, whatever its definition says
                resolution='update_additive' if state is ServiceState.AVAILABLE else 'create',
                route_comparison='declarative',
                route_detail=None,
                ops=list(ops),
            )
        ],
    )


@pytest.mark.db_roots('local', reason='the service managers are faked, so no catalog serves anything')
class TestServiceUpdateRunning:
    """What `pxt service update` does to a registered instance: a hosted one is submitted again, so that the control
    plane replaces it in place and it keeps serving, and a local one is stopped and started again."""

    @pytest.fixture
    def app_file(self, project_dir: pathlib.Path) -> str:
        skip_test_if_not_installed('fastapi')
        path = project_dir / 'app.py'
        path.write_text(
            "from pixeltable.serving import FastAPIRouter\n\ningest = FastAPIRouter(name='ingest')\n", encoding='utf-8'
        )
        return str(path)

    def _hosted(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app_file: str,
        state: ServiceState,
        *ops: ServiceChangeOp,
        error: ReceiptError | None = None,
        generation: int | None = None,
        declared: ServiceResources | None = None,
    ) -> _ControlPlane:
        """Fake a hosted instance in state that serves app_file's 'ingest' as the file defines it, with ops pending.

        error: why the change's generation fails; None: it succeeds.
        generation: the instance's generation as the plan read it.
        declared: the database entry's resources for 'ingest'.
        """
        record = ServiceInstanceRecord(
            service_name='ingest',
            base_path='',
            endpoint='https://acme-main.example.com/ingest',
            app_module=module_name(app_file, subject='application file'),
            spec=ServiceSpec(name='ingest'),
            state=state,
            resources=ServiceResources(cpu=2.0, memory_mb=4096),
        )
        control_plane = _ControlPlane(record, error=error)
        monkeypatch.setattr(management_client, 'api_call', control_plane.api_call)
        monkeypatch.setattr(receipts, 'POLL_INTERVAL', 0.0)
        # no pod answers behind the endpoint
        monkeypatch.setattr(ServiceManagerProxy, '_wait_for_endpoint', lambda self, instance: None)
        plan = _plan(app_file, 'pxt://acme:main', state, *ops, generation=generation)
        monkeypatch.setattr(serving_service, 'service_diff', lambda *args, **kwargs: plan)
        entry = DatabaseConfig(name='pxt://acme:main', services=None if declared is None else {'ingest': declared})
        monkeypatch.setattr(Config, 'get_database_config', lambda self, path: entry)
        return control_plane

    @pytest.mark.parametrize(
        ('state', 'op', 'otel'),
        [
            (ServiceState.AVAILABLE, ServiceChangeOp.otel(False, True), True),
            (ServiceState.AVAILABLE, ServiceChangeOp.fingerprint_changed(['app.py changed']), False),
            (ServiceState.STOPPED, None, False),
        ],
        ids=['changed', 'redeployed', 'stopped'],
    )
    def test_hosted(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app_file: str,
        state: ServiceState,
        op: ServiceChangeOp | None,
        otel: bool,
    ) -> None:
        """Whatever changed, the instance's full spec is submitted to run the database's current release."""
        ops = [] if op is None else [op]
        control_plane = self._hosted(monkeypatch, app_file, state, *ops)
        [diff] = serving_service.service_update(app_file, PxtPath('pxt://acme:main'), otel=otel).services
        endpoint = control_plane.record.endpoint
        assert (diff.status, diff.state, diff.endpoint, diff.exists) == ('applied', 'AVAILABLE', endpoint, True)
        assert [op.status for op in diff.ops] == ['applied'] * len(ops)

        prepared, submitted, _ = control_plane.sent
        assert [type(r).__name__ for r in control_plane.sent] == [
            'PrepareUpdateRequest',
            'SubmitUpdateRequest',
            'GetReceiptsRequest',
        ]
        assert submitted.expected_generations.service('ingest') == 3
        (mutation,) = submitted.service_mutations
        assert prepared.service_mutations[0].spec == mutation.spec
        assert prepared.service_mutations[0].pin == mutation.pin, 'prepared as it is submitted'
        assert (mutation.lifecycle, mutation.pin, mutation.otel) == ('running', 'latest', otel)
        assert diff.receipt is not None and diff.receipt.observed, 'the receipt of this change, as it settled'
        assert (mutation.resources, mutation.description) == (ServiceResources(cpu=4.0, memory_mb=8192), 'resized'), (
            'the desired resources, not the observed ones, so that a resize under way is not undone'
        )

    def test_hosted_plan_generation(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        """A change is submitted against the generation of a plan, the caller's or else its own, not a fresh read."""
        changed = ServiceChangeOp.otel(False, True)
        control_plane = self._hosted(monkeypatch, app_file, ServiceState.AVAILABLE, changed, generation=1)
        target = PxtPath('pxt://acme:main')
        serving_service.service_update(app_file, target, otel=True, expected_generations={'ingest': 2})
        serving_service.service_update(app_file, target, otel=True)
        submitted = [r for r in control_plane.sent if isinstance(r, SubmitUpdateRequest)]
        assert [r.expected_generations.service('ingest') for r in submitted] == [2, 1]

    def test_hosted_created_since_plan(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        """A service planned as absent that exists by the time of the submission is refused, not overwritten."""
        control_plane = self._hosted(monkeypatch, app_file, ServiceState.AVAILABLE, ServiceChangeOp.otel(False, True))
        with pxt_raises(pxt.ErrorCode.CONCURRENT_MODIFICATION, match="Service 'ingest' was created"):
            serving_service.service_update(
                app_file, PxtPath('pxt://acme:main'), otel=True, expected_generations={'ingest': 0}
            )
        assert not any(isinstance(r, SubmitUpdateRequest) for r in control_plane.sent)

    def test_hosted_deleted_since_plan(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        """A service planned as existing that is gone by the time of the submission is refused, not recreated."""
        control_plane = self._hosted(monkeypatch, app_file, ServiceState.AVAILABLE, ServiceChangeOp.otel(False, True))
        control_plane.generation = 0
        with pxt_raises(pxt.ErrorCode.CONCURRENT_MODIFICATION, match="Service 'ingest' was deleted"):
            serving_service.service_update(
                app_file, PxtPath('pxt://acme:main'), otel=True, expected_generations={'ingest': 3}
            )
        assert not any(isinstance(r, SubmitUpdateRequest) for r in control_plane.sent)

    def _hosted_diff(
        self,
        app_file: str,
        keep_release: bool = False,
        database_fingerprint: ProjectFingerprint | None = None,
        declared: ServiceResources | None = None,
        app_fields: dict[str, Any] | None = None,
        running: bool = True,
        **record_fields: Any,
    ) -> ServiceDiff:
        """The diff of a hosted instance of 'ingest' that serves app_file's definition and project, as recorded.

        database_fingerprint: the database's desired project; by default the local one.
        declared: the database entry's resources for 'ingest'.
        app_fields: _AppInfo fields to override.
        running: False for a service that the database does not run yet.
        """
        record = ServiceInstanceRecord(
            service_name='ingest',
            base_path='',
            app_module=module_name(app_file, subject='application file'),
            spec=ServiceSpec(name='ingest'),
            **record_fields,
        )
        fingerprint = ProjectFingerprint(
            files={}, python_version='3.11', system_dependencies=[], pixeltable_version='test'
        )
        services = None if declared is None else {'ingest': declared}
        app_info = serving_service._AppInfo(
            app_file=app_file,
            services={'ingest': serving_service._ServiceInfo(spec=record.spec, kind='declarative')},
            service_resources=services or {},
            model_mismatch_reason=None,
            db_uri='pxt://acme:main',
            target_db_release=DbRelease(
                fingerprint=fingerprint if database_fingerprint is None else database_fingerprint,
                image=None,
                default_image=None,
            ),
            local_fingerprint=fingerprint,
            default_image_mismatches=(),
        )
        app_info = dataclasses.replace(app_info, **(app_fields or {}))
        return serving_service._service_diff(
            'ingest',
            app_info.services['ingest'],
            ServiceInstance(record, Mock(spec=ServiceManagerProxy)) if running else None,
            False,
            app_info,
            PxtPath('pxt://acme:main'),
            otel=False,
            keep_release=keep_release,
        )

    def test_hosted_declared_resources(self, app_file: str) -> None:
        """Declared resources are compared field by field; a new replica count does not replace the pods."""
        declared = ServiceResources(cpu=1.0, memory_mb=1024, workers=3)
        current = ServiceResources(cpu=0.5, memory_mb=1024, workers=1, file_cache_gb=2.0)
        diff = self._hosted_diff(app_file, declared=declared, resources=current)
        assert [(op.target, op.name, op.details, op.requires_restart) for op in diff.ops] == [
            ('resources', 'cpu', {'from': '0.5', 'to': '1.0'}, True),
            ('resources', 'workers', {'from': '1', 'to': '3'}, False),
        ]
        assert diff.resolution == 'update_additive'

    def test_hosted_resized(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        """Declared resources override the desired spec's, and the ones the config leaves unset are kept."""
        declared = ServiceResources(memory_mb=1024, workers=3)
        op = ServiceChangeOp.resources('workers', None, 3)
        control_plane = self._hosted(monkeypatch, app_file, ServiceState.AVAILABLE, op, declared=declared)
        [diff] = serving_service.service_update(app_file, PxtPath('pxt://acme:main')).services
        assert diff.status == 'applied'
        prepared, submitted, _ = control_plane.sent
        assert prepared.service_mutations[0].resources == declared
        (mutation,) = submitted.service_mutations
        assert mutation.resources == ServiceResources(cpu=4.0, memory_mb=1024, workers=3)

    @pytest.mark.parametrize('keep_release', [False, True])
    def test_hosted_older_project(self, app_file: str, keep_release: bool) -> None:
        """An instance on an older project is moved onto the new one, or blocked if it keeps its release."""
        older = ProjectFingerprint(
            files={'app.py': 'old'}, python_version='3.11', system_dependencies=[], pixeltable_version='test'
        )
        diff = self._hosted_diff(app_file, keep_release, fingerprint=older)
        assert [op.target for op in diff.ops] == ['project']
        assert diff.resolution == ('blocked' if keep_release else 'update_additive')
        if keep_release:
            assert 'app.py removed since the release the service keeps' in diff.ops[0].description

    def test_hosted_unsettled_generation_beside_changes(self, app_file: str) -> None:
        """A failed generation stays in a plan that also changes something else, which replaces it."""
        error = ReceiptError(message='pod crashed', retryable=False)
        receipt = GenerationReceipt(
            kind='service', resource_id='svc-uuid', generation=5, db='main', service_name='ingest', error=error
        )
        diff = self._hosted_diff(app_file, receipt=receipt, update_pending=True)
        assert [op.name for op in diff.ops] == ['release']
        assert diff.receipt == receipt

    @pytest.mark.parametrize('keep_release', [False, True])
    def test_hosted_kept_release_newer_database(self, app_file: str, keep_release: bool) -> None:
        """A database whose project moved on blocks an update, unless the instance keeps its release."""
        newer = ProjectFingerprint(
            files={'app.py': 'new'}, python_version='3.11', system_dependencies=[], pixeltable_version='test'
        )
        diff = self._hosted_diff(app_file, keep_release, database_fingerprint=newer)
        assert diff.resolution == ('up_to_date' if keep_release else 'blocked')

    @pytest.mark.parametrize('keep_release', [False, True])
    def test_hosted_newer_release(self, app_file: str, keep_release: bool) -> None:
        """A database release the instance does not run yet, such as a rebuilt image, is an update."""
        diff = self._hosted_diff(app_file, keep_release, update_pending=True)
        assert [op.name for op in diff.ops] == ([] if keep_release else ['release'])
        assert diff.resolution == ('up_to_date' if keep_release else 'update_additive')

    @pytest.mark.parametrize(
        ('fields', 'description'),
        [
            ({'phase': ResourcePhase.PENDING}, 'is still in progress (PENDING); update waits for it'),
            ({'error': ReceiptError(message='pod crashed', retryable=False)}, 'failed: pod crashed; update retries it'),
            ({'outcome': ReceiptOutcome.OBSERVED}, None),
        ],
        ids=['pending', 'failed', 'observed'],
    )
    def test_hosted_unsettled_generation(self, app_file: str, fields: dict, description: str | None) -> None:
        """An in-progress or failed current generation is a pending change, even if the instance serves its spec."""
        receipt = GenerationReceipt(
            kind='service', resource_id='svc-uuid', generation=5, db='main', service_name='ingest', **fields
        )
        diff = self._hosted_diff(app_file, receipt=receipt)
        if description is None:
            assert (diff.ops, diff.resolution) == ([], 'up_to_date')
        else:
            assert [op.description for op in diff.ops] == [f'generation 5 {description}']
            assert diff.resolution == 'update_additive'
            assert diff.generation == 5

    @pytest.mark.parametrize(
        ('database_files', 'ops', 'resolution'),
        [
            (None, [('upload', 'additive', {})], 'update_additive'),
            ({}, [], 'up_to_date'),
            ({'app.py': 'old'}, [('upload', 'additive', {'changes': 'app.py removed'})], 'update_additive'),
        ],
        ids=['no-files-yet', 'same-files', 'older-files'],
    )
    def test_hosted_default_image(
        self, app_file: str, database_files: dict[str, str] | None, ops: list[tuple], resolution: Resolution
    ) -> None:
        """A database on the default image gets the project's files from the update itself, and only the files count:
        its image stays until `pxt db update`."""
        local = ProjectFingerprint(files={}, python_version='3.11', system_dependencies=[], pixeltable_version='test')
        database = (
            None
            if database_files is None
            # what an upload sends: no settings, and the environment of whichever machine uploaded it
            else local.model_copy(update={'files': database_files, 'python_version': '3.13', 'config': {}})
        )
        diff = self._hosted_diff(
            app_file,
            app_fields={
                'target_db_release': DbRelease(fingerprint=database, image='default', default_image=_DEFAULT_IMAGE),
                # the local config has the database entry, which is not a setting
                'local_fingerprint': local.model_copy(
                    update={'config': {'pixeltable': {'database': [{'name': 'pxt://acme:main'}]}}}
                ),
            },
            fingerprint=database,
        )
        assert [(op.name, op.severity, op.details) for op in diff.ops] == ops
        assert diff.resolution == resolution
        if len(ops) > 0:
            assert 'the default image (pixeltable 0.7.24, Python 3.12)' in diff.ops[0].description

    def test_hosted_default_image_lacks_a_package(self, app_file: str) -> None:
        """A project that declares a package the default image lacks needs an image of its own."""
        diff = self._hosted_diff(
            app_file,
            app_fields={
                'target_db_release': DbRelease(fingerprint=None, image='default', default_image=_DEFAULT_IMAGE),
                'default_image_mismatches': ('torch (requirements.txt)',),
            },
        )
        [op] = diff.ops
        assert (op.severity, op.details) == (
            'blocked',
            {'missing': 'torch (requirements.txt)', 'command': 'pxt db update pxt://acme:main'},
        )
        assert diff.resolution == 'blocked'

    def test_hosted_default_image_keep_release(self, app_file: str) -> None:
        """--keep-release uploads no project files, so a new service on a database that lacks them is blocked."""
        diff = self._hosted_diff(
            app_file,
            keep_release=True,
            running=False,
            app_fields={
                'target_db_release': DbRelease(fingerprint=None, image='default', default_image=_DEFAULT_IMAGE)
            },
        )
        [op] = [op for op in diff.ops if op.target == 'project']
        assert (op.name, op.severity) == ('upload', 'blocked')
        assert 'update without --keep-release' in op.description
        assert diff.resolution == 'blocked'

    def test_hosted_keep_release_no_wait(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        """--keep-release keeps the instance's code, and without waiting the change returns its receipt."""
        changed = ServiceChangeOp.otel(False, True)
        control_plane = self._hosted(monkeypatch, app_file, ServiceState.AVAILABLE, changed)
        [diff] = serving_service.service_update(
            app_file, PxtPath('pxt://acme:main'), otel=True, keep_release=True, wait=False
        ).services
        assert diff.status == 'accepted'
        assert diff.receipt is not None and diff.receipt.generation == 4
        assert [type(r).__name__ for r in control_plane.sent] == ['PrepareUpdateRequest', 'SubmitUpdateRequest']
        assert control_plane.sent[1].service_mutations[0].pin == 'keep'

    def test_hosted_failed(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        """A failed generation raises with how to read its logs and retry, and a restart waits on its own receipt."""
        error = ReceiptError(message='pod did not become ready within 300s', retryable=False)
        changed = ServiceChangeOp.otel(False, True)
        control_plane = self._hosted(monkeypatch, app_file, ServiceState.AVAILABLE, changed, error=error)
        match = (
            r'pod did not become ready within 300s\nRun `pxt service logs pxt://acme:main/ingest`.*'
            r'Then run `pxt service retry pxt://acme:main/ingest`'
        )
        with pxt_raises(pxt.ErrorCode.PROVIDER_ERROR, match=match):
            serving_service.service_update(app_file, PxtPath('pxt://acme:main'), otel=True)
        with pxt_raises(pxt.ErrorCode.PROVIDER_ERROR, match=match):
            serving_service.service_restart(['pxt://acme:main/ingest'])
        assert [type(r).__name__ for r in control_plane.sent][-2:] == [
            'RestartServiceInstanceRequest',
            'GetReceiptsRequest',
        ]

    def test_hosted_failed_next_lines(self, capsys: pytest.CaptureFixture[str], app_file: str) -> None:
        """`pxt service update` ends a failed hosted start with next lines for the service's logs and a retry."""
        plan = _plan(app_file, 'pxt://acme:main', ServiceState.AVAILABLE, ServiceChangeOp.otel(False, True))
        applied = plan.model_copy(deep=True)
        applied.services[0].status = 'accepted'
        applied.services[0].receipt = GenerationReceipt(
            kind='service',
            resource_id='svc-uuid',
            generation=3,
            db='main',
            service_name='ingest',
            error=ReceiptError(message='pod did not become ready within 300s', retryable=False),
        )
        responses = iter([plan.model_dump(mode='json'), applied.model_dump(mode='json')])
        with (
            patch.object(service_cmd, 'post_request', side_effect=lambda *args, **kwargs: next(responses)),
            patch.object(service_cmd, '_await_hosted'),
            pytest.raises(SystemExit),
        ):
            service_cmd.run(['update', app_file, 'pxt://acme:main', '-f'])
        assert capsys.readouterr().err.splitlines()[-3:] == [
            'pxt: main/ingest generation 3 failed: pod did not become ready within 300s',
            'next: pxt service logs pxt://acme:main/ingest  # prints its console output, with the traceback of a '
            'failed start',
            'next: pxt service retry pxt://acme:main/ingest  # tries it again as it is',
        ]

    def test_hosted_failed_database_next_lines(self, capsys: pytest.CaptureFixture[str], app_file: str) -> None:
        """`pxt service update` ends with `pxt db retry` when the database generation that it submitted with the
        services fails, while the service's receipt is still pending on it."""
        plan = _plan(app_file, 'pxt://acme:main', ServiceState.AVAILABLE, ServiceChangeOp.upload_project(None, None))
        applied = plan.model_copy(deep=True)
        applied.services[0].status = 'accepted'
        applied.services[0].receipt = GenerationReceipt(
            kind='service', resource_id='svc-uuid', generation=4, db='main', service_name='ingest'
        )
        applied.database_receipt = GenerationReceipt(kind='database', resource_id='db-uuid', generation=6, db='main')
        responses = iter([plan.model_dump(mode='json'), applied.model_dump(mode='json')])

        def settle(db_uri: str, receipts: list[GenerationReceipt], *, status_command: str) -> list[GenerationReceipt]:
            failed = ReceiptError(message='the pods did not become ready within 10 minutes', retryable=False)
            return [r.model_copy(update={'error': failed}) if r.kind == 'database' else r for r in receipts]

        with (
            patch.object(service_cmd, 'post_request', side_effect=lambda *args, **kwargs: next(responses)),
            patch.object(service_cmd, 'await_receipts', side_effect=settle),
            patch.object(service_cmd, '_running', return_value=[]),
            pytest.raises(SystemExit) as exit_info,
        ):
            service_cmd.run(['update', app_file, 'pxt://acme:main', '-f'])
        assert exit_info.value.code == 1
        assert capsys.readouterr().err.splitlines()[-2:] == [
            'pxt: main generation 6 failed: the pods did not become ready within 10 minutes',
            'next: pxt db retry pxt://acme:main  # tries it again as it is',
        ]

    def test_local(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A running local instance is stopped and started again on its port: binding happens once per process."""
        manager = Mock(spec=ServiceManager)
        record = LocalServiceInstanceRecord(
            service_name='ingest',
            base_path='',
            project_root=str(Config.get().project_root),
            endpoint='http://127.0.0.1:8123',
            app_module='app',
            spec=ServiceSpec(name='ingest'),
            port=8123,
            pid=1,
        )
        running = ServiceInstance(record, manager)
        manager.list.return_value = [running]
        manager.start.return_value = ServiceInstance(record.model_copy(update={'pid': 2}), manager)
        monkeypatch.setattr(serving_service, 'get_manager', lambda target: manager)
        plan = _plan('app.py', '', ServiceState.AVAILABLE, ServiceChangeOp.fingerprint_changed(['app.py changed']))
        monkeypatch.setattr(serving_service, 'service_diff', lambda *args, **kwargs: plan)

        [diff] = serving_service.service_update('app.py', PxtPath('')).services
        assert manager.mock_calls == [
            call.list(''),
            call.stop(running),
            call.start('app.py', 'ingest', '', otel=False, port=8123),
        ]
        assert (diff.status, diff.state, diff.endpoint, diff.exists) == ('applied', 'AVAILABLE', record.endpoint, True)


class _SetControlPlane:
    """The management API of a hosted database holding 'ingest', taking an app file's services in one submission.

    A submission that would hold more than max_services is refused whole, as Pixeltable Cloud refuses one past its
    plan's service count; otherwise every service in it is accepted as its next generation, and each receipt settles
    to OBSERVED on its first read.
    """

    def __init__(self, app_module: str, max_services: int | None = None) -> None:
        self.app_module = app_module
        self.max_services = max_services
        self.sent: list[Any] = []  # every request but the listings
        self.held = {'ingest': 3}
        self.issued: list[GenerationReceipt] = []
        self.db_generation = 5
        self.uploads: list[bytes] = []

    def _record(self, name: str) -> ServiceInstanceRecord:
        return ServiceInstanceRecord(
            service_name=name,
            base_path='',
            endpoint=f'https://acme-main.example.com/{name}',
            app_module=self.app_module,
            spec=ServiceSpec(name=name),
            state=ServiceState.AVAILABLE,
        )

    def api_call(self, request: Any) -> dict[str, Any]:
        if isinstance(request, ListServiceInstancesRequest):
            return {'instances': [self._record(name).model_dump(mode='json') for name in self.held]}
        self.sent.append(request)
        if isinstance(request, PrepareUpdateRequest):
            generations = ExpectedGenerations(
                services=[ServiceGeneration(service_name=name, generation=g) for name, g in self.held.items()]
            )
            desired = [
                ServiceMutation(service_name=name, spec=ServiceSpec(name=name), app_module=self.app_module)
                for name in self.held
            ]
            generations.database = self.db_generation
            upload = (
                None if request.blob is None else BlobUpload(url=f'https://store.example.com/{request.blob.sha256}')
            )
            return PrepareUpdateResponse(
                generations=generations, report=DatabaseReport(db='main'), services=desired, upload=upload
            ).model_dump(mode='json')
        if isinstance(request, SubmitUpdateRequest):
            after = self.held.keys() | {m.service_name for m in request.service_mutations}
            if self.max_services is not None and len(after) > self.max_services:
                raise pxt.exceptions.ExternalServiceError(
                    pxt.ErrorCode.PROVIDER_BAD_REQUEST,
                    f'pxt://acme:main holds {len(self.held)}, and this change takes it past {self.max_services}',
                    provider='pixeltable_cloud',
                    status_code=403,
                    provider_error_code='PLAN_LIMIT',
                )
            for mutation in request.service_mutations:
                self.held[mutation.service_name] = self.held.get(mutation.service_name, 0) + 1
            self.issued = [
                GenerationReceipt(
                    kind='service',
                    resource_id=f'{m.service_name}-uuid',
                    generation=self.held[m.service_name],
                    db='main',
                    service_name=m.service_name,
                )
                for m in request.service_mutations
            ]
            if request.database_target is not None:
                self.db_generation += 1
                self.issued.append(
                    GenerationReceipt(kind='database', resource_id='db-uuid', generation=self.db_generation, db='main')
                )
            return SubmitUpdateResponse(receipts=self.issued).model_dump(mode='json')
        assert isinstance(request, GetReceiptsRequest), type(request).__name__
        by_id = {r.resource_id: r for r in self.issued}
        settled = [
            by_id[ref.resource_id].model_copy(update={'outcome': ReceiptOutcome.OBSERVED}) for ref in request.receipts
        ]
        return GetReceiptsResponse(receipts=settled).model_dump(mode='json')


@pytest.mark.db_roots('local', reason='the service managers are faked, so no catalog serves anything')
class TestServiceUpdateHostedSet:
    """`pxt service update` sends an app file's hosted services in one submission, so that a refusal (a plan limit)
    leaves every service as it was rather than applying some of them first."""

    @pytest.fixture
    def app_file(self, project_dir: pathlib.Path) -> str:
        skip_test_if_not_installed('fastapi')
        path = project_dir / 'app.py'
        path.write_text(
            'from pixeltable.serving import FastAPIRouter\n\n'
            "ingest = FastAPIRouter(name='ingest')\n"
            "extra = FastAPIRouter(name='extra')\n"
            "reports = FastAPIRouter(name='reports')\n",
            encoding='utf-8',
        )
        return str(path)

    def _set(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app_file: str,
        *,
        max_services: int | None = None,
        resolutions: dict[str, Resolution] | None = None,
    ) -> _SetControlPlane:
        """Fake a hosted database holding 'ingest', with a plan that resolves each service as resolutions says; by
        default it updates 'ingest' and creates 'extra' and 'reports'."""
        if resolutions is None:
            resolutions = {'extra': 'create', 'ingest': 'update_additive', 'reports': 'create'}
        control_plane = _SetControlPlane(module_name(app_file, subject='application file'), max_services)
        monkeypatch.setattr(management_client, 'api_call', control_plane.api_call)
        monkeypatch.setattr(receipts, 'POLL_INTERVAL', 0.0)
        monkeypatch.setattr(ServiceManagerProxy, '_wait_for_endpoint', lambda self, instance: None)
        target = PxtPath('pxt://acme:main')
        diffs = [
            ServiceDiff(
                name=name,
                exists=name == 'ingest',
                generation=3 if name == 'ingest' else 0,
                state=ServiceState.AVAILABLE if name == 'ingest' else None,
                endpoint=None,
                is_local=False,
                catalog_path=target,
                kind='declarative',
                resolution=resolution,
                route_comparison='declarative',
                route_detail=None,
                ops=[],
            )
            for name, resolution in resolutions.items()
        ]
        plan = ServicePlan(app_file=app_file, target=target, services=diffs)
        monkeypatch.setattr(serving_service, 'service_diff', lambda *args, **kwargs: plan)
        monkeypatch.setattr(Config, 'get_database_config', lambda self, path: DatabaseConfig(name='pxt://acme:main'))
        return control_plane

    def test_a_refused_set_changes_no_service(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        # 'extra' alone fits in 2 services, so a submission per service would create it before 'reports' is refused
        control_plane = self._set(monkeypatch, app_file, max_services=2)
        with pxt_raises(pxt.ErrorCode.PROVIDER_BAD_REQUEST, match='past 2'):
            serving_service.service_update(app_file, PxtPath('pxt://acme:main'))
        assert [type(r).__name__ for r in control_plane.sent] == ['PrepareUpdateRequest', 'SubmitUpdateRequest']
        (submitted,) = [r for r in control_plane.sent if isinstance(r, SubmitUpdateRequest)]
        assert [m.service_name for m in submitted.service_mutations] == ['extra', 'ingest', 'reports']
        assert control_plane.held == {'ingest': 3}

    def test_an_accepted_set_gives_each_service_its_receipt(
        self, monkeypatch: pytest.MonkeyPatch, app_file: str
    ) -> None:
        control_plane = self._set(monkeypatch, app_file)
        plan = serving_service.service_update(app_file, PxtPath('pxt://acme:main'))
        assert {d.name: d.status for d in plan.services} == {
            'extra': 'applied',
            'ingest': 'applied',
            'reports': 'applied',
        }
        assert all(d.receipt is not None and d.receipt.service_name == d.name for d in plan.services)
        (prepared,) = [r for r in control_plane.sent if isinstance(r, PrepareUpdateRequest)]
        (submitted,) = [r for r in control_plane.sent if isinstance(r, SubmitUpdateRequest)]
        assert len(prepared.service_mutations) == 3
        assert {m.service_name: m.pin for m in submitted.service_mutations} == {
            'extra': None,
            'ingest': 'latest',
            'reports': None,
        }
        assert [(g.service_name, g.generation) for g in submitted.expected_generations.services] == [
            ('extra', 0),
            ('ingest', 3),
            ('reports', 0),
        ]

    @pytest.mark.parametrize('wait', [True, False])
    def test_a_set_carries_the_project_to_the_default_image(
        self, monkeypatch: pytest.MonkeyPatch, app_file: str, wait: bool
    ) -> None:
        """On the default image, the project's files go in the services' submission, and every service in it runs the
        release that makes; the update waits for the database too, and the CLI, which does not wait here, gets the
        database's receipt on the plan."""
        control_plane = self._set(monkeypatch, app_file)
        plan = serving_service.service_diff(app_file, PxtPath('pxt://acme:main'))
        plan.services[1].ops = [ServiceChangeOp.upload_project(None, None)]

        def put(request: Any, timeout: float) -> Any:
            control_plane.uploads.append(request.data.read())
            return Mock()

        monkeypatch.setattr('urllib.request.urlopen', put)
        plan = serving_service.service_update(app_file, PxtPath('pxt://acme:main'), wait=wait)

        # the first prepare reads the services, the second gets the archive's upload url
        prepared, prepared_upload, submitted, *awaited = control_plane.sent
        assert isinstance(prepared, PrepareUpdateRequest) and isinstance(prepared_upload, PrepareUpdateRequest)
        assert isinstance(submitted, SubmitUpdateRequest)
        target = submitted.database_target
        assert target is not None and target.image == 'default' and target.cpu is None
        assert target.fingerprint is not None and target.fingerprint.config == {}
        assert prepared.database_target == target and prepared_upload.blob == submitted.blob
        assert len(control_plane.uploads) == 1
        assert {m.service_name: m.pin for m in submitted.service_mutations} == {
            'extra': 'submission',
            'ingest': 'submission',
            'reports': 'submission',
        }
        assert submitted.expected_generations.database == 5
        assert plan.database_receipt is not None and plan.database_receipt.kind == 'database'
        if wait:
            [receipts_request] = awaited
            assert isinstance(receipts_request, GetReceiptsRequest)
            assert {r.kind for r in receipts_request.receipts} == {'service', 'database'}

    def test_a_set_submits_only_the_services_it_applies(self, monkeypatch: pytest.MonkeyPatch, app_file: str) -> None:
        control_plane = self._set(
            monkeypatch, app_file, resolutions={'extra': 'create', 'ingest': 'up_to_date', 'reports': 'blocked'}
        )
        plan = serving_service.service_update(app_file, PxtPath('pxt://acme:main'))
        assert {d.name: d.status for d in plan.services} == {
            'extra': 'applied',
            'ingest': 'skipped',
            'reports': 'refused',
        }
        (submitted,) = [r for r in control_plane.sent if isinstance(r, SubmitUpdateRequest)]
        assert [m.service_name for m in submitted.service_mutations] == ['extra']


class TestServiceOtel:
    @pytest.mark.otel
    @pytest.mark.db_roots('local', reason='run() is patched out, so it reaches no catalog')
    @pytest.mark.parametrize(
        ('excluded_urls_env', 'excluded_urls'),
        [
            ({}, '/health$'),
            # the fastapi variable wins over the general one
            ({'OTEL_PYTHON_FASTAPI_EXCLUDED_URLS': '/ping', 'OTEL_PYTHON_EXCLUDED_URLS': '/other'}, '/ping,/health$'),
            ({'OTEL_PYTHON_EXCLUDED_URLS': '/other'}, '/other,/health$'),
            # blank patterns are dropped, because an empty pattern matches every URL
            ({'OTEL_PYTHON_FASTAPI_EXCLUDED_URLS': ''}, '/health$'),
            ({'OTEL_PYTHON_FASTAPI_EXCLUDED_URLS': '   '}, '/health$'),
            ({'OTEL_PYTHON_FASTAPI_EXCLUDED_URLS': '/ping,'}, '/ping,/health$'),
        ],
    )
    def test_run_otel(
        self,
        init_env: None,
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        excluded_urls_env: dict[str, str],
        excluded_urls: str,
    ) -> None:
        """--otel resolves the instrumentation package and wires init()/instrument_fastapi() into run."""
        skip_test_if_not_installed('fastapi', 'uvicorn', 'opentelemetry.instrumentation.pixeltable')
        for name in ('OTEL_PYTHON_FASTAPI_EXCLUDED_URLS', 'OTEL_PYTHON_EXCLUDED_URLS'):
            monkeypatch.delenv(name, raising=False)
        for name, value in excluded_urls_env.items():
            monkeypatch.setenv(name, value)
        app_file = tmp_path / 'app.py'
        app_file.write_text('', encoding='utf-8')  # the app it declares is patched out below
        app = SimpleNamespace(routes=[])  # stands in for the FastAPI app, which run() counts the routes of

        with (
            patch('pixeltable.serving._app.create_app', return_value=(app, {}, [])),
            patch('uvicorn.run') as mock_run,
            patch('opentelemetry.instrumentation.pixeltable.init') as mock_otel_init,
            patch('opentelemetry.instrumentation.pixeltable.instrument_fastapi') as mock_instrument_fastapi,
            patch('opentelemetry.instrumentation.pixeltable._sdk._gateway_span_app') as mock_gateway_span_app,
        ):
            service_cmd.run(['run', str(app_file), 'my_dir', 'ingest', '--otel'])
        mock_otel_init.assert_called_once_with()
        # the patterns from the environment stay excluded next to /health$
        mock_instrument_fastapi.assert_called_once_with(
            app, excluded_urls=excluded_urls, exclude_spans=['receive', 'send']
        )
        mock_gateway_span_app.assert_called_once_with(app, excluded_urls)
        # uvicorn serves the wrapper, so that the gateway header starts the trace
        assert mock_run.call_args.args == (mock_gateway_span_app.return_value,)


class TestServiceStop:
    @pytest.mark.parametrize('other_target', ['two', ''])
    @pytest.mark.parametrize('qualified', [False, True])
    @pytest.mark.db_roots('local', reason='local service names are scoped by filesystem project')
    def test_stop_project_scope(
        self,
        session_cli: PxtRunner,
        apps: Callable[[str], str],
        session_project: pathlib.Path,
        tmp_path: pathlib.Path,
        other_target: str,
        qualified: bool,
    ) -> None:
        skip_test_if_not_installed('fastapi')
        skip_test_if_not_installed('uvicorn')
        app = apps('basic.py')
        other = tmp_path / 'other'
        other.mkdir()
        (other / 'pixeltable.toml').write_text('')
        shutil.copyfile(app, other / 'app.py')
        other_apps = other / 'apps'
        other_apps.mkdir()
        shutil.copyfile(pathlib.Path(app).parent / 'udfs.py', other_apps / 'udfs.py')
        deploy(session_cli, app, 'one')
        session_cli('schema', 'update', 'app.py', other_target, cwd=other)
        session_cli('service', 'update', 'app.py', other_target, '-f', cwd=other)
        second = next(s for s in session_cli('service', 'list', '--json').json if s['catalog_path'] == other_target)

        result = session_cli('service', 'stop', 'ingest', cwd=tmp_path, check=False)
        assert result.returncode == 1
        assert 'ambiguous' in result.stderr
        assert 'one/ingest' in result.stderr and f'{other_target}/ingest' in result.stderr

        nested = session_project / 'nested'
        nested.mkdir(exist_ok=True)
        result = session_cli('service', 'stop', 'ingest', '--json', cwd=nested)
        assert result.json[0]['status'] == 'applied'
        assert get_services(session_cli, 'one') == {}
        assert get_services(session_cli, other_target)['ingest']['pid'] == second['pid']
        assert httpx.get(f'{second["endpoint"]}/openapi.json', timeout=_REQUEST_TIMEOUT).status_code == 200

        result = session_cli('service', 'stop', 'ingest')
        assert 'skipped' in result.stdout and 'not found' in result.stdout
        if qualified:
            result = session_cli('service', 'stop', f'{other_target}/ingest', '--json')
        else:
            result = session_cli('service', 'stop', 'ingest', '--json', cwd=tmp_path)
        assert result.json[0]['status'] == 'applied'
        assert get_services(session_cli, other_target) == {}

    @pytest.mark.db_roots('local', reason='the hosted service manager is mocked')
    @pytest.mark.parametrize('as_json', [False, True])
    def test_already_stopped(self, capsys: pytest.CaptureFixture[str], as_json: bool) -> None:
        from pixeltable.serving.service import service_stop
        from pixeltable_cli.types import ServiceState

        instance = Mock(state=ServiceState.STOPPED)
        manager = Mock()
        manager.get.return_value = instance
        with patch('pixeltable.serving.service.get_manager', return_value=manager):
            ops = service_stop(['pxt://acme:main/ingest'])
        instance.stop.assert_not_called()
        with patch.object(service_cmd, 'post_request', return_value=[op.model_dump() for op in ops]):
            service_cmd.run(['stop', 'pxt://acme:main/ingest', *(['--json'] if as_json else [])])
        output = capsys.readouterr().out
        if as_json:
            [op] = json.loads(output)
            assert op['status'] == 'skipped'
            assert op['details']['reason'] == 'already stopped'
        else:
            assert 'skipped' in output and 'already stopped' in output
