"""The client's side of a hosted database update: prepare, upload, submit, and wait on the receipt.

A fake control plane answers the management API, so these check what the client sends and how it reads the
answers, not what a real control plane does with them.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import http.server
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest
import requests

import pixeltable as pxt
from pixeltable import exceptions as excs, metadata
from pixeltable.catalog import Path as PxtPath
from pixeltable.catalog.model import schema as schema_module
from pixeltable.config import Config, DatabaseConfig
from pixeltable.env import Env
from pixeltable.functions.string import format, swapcase
from pixeltable.service import management_client, receipts
from pixeltable.service.db import (
    DbRelease,
    create_db_update_ops,
    db_build_image,
    db_change_lifecycle,
    db_diff,
    db_release,
    db_retry,
    db_update,
    default_image_mismatches,
    local_database,
    local_db_udf_servers,
    local_db_uri,
    upload_project,
)
from pixeltable.service.db_md import DatabaseResources, DatabaseStatus, ImageKind
from pixeltable.service.management_protocol import (
    BlobUpload,
    DatabaseReport,
    DatabaseTarget,
    DbReceiptResponse,
    DefaultImage,
    DeleteDbRequest,
    ExpectedGenerations,
    GetDbRequest,
    GetDbResponse,
    GetReceiptsRequest,
    GetReceiptsResponse,
    GetUdfServersRequest,
    GetUdfServersResponse,
    ListOrgsRequest,
    ListOrgsResponse,
    OrgRecord,
    PrepareUpdateRequest,
    PrepareUpdateResponse,
    RetryRequest,
    RetryResponse,
    SetSecretRequest,
    SubmitUpdateRequest,
    SubmitUpdateResponse,
)
from pixeltable.utils.app_module import evict_modules
from pixeltable.utils.project import ProjectFingerprint
from pixeltable_cli.types import (
    DbPlan,
    DbState,
    GenerationReceipt,
    ReceiptError,
    ReceiptOutcome,
    ResourcePhase,
    SchemaPlan,
)
from pixeltable_cli.client.commands import schema as schema_command
from pixeltable_cli.utils import PxtPath as CliPath

from ..utils import pxt_raises, run_in_new_process

_DB_URI = 'pxt://acme:main'
_UDF_URLS = {'pixeltable.functions.video.clip': 'https://udf.example.com/clip'}
_UDF_HEADERS = {'Pxt-Udf-Secret': 'secret'}


class _ControlPlane:
    """Answers the management API for one database whose current generation is `generation`.

    current: the receipt of that generation. drift: how far another client moves the generation after each read.
    """

    def __init__(
        self,
        generation: int,
        settled: GenerationReceipt,
        *,
        in_agreement: bool = False,
        current: GenerationReceipt | None = None,
        drift: int = 0,
        refuse: bool = False,
    ) -> None:
        self.generation = generation
        self.settled = settled
        self.in_agreement = in_agreement
        self.current = current
        self.drift = drift
        self.refuse = refuse
        self.stored: dict[str, bytes] = {}
        self.uploads: list[dict[str, str]] = []
        self.submissions: list[SubmitUpdateRequest] = []
        self.receipt_reads = 0
        self.deleting = False
        self.retries: list[RetryRequest] = []
        # the names of the organizations in a ListOrgsResponse
        self.orgs = ['acme']
        self.udf_server_lookups = 0
        # the urls in a GetUdfServersResponse
        self.udf_urls = dict(_UDF_URLS)

    def api_call(self, request: Any, credential: Any = None) -> dict[str, Any]:
        if isinstance(request, PrepareUpdateRequest):
            resolution = 'up_to_date' if self.in_agreement else 'update_additive'
            plan = DbPlan(db_uri=_DB_URI, exists=True, state='AVAILABLE', resolution=resolution)
            upload = None
            if request.blob is not None and request.blob.sha256 not in self.stored:
                upload = BlobUpload(url=f'https://store.example.com/{request.blob.sha256}')
            response = PrepareUpdateResponse(
                generations=ExpectedGenerations(database=self.generation),
                report=self._report(),
                plan=plan,
                upload=upload,
            ).model_dump(mode='json')
            self.generation += self.drift
            return response
        if isinstance(request, SubmitUpdateRequest):
            self.submissions.append(request)
            if self.refuse:
                raise excs.ConcurrencyError(excs.ErrorCode.CONCURRENT_MODIFICATION, 'Pixeltable Cloud refused this')
            accepted = self.settled.model_copy(update={'outcome': None, 'error': None, 'phase': 'PENDING'})
            return SubmitUpdateResponse(receipts=[accepted]).model_dump(mode='json')
        if isinstance(request, GetReceiptsRequest):
            self.receipt_reads += 1
            if getattr(request, 'db', None) is not None and self.deleting:
                raise excs.ExternalServiceError(excs.ErrorCode.PROVIDER_ERROR, 'no database main', status_code=404)
            return GetReceiptsResponse(receipts=[self.settled]).model_dump(mode='json')
        if isinstance(request, RetryRequest):
            self.retries.append(request)
            accepted = self.settled.model_copy(update={'outcome': None, 'error': None, 'phase': 'PENDING'})
            return RetryResponse(receipt=accepted).model_dump(mode='json')
        if isinstance(request, DeleteDbRequest):
            self.deleting = True
            accepted = self.settled.model_copy(update={'outcome': None, 'phase': ResourcePhase.DELETING})
            return DbReceiptResponse(receipt=accepted).model_dump(mode='json')
        if isinstance(request, GetDbRequest):
            return GetDbResponse(report=self._report()).model_dump(mode='json')
        if isinstance(request, ListOrgsRequest):
            orgs = [OrgRecord(org_id=f'org_{org}', org=org, created_at=0.0, updated_at=0.0) for org in self.orgs]
            return ListOrgsResponse(orgs=orgs).model_dump(mode='json')
        if isinstance(request, GetUdfServersRequest):
            self.udf_server_lookups += 1
            targets = [s.database_target for s in self.submissions if s.db == request.db]
            if len(targets) == 0:
                raise excs.ExternalServiceError(excs.ErrorCode.PROVIDER_ERROR, 'no UDF servers', status_code=404)
            assert targets[-1] is not None and targets[-1].fingerprint is not None
            return GetUdfServersResponse(
                fingerprint=targets[-1].fingerprint, urls=self.udf_urls, headers=_UDF_HEADERS
            ).model_dump(mode='json')
        raise AssertionError(f'unexpected request {request.operation_type}')

    def _report(self) -> DatabaseReport:
        """A database resized to 4 cpus that still runs on 2."""
        current = DatabaseStatus(resources=DatabaseResources(cpu=2.0), state=DbState.AVAILABLE)
        return DatabaseReport(
            db='main', current=current, target_resources=DatabaseResources(cpu=4.0), receipt=self.current
        )

    def urlopen(self, request: urllib.request.Request, timeout: float) -> Any:
        body = request.data.read()  # type: ignore[union-attr]
        headers = {name.lower(): value for name, value in request.header_items()}
        self.uploads.append(headers)
        self.stored[hashlib.sha256(body).hexdigest()] = body
        return _Closable()


class _Closable:
    def close(self) -> None:
        pass


class _RefusingHandler(http.server.BaseHTTPRequestHandler):
    """Answers every request with 401, as a UDF server does for another release's secret."""

    def do_GET(self) -> None:
        self._refuse()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get('Content-Length', '0')))
        self._refuse()

    def _refuse(self) -> None:
        self.send_response(401)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass  # keeps the test output free of request logs


@contextlib.contextmanager
def _refusing_server() -> Iterator[str]:
    """Run an HTTP server with _RefusingHandler, and yield its url."""
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _RefusingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}'
    finally:
        server.shutdown()
        server.server_close()


def _receipt(**fields: Any) -> GenerationReceipt:
    return GenerationReceipt(kind='database', resource_id='db-uuid', generation=8, db='main', **fields)


@pytest.fixture
def project(init_env: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    # a released pxt: a development build of an unpinned project is refused before packaging
    monkeypatch.setattr(pxt, '__version__', '0.7.15')
    (tmp_path / 'pixeltable.toml').write_text(f'[[pixeltable.database]]\nname = "{_DB_URI}"\n', encoding='utf-8')
    (tmp_path / 'app.py').write_text('x = 1\n')
    (tmp_path / 'requirements.txt').write_text('pandas\n')
    original = Config.get().project_root
    Config.init(reinit=True, project_root=tmp_path)
    monkeypatch.setattr(receipts, 'POLL_INTERVAL', 0.0)
    yield tmp_path
    Config.init(reinit=True, project_root=original)


def _serve(monkeypatch: pytest.MonkeyPatch, control_plane: _ControlPlane) -> None:
    monkeypatch.setattr(management_client, 'api_call', control_plane.api_call)
    monkeypatch.setattr(urllib.request, 'urlopen', control_plane.urlopen)


class TestDbSubmission:
    def test_update(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The archive is uploaded once under its own hash, and submitted against the plan's generation."""
        control_plane = _ControlPlane(generation=7, settled=_receipt(outcome=ReceiptOutcome.OBSERVED))
        _serve(monkeypatch, control_plane)

        applied = db_update(_DB_URI, expected_generation=5)
        assert applied.status == 'applied'
        assert [r.observed for r in applied.receipts] == [True]

        (submitted,) = control_plane.submissions
        assert submitted.expected_generations.database == 5, 'the plan the caller confirmed, not a fresh read'
        assert submitted.database_target is not None
        assert 'default_bucket' not in submitted.database_target.model_dump(), 'the control plane owns it'
        assert submitted.blob is not None
        (upload,) = control_plane.uploads
        assert upload['if-none-match'] == '*'
        assert upload['x-amz-checksum-sha256'] == base64.b64encode(bytes.fromhex(submitted.blob.sha256)).decode()
        assert submitted.blob.sha256 in control_plane.stored

        db_update(_DB_URI, wait=False)
        assert len(control_plane.uploads) == 1, 'an unchanged project is not uploaded again'
        assert control_plane.submissions[1].blob == submitted.blob, 'an unchanged project is the same blob'

    @pytest.mark.db_roots('local', reason='the pixeltable.udf setting of this process routes the calls')
    def test_local_database(self, uses_db: None, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An update of the local database submits the catalog's identity, and local_db_udf_servers() returns
        the servers only while the project matches their release."""
        control_plane = _ControlPlane(generation=0, settled=_receipt(outcome=ReceiptOutcome.OBSERVED))
        _serve(monkeypatch, control_plane)
        # an earlier test in this process can leave endpoints in Env
        monkeypatch.setattr(Env.get(), 'udf_endpoints', None)
        local = local_database()
        assert local == local_database()
        assert local.name == 'main'
        db_uri = local_db_uri()
        assert db_uri == f'pxt://acme:{local.cloud_db_name()}'
        # local_db_uri() requires exactly one organization
        control_plane.orgs = []
        with pxt_raises(excs.ErrorCode.INVALID_STATE, match='your sign-in has no organization'):
            local_db_uri()
        control_plane.orgs = ['acme', 'other']
        for uri_or_servers in (local_db_uri, local_db_udf_servers):
            with pxt_raises(excs.ErrorCode.INVALID_STATE, match='your sign-in has 2'):
                uri_or_servers()
        control_plane.orgs = ['acme']

        # the name of another catalog's local database, and this local database's name in another organization
        for uri in ('pxt://acme:local-main-000000000000', f'pxt://other:{local.cloud_db_name()}'):
            for request in (db_update, db_diff, db_build_image):
                with pxt_raises(
                    excs.ErrorCode.INVALID_ARGUMENT, match='is not the local database of this installation'
                ):
                    request(uri)

        with pxt_raises(excs.ErrorCode.INVALID_STATE, match=r'have no servers\. Run `pxt db update`'):
            local_db_udf_servers()

        for update_or_diff in (db_update, db_diff):
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='the project has no `pixeltable.udf` setting'):
                update_or_diff(db_uri)
        # an update refuses a setting with an entry that is not a UDF, for a local and a hosted database
        config_file = project / 'pixeltable.toml'
        database_entry = config_file.read_text(encoding='utf-8')
        config_file.write_text(f"[pixeltable.udf.'json.dumps']\n{database_entry}", encoding='utf-8')
        Config.init(reinit=True, project_root=project)
        for update_or_diff in (db_update, db_diff):
            for uri in (db_uri, _DB_URI):
                with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match="'json.dumps' is not a UDF declared with"):
                    update_or_diff(uri)
        udf_setting = ''.join(
            f"[pixeltable.udf.'pixeltable.functions.{path}']\n"
            for path in ('video.clip', 'string.format', 'string.swapcase')
        )
        config_file.write_text(f'{udf_setting}{database_entry}', encoding='utf-8')
        Config.init(reinit=True, project_root=project)
        # the project has no entry for the local database, which then gets the defaults
        db_update(db_uri)
        (submitted,) = control_plane.submissions
        assert submitted.db == local.cloud_db_name()
        servers = local_db_udf_servers()
        assert servers.urls == _UDF_URLS and servers.headers == _UDF_HEADERS

        # queries and inserts that call two UDF servers make one lookup in all; the servers have no url for format()
        # and swapcase(), which fails each of them
        monkeypatch.delenv('PXT_UDF_SERVERS', raising=False)
        t = pxt.create_table('udf_lookup_tbl', {'s': pxt.String})
        t.insert([{'s': 'a'}])
        computed_t = pxt.create_table('udf_lookup_computed_tbl', {'s': pxt.String})
        computed_t.add_computed_column(formatted=format('<{0}>', computed_t.s))
        computed_t.add_computed_column(swapped=swapcase(computed_t.s))
        lookups = control_plane.udf_server_lookups
        no_server = (
            r"'pixeltable\.functions\.string\.(format|swapcase)' is in the `pixeltable\.udf` setting, but the database"
        )
        for _ in range(2):
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match=no_server):
                t.select(format('<{0}>', t.s), swapcase(t.s)).collect()
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match=no_server):
                computed_t.insert([{'s': 'a'}])
        assert control_plane.udf_server_lookups == lookups + 1
        # re-importing project code drops the endpoints; no public function re-imports in this process
        evict_modules(project)
        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match=no_server):
            t.select(swapcase(t.s)).collect()
        assert control_plane.udf_server_lookups == lookups + 2
        # so does a change of the local database's deployment, and then a refused call
        with _refusing_server() as url:
            control_plane.udf_urls['pixeltable.functions.string.format'] = url
            (project / 'app.py').write_text('x = 3\n')
            db_update(db_uri)
            for num_lookups in (lookups + 3, lookups + 4):
                with pxt_raises(excs.ErrorCode.PROVIDER_AUTH_ERROR, match='refused the credentials of this process'):
                    t.select(format('<{0}>', t.s)).collect()
                assert control_plane.udf_server_lookups == num_lookups

        # a changed setting deploys the UDF servers of a local database again, and restarts a hosted one
        deployed = submitted.database_target
        assert deployed is not None and deployed.fingerprint is not None
        other_config = deployed.fingerprint.model_copy(update={'config': {'pixeltable': {'udf': {}}}})
        changed = deployed.model_copy(update={'fingerprint': other_config})
        (op,) = create_db_update_ops(changed, deployed, requires_restart=False)
        assert op.description.endswith('which redeploys the UDF servers') and not op.requires_restart
        (op,) = create_db_update_ops(changed, deployed)
        assert op.description.endswith('which restarts the database') and op.requires_restart
        # a first deploy builds the image and uploads the project, which restarts only a hosted database
        first_deploy = create_db_update_ops(deployed, None, requires_restart=False)
        assert {op.target for op in first_deploy} == {'image', 'archive'}
        assert not any(op.requires_restart for op in first_deploy)
        assert all(op.requires_restart for op in create_db_update_ops(deployed, None))

        # a secret in the project config file
        udf_config = config_file.read_text(encoding='utf-8')
        config_file.write_text(f"[openai]\napi_key = 'sk-project'\n\n{udf_config}", encoding='utf-8')
        Config.init(reinit=True, project_root=project)
        num_uploads = len(control_plane.uploads)
        secret_error = r"(?s)'openai.api_key' in .* is a secret.*pxt secret set pxt://<org> OPENAI_API_KEY=<value>"
        for update_or_diff in (db_update, db_diff):
            with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match=secret_error):
                update_or_diff(db_uri)
        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match=secret_error):
            local_db_udf_servers()
        assert len(control_plane.uploads) == num_uploads
        config_file.write_text(udf_config, encoding='utf-8')
        Config.init(reinit=True, project_root=project)

        (project / 'app.py').write_text('x = 2\n')
        with pxt_raises(
            excs.ErrorCode.INVALID_STATE, match=r'(?s)run another version of the project.*app\.py.*Run `pxt db update`'
        ):
            local_db_udf_servers()

        # a config that still has the removed pixeltable.db_uri setting
        monkeypatch.setenv('PIXELTABLE_DB_URI', _DB_URI)
        Config.init(reinit=True, project_root=project)
        with pxt_raises(
            excs.ErrorCode.INVALID_CONFIGURATION, match='`pixeltable.db_uri` setting is no longer supported'
        ):
            local_db_uri()
        monkeypatch.delenv('PIXELTABLE_DB_URI')
        Config.init(reinit=True, project_root=project)

    def test_no_local_db(self, tmp_path: Path) -> None:
        """On an installation without a local database, local_db_uri(), an update of another catalog's local database,
        and create_local_db() outside a project fail without creating the database."""
        home = tmp_path / 'home'
        code = """
            from pixeltable import exceptions as excs
            from pixeltable.service import db
            errors = []
            for request in (
                db.local_db_uri,
                lambda: db.db_update('pxt://acme:local-main-000000000000'),
                db.create_local_db,
            ):
                try:
                    request()
                except excs.RequestError as e:
                    errors.append(str(e))
            print(json.dumps(errors))
        """
        env: dict[str, str | None] = {
            'PIXELTABLE_HOME': str(home),
            'PIXELTABLE_PGDATA': str(home / 'pgdata'),
            'PIXELTABLE_DB_CONNECT_STR': None,
        }
        no_local_db, other_catalog, no_project = run_in_new_process(code, env, cwd=tmp_path)
        assert no_local_db.startswith('This installation has no local database.')
        assert other_catalog.startswith('This installation has no local database.')
        assert no_project.startswith('no project configuration here; run `pxt init`')
        # the removed pixeltable.db_uri setting is refused first
        errors = run_in_new_process(code, {**env, 'PIXELTABLE_DB_URI': _DB_URI}, cwd=tmp_path)
        assert '`pixeltable.db_uri` setting is no longer supported' in errors[2]
        assert not (home / 'pgdata').exists()

    def test_upload_network_failure(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failed upload is retried once, then reported as a pixeltable error rather than a raw traceback."""
        control_plane = _ControlPlane(generation=7, settled=_receipt(outcome=ReceiptOutcome.OBSERVED))
        _serve(monkeypatch, control_plane)
        attempts: list[urllib.request.Request] = []

        def refuse(request: urllib.request.Request, timeout: float) -> Any:
            attempts.append(request)
            raise urllib.error.URLError('connection reset by peer')

        monkeypatch.setattr(urllib.request, 'urlopen', refuse)
        with pxt_raises(excs.ErrorCode.PROVIDER_ERROR, match='connection reset by peer'):
            db_update(_DB_URI)
        assert len(attempts) == 2
        assert control_plane.submissions == []

    def test_retry(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failed current generation is retried as such; one that has not failed is refused."""
        failed = _receipt(error=ReceiptError(message='the image build failed', retryable=False))
        control_plane = _ControlPlane(generation=8, settled=_receipt(outcome=ReceiptOutcome.OBSERVED), current=failed)
        _serve(monkeypatch, control_plane)

        assert db_retry(_DB_URI).observed
        (retried,) = control_plane.retries
        assert (retried.kind, retried.generation) == ('database', 8)

        control_plane.current = _receipt(phase=ResourcePhase.PENDING)
        with pxt_raises(excs.ErrorCode.INVALID_STATE, match='has not failed'):
            db_retry(_DB_URI)

    def test_unsettled_generation_with_changes(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """With other changes pending, the plan still reports the current generation, which the update replaces."""
        pending = _receipt(phase=ResourcePhase.PENDING)
        _serve(
            monkeypatch, _ControlPlane(generation=8, settled=_receipt(outcome=ReceiptOutcome.OBSERVED), current=pending)
        )

        plan = db_diff(_DB_URI)
        assert plan.receipts == [pending]
        assert not any(op.target == 'generation' for op in plan.ops)

    def test_delete(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A deletion is waited on by receipt id, so its released name does not fail the wait."""
        observed = _receipt(outcome=ReceiptOutcome.OBSERVED, phase=ResourcePhase.DELETED)
        _serve(monkeypatch, _ControlPlane(generation=7, settled=observed))

        assert db_change_lifecycle(_DB_URI, 'delete').observed

    def test_no_wait(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        control_plane = _ControlPlane(generation=7, settled=_receipt(outcome=ReceiptOutcome.OBSERVED))
        _serve(monkeypatch, control_plane)

        accepted = db_update(_DB_URI, wait=False)
        assert accepted.status == 'accepted'
        assert accepted.resolution == 'update_additive', 'nothing has finished yet'
        assert control_plane.receipt_reads == 0

    @pytest.mark.parametrize(
        ('fields', 'reason'),
        [
            ({'error': ReceiptError(message='the image build failed', retryable=False)}, 'the image build failed'),
            ({'phase': ResourcePhase.FAILED}, 'no reason was reported'),
        ],
        ids=['error', 'phase'],
    )
    def test_failed(self, project: Path, monkeypatch: pytest.MonkeyPatch, fields: dict, reason: str) -> None:
        _serve(monkeypatch, _ControlPlane(generation=7, settled=_receipt(**fields)))

        with pxt_raises(excs.ErrorCode.PROVIDER_ERROR, match=rf'{reason}\nRun `pxt db retry'):
            db_update(_DB_URI)

    def test_failed_generation_is_not_agreement(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failed current generation that declares the project is reported, and update submits it again."""
        failed = _receipt(error=ReceiptError(message='the image build failed', retryable=False))
        control_plane = _ControlPlane(
            generation=8, settled=_receipt(outcome=ReceiptOutcome.OBSERVED), in_agreement=True, current=failed
        )
        _serve(monkeypatch, control_plane)

        plan = db_diff(_DB_URI)
        assert not plan.in_agreement
        assert [op.target for op in plan.ops] == ['generation']
        assert 'failed: the image build failed' in plan.ops[0].description
        assert plan.receipts == [failed]

        db_update(_DB_URI)
        assert len(control_plane.submissions) == 1

    def test_refused(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A refused submission says which generation the database has moved to since it was planned."""
        control_plane = _ControlPlane(
            generation=7, settled=_receipt(outcome=ReceiptOutcome.OBSERVED), drift=1, refuse=True
        )
        _serve(monkeypatch, control_plane)

        with pxt_raises(
            excs.ErrorCode.CONCURRENT_MODIFICATION,
            match=r'pxt://acme:main is at generation 9, not 7\nRun the command again to plan against them',
        ):
            db_update(_DB_URI)

    def test_failure_ends_the_wait(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failed receipt is reported at once, while another one is still pending."""
        failed = _receipt(error=ReceiptError(message='the image build failed', retryable=False))
        pending = _receipt(phase=ResourcePhase.BLOCKED).model_copy(update={'resource_id': 'svc-uuid'})
        monkeypatch.setattr(management_client, 'api_call', lambda *a, **k: pytest.fail('the wait polled'))

        with pxt_raises(excs.ErrorCode.PROVIDER_ERROR, match='the image build failed'):
            receipts.await_receipts(PxtPath.parse(_DB_URI, allow_empty_path=True), [pending, failed])

    def test_poll_failure(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A poll that fails transiently does not end the wait; a refused one does."""
        observed = _receipt(outcome=ReceiptOutcome.OBSERVED)
        failures: list[Exception] = [
            excs.ExternalServiceError(excs.ErrorCode.PROVIDER_ERROR, 'Management API error 500', status_code=500),
            requests.exceptions.ConnectionError('connection reset'),
        ]

        def api_call(request: Any, credential: Any = None) -> dict[str, Any]:
            assert isinstance(request, GetReceiptsRequest)
            if len(failures) > 0:
                raise failures.pop(0)
            return GetReceiptsResponse(receipts=[observed]).model_dump(mode='json')

        monkeypatch.setattr(management_client, 'api_call', api_call)
        db_path = PxtPath.parse(_DB_URI, allow_empty_path=True)
        pending = _receipt(phase=ResourcePhase.PENDING)
        assert receipts.await_receipts(db_path, [pending]) == [observed]

        failures.append(excs.AuthorizationError(excs.ErrorCode.INSUFFICIENT_PRIVILEGES, 'not permitted'))
        with pxt_raises(excs.ErrorCode.INSUFFICIENT_PRIVILEGES):
            receipts.await_receipts(db_path, [pending])

    def test_unknown_outcome(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An outcome this version does not know is not taken for success."""
        _serve(monkeypatch, _ControlPlane(generation=7, settled=_receipt(outcome='ROLLED_BACK')))

        with pxt_raises(excs.ErrorCode.INTERNAL_ERROR, match='unknown outcome ROLLED_BACK'):
            db_update(_DB_URI)

    def test_build_image_pins_generation(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A rebuild submits against the generation it read before packaging, not one read afterwards."""
        control_plane = _ControlPlane(generation=7, settled=_receipt(outcome=ReceiptOutcome.OBSERVED), drift=1)
        _serve(monkeypatch, control_plane)

        _, accepted = db_build_image(_DB_URI)
        assert [r.observed for r in accepted] == [True]
        (submitted,) = control_plane.submissions
        assert submitted.expected_generations.database == 7
        assert submitted.database_target is not None
        assert submitted.database_target.cpu == 4.0, 'the desired capacity, so that a resize under way is not undone'
        assert submitted.database_target.pxt_md_version == metadata.VERSION

    def test_superseded(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _serve(monkeypatch, _ControlPlane(generation=7, settled=_receipt(outcome=ReceiptOutcome.SUPERSEDED)))

        with pxt_raises(excs.ErrorCode.CONCURRENT_MODIFICATION, match='replaced by a newer update'):
            db_update(_DB_URI)


class TestDefaultImage:
    """A database that never had `pxt db update` runs the default image, which gets the project's files alone."""

    _IMAGE = DefaultImage(
        pixeltable_version='0.7.24',
        python_version='3.12',
        packages={'openai': '3.54.0', 'sentence-transformers': '6.3.0', 'boto3': '1.40.0'},
        system_packages=['ffmpeg'],
    )

    def test_upload(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The files go up with no size and no settings, which only `pxt db update` sends."""
        # a development build that `pxt db update` refuses for an unpinned project: the default image installs nothing
        monkeypatch.setattr(pxt, '__version__', '0.7.24.dev3+abc1234')
        (project / 'pixeltable.toml').write_text(
            f'[openai]\nbase_url = "https://example.com"\n\n[[pixeltable.database]]\nname = "{_DB_URI}"\ncpu = 8\n',
            encoding='utf-8',
        )
        Config.init(reinit=True, project_root=project)
        control_plane = _ControlPlane(generation=7, settled=_receipt(outcome=ReceiptOutcome.OBSERVED))
        _serve(monkeypatch, control_plane)

        settled = upload_project(_DB_URI)
        assert [r.observed for r in settled] == [True]
        (submitted,) = control_plane.submissions
        target = submitted.database_target
        assert target is not None and target.image == 'default'
        assert target.capacity() == DatabaseResources().capacity(), 'the database keeps its size'
        assert target.fingerprint is not None and target.fingerprint.config == {}, 'no settings'
        assert set(target.fingerprint.files) >= {'app.py', 'requirements.txt'}
        assert submitted.expected_generations.database == 7
        assert submitted.blob is not None and submitted.blob.sha256 in control_plane.stored

    def test_plan(self) -> None:
        """Files alone are planned: no image build, no settings, no size."""
        fingerprint = ProjectFingerprint(
            files={'app.py': 'a'}, python_version='3.12', system_dependencies=[], pixeltable_version='0.7.24'
        )
        target = DatabaseResources(fingerprint=fingerprint, image='default')
        assert [op.target for op in create_db_update_ops(target, None)] == ['archive']
        on_default = DatabaseResources(fingerprint=None, image='default', cpu=2.0)
        assert [op.target for op in create_db_update_ops(target, on_default)] == ['archive']
        current = DatabaseResources(fingerprint=fingerprint, image='default', cpu=2.0)
        assert create_db_update_ops(target, current) == [], 'the same files'
        other = fingerprint.model_copy(update={'python_version': '3.13', 'config': {'openai': {'base_url': 'x'}}})
        assert create_db_update_ops(target.model_copy(update={'fingerprint': other}), current) == [], (
            'only the files count'
        )
        changed = fingerprint.model_copy(update={'files': {'app.py': 'b'}})
        [op] = create_db_update_ops(target.model_copy(update={'fingerprint': changed}), current)
        assert (op.target, op.details) == ('archive', {'changes': 'app.py changed'})

        # `pxt db update` on the default image builds the project's image, whatever the files
        project_target = DatabaseResources(fingerprint=fingerprint, image='project')
        assert [op.target for op in create_db_update_ops(project_target, current)] == ['image', 'archive']

    def test_mismatches(self, project: Path) -> None:
        """What the project declares is checked by name against what the image installs."""
        (project / 'openai').mkdir()
        (project / 'openai' / 'private_client-1.0-py3-none-any.whl').write_bytes(b'')
        (project / 'requirements.txt').write_text(
            '# providers\nOpenAI>=2  # any version\nsentence_transformers\npixeltable[serve]==0.7.15\n'
            'torch\n--extra-index-url https://example.com/simple\n'
            'local-lib @ https://example.com/local-lib-1.0.tar.gz\nopenai/private_client-1.0-py3-none-any.whl\n',
            encoding='utf-8',
        )
        (project / 'pyproject.toml').write_text(
            '[project]\nname = "app"\ndependencies = ["boto3", "spacy>=3"]\n', encoding='utf-8'
        )
        (project / 'pixeltable.toml').write_text(
            f'[openai]\nbase_url = "https://example.com"\n\n[[pixeltable.database]]\nname = "{_DB_URI}"\n',
            encoding='utf-8',
        )
        Config.init(reinit=True, project_root=project)
        config = DatabaseConfig(
            name=_DB_URI,
            system_dependencies=['ffmpeg>=6', 'conda-forge::ffmpeg', 'poppler'],
            python_version='3.11',
            uv_options='--x',
        )
        assert default_image_mismatches(project, config, self._IMAGE) == [
            'torch (requirements.txt)',
            "'--extra-index-url https://example.com/simple' in requirements.txt",
            "'local-lib @ https://example.com/local-lib-1.0.tar.gz' in requirements.txt",
            # a path, not the package openai
            "'openai/private_client-1.0-py3-none-any.whl' in requirements.txt",
            'spacy (pyproject.toml)',
            'setting openai.base_url',
            "system dependency 'poppler'",
            'python_version 3.11 (the image runs 3.12)',
            'uv_options',
        ]
        (project / 'requirements.txt').write_text('openai\n', encoding='utf-8')
        (project / 'pyproject.toml').unlink()
        (project / 'pixeltable.toml').write_text(f'[[pixeltable.database]]\nname = "{_DB_URI}"\n', encoding='utf-8')
        Config.init(reinit=True, project_root=project)
        assert default_image_mismatches(project, None, self._IMAGE) == []

        # a line that `pxt db update` refuses is refused here too, so that the plan does not send the project there
        (project / 'requirements.txt').write_text('openai\n-e .\n', encoding='utf-8')
        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match='an editable install'):
            default_image_mismatches(project, None, self._IMAGE)

    @pytest.mark.parametrize(
        ('image', 'database_files', 'expected'),
        [
            ('default', None, ('upload', 'additive', 'udfs.py added')),
            ('default', {'udfs.py': 'old'}, ('upload', 'additive', 'udfs.py changed')),
            ('default', 'local', None),
            ('project', {'udfs.py': 'old'}, ('project', 'blocked', 'udfs.py changed')),
            (None, None, None),
        ],
        ids=['default-new', 'default-older', 'default-current', 'project-older', 'base-of-an-older-control-plane'],
    )
    def test_schema_ops(
        self,
        project: Path,
        monkeypatch: pytest.MonkeyPatch,
        image: ImageKind | None,
        database_files: dict[str, str] | str | None,
        expected: tuple[str, str, str] | None,
    ) -> None:
        """`pxt schema update` uploads the udf sources a database on the default image lacks, and is blocked by them
        on an image built from the project."""
        # schema_diff() reads the tables of the hosted catalog, which this test cannot reach, so the release and the
        # udf sources are set directly
        (project / 'udfs.py').write_text('def f(): ...\n', encoding='utf-8')
        (project / 'requirements.txt').write_text('openai\n', encoding='utf-8')
        local = schema_module.project_fingerprint(project, None)
        files = local.files if database_files == 'local' else database_files
        fingerprint = None if files is None else local.model_copy(update={'files': files})
        release = DbRelease(fingerprint=fingerprint, image=image, default_image=self._IMAGE)
        monkeypatch.setattr(schema_module, 'db_release', lambda db_path: release)
        monkeypatch.setattr(schema_module, 'udf_source_files', lambda bases: {'udfs.py'})

        ops = schema_module._project_ops(CliPath(_DB_URI), [])
        if expected is None:
            assert ops == []
            return
        [op] = ops
        name, severity, change = expected
        assert (op.name, op.severity) == (name, severity)
        assert change in op.description
        if severity == 'additive':
            assert 'pixeltable 0.7.24, Python 3.12' in op.description
        plan = SchemaPlan(app_file='app.py', catalog_dir=CliPath(_DB_URI), ops=ops)
        assert not plan.in_agreement, 'a pending upload is a change'

    def test_schema_ops_lacking_a_package(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (project / 'udfs.py').write_text('import torch\n', encoding='utf-8')
        (project / 'requirements.txt').write_text('torch\n', encoding='utf-8')
        release = DbRelease(fingerprint=None, image='default', default_image=self._IMAGE)
        monkeypatch.setattr(schema_module, 'db_release', lambda db_path: release)
        monkeypatch.setattr(schema_module, 'udf_source_files', lambda bases: {'udfs.py'})
        [op] = schema_module._project_ops(CliPath(_DB_URI), [])
        assert op.severity == 'blocked'
        assert 'torch (requirements.txt)' in op.description
        assert (op.details.command, op.details.missing) == (f'pxt db update {_DB_URI}', 'torch (requirements.txt)')

        # the database already has the udf sources: a column can still call a built-in udf that needs the package
        deployed = DbRelease(
            fingerprint=schema_module.project_fingerprint(project, None), image='default', default_image=self._IMAGE
        )
        monkeypatch.setattr(schema_module, 'db_release', lambda db_path: deployed)
        [op] = schema_module._project_ops(CliPath(_DB_URI), [])
        assert (op.severity, op.details.missing) == ('blocked', 'torch (requirements.txt)')

    @pytest.mark.db_roots('local', reason='the hosted catalog is faked by the local one')
    def test_schema_update(
        self, uses_db: None, project_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`pxt schema update` uploads the udf sources before it creates the columns that call them."""
        # the local catalog stands in for the hosted one, which this test cannot reach
        (project_env / 'udfs.py').write_text('def f(): ...\n', encoding='utf-8')
        schema_file = project_env / 'schema.py'
        schema_file.write_text(
            'import pixeltable as pxt\n\nTableModel = pxt.model_base()\n\n\n'
            "class Docs(TableModel, name='docs'):\n    title: pxt.String\n",
            encoding='utf-8',
        )
        release = DbRelease(fingerprint=None, image='default', default_image=self._IMAGE)
        monkeypatch.setattr(schema_module, 'db_release', lambda db_path: release)
        monkeypatch.setattr(schema_module, 'udf_source_files', lambda bases: {'udfs.py'})

        # the control plane refuses the upload, after a `pxt db update` was accepted: the catalog stays unchanged
        def refuse(db_uri: str) -> None:
            raise excs.ConcurrencyError(excs.ErrorCode.CONCURRENT_MODIFICATION, 'Pixeltable Cloud refused this request')

        monkeypatch.setattr(schema_module, 'upload_project', refuse)
        with pxt_raises(excs.ErrorCode.CONCURRENT_MODIFICATION, match='refused'):
            schema_module.schema_update(str(schema_file), CliPath('my_app'))
        assert (pxt.list_dirs(), pxt.list_tables()) == ([], [])

        # the upload succeeds and precedes the migration
        tables_at_upload: list[list[str]] = []
        monkeypatch.setattr(schema_module, 'upload_project', lambda db_uri: tables_at_upload.append(pxt.list_tables()))
        plan = schema_module.schema_update(str(schema_file), CliPath('my_app'))
        assert tables_at_upload == [[]]
        [op] = plan.ops
        assert (op.name, op.status) == ('upload', 'applied')
        assert pxt.list_tables() == ['my_app/docs']
        schema_command._update_output(plan, as_json=False)
        assert capsys.readouterr().out.splitlines()[0] == 'uploaded  project files'

    def test_release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A field that the desired generation leaves unset keeps the current generation's value."""
        old = ProjectFingerprint(
            files={'app.py': 'a'}, python_version='3.12', system_dependencies=[], pixeltable_version='0.7.24'
        )
        new = old.model_copy(update={'files': {'app.py': 'b'}})
        report = DatabaseReport(
            db='main',
            current=DatabaseStatus(
                resources=DatabaseResources(fingerprint=old, image='default'), state=DbState.AVAILABLE
            ),
            target_resources=DatabaseResources(fingerprint=new),
            default_image=self._IMAGE,
        )
        monkeypatch.setattr(
            management_client, 'api_call', lambda request: GetDbResponse(report=report).model_dump(mode='json')
        )
        db_path = PxtPath.parse(_DB_URI, allow_empty_path=True)
        assert db_release(db_path) == DbRelease(fingerprint=old, image='default', default_image=self._IMAGE)
        assert db_release(db_path, desired=True) == DbRelease(
            fingerprint=new, image='default', default_image=self._IMAGE
        )


class TestResend:
    """A request whose response is lost is resent only when a second delivery changes nothing."""

    @pytest.fixture
    def flaky(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        sent: list[str] = []

        def post(url: str, data: str, **kwargs: Any) -> requests.Response:
            sent.append(data)
            if len(sent) == 1:
                raise requests.exceptions.ConnectionError('connection reset by peer')
            response = requests.Response()
            response.status_code = 200
            response._content = b'{}'
            return response

        monkeypatch.setattr(management_client.SESSION, 'post', post)
        monkeypatch.setattr(management_client, '_IDEMPOTENT_BACKOFF', 0.0)
        return sent

    def test_submission(self, flaky: list[str]) -> None:
        submission = SubmitUpdateRequest(
            db='main', database_target=DatabaseTarget(), expected_generations=ExpectedGenerations(database=1)
        )
        management_client.api_call(submission, management_client.Credential('api_key', 'key', 'test'))
        assert len(flaky) == 2 and flaky[0] == flaky[1], 'the same submission, sent twice'

    def test_secret(self, flaky: list[str]) -> None:
        credential = management_client.Credential('api_key', 'key', 'test')
        with pytest.raises(requests.exceptions.ConnectionError):
            management_client.api_call(SetSecretRequest(org='acme', key='K', value='v'), credential)
        assert len(flaky) == 1
