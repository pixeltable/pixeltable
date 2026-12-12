import concurrent.futures
import contextlib
import functools
import gc
import http
import http.server
import io
import json
import math
import os
import pathlib
import re
import shutil
import socket
import ssl
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import httpx
import numpy as np
import PIL.Image
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests
import sqlalchemy as sql
from tenacity import RetryCallState

import pixeltable as pxt
from pixeltable import exceptions as excs
from pixeltable.catalog import IfExistsParam, InsertableTable, TablePathKey, TableVersionKey, table_copy
from pixeltable.catalog.catalog_proxy import CatalogProxy
from pixeltable.catalog.path import Path as CatalogPath
from pixeltable.catalog.types import TableVersionMd
from pixeltable.catalog.update_status import RowCountStats
from pixeltable.config import Config
from pixeltable.env import Env
from pixeltable.metadata import VERSION as MD_SCHEMA_VERSION
from pixeltable.runtime import get_runtime
from pixeltable.service import proxy_client, proxy_daemon, proxy_dispatch, proxy_protocol
from pixeltable.service.management_client import Credential
from pixeltable.service.proxy_client import GatewayTransport, HttpTransport, ProxyClient
from pixeltable.service.proxy_protocol import ArchiveMember, PxtArchivePartSink, PxtStorePartSink
from pixeltable.utils import cloud_utils
from pixeltable.utils.filecache import FileCache
from pixeltable.utils.local_store import TempStore
from pixeltable.utils.object_stores import FileDestination, ObjectOps, StorageTarget

from .utils import DatabaseRoot, bystander_process, get_image_files, pxt_raises, reload_env

_KEY = Credential('api_key', 'key', 'the PIXELTABLE_API_KEY environment variable')


@pytest.fixture
def hosted_identity(init_env: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give the Env the daemon's org/db identity for the test, and take it back afterwards."""
    monkeypatch.setenv('PXTCLOUD_ORG', 'org1')
    monkeypatch.setenv('PXTCLOUD_DB', 'db1')
    reload_env()
    yield
    monkeypatch.delenv('PXTCLOUD_ORG', raising=False)
    monkeypatch.delenv('PXTCLOUD_DB', raising=False)
    reload_env()


class _RemotePartSink(proxy_protocol.PartSink[int | str]):
    """PartSink that stores out-of-band parts in a dict of object store-style object keys,
    mirroring PxtStorePartSink's contract."""

    def __init__(self) -> None:
        super().__init__()
        self.objects: dict[str, bytes] = {}

    def add_media_bytes(self, data: bytes, extension: str) -> str:
        key = f'uploads/req/{len(self.objects)}{extension}'
        self.objects[key] = data
        return key

    def add_media_file(self, path: str) -> str:
        with open(path, 'rb') as f:
            return self.add_media_bytes(f.read(), pathlib.Path(path).suffix)

    def add_scalar_bytes(self, data: bytes, extension: str) -> int | str:
        if len(data) < proxy_protocol.PxtStorePartSink._MIN_OUT_OF_BAND_SIZE:
            return self.add_inline(data)
        return self.add_media_bytes(data, extension)


def _tar_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _sparse_tar_bytes(name: str, size: int) -> bytes:
    """A tar whose one member stores a single byte but extracts to size bytes (GNU sparse format 0.1)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.PAX_FORMAT) as tf:
        info = tarfile.TarInfo(name)
        info.size = 1
        info.pax_headers = {'GNU.sparse.map': '0,1', 'GNU.sparse.size': str(size)}
        tf.addfile(info, io.BytesIO(b'x'))
    return buf.getvalue()


def _tar_members(data: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as tf:
        members: dict[str, bytes] = {}
        for info in tf.getmembers():
            f = tf.extractfile(info)
            assert f is not None
            members[info.name] = f.read()
        return members


class _RecordingHttpTransport(httpx.BaseTransport):
    """Records the headers of each request and the pieces its body stream yields, and answers 'ok'."""

    def __init__(self) -> None:
        self.requests: list[tuple[httpx.Headers, list[bytes]]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        assert isinstance(request.stream, httpx.SyncByteStream)
        self.requests.append((request.headers, [bytes(piece) for piece in request.stream]))
        return httpx.Response(200, content=b'ok')


class TestProxyDaemon:
    @staticmethod
    def _media_args(tmp_path: pathlib.Path) -> dict[str, Any]:
        """A rows payload with one of each binary-bearing value type."""
        src = tmp_path / 'cat.png'
        PIL.Image.new('RGB', (8, 6), color=(1, 2, 3)).save(src, format='PNG')
        mem_img = PIL.Image.new('RGB', (4, 4), color=(9, 8, 7))
        f_img = PIL.Image.new('F', (4, 4), color=1.5)  # PNG cannot encode mode F
        return {
            'rows': [
                {
                    'img_file': proxy_protocol.LocalFile(str(src)),
                    'img': mem_img,
                    'data': b'abc',
                    'arr': np.arange(3),
                    'f_img': f_img,
                }
            ]
        }

    def test_media_sink_round_trip(self, tmp_path: pathlib.Path) -> None:
        args = self._media_args(tmp_path)
        sink = _RemotePartSink()
        wire = proxy_protocol.serialize_args(args, sink)
        row = wire['rows'][0]

        # media parts go out of band as object keys (names/formats preserved); small scalars stay inline
        assert row['img_file'] == {'$pxt': 'file', 'name': 'cat.png', 'v': 'uploads/req/0.png'}
        assert row['img'] == {'$pxt': 'image', 'format': None, 'v': 'uploads/req/1.png'}
        assert row['data'] == {'$pxt': 'bytes', 'v': 0}
        assert row['arr'] == {'$pxt': 'ndarray', 'v': 1}
        assert row['f_img'] == {
            '$pxt': 'rawimage',
            'format': None,
            'mode': 'F',
            'size': [4, 4],
            'palette': None,
            'v': 'uploads/req/2.bin',
        }
        assert proxy_protocol.collect_remote_keys(wire) == [
            ('uploads/req/0.png', None),
            ('uploads/req/1.png', None),
            ('uploads/req/2.bin', None),
        ]

        # deserializing resolves each key through a remote_parts map of pre-downloaded local paths
        remote_parts: dict[tuple[str, str | None], str] = {}
        for key, data in sink.objects.items():
            local = tmp_path / key.replace('/', '_')
            local.write_bytes(data)
            remote_parts[key, None] = str(local)
        uploaded_names: dict[str, str] = {}
        result = proxy_protocol._deserialize(wire, sink.binary_parts, uploaded_names, remote_parts)
        out_row = result['rows'][0]
        assert out_row['img_file'] == remote_parts['uploads/req/0.png', None]
        assert uploaded_names[out_row['img_file']] == 'cat.png'
        assert isinstance(out_row['img'], PIL.Image.Image)
        assert out_row['img'].size == (4, 4)
        assert out_row['data'] == b'abc'
        assert np.array_equal(out_row['arr'], np.arange(3))
        assert out_row['f_img'].mode == 'F'
        assert np.array_equal(np.asarray(out_row['f_img']), np.full((4, 4), 1.5, dtype=np.float32))

        # a remote key without a remote_parts map cannot be localized
        with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='has no access to uploaded objects'):
            proxy_protocol._deserialize(wire, sink.binary_parts, None, None)

    def test_inline_sink_wire_format(self, tmp_path: pathlib.Path) -> None:
        # InlinePartSink inlines every binary value as an int-indexed part (the local daemon's wire shape)
        args = self._media_args(tmp_path)
        sink = proxy_protocol.InlinePartSink()
        wire = proxy_protocol.serialize_args(args, sink)
        row = wire['rows'][0]
        assert row['img_file'] == {'$pxt': 'file', 'name': 'cat.png', 'v': 0}
        assert row['img'] == {'$pxt': 'image', 'format': None, 'v': 1}
        assert row['data'] == {'$pxt': 'bytes', 'v': 2}
        assert row['arr'] == {'$pxt': 'ndarray', 'v': 3}
        assert row['f_img']['v'] == 4
        assert len(sink.binary_parts) == 5
        assert sink.binary_parts[0] == (tmp_path / 'cat.png').read_bytes()
        assert sink.binary_parts[2] == b'abc'
        assert proxy_protocol.collect_remote_keys(wire) == []

    def test_scalars_reach_a_handler_from_the_object_store(
        self, hosted_identity: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """End to end on the daemon side: prefetch localizes an uploaded scalar, dispatch decodes it."""
        arr = np.arange(64, dtype=np.float32)
        npy = io.BytesIO()
        np.save(npy, arr, allow_pickle=False)
        objects = {'req/0.bin': b'z' * 1024, 'req/1.npy': npy.getvalue()}
        self._install_fake_upload_store(monkeypatch, objects, [])
        seen: list[Any] = []

        def echo_handler(request: proxy_protocol.ProxyRequest) -> None:
            seen.append(proxy_protocol.deserialize_request(request))

        monkeypatch.setitem(proxy_dispatch._HANDLERS, ('CatalogBase', 'echo_test'), echo_handler)
        request = proxy_protocol.ProxyRequest(
            class_name='CatalogBase',
            method='echo_test',
            args={
                'blob': {'$pxt': 'bytes', 'v': 'uploads/req/0.bin'},
                'arr': {'$pxt': 'ndarray', 'v': 'uploads/req/1.npy'},
            },
        )
        head, _ = proxy_protocol.decode_body(proxy_dispatch.handle(request.model_dump_json(), []))
        assert json.loads(head).get('error') is None
        assert seen[0]['blob'] == objects['req/0.bin']
        assert np.array_equal(seen[0]['arr'], arr)
        # handle() removed the files it localized for the request
        assert not any(pathlib.Path(p).exists() for p in request._remote_parts.values())

    def test_response_round_trip(self) -> None:
        """The generic response path preserves every value it is given."""
        tbl_id = uuid.uuid4()
        result = {
            'nan': math.nan,
            'inf': math.inf,
            'pair': (1, 2),
            'int_keys': {1: 'x'},
            'reserved': {'$pxt': 'UUID', 'v': 'not-a-uuid'},
            'id': tbl_id,
            'data': b'abc',
        }
        body = proxy_protocol.encode_response({'result': result})
        head, parts = proxy_protocol.decode_body(body)
        decoded = proxy_protocol.deserialize_value(json.loads(head)['result'], parts)

        assert math.isnan(decoded['nan'])
        assert decoded['inf'] == math.inf
        assert decoded['pair'] == (1, 2)
        assert decoded['int_keys'] == {1: 'x'}
        assert decoded['reserved'] == result['reserved']
        assert decoded['id'] == tbl_id
        assert decoded['data'] == b'abc'

    def test_update_status_from_older_server(self) -> None:
        """An UpdateStatus decodes when its RowCountStats contains an unknown field."""
        sink = proxy_protocol.InlinePartSink()
        status = pxt.UpdateStatus(row_count_stats=RowCountStats(inserted_rows=2))
        wire = proxy_protocol.serialize_args({'status': status}, sink)['status']
        wire['v']['row_count_stats']['computed_values'] = 0
        assert proxy_protocol.deserialize_value(wire, sink.binary_parts) == status

    def test_iter_body_chunks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A body is sliced, without copying, into pieces of at most _BODY_CHUNK_SIZE bytes."""
        monkeypatch.setattr(proxy_protocol, '_BODY_CHUNK_SIZE', 4)
        for body, sizes in ((b'', []), (b'abcdefgh', [4, 4]), (b'abcdefghij', [4, 4, 2])):
            chunks = list(proxy_protocol.iter_body_chunks(body))
            assert [len(chunk) for chunk in chunks] == sizes
            assert all(chunk.obj is body for chunk in chunks)
            assert b''.join(chunks) == body

    def test_http_transport_posts_in_slices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A request body goes to the socket one slice at a time, framed by its full Content-Length."""
        monkeypatch.setattr(proxy_protocol, '_BODY_CHUNK_SIZE', 4)
        recorder = _RecordingHttpTransport()
        transport = HttpTransport('http://daemon')
        transport._http = httpx.Client(base_url='http://daemon', transport=recorder)

        assert transport.post(b'abcdefghij') == b'ok'
        [(headers, pieces)] = recorder.requests
        assert headers['Content-Length'] == '10'
        assert 'Transfer-Encoding' not in headers
        assert pieces == [b'abcd', b'efgh', b'ij']

    def test_rpc_response_goes_out_in_slices(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The daemon writes an /rpc response one slice at a time, framed by its full Content-Length."""
        pytest.importorskip('fastapi')
        from starlette.testclient import TestClient
        from starlette.types import Message, Receive, Scope, Send

        monkeypatch.setattr(proxy_protocol, '_BODY_CHUNK_SIZE', 4)
        monkeypatch.setattr(proxy_dispatch, 'handle', lambda *args, **kwargs: b'abcdefghij')
        app = proxy_daemon._build_app()
        pieces: list[bytes] = []

        async def recording_app(scope: Scope, receive: Receive, send: Send) -> None:
            async def record(message: Message) -> None:
                # the server makes one socket write per body message
                if message['type'] == 'http.response.body':
                    pieces.append(bytes(message['body']))
                await send(message)

            await app(scope, receive, record)

        response = TestClient(recording_app).post('/rpc', content=proxy_protocol.encode_body(b'{}', []))
        assert response.headers['Content-Length'] == '10'
        assert 'Transfer-Encoding' not in response.headers
        assert response.content == b'abcdefghij'
        assert pieces == [b'abcd', b'efgh', b'ij', b'']

    def test_main_address_args(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The address a cloud pod names on the command line is what the daemon serves on."""
        served: list[tuple[bool, str | None, int | None]] = []
        monkeypatch.setattr(proxy_daemon.Config, 'init', classmethod(lambda cls, **kwargs: None))
        monkeypatch.setattr(
            proxy_daemon, '_serve', lambda test_mode=False, host=None, port=None: served.append((test_mode, host, port))
        )

        proxy_daemon.main(['--test', '--host', '0.0.0.0', '--port', '8000'])
        assert served == [(True, '0.0.0.0', 8000)]

        # without them the daemon picks its own port and publishes it in the lock file
        served.clear()
        proxy_daemon.main([])
        assert served == [(False, None, None)]

    def test_serve_without_otel_packages(
        self, init_env: None, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
    ) -> None:
        """An OTLP endpoint without the otel packages leaves the daemon serving, without telemetry. A span dump file
        alone turns telemetry on."""
        pytest.importorskip('fastapi')
        uvicorn = pytest.importorskip('uvicorn')
        from starlette.testclient import TestClient

        monkeypatch.setenv('OTEL_EXPORTER_OTLP_ENDPOINT', 'http://localhost:4318')
        # _serve() sets this variable, and monkeypatch removes it again after the test
        monkeypatch.setenv('PIXELTABLE_PROXY_DAEMON', '1')
        monkeypatch.setattr(
            Env.get(), 'is_installed_package', lambda package_name: not package_name.startswith('opentelemetry')
        )
        served_apps: list[Any] = []
        monkeypatch.setattr(uvicorn, 'run', lambda app, **kwargs: served_apps.append(app))

        proxy_daemon._serve(host='127.0.0.1', port=8000)
        (served_app,) = served_apps
        assert TestClient(served_app).get('/health').status_code == 200

        # a span dump file with no endpoint starts the instrumentation, which is what the `pxt db spans` hint for a
        # local database asks for
        from pixeltable.serving import _app

        monkeypatch.delenv('OTEL_EXPORTER_OTLP_ENDPOINT')
        monkeypatch.setenv('OTEL_SPAN_DUMP', str(tmp_path / 'spans.jsonl'))
        monkeypatch.setattr(Env.get(), 'is_installed_package', lambda package_name: True)
        initialized: list[bool] = []
        monkeypatch.setattr(_app, 'init_instrumentation', lambda: initialized.append(True))
        monkeypatch.setattr(_app, 'instrument_app', lambda app: app)
        served_apps.clear()
        proxy_daemon._serve(host='127.0.0.1', port=8000)
        assert initialized == [True] and len(served_apps) == 1

    def test_collect_remote_keys(self) -> None:
        file_tag = {'$pxt': 'file', 'name': 'a.png', 'v': 'uploads/r/0.png'}
        args = {
            # a dir tree: one {relpath, file} entry per file
            'source': [
                {'relpath': 'd/a.png', 'file': file_tag},
                {'relpath': 'd/b.png', 'file': {'$pxt': 'file', 'name': 'b.png', 'v': 'uploads/r/1.png'}},
            ],
            # duplicate references to one key collapse to a single download
            'rows': [{'img': {'$pxt': 'image', 'format': 'PNG', 'v': 'uploads/r/2.png'}, 'dup': dict(file_tag)}],
            # keys inside nested containers are found
            'nested': {'$pxt': 'tuple', 'v': [{'$pxt': 'file', 'name': 'c', 'v': 'uploads/r/3'}]},
            # scalars that outgrew the inline threshold carry keys of their own
            'blob': {'$pxt': 'bytes', 'v': 'uploads/r/4.bin'},
            'arr': {'$pxt': 'ndarray', 'v': 'uploads/r/5.npy'},
            # archived parts are identified by their archive's key and their member names
            'archived': [
                {'$pxt': 'image', 'format': 'PNG', 'v': 'uploads/r/tar0.tar', 'member': '6.png'},
                {'$pxt': 'bytes', 'v': 'uploads/r/tar0.tar', 'member': '7.bin'},
            ],
            # int-indexed (inline) parts and str tags that are not parts at all are not remote keys
            'inline': {'$pxt': 'file', 'name': 'd', 'v': 0},
            'inline_blob': {'$pxt': 'bytes', 'v': 1},
            'not_a_part': {'$pxt': 'mediapath', 'v': 'uploads/r/9.png'},
        }
        expected = [
            ('uploads/r/0.png', None),
            ('uploads/r/1.png', None),
            ('uploads/r/2.png', None),
            ('uploads/r/3', None),
            ('uploads/r/4.bin', None),
            ('uploads/r/5.npy', None),
            ('uploads/r/tar0.tar', '6.png'),
            ('uploads/r/tar0.tar', '7.bin'),
        ]
        assert proxy_protocol.collect_remote_keys(args) == expected

        # a member name that is not a string is the client's error
        bad_member = {'$pxt': 'file', 'name': 'a', 'v': 'uploads/r/tar0.tar', 'member': ['0.png']}
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='Invalid archive member name: expected a string, got list'
        ):
            proxy_protocol.collect_remote_keys({'rows': [bad_member]})

    def test_dir_tree_rejects_escaping_relpaths(self, tmp_path: pathlib.Path) -> None:
        # files outside any staging root, which no case may move, change or write into
        victim = tmp_path / 'victim'
        victim.mkdir()
        (victim / 'secret').write_bytes(b'secret')
        link = tmp_path / 'link'
        link.symlink_to(victim, target_is_directory=True)

        # each entry is (relpath, file); a None file is one the request uploaded
        cases: list[list[tuple[str, pathlib.Path | None]]] = [
            [('/abs/escape.txt', None)],
            [('x/../../escape.txt', None)],
            [('x/../../../escape.txt', None)],
            [('../escape.txt', None)],
            # a valid entry does not get written ahead of an escaping one
            [('d/ok.txt', None), ('d/../../escape.txt', None)],
            # a file the request did not upload
            [('top/secret', victim / 'secret')],
            # a symlink, then a write through it
            [('top/link', link), ('top/link/escape.txt', None)],
        ]
        for n, entries in enumerate(cases):
            case_dir = tmp_path / str(n)
            case_dir.mkdir()
            root = case_dir / 'stage' / 'root'
            files: list[dict[str, Any]] = []
            uploaded: list[str] = []
            for i, (relpath, local) in enumerate(entries):
                file = local
                if file is None:
                    file = case_dir / f'{i}.txt'
                    file.write_bytes(b'attacker bytes')
                    uploaded.append(str(file))
                files.append({'relpath': relpath, 'file': str(file)})
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT):
                proxy_protocol.decode_dir_tree(files, root, uploaded)
            assert not root.exists(), entries
            assert all(os.path.lexists(f['file']) for f in files), entries
            assert [p.name for p in victim.iterdir()] == ['secret'], entries
            assert (victim / 'secret').read_bytes() == b'secret', entries

    def test_prepare_once_on_stale_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = ProxyClient.local('http://127.0.0.1:1')
        prepare_calls = 0
        orig_prepare = ProxyClient._prepare

        def counting_prepare(self: ProxyClient, args: dict[str, Any]) -> Any:
            nonlocal prepare_calls
            prepare_calls += 1
            return orig_prepare(self, args)

        # a stale-md response makes dispatch_table_method retry the POST without re-serializing (and thus
        # without re-reading/re-uploading media)
        # _post() hands back the response head with the body's binary parts
        responses: list[tuple[proxy_protocol.ProxyResponse, list[bytes]]] = [
            (proxy_protocol.ProxyResponse(is_stale_md=True), []),
            (proxy_protocol.ProxyResponse(result='ok'), []),
        ]
        monkeypatch.setattr(ProxyClient, '_prepare', counting_prepare)
        monkeypatch.setattr(ProxyClient, '_post', lambda self, *args, **kwargs: responses.pop(0))
        result = client.dispatch_table_method(
            'insert', {'rows': []}, path_key=None, get_snapshot_key=lambda: None, refresh=lambda md: None
        )
        assert result == 'ok'
        assert prepare_calls == 1

    def test_transport_part_sinks(self) -> None:
        # media parts travel inline to a local daemon, but out of band (via R2) to a hosted db
        local_sink = HttpTransport('http://127.0.0.1:1').new_part_sink()
        assert type(local_sink) is proxy_protocol.InlinePartSink

        gateway = GatewayTransport('org1', 'db1', lambda: _KEY, 'https://h', 'svc.pxt.run')
        remote_sink = gateway.new_part_sink()
        next_sink = gateway.new_part_sink()
        assert type(remote_sink) is PxtArchivePartSink
        assert type(next_sink) is PxtArchivePartSink
        # each request gets its own uploads/ prefix
        assert next_sink._key_prefix != remote_sink._key_prefix

    def test_pxt_store_sink_defers_uploads(
        self, init_env: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PxtStorePartSink mints keys while serializing and performs every upload in flush().

        _ResponseMedia uses this per-object sink, since it presigns a url for each key."""
        uploaded: dict[str, tuple[pathlib.Path, bytes]] = {}
        urls: dict[str, str] = {}
        stores: list[tuple[str, bool]] = []

        class FakeStore:
            def copy_local_file(self, src_path: pathlib.Path, dest: FileDestination) -> str:
                assert dest.remote_key is not None
                uploaded[dest.remote_key] = (src_path, src_path.read_bytes())
                urls[dest.remote_key] = dest.url
                return dest.url

        def fake_get_store(
            dest: Any, allow_obj_name: bool, col_name: Any = None, scope_credentials: bool = False
        ) -> Any:
            stores.append((dest, scope_credentials))
            return FakeStore()

        monkeypatch.setattr(ObjectOps, 'get_store', staticmethod(fake_get_store))

        src = tmp_path / 'cat.png'
        PIL.Image.new('RGB', (8, 6), color=(1, 2, 3)).save(src, format='PNG')
        sink = PxtStorePartSink('org1', 'db1')
        # the same path twice, plus an in-memory value (which stages a temp file)
        keys: list[str] = []
        for key in (sink.add_media_file(str(src)), sink.add_media_file(str(src)), sink.add_media_bytes(b'raw', '.jpg')):
            assert isinstance(key, str)
            keys.append(key)

        # nothing has been uploaded yet, and no credentials have been fetched
        assert uploaded == {}
        assert stores == []
        # repeated references to one path get distinct keys (the daemon consumes each localized file)
        assert len(set(keys)) == 3
        assert all(k.startswith(sink._key_prefix) for k in keys)

        sink.flush()
        # one store for the whole request, with credentials for its own prefix
        assert stores == [(f'pxt://org1:db1/buckets/home/{sink._key_prefix}', True)]
        assert set(uploaded) == set(keys)
        assert urls == {key: f'pxt://org1:db1/buckets/home/{key}' for key in keys}
        assert uploaded[keys[0]][1] == uploaded[keys[1]][1] == src.read_bytes()
        assert uploaded[keys[2]][1] == b'raw'

        # the file staged for the in-memory value was removed after its upload; the caller's own file was not
        staged = uploaded[keys[2]][0]
        assert TempStore.contains_path(staged)
        assert not staged.exists()
        assert uploaded[keys[0]][0] == src
        assert src.exists()

        # flush() drained the queue, so a second call uploads nothing
        stores.clear()
        sink.flush()
        assert stores == []

    @staticmethod
    def _install_fake_upload_store(
        monkeypatch: pytest.MonkeyPatch,
        objects: dict[str, bytes],
        stores: list[tuple[str, bool]],
        downloads: list[str] | None = None,
    ) -> None:
        """Route ObjectOps.get_store to a fake store serving objects (keyed store-relative, i.e. without the
        'uploads/' prefix). Uploads are stored in objects, and each download's key is appended to downloads."""
        from pixeltable.utils.object_stores import ObjectOps

        class FakeStore:
            def copy_local_file(self, src_path: pathlib.Path, dest: FileDestination) -> str:
                assert dest.remote_key is not None and dest.remote_key.startswith('uploads/')
                objects[dest.remote_key.removeprefix('uploads/')] = src_path.read_bytes()
                return dest.url

            def copy_object_to_local_file(self, src_path: str, dest_path: pathlib.Path) -> None:
                if downloads is not None:
                    downloads.append(src_path)
                if src_path not in objects:
                    # what a real store raises for a 404 (message blames the bucket)
                    raise excs.NotFoundError(excs.ErrorCode.STORAGE_NOT_FOUND, "Bucket 'b' not found")
                dest_path.write_bytes(objects[src_path])

        def fake_get_store(
            dest: Any, allow_obj_name: bool, col_name: Any = None, scope_credentials: bool = False
        ) -> Any:
            stores.append((dest, scope_credentials))
            return FakeStore()

        monkeypatch.setattr(ObjectOps, 'get_store', staticmethod(fake_get_store))

    @staticmethod
    def _remote_file_request(*parts: str | tuple[str, str]) -> proxy_protocol.ProxyRequest:
        """A request with a 'file' tag for each part: an object key, or an (archive key, member name) pair."""
        rows: list[dict[str, Any]] = []
        for i, part in enumerate(parts):
            tag: dict[str, Any] = {'$pxt': 'file', 'name': f'x{i}'}
            if isinstance(part, str):
                tag['v'] = part
            else:
                tag['v'], tag['member'] = part
            rows.append({'f': tag})
        return proxy_protocol.ProxyRequest(class_name='CatalogBase', method='echo_test', args={'rows': rows})

    def test_prefetch_remote_parts(self, hosted_identity: None, monkeypatch: pytest.MonkeyPatch) -> None:
        objects = {'req/0.png': b'png-bytes', 'req/1.jpg': b'jpg-bytes'}
        stores: list[tuple[str, bool]] = []
        self._install_fake_upload_store(monkeypatch, objects, stores)

        # happy path: keys download into TempStore, preserving each key's extension
        request = self._remote_file_request('uploads/req/0.png', 'uploads/req/1.jpg')
        proxy_dispatch._prefetch_remote_parts(request)
        assert stores == [('pxt://org1:db1/buckets/home/uploads/', False)]
        assert set(request._remote_parts) == {('uploads/req/0.png', None), ('uploads/req/1.jpg', None)}
        for (key, _), path_str in request._remote_parts.items():
            path = pathlib.Path(path_str)
            assert TempStore.contains_path(path)
            assert path.suffix == pathlib.Path(key).suffix
            assert path.read_bytes() == objects[key.removeprefix('uploads/')]
            path.unlink()

        # a request without remote keys makes no store (and thus no control-plane) call
        stores.clear()
        proxy_dispatch._prefetch_remote_parts(
            proxy_protocol.ProxyRequest(class_name='CatalogBase', method='echo_test', args={'rows': []})
        )
        assert stores == []

        # keys outside uploads/ (e.g. persisted store objects) are rejected before any download
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match=r"Invalid uploaded object key: 'pixeltable/data/foo\.png'"
        ):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request('pixeltable/data/foo.png'))

        # a missing object is reported as an expired/incomplete upload, naming the key
        with pxt_raises(pxt.ErrorCode.STORAGE_NOT_FOUND, match=r'uploads/req/9\.png.*expired'):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request('uploads/req/9.png'))

        # without the container's org/db in the environment, remote keys cannot be localized
        monkeypatch.delenv('PXTCLOUD_ORG')
        reload_env()
        with pxt_raises(
            pxt.ErrorCode.INVALID_CONFIGURATION,
            match=r'Internal error: PXTCLOUD_ORG and PXTCLOUD_DB are not present in the container.',
        ):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request('uploads/req/0.png'))

    @pytest.mark.parametrize(
        'part', ['uploads/req/0.png', ('uploads/req/tar0.tar', '0.png')], ids=['object', 'archive_member']
    )
    def test_handle_cleans_remote_parts(
        self, hosted_identity: None, monkeypatch: pytest.MonkeyPatch, part: str | tuple[str, str]
    ) -> None:
        objects = {'req/0.png': b'png-bytes', 'req/tar0.tar': _tar_bytes({'0.png': b'png-bytes'})}
        self._install_fake_upload_store(monkeypatch, objects, [])
        localized: list[str] = []

        def echo_handler(request: proxy_protocol.ProxyRequest) -> None:
            args = proxy_protocol.deserialize_request(request)
            localized.append(args['rows'][0]['f'])
            assert pathlib.Path(localized[-1]).read_bytes() == b'png-bytes'

        monkeypatch.setitem(proxy_dispatch._HANDLERS, ('CatalogBase', 'echo_test'), echo_handler)

        # success: the handler saw the localized file; handle() unlinked it afterwards
        request = self._remote_file_request(part)
        head, _ = proxy_protocol.decode_body(proxy_dispatch.handle(request.model_dump_json(), []))
        assert json.loads(head).get('error') is None
        assert len(localized) == 1
        assert not pathlib.Path(localized[0]).exists()

        # failure: cleanup also runs when the handler raises
        def failing_handler(request: proxy_protocol.ProxyRequest) -> None:
            localized.extend(request._remote_parts.values())
            raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, 'boom')

        monkeypatch.setitem(proxy_dispatch._HANDLERS, ('CatalogBase', 'echo_test'), failing_handler)
        request = self._remote_file_request(part)
        head, _ = proxy_protocol.decode_body(proxy_dispatch.handle(request.model_dump_json(), []))
        error = json.loads(head)['error']
        assert 'boom' in error['message']
        assert len(localized) == 2
        assert not pathlib.Path(localized[1]).exists()

    def test_archive_sink_packs_parts(
        self, init_env: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PxtArchivePartSink packs parts into archives that roll over at the target size; a large part is
        uploaded as an object of its own."""
        objects: dict[str, bytes] = {}
        stores: list[tuple[str, bool]] = []
        self._install_fake_upload_store(monkeypatch, objects, stores)
        monkeypatch.setattr(PxtArchivePartSink, '_ARCHIVE_TARGET_SIZE', 4096)
        monkeypatch.setattr(PxtArchivePartSink, '_MAX_ARCHIVE_MEMBER_SIZE', 2048)
        small = tmp_path / 'small.png'
        small.write_bytes(b's' * 1000)
        large = tmp_path / 'large.mp4'
        large.write_bytes(b'L' * 3000)
        tmp_count = TempStore.count()

        sink = PxtArchivePartSink('org1', 'db1')
        prefix = sink._key_prefix
        refs: list[int | str | ArchiveMember] = [sink.add_media_file(str(small)), sink.add_media_file(str(small))]
        # the open archive is below its target size, so nothing is uploaded and no credentials are fetched
        assert objects == {}
        assert stores == []
        # this member takes the archive past 4096 bytes, which closes it
        refs.append(sink.add_media_bytes(b'b' * 1500, '.jpg'))
        refs.append(sink.add_media_file(str(large)))
        refs.append(sink.add_scalar_bytes(b'x' * 600, '.bin'))
        refs.append(sink.add_scalar_bytes(b'tiny', '.bin'))
        sink.flush()

        assert refs == [
            ArchiveMember(f'{prefix}tar0.tar', '0.png'),
            # repeated references to one path get members of their own (the daemon consumes each localized file)
            ArchiveMember(f'{prefix}tar0.tar', '1.png'),
            ArchiveMember(f'{prefix}tar0.tar', '2.jpg'),
            f'{prefix}3.mp4',
            ArchiveMember(f'{prefix}tar1.tar', '4.bin'),
            0,
        ]
        assert stores == [(f'pxt://org1:db1/buckets/home/{prefix}', True)]
        rel_prefix = prefix.removeprefix('uploads/')
        assert set(objects) == {f'{rel_prefix}tar0.tar', f'{rel_prefix}tar1.tar', f'{rel_prefix}3.mp4'}
        assert _tar_members(objects[f'{rel_prefix}tar0.tar']) == {
            '0.png': small.read_bytes(),
            '1.png': small.read_bytes(),
            '2.jpg': b'b' * 1500,
        }
        assert _tar_members(objects[f'{rel_prefix}tar1.tar']) == {'4.bin': b'x' * 600}
        assert objects[f'{rel_prefix}3.mp4'] == large.read_bytes()
        assert sink.binary_parts == [b'tiny']

        # the caller's files are untouched, and every archive was removed from TempStore
        assert small.exists() and large.exists()
        assert TempStore.count() == tmp_count

    def test_archive_sink_abort(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """A serialization failure before any archive fills up uploads nothing and leaves nothing in TempStore."""
        objects: dict[str, bytes] = {}
        self._install_fake_upload_store(monkeypatch, objects, [])
        monkeypatch.setattr(PxtArchivePartSink, '_MAX_ARCHIVE_MEMBER_SIZE', 2048)
        tmp_count = TempStore.count()

        sink = PxtArchivePartSink('org1', 'db1')
        # a large value staged for its own upload, a small one in the open archive, then a value that cannot be
        # serialized
        args = {'large': b'x' * 3000, 'small': b'y' * 1000, 'bad': object()}
        with pytest.raises(AssertionError, match='cannot serialize object'):
            proxy_protocol.serialize_args(args, sink)
        assert objects == {}
        assert TempStore.count() == tmp_count

    @staticmethod
    def _wait_for_temp_count(expected: int) -> None:
        """Wait for background uploads to remove their local files."""
        deadline = time.monotonic() + 10
        while TempStore.count() != expected and time.monotonic() < deadline:
            time.sleep(0.05)
        assert TempStore.count() == expected

    def test_failures_do_not_wait_for_running_uploads(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """A failure reaches the caller while an upload is still running, so it does not hold up a Ctrl+C; the
        running upload removes its own local file when it finishes."""
        started, release = threading.Event(), threading.Event()

        class BlockingStore:
            def copy_local_file(self, src_path: pathlib.Path, dest: FileDestination) -> str:
                assert dest.remote_key is not None
                if dest.remote_key.endswith('.fail'):
                    started.wait(5)
                    raise RuntimeError('upload failed')
                started.set()
                release.wait(30)
                return dest.url

        monkeypatch.setattr(ObjectOps, 'get_store', staticmethod(lambda *args, **kwargs: BlockingStore()))
        tmp_count = TempStore.count()

        # the archive sink: every member closes its archive, so an upload is running when serialization fails
        monkeypatch.setattr(PxtArchivePartSink, '_ARCHIVE_TARGET_SIZE', 1)
        # releases the upload after 5 s; if abort() waited for it, serialize_args() would return only after that
        watchdog = threading.Timer(5, release.set)
        watchdog.start()
        with pytest.raises(AssertionError, match='cannot serialize object'):
            proxy_protocol.serialize_args({'small': b'y' * 1000, 'bad': object()}, PxtArchivePartSink('org1', 'db1'))
        assert started.is_set() and not release.is_set()
        watchdog.cancel()
        release.set()
        self._wait_for_temp_count(tmp_count)

        # PxtStorePartSink: one upload fails while another is running
        started.clear()
        release.clear()
        sink = PxtStorePartSink('org1', 'db1')
        sink.add_media_bytes(b'x' * 1000, '.slow')
        sink.add_media_bytes(b'x' * 1000, '.fail')
        watchdog = threading.Timer(5, release.set)
        watchdog.start()
        with pytest.raises(RuntimeError, match='upload failed'):
            sink.flush()
        assert not release.is_set()
        watchdog.cancel()
        release.set()
        self._wait_for_temp_count(tmp_count)

    def test_sinks_clean_up_after_failed_store_setup(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """A credential fetch that fails in flush() leaves nothing in TempStore."""

        def failing_get_store(
            dest: Any, allow_obj_name: bool, col_name: Any = None, scope_credentials: bool = False
        ) -> Any:
            raise RuntimeError('credential fetch failed')

        monkeypatch.setattr(ObjectOps, 'get_store', staticmethod(failing_get_store))
        monkeypatch.setattr(PxtArchivePartSink, '_MAX_ARCHIVE_MEMBER_SIZE', 2048)
        tmp_count = TempStore.count()

        # the archive is closed but never queued for upload; flush() removes it
        archive_sink = PxtArchivePartSink('org1', 'db1')
        archive_sink.add_media_bytes(b'y' * 1000, '.bin')
        with pytest.raises(RuntimeError, match='credential fetch failed'):
            archive_sink.flush()
        assert TempStore.count() == tmp_count

        # the staged file stays queued, so abort() can remove it
        store_sink = PxtStorePartSink('org1', 'db1')
        store_sink.add_media_bytes(b'x' * 3000, '.bin')
        with pytest.raises(RuntimeError, match='credential fetch failed'):
            store_sink.flush()
        store_sink.abort()
        assert TempStore.count() == tmp_count

    def test_prefetch_archive_parts(self, hosted_identity: None, monkeypatch: pytest.MonkeyPatch) -> None:
        objects = {
            'req/tar0.tar': _tar_bytes({'0.png': b'a', '1.png': b'b'}),
            'req/tar1.tar': _tar_bytes({'2.jpg': b'c'}),
            'req/3.bin': b'd',
            'req/bad.tar': b'not a tar file',
            'req/sparse.tar': _sparse_tar_bytes('0.bin', 50 * 1024 * 1024),
        }
        stores: list[tuple[str, bool]] = []
        downloads: list[str] = []
        self._install_fake_upload_store(monkeypatch, objects, stores, downloads)
        tmp_count = TempStore.count()

        request = self._remote_file_request(
            ('uploads/req/tar0.tar', '0.png'),
            ('uploads/req/tar0.tar', '1.png'),
            ('uploads/req/tar1.tar', '2.jpg'),
            'uploads/req/3.bin',
            ('uploads/req/tar0.tar', '0.png'),
        )
        proxy_dispatch._prefetch_remote_parts(request)
        # one download per archive, however many of its members are referenced
        assert sorted(downloads) == ['req/3.bin', 'req/tar0.tar', 'req/tar1.tar']
        assert stores == [('pxt://org1:db1/buckets/home/uploads/', False)]
        expected = {
            ('uploads/req/tar0.tar', '0.png'): b'a',
            ('uploads/req/tar0.tar', '1.png'): b'b',
            ('uploads/req/tar1.tar', '2.jpg'): b'c',
            ('uploads/req/3.bin', None): b'd',
        }
        assert set(request._remote_parts) == set(expected)
        for (key, member), path_str in request._remote_parts.items():
            path = pathlib.Path(path_str)
            assert TempStore.contains_path(path)
            assert path.suffix == pathlib.PurePosixPath(member or key).suffix
            assert path.read_bytes() == expected[key, member]
            path.unlink()
        # the downloaded archives were removed after extraction
        assert TempStore.count() == tmp_count

        # an archive key outside uploads/ is rejected before any download
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r"Invalid uploaded object key: 'pixeltable/data/x\.tar'"):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request(('pixeltable/data/x.tar', '0.png')))

        # a missing archive is reported as an expired/incomplete upload
        with pxt_raises(pxt.ErrorCode.STORAGE_NOT_FOUND, match=r'uploads/req/tar9\.tar.*expired'):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request(('uploads/req/tar9.tar', '0.png')))

        # a member absent from its archive
        with pxt_raises(pxt.ErrorCode.STORAGE_NOT_FOUND, match=r"'uploads/req/tar0\.tar' is missing member '7\.png'"):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request(('uploads/req/tar0.tar', '7.png')))

        # an object that is not a tar file
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=r'bad\.tar.*not a valid tar file'):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request(('uploads/req/bad.tar', '0.png')))

        # a sparse member, which would extract to 50 MB from a 10 KB archive
        with pxt_raises(pxt.ErrorCode.INVALID_DATA_FORMAT, match=r"member '0\.bin' is not a regular, non-sparse file"):
            proxy_dispatch._prefetch_remote_parts(self._remote_file_request(('uploads/req/sparse.tar', '0.bin')))

        # the failed requests left no archive and no extracted member behind
        assert TempStore.count() == tmp_count

    def test_archive_round_trip_through_prefetch(
        self, hosted_identity: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Serialize with PxtArchivePartSink, localize on the daemon side, and decode."""
        objects: dict[str, bytes] = {}
        self._install_fake_upload_store(monkeypatch, objects, [])
        # every member closes its archive, so the request spans several archives
        monkeypatch.setattr(PxtArchivePartSink, '_ARCHIVE_TARGET_SIZE', 1)
        args = self._media_args(tmp_path)
        big_arr = np.arange(256, dtype=np.float64)
        args['rows'][0] |= {'blob': b'z' * 1024, 'big_arr': big_arr}

        sink = PxtArchivePartSink('org1', 'db1')
        wire = proxy_protocol.serialize_args(args, sink)
        parts = proxy_protocol.collect_remote_keys(wire)
        assert len(parts) == 5
        assert all(member is not None for _, member in parts)
        assert len(objects) == 5

        request = proxy_protocol.ProxyRequest(class_name='CatalogBase', method='echo_test', args=wire)
        request._binary_parts = sink.binary_parts
        proxy_dispatch._prefetch_remote_parts(request)
        row = proxy_protocol.deserialize_request(request)['rows'][0]
        assert pathlib.Path(row['img_file']).read_bytes() == (tmp_path / 'cat.png').read_bytes()
        assert request._uploaded_names[row['img_file']] == 'cat.png'
        assert isinstance(row['img'], PIL.Image.Image)
        assert row['img'].size == (4, 4)
        assert row['data'] == b'abc'
        assert np.array_equal(row['arr'], np.arange(3))
        assert row['blob'] == b'z' * 1024
        assert np.array_equal(row['big_arr'], big_arr)
        assert row['f_img'].mode == 'F'
        assert np.array_equal(np.asarray(row['f_img']), np.full((4, 4), 1.5, dtype=np.float32))
        for path_str in request._remote_parts.values():
            pathlib.Path(path_str).unlink()

    def test_exclamation_mark_in_file_names(
        self, hosted_identity: None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A file name whose suffix contains '!' reaches the daemon intact, archived or uploaded on its own."""
        objects: dict[str, bytes] = {}
        self._install_fake_upload_store(monkeypatch, objects, [])
        monkeypatch.setattr(PxtArchivePartSink, '_MAX_ARCHIVE_MEMBER_SIZE', 2048)
        large = tmp_path / 'movie.mp4!cut'
        large.write_bytes(b'L' * 3000)
        small = tmp_path / 'clip.tar!x'
        small.write_bytes(b's' * 1000)

        sink = PxtArchivePartSink('org1', 'db1')
        args = {
            'rows': [{'large': proxy_protocol.LocalFile(str(large)), 'small': proxy_protocol.LocalFile(str(small))}]
        }
        wire = proxy_protocol.serialize_args(args, sink)
        assert wire['rows'][0]['large'] == {
            '$pxt': 'file',
            'name': 'movie.mp4!cut',
            'v': f'{sink._key_prefix}0.mp4!cut',
        }
        assert wire['rows'][0]['small']['member'] == '1.tar!x'

        request = proxy_protocol.ProxyRequest(class_name='CatalogBase', method='echo_test', args=wire)
        proxy_dispatch._prefetch_remote_parts(request)
        row = proxy_protocol.deserialize_request(request)['rows'][0]
        assert pathlib.Path(row['large']).read_bytes() == large.read_bytes()
        assert pathlib.Path(row['small']).read_bytes() == small.read_bytes()
        for path_str in request._remote_parts.values():
            pathlib.Path(path_str).unlink()

    def test_protocol_mismatch_tells_a_newer_client_to_rebuild(self, monkeypatch: pytest.MonkeyPatch) -> None:
        message = self._protocol_error(proxy_protocol.PROTOCOL_VERSION + 1, 'org1', monkeypatch)
        assert 'pxt db build-image pxt://org1:db1' in message
        assert 'upgrade a lockfile pin first' in message
        assert 'pxt db restart does not change the image' in message
        assert 'pip install --upgrade pixeltable' not in message
        assert 'pxt localproxy' not in message

    def test_protocol_mismatch_tells_a_newer_client_to_restart_local_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        message = self._protocol_error(proxy_protocol.PROTOCOL_VERSION + 1, 'local', monkeypatch)
        assert 'pxt localproxy stop db1, then pxt localproxy start db1' in message
        assert 'pxt db build-image' not in message
        assert 'pip install --upgrade pixeltable' not in message

    @pytest.mark.parametrize('org', ['org1', 'local'])
    def test_protocol_mismatch_tells_an_older_client_to_upgrade(
        self, org: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        message = self._protocol_error(proxy_protocol.PROTOCOL_VERSION - 1, org, monkeypatch)
        assert message.endswith('pip install --upgrade pixeltable')
        assert 'pxt db build-image' not in message
        assert 'pxt localproxy' not in message

    @pytest.mark.parametrize('org', ['org1', 'local'])
    @pytest.mark.parametrize('table_method', [False, True])
    @pytest.mark.parametrize(
        'server_version', [proxy_protocol.PROTOCOL_VERSION - 1, proxy_protocol.PROTOCOL_VERSION + 1]
    )
    def test_client_expands_a_legacy_protocol_mismatch(
        self, org: str, table_method: bool, server_version: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client_version = proxy_protocol.PROTOCOL_VERSION
        legacy = f'Unsupported proxy protocol version: {client_version} (server expects {server_version})'
        client = (
            ProxyClient.local('http://127.0.0.1:1', db='db1')
            if org == 'local'
            else ProxyClient.remote(org, 'db1', lambda: _KEY, 'https://h', 'svc.pxt.run')
        )
        response = proxy_protocol.encode_response(
            {
                'error': {
                    'error_code': 'UNSUPPORTED_OPERATION',
                    'message': legacy,
                    'retryable': False,
                    'retry_after': 3.0,
                    'detail': 'test-only diagnostic',
                }
            }
        )
        monkeypatch.setattr(client._transport, 'post', lambda body: response)
        try:
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Unsupported proxy protocol version') as err:
                self._client_call(client, table_method)
            message = err.value.message
            assert err.value.retry_after == 3.0
            assert err.value.detail == 'test-only diagnostic'
            if server_version > client_version:
                assert message.endswith('pip install --upgrade pixeltable')
            elif org == 'local':
                assert 'pxt localproxy stop db1, then pxt localproxy start db1' in message
                assert 'pxt db build-image' not in message
            else:
                assert 'pxt db build-image pxt://org1:db1' in message
                assert 'pxt localproxy' not in message
        finally:
            client.close()

    @pytest.mark.parametrize('table_method', [False, True])
    @pytest.mark.parametrize(
        'suffix', ['. Follow the newer server recovery instructions.', '\nNew recovery instructions.']
    )
    def test_client_preserves_enriched_protocol_mismatch(
        self, table_method: bool, suffix: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        message = f'Unsupported proxy protocol version: 6 (server expects 7){suffix}'
        client = ProxyClient.local('http://127.0.0.1:1', db='db1')
        response = proxy_protocol.encode_response(
            {
                'error': {
                    'error_code': 'UNSUPPORTED_OPERATION',
                    'message': message,
                    'retryable': False,
                    'client_protocol_version': 6,
                    'server_protocol_version': 4,
                }
            }
        )
        monkeypatch.setattr(client._transport, 'post', lambda body: response)
        try:
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Unsupported proxy protocol version') as err:
                self._client_call(client, table_method)
            assert err.value.message == message
        finally:
            client.close()

    @pytest.mark.parametrize('table_method', [False, True])
    def test_client_trusts_protocol_version_fields(self, table_method: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        """The sentence says the database is newer. The fields say this client is, and they win."""
        sentence = 'Unsupported proxy protocol version: 1 (server expects 2)'
        client = ProxyClient.remote('org1', 'db1', lambda: _KEY, 'https://h', 'svc.pxt.run')
        response = proxy_protocol.encode_response(
            {
                'error': {
                    'error_code': 'UNSUPPORTED_OPERATION',
                    'message': sentence,
                    'retryable': False,
                    'client_protocol_version': proxy_protocol.PROTOCOL_VERSION,
                    'server_protocol_version': proxy_protocol.PROTOCOL_VERSION - 1,
                }
            }
        )
        monkeypatch.setattr(client._transport, 'post', lambda body: response)
        try:
            with pxt_raises(pxt.ErrorCode.UNSUPPORTED_OPERATION, match='Unsupported proxy protocol version') as err:
                self._client_call(client, table_method)
            assert 'pxt db build-image pxt://org1:db1' in err.value.message
            assert 'pip install --upgrade pixeltable' not in err.value.message
        finally:
            client.close()

    @staticmethod
    def _client_call(client: ProxyClient, table_method: bool) -> None:
        if table_method:
            key = TablePathKey((TableVersionKey(uuid.uuid4(), None),))
            client.dispatch_table_method(
                'insert', {'rows': []}, path_key=key, get_snapshot_key=lambda: key, refresh=lambda md: None
            )
        else:
            client.send_request('Catalog', 'list_dirs', {})

    def _protocol_error(self, client_version: int, org: str, monkeypatch: pytest.MonkeyPatch) -> str:
        values = {
            ('pxtcloud', 'org'): org if org != 'local' else None,
            ('pxtcloud', 'db'): 'db1',
            ('pixeltable', 'db'): 'db1',
        }
        monkeypatch.setattr(
            Config.get(), 'get_string_value', lambda key, section='pixeltable': values.get((section, key))
        )
        request = proxy_protocol.ProxyRequest(
            class_name='Catalog', method='list_dirs', args={}, protocol_version=client_version
        )
        head, _parts = proxy_protocol.decode_body(proxy_dispatch.handle(request.model_dump_json(), []))
        error = json.loads(head)['error']
        assert error['error_code'] == 'UNSUPPORTED_OPERATION'
        assert error['client_protocol_version'] == client_version
        assert error['server_protocol_version'] == proxy_protocol.PROTOCOL_VERSION
        return error['message']

    @staticmethod
    def _export_copy(
        db_root: DatabaseRoot, export_dir: pathlib.Path
    ) -> tuple[CatalogProxy, CatalogPath, TableVersionMd, table_copy._Chunk]:
        """Create a local table with two rows and export it into export_dir. Return the catalog of db_root, the path
        for the copy, and the metadata and the chunk of the export."""
        src = pxt.create_table('src', {'id': pxt.Int, 'img': pxt.Image})
        src.insert({'id': i, 'img': get_image_files()[0]} for i in range(2))
        assert isinstance(src, InsertableTable)
        exporter = table_copy._export_table(src, export_dir, is_other_db=True, with_rows=True)
        (chunk,) = exporter.chunks
        copy_path = CatalogPath.parse(db_root.make_catalog_path('copy'))
        cat = get_runtime().get_catalog(copy_path)
        assert isinstance(cat, CatalogProxy)
        return cat, copy_path, exporter.md, chunk

    @pytest.mark.db_roots('proxy', 'cloud', reason='sends import_table() requests to a daemon')
    def test_import_table_refused(
        self, db_root: DatabaseRoot, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cat, copy_path, md, chunk = self._export_copy(db_root, tmp_path)
        rows_file = chunk.rows_file

        # the request gives the rows file or a media file as a plain path instead of an uploaded file
        for chunk_args in (
            {'rows_file': rows_file, 'media': {}},
            {'rows_file': proxy_protocol.LocalFile(str(rows_file)), 'media': chunk.new_media},
        ):
            args = {
                'path': copy_path,
                'tbl_id': uuid.uuid4(),
                'md': md,
                'chunks': [chunk_args],
                'if_exists': IfExistsParam.ERROR,
            }
            with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='must be uploaded files'):
                cat.client.send_request('CatalogBase', 'import_table', args)

        # The chunk leaves out its media files. The rows then keep the local urls of the files of the source table,
        # which are outside of the media directories of the copy.
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='is not a media file of'):
            cat.import_table(copy_path, uuid.uuid4(), md, [table_copy.CopyChunk(rows_file, {})], IfExistsParam.ERROR)

        # rows with rowids that the copy has not assigned yet
        rows = pq.read_table(rows_file)
        shifted_rows_file = tmp_path / 'shifted_rows.parquet'
        pq.write_table(
            rows.set_column(rows.schema.get_field_index('rowid'), 'rowid', pa.array([100, 101])), shifted_rows_file
        )
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='is not a row of'):
            cat.import_table(
                copy_path,
                uuid.uuid4(),
                md,
                [table_copy.CopyChunk(shifted_rows_file, chunk.new_media)],
                IfExistsParam.ERROR,
            )

        # metadata of another version than the version of the database
        with monkeypatch.context() as m:
            m.setattr(
                proxy_client,
                'ProxyRequest',
                functools.partial(proxy_protocol.ProxyRequest, schema_version=MD_SCHEMA_VERSION - 1),
            )
            with pxt_raises(pxt.ErrorCode.INVALID_CONFIGURATION, match='Cannot copy a table into this database'):
                cat.import_table(
                    copy_path, uuid.uuid4(), md, [table_copy.CopyChunk(rows_file, chunk.new_media)], IfExistsParam.ERROR
                )

        # a refused request creates nothing
        assert pxt.get_table(db_root.make_catalog_path('copy'), if_not_exists='ignore') is None

    @pytest.mark.db_roots('proxy', 'cloud', reason='sends import_table() requests to a daemon')
    def test_import_table_repeated(self, db_root: DatabaseRoot, tmp_path: pathlib.Path) -> None:
        """A client repeats a request when it loses the response, even if the daemon committed the request."""
        cat, copy_path, md, chunk = self._export_copy(db_root, tmp_path)
        copy_id = uuid.uuid4()
        copy_chunk = table_copy.CopyChunk(chunk.rows_file, chunk.new_media)

        # the repeated request returns the table that the first one created, even with if_exists='error'
        for _ in range(2):
            copy, was_created = cat.import_table(copy_path, copy_id, md, [copy_chunk], IfExistsParam.ERROR)
            assert copy._id == copy_id and was_created
        assert sorted(copy.collect()['id']) == [0, 1]

    @pytest.mark.parametrize(('creation_time_offset', 'live'), [(0.0, True), (None, True), (-100.0, False)])
    def test_port_lock_creation_time(self, init_env: None, creation_time_offset: float | None, live: bool) -> None:
        """A port.lock that records an earlier creation time than the process with its pid has is stale: that daemon
        is gone and another process reused its pid. One that records none, from an older daemon, goes by the pid
        alone."""
        db = 'port_lock_test'
        proxy_daemon.create(db)
        try:
            with bystander_process() as bystander:
                info: dict[str, Any] = {'port': 1, 'pid': bystander.pid}
                if creation_time_offset is not None:
                    info['process_started_at'] = psutil.Process(bystander.pid).create_time() + creation_time_offset
                (proxy_daemon.proxy_home(db) / 'port.lock').write_text(json.dumps(info))
                assert proxy_daemon.read_port_lock(db) == (info if live else None)
        finally:
            shutil.rmtree(proxy_daemon.proxy_home(db))

    def test_stop_reused_port_lock_pid(self, init_env: None) -> None:
        """stop() removes a stale port.lock without signaling the process that now has its pid."""
        db = 'port_lock_test'
        proxy_daemon.create(db)
        lock = proxy_daemon.proxy_home(db) / 'port.lock'
        try:
            with bystander_process() as bystander:
                started_at = psutil.Process(bystander.pid).create_time()
                lock.write_text(json.dumps({'port': 1, 'pid': bystander.pid, 'process_started_at': started_at - 100}))
                proxy_daemon.stop(db)
                assert not lock.exists()
                assert bystander.poll() is None
        finally:
            shutil.rmtree(proxy_daemon.proxy_home(db))

    def test_delete_without_home(self, init_env: None) -> None:
        """delete() leaves a database alone when it has no proxy home, even in the shared postmaster."""
        env = Env.get()
        db = f'localproxy_{uuid.uuid4().hex}'
        assert not proxy_daemon.proxy_home(db).exists()
        engine = sql.create_engine(env._dbms.default_system_db_url(), isolation_level='AUTOCOMMIT')
        try:
            with engine.connect() as conn:
                conn.execute(sql.text(f'CREATE DATABASE {db}'))
            proxy_daemon.delete(db)
            assert env._store_db_exists(db)
        finally:
            with engine.connect() as conn:
                conn.execute(sql.text(f'DROP DATABASE IF EXISTS {db}'))
            engine.dispose()


@contextlib.contextmanager
def _gateway(
    answers: Iterable[httpx.Response | None], credential_cb: Callable[[], Credential] = lambda: _KEY
) -> Iterator[tuple[GatewayTransport, list[httpx.Request]]]:
    """A transport to a loopback gateway that answers each request with the next of `answers`, and the requests it
    received. None closes the connection without an answer, as when the daemon dies during the request."""
    requests: list[httpx.Request] = []
    next_answers = iter(answers)

    class Gateway(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'  # keeps the connection open after the answer

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get('Content-Length', 0)))
            requests.append(httpx.Request(self.command, self.path, headers=self.headers.items()))
            answer = next(next_answers)
            if answer is None:
                self.close_connection = True
                return
            self.send_response(answer.status_code)
            for name, value in answer.headers.items():
                if name != 'content-length':
                    self.send_header(name, value)
            self.send_header('Content-Length', str(len(answer.content)))
            self.end_headers()
            self.wfile.write(answer.content)

        def do_GET(self) -> None:
            self.do_POST()

    with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Gateway) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        origin = f'http://127.0.0.1:{server.server_port}'
        transport = GatewayTransport('org1', 'db1', credential_cb, origin, 'svc.pxt.run')
        try:
            yield transport, requests
        finally:
            transport.close()
            server.shutdown()


def _mock_gateway(answers: Iterable[httpx.Response | BaseException]) -> tuple[GatewayTransport, list[httpx.Request]]:
    """A transport whose httpx client answers each request with the next of `answers`, and the requests it received.
    An exception in `answers` is raised the way httpx raises it.

    The client is on an httpx.MockTransport because a loopback gateway cannot refuse one connection and accept the
    next, and a loopback HTTPS proxy cannot fail once and then pass a request on to a gateway with a trusted
    certificate.
    """
    requests: list[httpx.Request] = []
    next_answers = iter(answers)

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        answer = next(next_answers)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    transport = GatewayTransport('org1', 'db1', lambda: _KEY, 'https://org1-db1.svc.pxt.run', 'svc.pxt.run')
    transport._http = httpx.Client(base_url=transport._endpoint, transport=httpx.MockTransport(handle))
    return transport, requests


def _gateway_answer(
    status: int, error_code: str, message: str, retryable: bool = False, retry_after: int | None = None
) -> httpx.Response:
    """An error the gateway answers on its own, with its Retry-After header."""
    headers = {} if retry_after is None else {'Retry-After': str(retry_after)}
    detail = {'error_code': error_code, 'message': message, 'retryable': retryable}
    return httpx.Response(status, json={'detail': detail}, headers=headers)


def _connect_refused() -> httpx.ConnectError:
    return httpx.ConnectError('[Errno 61] Connection refused')


class TestGatewayRetries:
    """What the client reissues, and what it refuses to reissue."""

    @pytest.fixture(autouse=True)
    def _isolated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """GatewayTransport reads HTTPS_PROXY and NO_PROXY: a developer's settings would reroute these tests."""
        for name in ('HTTPS_PROXY', 'https_proxy', 'NO_PROXY', 'no_proxy'):
            monkeypatch.delenv(name, raising=False)

    @pytest.fixture
    def short_retry_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Cut the retry budget from 90 s to 0.5 s, so that a test that spends it does not wait 90 s. No public
        setting changes it."""
        monkeypatch.setattr(proxy_client, '_RETRY_MAX_DELAY', 0.5)

    @pytest.mark.parametrize(
        'failure',
        [
            # the connection closes without an answer
            None,
            # the daemon's own 500, which the gateway passes on without its error body
            httpx.Response(500, content=b'Internal Server Error'),
            # a load balancer's 502 when a gateway pod dies during the request
            httpx.Response(502, content=b'<html>502 Bad Gateway</html>'),
        ],
    )
    def test_a_daemon_that_dies_holding_the_request_is_not_retried(self, failure: httpx.Response | None) -> None:
        """The failure that motivated this: the daemon is OOM-killed mid-request, so reissuing it just
        kills the daemon again."""
        with (
            _gateway([failure] * 3) as (transport, requests),
            pxt_raises(
                pxt.ErrorCode.INTERNAL_ERROR, match=r'became unresponsive while handling this request: pxt://org1:db1'
            ),
        ):
            transport.post(b'body')
        assert len(requests) == 1  # no reissue

    @pytest.mark.parametrize(
        'answer',
        [
            # a load balancer's 503
            httpx.Response(503, content=b'unavailable'),
            # a load balancer's 429
            httpx.Response(429, content=b'slow down'),
        ],
    )
    def test_a_write_is_not_resent_after_a_429_or_503_without_the_gateway_error_body(
        self, answer: httpx.Response
    ) -> None:
        """Without the gateway's error body, the daemon may have applied the write."""
        with (
            _gateway([answer] * 2) as (transport, requests),
            pxt_raises(
                excs.ErrorCode.DATABASE_UNAVAILABLE,
                match=rf'\Apxt://org1:db1 is unavailable \(HTTP {answer.status_code}\)\.\Z',
            ),
        ):
            transport.post(b'body')
        assert len(requests) == 1

    @pytest.mark.parametrize(
        ('status', 'error_code', 'message'),
        [
            # nginx answers 502 or 504 after the daemon received the request too, so a write may have been applied
            (502, 'INTERNAL_ERROR', 'The service did not answer. A write may already have been applied.'),
            (504, 'INTERNAL_ERROR', 'The service did not respond in time. A write may already have been applied.'),
            # the gateway itself failed
            (500, 'INTERNAL_ERROR', 'The gateway could not process this request.'),
            # only the owner starts a database stopped by pxt db stop or by the usage limit
            (503, 'INVALID_STATE', 'This database is stopped. Start it with `pxt db start`.'),
            (
                503,
                'INVALID_STATE',
                'This database is stopped: its organization passed the monthly usage its plan includes.',
            ),
            (404, 'SERVICE_NOT_FOUND', 'No service matches this host and path.'),
        ],
    )
    def test_a_gateway_error_is_raised_at_once(self, status: int, error_code: str, message: str) -> None:
        """An error that the gateway marks as not retryable is raised with the gateway's code and message."""
        answers = [_gateway_answer(status, error_code, message)] * 2
        with (
            _gateway(answers) as (transport, requests),
            pxt_raises(excs.ErrorCode[error_code], match=re.escape(f'pxt://org1:db1: {message}')),
        ):
            transport.post(b'body')
        assert len(requests) == 1

    @pytest.mark.parametrize(
        'failure',
        [
            _connect_refused(),
            # the HTTPS proxy could not connect to the gateway
            httpx.ProxyError('502 Bad Gateway'),
        ],
    )
    def test_a_request_that_never_landed_is_retried(self, failure: BaseException) -> None:
        """A connection that fails leaves the daemon with nothing to act on, so the request can go again."""
        transport, requests = _mock_gateway([failure, httpx.Response(200, content=b'second')])
        assert transport.post(b'body') == b'second'
        assert len(requests) == 2

    @pytest.mark.parametrize(
        'answer',
        [
            # the gateway could not ask WorkOS
            _gateway_answer(503, 'PROVIDER_ERROR', 'API key validation is temporarily unavailable.', True, 1),
            # the gateway's per-key limit
            _gateway_answer(429, 'RATE_LIMITED', 'Too many requests with this API key.', True, 1),
            # a request to a database that was stopped for being idle starts it (the gateway's Retry-After is 30)
            _gateway_answer(503, 'DATABASE_UNAVAILABLE', 'This database is starting.', True, 1),
        ],
    )
    def test_an_answer_that_says_to_retry_is_retried(self, answer: httpx.Response) -> None:
        with _gateway([answer, answer, httpx.Response(200, content=b'third')]) as (transport, requests):
            assert transport.post(b'body') == b'third'
        assert len(requests) == 3

    @pytest.mark.parametrize(
        ('retry_after', 'shortest', 'longest'),
        [
            # a Retry-After of 0 would otherwise resend at once for the whole budget: the shortest exponential backoff
            # is 0.5 s, plus up to 1 s of jitter
            (0, 0.5, 1.5),
            # a Retry-After longer than the budget waits only as long as the budget
            (3600, proxy_client._RETRY_MAX_DELAY, proxy_client._RETRY_MAX_DELAY),
        ],
    )
    def test_the_wait_for_a_retry_after_is_bounded(
        self, retry_after: int, shortest: float, longest: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Records each wait instead of sleeping through it. The budget counts from the start of the first try: a budget
        short enough to sleep through in a test can run out during a slow first try, before any retry."""
        waits: list[float] = []
        wait = proxy_client._wait

        def record_wait(retry_state: RetryCallState) -> float:
            waits.append(wait(retry_state))
            return 0.0

        monkeypatch.setattr(proxy_client, '_wait', record_wait)
        answers = [
            _gateway_answer(429, 'RATE_LIMITED', 'Too many requests with this API key.', True, retry_after),
            httpx.Response(200),
        ]
        with _gateway(answers) as (transport, requests):
            transport.post(b'body')
        assert len(requests) == 2
        [waited] = waits
        assert shortest <= waited <= longest

    def test_a_starting_database_is_waited_for(self, short_retry_budget: None) -> None:
        """A database takes about 2 minutes to start, which is longer than the budget for other retries. A failed
        connection in between does not shorten the wait."""
        starting = _gateway_answer(503, 'DATABASE_UNAVAILABLE', 'This database is starting.', True, 1)
        transport, requests = _mock_gateway(
            [starting, _connect_refused(), starting, httpx.Response(200, content=b'up')]
        )
        assert transport.post(b'body') == b'up'
        assert len(requests) == 4

    @pytest.mark.parametrize(
        ('method', 'answer', 'error_code', 'message'),
        [
            (
                'POST',
                _gateway_answer(429, 'RATE_LIMITED', 'Too many requests with this API key.', True, 1),
                excs.ErrorCode.RATE_LIMITED,
                r'\Apxt://org1:db1: Too many requests with this API key\.\Z',
            ),
            # a load balancer's 503 with a Retry-After does not get the longer wait of a database that is starting.
            # Only a GET goes again after it.
            (
                'GET',
                httpx.Response(503, headers={'Retry-After': '1'}, content=b'unavailable'),
                excs.ErrorCode.DATABASE_UNAVAILABLE,
                r'\Apxt://org1:db1 is unavailable \(HTTP 503\)\.\Z',
            ),
        ],
    )
    def test_a_retryable_answer_past_the_budget_is_raised(
        self,
        method: str,
        answer: httpx.Response,
        error_code: excs.ErrorCode,
        message: str,
        monkeypatch: pytest.MonkeyPatch,
        init_env: None,
    ) -> None:
        """The gateway answered, so the error is its own, without advice about the network."""
        tries = 0

        def credential() -> Credential:
            # the budget counts from the start of the first try, which can take longer than 0.5 s on a busy machine, so
            # it drops from 90 s to 0.5 s only at the start of the second try
            nonlocal tries
            tries += 1
            if tries == 2:
                monkeypatch.setattr(proxy_client, '_RETRY_MAX_DELAY', 0.5)
            return _KEY

        # a longer budget gets to the third answer, which succeeds
        answers = [answer, answer, httpx.Response(200, content=b'third')]
        with _gateway(answers, credential) as (transport, requests), pxt_raises(error_code, match=message):
            if method == 'GET':
                transport.fetch(transport.media_url('a/b.jpg'))
            else:
                transport.post(b'body')
        assert len(requests) == 2

    @pytest.mark.parametrize(
        ('environ', 'address'),
        [
            ({}, ('org1-db1.svc.pxt.run', 443)),
            ({'HTTPS_PROXY': 'http://127.0.0.1:3128'}, ('127.0.0.1', 3128)),
            ({'HTTPS_PROXY': 'https://127.0.0.1:3128'}, ('127.0.0.1', 3128)),
            # a proxy without a scheme is an http:// one
            ({'HTTPS_PROXY': '127.0.0.1:3128'}, ('127.0.0.1', 3128)),
            # httpx needs the socksio package for a socks5:// proxy, so the connection is direct
            ({'HTTPS_PROXY': 'socks5://127.0.0.1:1080'}, ('org1-db1.svc.pxt.run', 443)),
            # NO_PROXY exempts the host by one of its domains, by its name, or by its name and port
            (
                {'HTTPS_PROXY': 'http://127.0.0.1:3128', 'NO_PROXY': 'localhost,.svc.pxt.run'},
                ('org1-db1.svc.pxt.run', 443),
            ),
            (
                {'HTTPS_PROXY': 'http://127.0.0.1:3128', 'NO_PROXY': 'org1-db1.svc.pxt.run'},
                ('org1-db1.svc.pxt.run', 443),
            ),
            (
                {'HTTPS_PROXY': 'http://127.0.0.1:3128', 'NO_PROXY': 'org1-db1.svc.pxt.run:443'},
                ('org1-db1.svc.pxt.run', 443),
            ),
            # an entry for another port leaves the gateway to the proxy
            ({'HTTPS_PROXY': 'http://127.0.0.1:3128', 'NO_PROXY': 'org1-db1.svc.pxt.run:8443'}, ('127.0.0.1', 3128)),
        ],
    )
    def test_a_socket_the_os_denies_is_not_retried(
        self, environ: dict[str, str], address: tuple[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A firewall or sandbox that denies the socket denies it again, so the error comes at once. The address it
        denies is the proxy's, or the gateway's for a direct connection."""
        addresses: list[tuple[str, int]] = []

        def deny(target: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
            addresses.append(target)
            raise PermissionError(1, 'Operation not permitted')

        monkeypatch.setattr(socket, 'create_connection', deny)
        for name, value in environ.items():
            monkeypatch.setenv(name, value)
        transport = GatewayTransport('org1', 'db1', lambda: _KEY, 'https://org1-db1.svc.pxt.run', 'svc.pxt.run')
        with pxt_raises(
            excs.ErrorCode.DATABASE_UNAVAILABLE,
            match=r'\ACannot reach pxt://org1:db1: the OS denied the connection \(\[Errno 1\] Operation not '
            r'permitted\)\.\n',
        ):
            transport.post(b'body')
        assert addresses == [address]

    @pytest.mark.parametrize(
        'proxy_url',
        [
            'http://agent:secret@127.0.0.1:99999',
            # a fullwidth colon fails urlsplit()'s NFKC check, whose own error repeats the netloc
            'http://agent:secret@proxy.invalid\uff1a3128',
        ],
    )
    def test_an_invalid_proxy_url_is_a_configuration_error(
        self, proxy_url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The error leaves out the URL, which can contain the proxy password."""
        monkeypatch.setenv('HTTPS_PROXY', proxy_url)
        with pxt_raises(excs.ErrorCode.INVALID_CONFIGURATION, match=r'\AHTTPS_PROXY is not a valid URL\.\Z') as info:
            GatewayTransport('org1', 'db1', lambda: _KEY, 'https://org1-db1.svc.pxt.run', 'svc.pxt.run')
        assert 'secret' not in str(info.value)
        assert info.value.__cause__ is None and info.value.__suppress_context__

    @pytest.mark.parametrize('through_proxy', [False, True])
    def test_connections_send_keepalive_probes(self, through_proxy: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        """The daemon sends nothing until a request is done, so probes keep a NAT or firewall from dropping the
        connection during a long request."""
        sockets: list[socket.socket] = []
        create_connection = socket.create_connection

        def record(*args: Any, **kwargs: Any) -> socket.socket:
            sock = create_connection(*args, **kwargs)
            sockets.append(sock)
            return sock

        # read as each request arrives, since the client closes its socket once the proxy refuses the tunnel
        so_keepalive: list[int] = []

        class Server(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'  # keeps the connection open after the answer

            def record_so_keepalive(self) -> None:
                [sock] = sockets
                so_keepalive.append(sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE))

            def do_POST(self) -> None:
                # the daemon, on a direct connection
                self.rfile.read(int(self.headers['Content-Length']))
                self.record_so_keepalive()
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'ok')

            def do_CONNECT(self) -> None:
                # the HTTPS proxy, refusing the tunnel
                self.record_so_keepalive()
                self.send_response(403)
                self.send_header('Content-Length', '0')
                self.end_headers()

        monkeypatch.setattr(socket, 'create_connection', record)
        with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Server) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            server_url = f'http://127.0.0.1:{server.server_port}'
            if through_proxy:
                monkeypatch.setenv('HTTPS_PROXY', server_url)
                transport = GatewayTransport('org1', 'db1', lambda: _KEY, 'https://org1-db1.svc.pxt.run', 'svc.pxt.run')
                with pxt_raises(excs.ErrorCode.DATABASE_UNAVAILABLE, match='the HTTPS proxy refused the connection'):
                    transport.post(b'body')
            else:
                transport = GatewayTransport('org1', 'db1', lambda: _KEY, server_url, 'svc.pxt.run')
                assert transport.post(b'body') == b'ok'
            [request_so_keepalive] = so_keepalive
            assert request_so_keepalive != 0
            transport.close()
            server.shutdown()

    def test_concurrent_requests_do_not_wait_for_a_free_connection(self) -> None:
        """A long request holds its connection, so other requests open connections of their own."""
        # one more than the idle connections the transport keeps
        concurrent_requests = 17
        # the daemon answers once every request is in progress at the same time
        all_in_progress = threading.Barrier(concurrent_requests, timeout=10)

        class Daemon(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers['Content-Length']))
                all_in_progress.wait()
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'ok')

        class Server(http.server.ThreadingHTTPServer):
            # a listen backlog with room for every request at once. Past socketserver's 5, Linux drops a SYN, which the
            # client resends a second later, or answers with a SYN cookie, which can end in a reset before the daemon
            # accepts the connection; the client does not resend a reset POST.
            request_queue_size = concurrent_requests

        with Server(('127.0.0.1', 0), Daemon) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            transport = GatewayTransport(
                'org1', 'db1', lambda: _KEY, f'http://127.0.0.1:{server.server_port}', 'svc.pxt.run'
            )
            with concurrent.futures.ThreadPoolExecutor(concurrent_requests) as pool:
                answers = list(pool.map(lambda _: transport.post(b'body'), range(concurrent_requests)))
            transport.close()
            server.shutdown()
        assert answers == [b'ok'] * concurrent_requests

    def test_a_collected_transport_closes_its_connections(self) -> None:
        """A transport dropped without close() closes its pooled connections when it is collected. A socket that is
        collected without being closed warns."""

        class Daemon(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'  # keeps the connection open after the answer

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Length', '2')
                self.end_headers()
                self.wfile.write(b'ok')

        with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Daemon) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            origin = f'http://127.0.0.1:{server.server_port}'
            transport = GatewayTransport('org1', 'db1', lambda: _KEY, origin, 'svc.pxt.run')
            assert transport.post(b'body') == b'ok'
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ResourceWarning)
                del transport
                gc.collect()
            server.shutdown()
        assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []

    @pytest.mark.parametrize(
        ('https_proxy', 'failure', 'advice'),
        [
            (
                None,
                _connect_refused(),
                r'If this network limits outbound HTTPS, allow org1-db1\.svc\.pxt\.run \(or \*\.svc\.pxt\.run for '
                r'every database\) on port 443, or set HTTPS_PROXY to the proxy it uses\.',
            ),
            (
                'http://127.0.0.1:3128',
                httpx.ProxyError('502 Bad Gateway'),
                r'Check that the proxy in HTTPS_PROXY \(127\.0\.0\.1\) answers\. If the HTTPS proxy limits outbound '
                r'traffic, allow org1-db1\.svc\.pxt\.run \(or \*\.svc\.pxt\.run for '
                r'every database\) on port 443 in the proxy\.',
            ),
        ],
    )
    def test_every_try_failing_to_connect_names_the_host(
        self,
        https_proxy: str | None,
        failure: BaseException,
        advice: str,
        short_retry_budget: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A network that blocks the gateway refuses or drops every try: after the budget, an error that says
        what to allow, rather than a bare transport error."""
        if https_proxy is not None:
            monkeypatch.setenv('HTTPS_PROXY', https_proxy)
        transport, requests = _mock_gateway([failure] * 50)
        with pxt_raises(excs.ErrorCode.DATABASE_UNAVAILABLE, match=rf'\ACannot reach pxt://org1:db1: .*\.\n{advice}\Z'):
            transport.post(b'body')
        assert len(requests) > 1

    @pytest.mark.parametrize(
        ('https_proxy', 'answer', 'error'),
        [
            (
                'http://127.0.0.1:3128',
                '403 Forbidden',
                r'refused the connection \(403 Forbidden\)\.\n'
                r'Allow org1-db1\.svc\.pxt\.run \(or \*\.svc\.pxt\.run for every database\) on port 443 in the '
                r'proxy, or exempt it with NO_PROXY\.',
            ),
            (
                'http://127.0.0.1:3128',
                '407 Proxy Authentication Required',
                r'requires authentication \(407 Proxy Authentication Required\)\.\n'
                r'Put the proxy credentials in HTTPS_PROXY, as http://user:password@127\.0\.0\.1:3128\.',
            ),
            (
                'http://agent:wrong@127.0.0.1:3128',
                '407 Proxy Authentication Required',
                r'requires authentication .*\nCheck the proxy credentials in HTTPS_PROXY\.\Z',
            ),
        ],
    )
    def test_a_proxy_that_refuses_is_not_retried(
        self, https_proxy: str, answer: str, error: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The error says what to change in the proxy or in HTTPS_PROXY."""
        monkeypatch.setenv('HTTPS_PROXY', https_proxy)
        transport, requests = _mock_gateway([httpx.ProxyError(answer)] * 2)
        with pxt_raises(excs.ErrorCode.DATABASE_UNAVAILABLE, match=error):
            transport.post(b'body')
        assert len(requests) == 1

    @pytest.mark.parametrize(
        ('userinfo', 'statuses', 'proxy_authorization', 'error'),
        [
            # a 502 means the proxy could not reach the gateway, and a retry can succeed. A 403 is a refusal.
            ('', [502, 403], None, r'the HTTPS proxy refused the connection \(403 Forbidden\)\.\n'),
            # 'YWdlbnQ6cEBzcw==' is agent:p@ss in base64
            (
                'agent:p%40ss@',
                [407],
                'Basic YWdlbnQ6cEBzcw==',
                r'requires authentication \(407 Proxy Authentication Required\)\.\nCheck the proxy credentials',
            ),
        ],
    )
    def test_a_proxy_answer_over_a_real_socket(
        self,
        userinfo: str,
        statuses: list[int],
        proxy_authorization: str | None,
        error: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """httpx reports the proxy's answer to CONNECT in its own words, which decide the retry and the advice."""
        connects: list[tuple[str, str | None]] = []
        answers = iter(statuses)

        class Proxy(http.server.BaseHTTPRequestHandler):
            def do_CONNECT(self) -> None:
                connects.append((self.path, self.headers.get('Proxy-Authorization')))
                self.send_response(next(answers))
                self.send_header('Content-Length', '0')
                self.end_headers()

        with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Proxy) as proxy:
            threading.Thread(target=proxy.serve_forever, daemon=True).start()
            monkeypatch.setenv('HTTPS_PROXY', f'http://{userinfo}127.0.0.1:{proxy.server_port}')
            transport = GatewayTransport('org1', 'db1', lambda: _KEY, 'https://org1-db1.svc.pxt.run', 'svc.pxt.run')
            with pxt_raises(excs.ErrorCode.DATABASE_UNAVAILABLE, match=error):
                transport.post(b'body')
            proxy.shutdown()
        assert connects == [('org1-db1.svc.pxt.run:443', proxy_authorization)] * len(statuses)

    def test_a_refused_credential_opens_no_connection(self) -> None:
        """Renewing a session is a round trip of its own, so the credential is resolved before connecting."""

        def refuse() -> Credential:
            raise excs.AuthorizationError(excs.ErrorCode.MISSING_CREDENTIALS, 'no credential in this test')

        with (
            _gateway([httpx.Response(200, content=b'ok')], refuse) as (transport, requests),
            pxt_raises(excs.ErrorCode.MISSING_CREDENTIALS, match='no credential in this test'),
        ):
            transport.post(b'body')
        assert requests == []

    def test_each_request_sends_the_current_credential(self) -> None:
        """A session renewed between two requests reaches the second: the credential is resolved per request."""
        credentials = iter([Credential('session', token, 'a test') for token in ('first-token', 'renewed-token')])
        answers = [httpx.Response(200, content=b'ok')] * 2
        with _gateway(answers, lambda: next(credentials)) as (transport, requests):
            assert transport.post(b'one') == b'ok'
            assert transport.post(b'two') == b'ok'
        assert [r.headers['Authorization'] for r in requests] == ['Bearer first-token', 'Bearer renewed-token']
        assert [r.headers['Content-Length'] for r in requests] == ['3', '3']

    def test_a_rejected_key_names_its_source_and_is_not_retried(self) -> None:
        answer = _gateway_answer(401, 'MISSING_CREDENTIALS', 'Missing or invalid API key.')
        with (
            _gateway([answer] * 2) as (transport, requests),
            pxt_raises(
                excs.ErrorCode.PROVIDER_AUTH_ERROR,
                match=r'The API key from the PIXELTABLE_API_KEY environment variable was rejected: Missing or invalid '
                r'API key\. Replace it ',
            ),
        ):
            transport.post(b'body')
        assert len(requests) == 1
        assert requests[0].headers['X-api-key'] == 'key'

    def test_a_key_without_access_to_the_database_is_refused(self) -> None:
        answer = _gateway_answer(403, 'INSUFFICIENT_PRIVILEGES', 'This API key is not permitted to call this service.')
        with (
            _gateway([answer] * 2) as (transport, requests),
            pxt_raises(
                excs.ErrorCode.INSUFFICIENT_PRIVILEGES,
                match='is valid but is not permitted to connect to pxt://org1:db1',
            ),
        ):
            transport.post(b'body')
        assert len(requests) == 1

    @pytest.mark.parametrize(
        'answer',
        [
            # the daemon's answer for a missing media file
            httpx.Response(404, json={'detail': 'not found'}),
            # JSON that is not an object
            httpx.Response(404, json=['nope']),
            # a firewall's own page, which says nothing about the credential
            httpx.Response(403, content=b'<html>Access denied</html>'),
            httpx.Response(409, content=b'conflict'),
            # httpx does not follow redirects
            httpx.Response(302, headers={'Location': 'https://elsewhere/'}),
            # an error code from a newer gateway, which this client cannot rebuild
            _gateway_answer(400, 'A_NEWER_CODE', 'A refusal this client does not know.'),
        ],
    )
    def test_an_unexpected_answer_is_not_retried(self, answer: httpx.Response) -> None:
        """Only the gateway's own refusals read as a refused credential."""
        with (
            _gateway([answer] * 2) as (transport, requests),
            pxt_raises(
                excs.ErrorCode.PROVIDER_UNEXPECTED_RESPONSE,
                match=re.escape(f'A request to pxt://org1:db1 got an unexpected answer (HTTP {answer.status_code}).'),
            ),
        ):
            transport.post(b'body')
        assert len(requests) == 1

    def test_a_certificate_that_does_not_verify_is_not_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A proxy or firewall that inspects TLS presents the same certificate on every try."""
        handshakes: list[socket.socket] = []

        def refuse_certificate(context: ssl.SSLContext, sock: socket.socket, *args: Any, **kwargs: Any) -> None:
            handshakes.append(sock)
            raise ssl.SSLCertVerificationError(
                1, '[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate in chain'
            )

        monkeypatch.setattr(ssl.SSLContext, 'wrap_socket', refuse_certificate)
        with socket.create_server(('127.0.0.1', 0)) as inspecting_proxy:
            origin = f'https://127.0.0.1:{inspecting_proxy.getsockname()[1]}'
            transport = GatewayTransport('org1', 'db1', lambda: _KEY, origin, 'svc.pxt.run')
            with pxt_raises(
                excs.ErrorCode.DATABASE_UNAVAILABLE,
                match=r'Cannot reach pxt://org1:db1: the TLS certificate did not verify .*\n'
                r'A proxy or firewall on this network may inspect TLS: have it pass .* through uninspected, or set '
                r'SSL_CERT_FILE to a file with its CA certificate\.',
            ):
                transport.post(b'body')
        assert len(handshakes) == 1

    def test_daemon_media_is_fetched_with_the_credential(self, init_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        """The gateway checks every request, so a media download goes through the transport, not fetch_url().
        A URL anywhere else still goes to fetch_url()."""
        monkeypatch.setattr(proxy_client, 'fetch_url', lambda url: pathlib.Path(f'/fetched{url}'))
        with _gateway([httpx.Response(200, content=b'jpeg bytes')]) as (transport, requests):
            fetched = transport.fetch(transport.media_url('a/b.jpg'))
            assert fetched.suffix == '.jpg'
            assert fetched.read_bytes() == b'jpeg bytes'
            [request] = requests
            assert (request.method, request.url.path, request.headers['X-api-key']) == (
                'GET',
                '/db/media/a/b.jpg',
                'key',
            )
            assert transport.fetch('https://elsewhere/x.jpg') == pathlib.Path('/fetchedhttps://elsewhere/x.jpg')

    @pytest.mark.parametrize(
        'failure',
        [
            # the connection closes without an answer
            None,
            # a load balancer's 502 when a gateway pod dies during the request
            httpx.Response(502, content=b'<html>502 Bad Gateway</html>'),
            # the gateway's 502 when the daemon dies during the request
            _gateway_answer(
                502, 'INTERNAL_ERROR', 'The service or database did not answer. A write may already have been applied.'
            ),
        ],
    )
    def test_a_media_download_that_fails_midway_is_retried(
        self, failure: httpx.Response | None, init_env: None
    ) -> None:
        """A GET changes nothing, so it can go again after the daemon received it."""
        with _gateway([failure, httpx.Response(200, content=b'jpeg bytes')]) as (transport, requests):
            assert transport.fetch(transport.media_url('a/b.jpg')).read_bytes() == b'jpeg bytes'
        assert len(requests) == 2


class _SigningPlane:
    """The control plane's signing operations: get_presigned_urls answers batch_status (400 is a control plane from
    before it), and get_presigned_url signs one key. Either names the bucket, which must be 'home'. Any other
    operation, such as a request for bucket credentials, fails the test."""

    def __init__(self) -> None:
        self.batch_status = 200
        self.batch_body: Callable[[dict[str, Any]], str] = json.dumps  # writes the body of a 200 to get_presigned_urls
        self.requests: list[dict[str, Any]] = []

    @staticmethod
    def signed(db: str, key: str) -> str:
        return f'https://r2.example.com/{db}/{key}?X-Amz-Signature=sig'

    def post(self, url: str, data: str, headers: dict[str, str], timeout: float) -> requests.Response:
        request = json.loads(data)
        self.requests.append(request)
        op, db = request['operation_type'], request['db']
        assert op not in ('get_presigned_urls', 'get_presigned_url') or request['bucket_name'] == 'home', request
        response = requests.Response()
        response.encoding = 'utf-8'
        response.status_code = 200
        if op == 'get_presigned_urls' and self.batch_status == 200:
            body = {'urls': {key: self.signed(db, key) for key in request['keys']}, 'expires_in': request['expires_in']}
            response._content = self.batch_body(body).encode()
            return response
        elif op == 'get_presigned_urls':
            response.status_code = self.batch_status
            # the control plane's error body: '<status phrase> : <reason>'
            response._content = f'{http.HTTPStatus(self.batch_status).phrase} : refused in this test'.encode()
            return response
        elif op == 'get_presigned_url':
            key = request['key']
            body = {'url': self.signed(db, key), 'key': key, 'expiration': request['expiration']}
        else:
            raise AssertionError(f'unexpected control-plane request: {op}')
        response._content = json.dumps(body).encode()
        return response

    def operations(self) -> list[str]:
        return [request['operation_type'] for request in self.requests]


class _SignedObjects:
    """A store that serves each signed URL its path as content, or answers status; records the URLs opened."""

    def __init__(self) -> None:
        self.status = 200
        self.expired = 0  # opens refused with 403 before status applies, as R2 refuses an expired URL
        self.opened: list[str] = []
        self._lock = threading.Lock()

    def urlopen(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        url = request.full_url
        with self._lock:
            self.opened.append(url)
            expired = self.expired > 0
            self.expired -= int(expired)
        if expired or self.status != 200:
            raise urllib.error.HTTPError(url, 403 if expired else self.status, 'Forbidden', None, None)
        parsed = urllib.parse.urlsplit(url)
        assert parsed.query == 'X-Amz-Signature=sig', url  # the signature reached the store
        return io.BytesIO(parsed.path.encode())


def _assert_no_signed_url(e: BaseException) -> None:
    """Neither e nor any exception a traceback prints with it holds a signed URL in its message, args or attributes."""
    exc: BaseException | None = e
    while exc is not None:
        for text in (str(exc), repr(exc.args), repr(vars(exc))):
            assert 'X-Amz-Signature' not in text, f'{type(exc).__name__} holds a signed URL: {text}'
        # a traceback prints the cause, or else the context unless it is suppressed
        exc = exc.__cause__ if exc.__cause__ is not None or exc.__suppress_context__ else exc.__context__


class TestHostedMediaReads:
    """A client reads home-bucket media through URLs the control plane signs, never with bucket credentials."""

    @pytest.fixture
    def signing(
        self, init_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[tuple[_SigningPlane, _SignedObjects]]:
        plane, objects = _SigningPlane(), _SignedObjects()
        monkeypatch.setattr(cloud_utils, 'resolve', lambda purpose: _KEY)
        monkeypatch.setattr(cloud_utils, 'SESSION', plane)
        monkeypatch.setattr(urllib.request, 'urlopen', objects.urlopen)
        yield plane, objects
        FileCache.get().clear(proxy_client._PROXY_MEDIA_TBL_ID)

    @staticmethod
    def _client(monkeypatch: pytest.MonkeyPatch) -> tuple[ProxyClient, list[str], list[str]]:
        """A client on the gateway, with the paths it GETs from the daemon and the URLs it passes to fetch_url()."""
        transport = GatewayTransport('org1', 'db1', lambda: _KEY, 'https://h', 'svc.pxt.run')
        daemon_gets: list[str] = []
        fetched: list[str] = []

        def daemon_request(method: str, path: str, body: bytes | None = None) -> bytes:
            daemon_gets.append(path)
            return b'daemon'

        def fetch_url(url: str) -> pathlib.Path:
            fetched.append(url)
            path = TempStore.create_path(extension='.png')
            path.write_bytes(b'remote')
            return path

        monkeypatch.setattr(transport, '_request', daemon_request)
        monkeypatch.setattr(proxy_client, 'fetch_url', fetch_url)
        return ProxyClient(transport, CatalogPath(org='org1', db='db1')), daemon_gets, fetched

    def test_signed_in_batches(
        self, signing: tuple[_SigningPlane, _SignedObjects], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """250 home-bucket URLs, in both spellings, take three signing calls of at most 100 keys, and no request for
        bucket credentials."""
        plane, objects = signing
        client, daemon_gets, fetched = self._client(monkeypatch)
        db = f'db_{uuid.uuid4().hex}'
        keys = [f'media/{i:03d}.jpg' for i in range(250)]
        urls = [
            f'pxtfs://org1:{db}/home/{key}' if i % 2 == 0 else f'pxt://org1:{db}/buckets/home/{key}'
            for i, key in enumerate(keys)
        ]

        local = client.fetch_media(urls)

        assert plane.operations() == ['get_presigned_urls'] * 3
        assert [request['keys'] for request in plane.requests] == [keys[:100], keys[100:200], keys[200:]]
        assert {(r['org'], r['db'], r['bucket_name'], r['expires_in']) for r in plane.requests} == {
            ('org1', db, 'home', proxy_client._SIGNED_URL_TTL_S)
        }
        assert sorted(objects.opened) == sorted(plane.signed(db, key) for key in keys)
        for url, key in zip(urls, keys):
            assert local[url].endswith('.jpg')
            assert pathlib.Path(local[url]).read_bytes() == f'/{db}/{key}'.encode()
        assert daemon_gets == [] and fetched == []
        # no store was built for the bucket, so nothing holds its credentials
        assert not any(db in key for key in Env.get().object_store_clients(StorageTarget.PIXELTABLE_STORE).clients)

        # the cache keeps the URLs as stored: reading them again signs and downloads nothing
        assert client.fetch_media(urls) == local
        assert len(plane.requests) == 3
        assert len(objects.opened) == 250

    def test_mixed_media(self, signing: tuple[_SigningPlane, _SignedObjects], monkeypatch: pytest.MonkeyPatch) -> None:
        """Daemon media still comes through the gateway, with the credential, and other remote media through
        fetch_url(). Both spellings of an address share a key, and the keys of each database are signed in a call of
        their own."""
        plane, _ = signing
        client, daemon_gets, fetched = self._client(monkeypatch)
        db1, db2 = f'db_{uuid.uuid4().hex}', f'db_{uuid.uuid4().hex}'
        daemon_url = 'https://h/db/media/a/b.png'
        remote_url = 'https://example.com/c.png'
        pxtfs_url = f'pxtfs://org1:{db1}/home/k/1.png'
        pxt_url = f'pxt://org1:{db1}/buckets/home/k/1.png'
        other_db_url = f'pxtfs://org1:{db2}/home/k/2.png'

        local = client.fetch_media([daemon_url, remote_url, pxtfs_url, pxt_url, other_db_url])

        assert daemon_gets == ['/media/a/b.png']
        assert fetched == [remote_url]
        assert sorted((request['db'], request['keys']) for request in plane.requests) == sorted(
            [(db1, ['k/1.png']), (db2, ['k/2.png'])]
        )
        assert pathlib.Path(local[daemon_url]).read_bytes() == b'daemon'
        assert pathlib.Path(local[remote_url]).read_bytes() == b'remote'
        assert pathlib.Path(local[pxtfs_url]).read_bytes() == f'/{db1}/k/1.png'.encode()
        assert pathlib.Path(local[pxt_url]).read_bytes() == f'/{db1}/k/1.png'.encode()
        assert pathlib.Path(local[other_db_url]).read_bytes() == f'/{db2}/k/2.png'.encode()

    def test_batches_count_keys_not_spellings(
        self, signing: tuple[_SigningPlane, _SignedObjects], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """150 keys, each stored in both spellings, take two signing calls of 100 and 50 keys."""
        plane, objects = signing
        client, _, _ = self._client(monkeypatch)
        db = f'db_{uuid.uuid4().hex}'
        keys = [f'media/{i:03d}.jpg' for i in range(150)]
        urls = [url for key in keys for url in (f'pxtfs://org1:{db}/home/{key}', f'pxt://org1:{db}/buckets/home/{key}')]

        local = client.fetch_media(urls)

        assert [request['keys'] for request in plane.requests] == [keys[:100], keys[100:]]
        assert len(objects.opened) == 300
        for i, url in enumerate(urls):
            assert pathlib.Path(local[url]).read_bytes() == f'/{db}/{keys[i // 2]}'.encode()

    def test_signed_per_file_by_an_older_control_plane(
        self, signing: tuple[_SigningPlane, _SignedObjects], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A control plane from before get_presigned_urls answers it 400: each key of that batch is then signed with
        get_presigned_url."""
        plane, objects = signing
        plane.batch_status = 400
        client, _, _ = self._client(monkeypatch)
        db = f'db_{uuid.uuid4().hex}'
        keys = [f'k/{i:03d}.jpg' for i in range(150)]

        local = client.fetch_media([f'pxtfs://org1:{db}/home/{key}' for key in keys])

        assert plane.operations() == (
            ['get_presigned_urls'] + ['get_presigned_url'] * 100 + ['get_presigned_urls'] + ['get_presigned_url'] * 50
        )
        per_file = [request for request in plane.requests if request['operation_type'] == 'get_presigned_url']
        assert [request['key'] for request in per_file] == keys
        assert all(
            (request['method'], request['expiration']) == ('get', proxy_client._SIGNED_URL_TTL_S)
            for request in per_file
        )
        assert len(objects.opened) == 150
        assert len(local) == 150

    @pytest.mark.parametrize(
        ('status', 'code'),
        [
            (403, excs.ErrorCode.INSUFFICIENT_PRIVILEGES),
            (404, excs.ErrorCode.PROVIDER_BAD_REQUEST),
            (503, excs.ErrorCode.PROVIDER_ERROR),
        ],
    )
    def test_other_signing_errors_are_raised(
        self,
        signing: tuple[_SigningPlane, _SignedObjects],
        monkeypatch: pytest.MonkeyPatch,
        status: int,
        code: excs.ErrorCode,
    ) -> None:
        """Any other refusal or failure to sign is raised: no key is signed per file and nothing is downloaded."""
        plane, objects = signing
        plane.batch_status = status
        client, _, _ = self._client(monkeypatch)

        with pxt_raises(code):
            client.fetch_media([f'pxtfs://org1:db_{uuid.uuid4().hex}/home/k/1.jpg'])
        assert plane.operations() == ['get_presigned_urls']
        assert objects.opened == []

    @pytest.mark.parametrize(
        'batch_body',
        [
            pytest.param(lambda body: json.dumps({'urls': body['urls']}), id='no-expires_in'),
            pytest.param(lambda body: json.dumps(body)[:-1], id='not-json'),
        ],
    )
    def test_a_malformed_signing_answer_quotes_no_url(
        self,
        signing: tuple[_SigningPlane, _SignedObjects],
        monkeypatch: pytest.MonkeyPatch,
        batch_body: Callable[[dict[str, Any]], str],
    ) -> None:
        """A 200 that is not JSON, or not the answer's shape, is raised without its body, whose URLs are credentials."""
        plane, objects = signing
        plane.batch_body = batch_body
        client, _, _ = self._client(monkeypatch)

        with pxt_raises(excs.ErrorCode.PROVIDER_ERROR) as info:
            client.fetch_media([f'pxtfs://org1:db_{uuid.uuid4().hex}/home/k/1.jpg'])
        assert str(info.value) == 'Pixeltable Cloud returned a malformed answer to get_presigned_urls'
        _assert_no_signed_url(info.value)
        assert plane.operations() == ['get_presigned_urls']
        assert objects.opened == []

    def test_a_refused_download_names_the_stored_url(
        self, signing: tuple[_SigningPlane, _SignedObjects], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The error names the URL as stored, not the signed URL, whose query string is a credential."""
        _, objects = signing
        objects.status = 403
        client, _, _ = self._client(monkeypatch)
        url = f'pxt://org1:db_{uuid.uuid4().hex}/buckets/home/k/1.jpg'

        with pxt_raises(excs.ErrorCode.PROVIDER_ERROR, match='Failed to download pxt://') as info:
            client.fetch_media([url])
        assert str(info.value) == f'Failed to download {url}: HTTP 403'
        _assert_no_signed_url(info.value)
        assert len(objects.opened) == 2  # signed again once, as an expired URL would be, then raised

    def test_a_failed_download_names_the_stored_url(
        self, signing: tuple[_SigningPlane, _SignedObjects], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Any other download error is named by its type alone: its message can quote the signed URL, as a ValueError
        for a malformed URL does."""
        plane, _ = signing
        client, _, _ = self._client(monkeypatch)
        url = f'pxt://org1:db_{uuid.uuid4().hex}/buckets/home/k/1.jpg'

        def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
            raise ValueError(request.full_url)

        monkeypatch.setattr(urllib.request, 'urlopen', urlopen)
        with pxt_raises(excs.ErrorCode.PROVIDER_ERROR) as info:
            client.fetch_media([url])
        assert str(info.value) == f'Failed to download {url}: ValueError'
        _assert_no_signed_url(info.value)
        assert plane.operations() == ['get_presigned_urls']  # only a 403 is signed again

    def test_an_expired_url_is_signed_again_once(
        self, signing: tuple[_SigningPlane, _SignedObjects], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A URL signed before a long result's first download can expire before its own starts."""
        plane, objects = signing
        objects.expired = 1
        client, _, _ = self._client(monkeypatch)
        db = f'db_{uuid.uuid4().hex}'
        url = f'pxtfs://org1:{db}/home/k/1.jpg'

        local = client.fetch_media([url])

        assert pathlib.Path(local[url]).read_bytes() == f'/{db}/k/1.jpg'.encode()
        assert plane.operations() == ['get_presigned_urls', 'get_presigned_urls']
        assert [request['keys'] for request in plane.requests] == [['k/1.jpg'], ['k/1.jpg']]
        assert len(objects.opened) == 2
