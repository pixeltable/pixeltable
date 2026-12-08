"""Wire protocol for delegated catalog execution (the 'proxy' service).

A single generic request carries (class, method, args); dispatch routes on (class, method). Arguments
and return values are encoded by a type-driven serializer that round-trips Pixeltable's own objects
(column types, expressions, paths, enums, TableVersionMd) via their existing serialization, so adding a
new method is "register a handler + make sure its arg/return types serialize" -- no new models.
"""

from __future__ import annotations

import abc
import contextlib
import dataclasses
import datetime
import io
import json
import math
import os
import pathlib
import shutil
import struct
import tarfile
from concurrent.futures import FIRST_COMPLETED, FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from typing import IO, TYPE_CHECKING, Any, Callable, Collection, Generic, Iterator, TypedDict, TypeVar
from uuid import UUID, uuid4

import numpy as np
import PIL.Image
import PIL.ImageFile
from pydantic import BaseModel, PrivateAttr

from pixeltable import exceptions as excs, exprs, func, type_system as ts
from pixeltable.catalog.dir import Dir
from pixeltable.catalog.globals import DirEntry, IfExistsParam, IfNotExistsParam, MediaValidation
from pixeltable.catalog.model import BtreeIndex, EmbeddingIndex
from pixeltable.catalog.path import Path
from pixeltable.catalog.table_path import TablePath, TablePathKey, TableVersionPath
from pixeltable.catalog.types import TableVersionMd
from pixeltable.catalog.update_status import RowCountStats, UpdateStatus
from pixeltable.env import Env
from pixeltable.metadata import VERSION as MD_SCHEMA_VERSION, schema
from pixeltable.query_clauses import SampleClause
from pixeltable.row import RowBatch
from pixeltable.utils import parse_local_file_path
from pixeltable.utils.image import PNG_MODES, save as save_image
from pixeltable.utils.local_store import TempStore
from pixeltable.utils.object_stores import FileDestination, ObjectOps, ObjectStoreBase, home_bucket_uri

if TYPE_CHECKING:
    from pixeltable._query import Query

PROTOCOL_VERSION = 12


def protocol_mismatch_message(client_version: int, server_version: int, catalog_uri: Path) -> str:
    """The error a caller sees when its proxy protocol version does not match the database."""
    stated = f'Unsupported proxy protocol version: {client_version} (server expects {server_version})'
    if client_version > server_version:
        if catalog_uri.org == 'local':
            db = catalog_uri.db or '<db>'
            return (
                f'{stated}. This Pixeltable is newer than the local proxy. Restart it with this Python '
                f'environment by running: pxt localproxy stop {db}, then pxt localproxy start {db}.'
            )
        return (
            f'{stated}. This Pixeltable is newer than the database. Rebuild its image from the project '
            f'by running: pxt db build-image {catalog_uri.uri_str}. The image installs the Pixeltable the project '
            'resolves, so upgrade a lockfile pin first. With no lockfile, that build installs the current '
            'PyPI release. Running pxt db restart does not change the image.'
        )
    if client_version < server_version:
        return (
            f'{stated}. This Pixeltable is older than the database. Please update to the latest Pixeltable '
            'version by running: pip install --upgrade pixeltable'
        )
    return stated


# Reserved key marking a type-tagged value: {_TAG: <type-name>, 'v': <payload>}.
_TAG = '$pxt'


T = TypeVar('T')


class PartSink(abc.ABC, Generic[T]):
    """Destination for a request's binary values during serialization.

    Subclasses may handle the data in a variety of ways, and return a value of type `T` that refers to the stored
    data (in a subclass-specific way).
    """

    binary_parts: list[bytes]

    def __init__(self) -> None:
        self.binary_parts = []

    def add_inline(self, data: bytes) -> int:
        self.binary_parts.append(data)
        return len(self.binary_parts) - 1

    @abc.abstractmethod
    def add_media_bytes(self, data: bytes, extension: str) -> T:
        """Add an in-memory media value; returns a reference to the value."""

    @abc.abstractmethod
    def add_media_file(self, path: str) -> T:
        """Add a file-backed media value; returns a part index (inline), an object key, or an ArchiveMember."""

    @abc.abstractmethod
    def add_scalar_bytes(self, data: bytes, extension: str) -> T:
        """Add a non-media binary value (a Binary cell, an array); returns a reference to the value.

        Sending a small value out of band costs more in round trips than it saves in request size, so a sink
        may inline one even where it sends every media value out of band.
        """

    def flush(self) -> None:
        """Complete any work the sink deferred while serializing."""

    def abort(self) -> None:
        """Discard the sink's deferred work; called when serialization or flush() fails."""


class InlinePartSink(PartSink[int]):
    """A PartSink that inlines everything into binary_parts (referenced by index from the JSON head)."""

    binary_parts: list[bytes]

    def add_media_bytes(self, data: bytes, extension: str) -> int:
        return self.add_inline(data)

    def add_media_file(self, path: str) -> int:
        with open(path, 'rb') as f:
            return self.add_inline(f.read())

    def add_scalar_bytes(self, data: bytes, extension: str) -> int:
        return self.add_inline(data)


@dataclasses.dataclass(frozen=True)
class ArchiveMember:
    """A reference to a binary part stored as a member of an uploaded archive."""

    key: str  # the archive's object key
    name: str


class PxtStorePartSink(PartSink[int | str | ArchiveMember]):
    """PartSink that uploads binary parts to the hosted db's home bucket. The parts will be deposited in the
    uploads/ folder of the db's home bucket, in a per-request subfolder uploads/<request-uuid>.

    The RPC then carries only the object keys; the daemon localizes the objects before dispatch; see
    proxy_dispatch._prefetch_remote_parts(). Objects under uploads/ expire via a bucket lifecycle rule, so
    they must never become stored cell values.

    Each part's key is minted during serialization, but the transfer itself is deferred to flush() so that a
    request's uploads run concurrently rather than one per part.

    Scalars (tags 'bytes'/'ndarray') take the same path if the exceed _MIN_OUT_OF_BAND_SIZE; otherwise they
    are inlined.
    """

    _MAX_UPLOAD_THREADS = 16
    # Below this, an upload plus a download costs more than the bytes do in the request itself.
    _MIN_OUT_OF_BAND_SIZE = 512

    _org: str
    _db: str
    _key_prefix: str  # 'uploads/<request-uuid>/'
    _num_parts: int
    _store: ObjectStoreBase | None  # built on the first flush, so scalar requests skip the overhead of construction
    _pending: list[tuple[pathlib.Path, str, bool]]  # (local path, object key, remove the path after uploading it)

    def __init__(self, org: str, db: str) -> None:
        super().__init__()
        self._org = org
        self._db = db
        self._key_prefix = f'uploads/{uuid4().hex}/'
        self._num_parts = 0
        self._store = None
        self._pending = []

    def _get_store(self) -> ObjectStoreBase:
        if self._store is None:
            # a client holds these credentials, so limit them to this request's uploads
            self._store = ObjectOps.get_store(
                home_bucket_uri(self._org, self._db, self._key_prefix), False, scope_credentials=True
            )
        return self._store

    def object_uri(self, key: str) -> str:
        """The address of the object that the part with key is uploaded as."""
        return home_bucket_uri(self._org, self._db, key)

    def add_media_bytes(self, data: bytes, extension: str) -> str | ArchiveMember:
        # stage to a temp file so all uploads go through the file path (boto3's transfer manager); flush()
        # removes the staged file once it has been uploaded
        tmp_path = TempStore.create_path(extension=extension)
        tmp_path.write_bytes(data)
        return self._add_pending(tmp_path, remove_after_upload=True)

    def add_media_file(self, path: str) -> str | ArchiveMember:
        return self._add_pending(pathlib.Path(path), remove_after_upload=False)

    def add_scalar_bytes(self, data: bytes, extension: str) -> int | str | ArchiveMember:
        if len(data) < self._MIN_OUT_OF_BAND_SIZE:
            return self.add_inline(data)
        return self.add_media_bytes(data, extension)

    def _next_part_name(self, suffix: str) -> str:
        name = f'{self._num_parts}{suffix}'
        self._num_parts += 1
        return name

    def _add_pending(self, path: pathlib.Path, *, remove_after_upload: bool) -> str:
        """Mint this part's object key and queue its upload for flush()."""
        key = f'{self._key_prefix}{self._next_part_name(path.suffix)}'
        self._pending.append((path, key, remove_after_upload))
        return key

    def _upload_one(self, store: ObjectStoreBase, path: pathlib.Path, key: str, remove_after_upload: bool) -> None:
        try:
            store.copy_local_file(path, FileDestination(url=self.object_uri(key), remote_key=key))
        finally:
            if remove_after_upload:
                path.unlink(missing_ok=True)

    def flush(self) -> None:
        """Upload the queued parts concurrently.

        Repeated references to one path are not coalesced into a single object: the daemon moves each
        localized file into the media store (ObjectOps.put_file_resolved), which would consume a shared one.
        """
        if len(self._pending) == 0:
            return
        # fetch credentials and build the store once, here: the boto3 client it holds is bound to it at
        # construction (see S3Store.client()), so the upload threads share that one client, as boto3 permits
        store = self._get_store()
        pending, self._pending = self._pending, []
        executor = ThreadPoolExecutor(
            max_workers=min(self._MAX_UPLOAD_THREADS, len(pending)), thread_name_prefix='pxt-part-upload'
        )
        uploads: list[Future[None]] = []
        try:
            for item in pending:
                uploads.append(executor.submit(self._upload_one, store, *item))
            for upload in wait(uploads, return_when=FIRST_EXCEPTION).done:
                upload.result()
        finally:
            # waiting for a running upload would hold up a Ctrl+C; each one removes its own staged file
            executor.shutdown(wait=False, cancel_futures=True)
            for i, (path, _, remove_after_upload) in enumerate(pending):
                if remove_after_upload and (i >= len(uploads) or uploads[i].cancelled()):
                    path.unlink(missing_ok=True)

    def abort(self) -> None:
        pending, self._pending = self._pending, []
        for path, _, remove_after_upload in pending:
            if remove_after_upload:
                path.unlink(missing_ok=True)


class PxtArchivePartSink(PxtStorePartSink):
    """PartSink that packs a request's out-of-band parts into tar archives under uploads/<request-uuid>/.

    Each part is appended to an open, uncompressed tar in TempStore as it is serialized. An archive that
    reaches _ARCHIVE_TARGET_SIZE is closed and uploaded on a background pool, so uploads overlap
    serialization. A part's reference is an ArchiveMember, which _serialize() writes to the tag's 'v' and
    'member' fields; proxy_dispatch._prefetch_remote_parts() downloads each archive once and extracts the
    referenced members.

    A part of _MAX_ARCHIVE_MEMBER_SIZE or more is uploaded as an object of its own, as PxtStorePartSink does:
    an archive saves it no round trip and would cost a local copy.
    """

    _ARCHIVE_TARGET_SIZE = 100 * 1024 * 1024
    _MAX_ARCHIVE_MEMBER_SIZE = 32 * 1024 * 1024
    _MAX_ARCHIVE_UPLOADS = 4
    # closed archives awaiting upload; bounds the temp disk used when serialization outruns the uploads
    _MAX_PENDING_ARCHIVES = 8

    _tar: tarfile.TarFile | None
    _tar_path: pathlib.Path | None
    _tar_key: str | None
    _num_archives: int
    _executor: ThreadPoolExecutor | None
    _uploads: list[tuple[Future[None], pathlib.Path]]  # (upload, local archive file)

    def __init__(self, org: str, db: str) -> None:
        super().__init__(org, db)
        self._tar = None
        self._tar_path = None
        self._tar_key = None
        self._num_archives = 0
        self._executor = None
        self._uploads = []

    def add_media_bytes(self, data: bytes, extension: str) -> str | ArchiveMember:
        if len(data) >= self._MAX_ARCHIVE_MEMBER_SIZE:
            return super().add_media_bytes(data, extension)
        return self._add_member(extension, len(data), io.BytesIO(data))

    def add_media_file(self, path: str) -> str | ArchiveMember:
        with open(path, 'rb') as f:
            size = os.fstat(f.fileno()).st_size
            if size < self._MAX_ARCHIVE_MEMBER_SIZE:
                return self._add_member(pathlib.Path(path).suffix, size, f)
        return super().add_media_file(path)

    def _add_member(self, suffix: str, size: int, fileobj: IO[bytes]) -> ArchiveMember:
        if self._tar is None:
            self._open_archive()
        assert self._tar is not None and self._tar_key is not None
        name = self._next_part_name(suffix)
        info = tarfile.TarInfo(name)
        info.size = size
        self._tar.addfile(info, fileobj)
        ref = ArchiveMember(self._tar_key, name)
        if self._tar.offset >= self._ARCHIVE_TARGET_SIZE:
            self._close_archive()
        return ref

    def _open_archive(self) -> None:
        # surface a failed upload now rather than after the rest of the request is serialized
        for upload, _ in self._uploads:
            if upload.done():
                upload.result()
        in_flight = [upload for upload, _ in self._uploads if not upload.done()]
        if len(in_flight) >= self._MAX_PENDING_ARCHIVES:
            wait(in_flight, return_when=FIRST_COMPLETED)
        self._tar_path = TempStore.create_path(extension='.tar')
        self._tar_key = f'{self._key_prefix}tar{self._num_archives}.tar'
        self._num_archives += 1
        self._tar = tarfile.open(self._tar_path, 'w', format=tarfile.PAX_FORMAT)  # noqa: SIM115

    def _close_archive(self) -> None:
        """Close the open archive and queue its upload."""
        assert self._tar is not None and self._tar_path is not None and self._tar_key is not None
        self._tar.close()
        # built on this thread, so the upload threads never race to construct it
        store = self._get_store()
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._MAX_ARCHIVE_UPLOADS, thread_name_prefix='pxt-archive-upload'
            )
        upload = self._executor.submit(self._upload_one, store, self._tar_path, self._tar_key, True)
        self._uploads.append((upload, self._tar_path))
        self._tar, self._tar_path, self._tar_key = None, None, None

    def _shut_down(self) -> None:
        """Remove the archive not yet queued for upload and the archives of the cancelled uploads.

        Waiting for a running upload would hold up a Ctrl+C, so it is left to finish and remove its own archive.
        """
        if self._tar is not None:
            with contextlib.suppress(OSError):
                self._tar.close()
        if self._tar_path is not None:
            self._tar_path.unlink(missing_ok=True)
        self._tar, self._tar_path, self._tar_key = None, None, None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        uploads, self._uploads = self._uploads, []
        for upload, path in uploads:
            if not upload.running():
                path.unlink(missing_ok=True)

    def flush(self) -> None:
        """Upload the open archive, then wait for every upload; re-raises the first failure."""
        try:
            if self._tar is not None:
                self._close_archive()
            for upload in wait([upload for upload, _ in self._uploads], return_when=FIRST_EXCEPTION).done:
                upload.result()
            super().flush()
        finally:
            self._shut_down()

    def abort(self) -> None:
        self._shut_down()
        super().abort()


@dataclasses.dataclass
class LocalFile:
    """A reference to a local file so _serialize()/_deserialize() can handle it correctly."""

    path: str
    # the receiver gets the file as a PIL image instead of its path
    as_image: bool = False


@dataclasses.dataclass
class MediaPath:
    """References persisted daemon media (under the media dir) by a media-dir-relative path."""

    path: str


class ProxyRequest(BaseModel):
    protocol_version: int = PROTOCOL_VERSION
    schema_version: int = MD_SCHEMA_VERSION
    class_name: str  # the CatalogBase/TableBase method's defining class
    method: str

    # TablePathKey.as_dict() for Table methods, used to obtain a Table instance
    path_key: dict | None = None

    # TablePathKey.as_dict() of the expected concrete versions, for staleness validation
    snapshot_path_key: dict | None = None

    args: dict[str, Any]  # method kwargs
    request_id: str | None = None  # set for mutating methods (idempotency); unused for now
    catalog_frozen: bool = False  # the client runs inside Catalog.freeze()

    # raw binary parts, referenced by index from the tagged values in args
    _binary_parts: list[bytes] = PrivateAttr(default_factory=list)

    # temp path -> the client's original filename; needed for informative error messages
    _uploaded_names: dict[str, str] = PrivateAttr(default_factory=dict)

    # (object key, member name) -> local temp path, for the client's out-of-band parts; populated by the server
    # before dispatch (see proxy_dispatch._prefetch_remote_parts)
    _remote_parts: dict[tuple[str, str | None], str] = PrivateAttr(default_factory=dict)


class ProxyResponse(TypedDict, total=False):
    """The header fields of a proxy response."""

    # only one of these is set
    result: Any  # return value of the dispatched method
    error: dict[str, Any]  # excs.Error.to_dict(), set instead of result on failure
    prohibited_write: bool  # the method attempted a write under the request's catalog_frozen

    # only set after a mutation or when is_stale_md == True
    current_md: list[TableVersionMd] | list[dict[str, Any]]

    is_stale_md: bool  # True if the request's snapshot_path_key was behind the current schema version


def _ref_fields(ref: int | str | ArchiveMember) -> dict[str, Any]:
    """The tag fields that reference a binary part."""
    if isinstance(ref, ArchiveMember):
        return {'v': ref.key, 'member': ref.name}
    return {'v': ref}


def _serialize(obj: Any, sink: PartSink) -> Any:
    """Encode a Python value to a json-serializable dict that can be deserialized by _deserialize().

    Binary values go to sink: inlined into its binary_parts (referenced by index), or routed out of band by
    a media-capable sink (referenced by object key).
    """
    if isinstance(obj, float) and not math.isfinite(obj):
        # nan/inf are valid Float cell values but are lost (rendered as null) by JSON serialization
        return {_TAG: 'float', 'v': repr(obj)}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, IfExistsParam):
        return {_TAG: 'IfExistsParam', 'v': obj.name}
    if isinstance(obj, IfNotExistsParam):
        return {_TAG: 'IfNotExistsParam', 'v': obj.name}
    if isinstance(obj, MediaValidation):
        return {_TAG: 'MediaValidation', 'v': obj.name}
    if isinstance(obj, ts.ColumnType):
        return {_TAG: 'ColumnType', 'v': obj.as_dict()}
    if isinstance(obj, Path):
        # Paths on the wire are in-db (the target catalog is implied by routing), so org/db are dropped.
        return {_TAG: 'Path', 'v': {'components': list(obj.components), 'version': obj.version}}
    if isinstance(obj, TableVersionMd):
        return {_TAG: 'TableVersionMd', 'v': obj.as_dict()}
    if isinstance(obj, TablePath):
        # the path's version key; the server rebuilds a TableVersionPath from it
        return {_TAG: 'TablePathKey', 'v': obj.key().as_dict()}
    if isinstance(obj, exprs.Expr):
        return {_TAG: 'Expr', 'v': obj.as_dict()}
    if isinstance(obj, SampleClause):
        return {_TAG: 'SampleClause', 'v': obj.as_dict()}
    if isinstance(obj, func.Function):
        return {_TAG: 'Function', 'v': obj.as_dict()}
    if isinstance(obj, func.GeneratingFunctionCall):
        return {_TAG: 'GeneratingFunctionCall', 'v': obj.as_dict()}
    if isinstance(obj, EmbeddingIndex):
        # A declarative model's embedding-index spec (a dataclass of an Expr column ref + embedding Functions +
        # scalars); serialize field-by-field so the nested Exprs/Functions round-trip via their own handlers.
        return {
            _TAG: 'EmbeddingIndex',
            'v': {f.name: _serialize(getattr(obj, f.name), InlinePartSink()) for f in dataclasses.fields(obj)},
        }
    if isinstance(obj, BtreeIndex):
        # A declarative model's B-tree-index spec (a dataclass wrapping an Expr column ref).
        return {
            _TAG: 'BtreeIndex',
            'v': {f.name: _serialize(getattr(obj, f.name), InlinePartSink()) for f in dataclasses.fields(obj)},
        }
    if isinstance(obj, DirEntry):
        # only the fields read by get_dir_contents() callers: dir presence, table id/md, error count, base path
        return {
            _TAG: 'DirEntry',
            'v': {
                'is_dir': obj.dir is not None,
                'table': None if obj.table is None else {'id': _serialize(obj.table.id, sink), 'md': obj.table.md},
                'dir_entries': {name: _serialize(child, sink) for name, child in obj.dir_entries.items()},
                'table_error_count': obj.table_error_count,
                'base_path': _serialize(obj.base_path, sink),
            },
        }
    if isinstance(obj, UpdateStatus):
        d = dataclasses.asdict(obj)
        d['rows'] = _serialize(obj.rows, sink)  # returned rows may hold non-JSON scalars (timestamps, etc.)
        return {_TAG: 'UpdateStatus', 'v': d}
    if isinstance(obj, RowBatch):
        return {
            _TAG: 'RowBatch',
            'v': {
                'schema': {name: t.as_dict() for name, t in obj._col_types.items()},
                'rows': [[_serialize(val, sink) for val in row._data] for row in obj],
                'errors': [row.errors for row in obj],
                'index_values': [
                    {name: _serialize(val, sink) for name, val in row.index_values.items()} for row in obj
                ],
            },
        }
    if isinstance(obj, Dir):
        # a Dir is an identity-only handle; only its id crosses the wire
        return {_TAG: 'Dir', 'v': str(obj._id)}
    if isinstance(obj, UUID):
        return {_TAG: 'UUID', 'v': str(obj)}
    if isinstance(obj, datetime.datetime):
        return {_TAG: 'datetime', 'v': obj.isoformat()}
    if isinstance(obj, datetime.date):
        # check after datetime (datetime is a subclass of date)
        return {_TAG: 'date', 'v': obj.isoformat()}
    if isinstance(obj, pathlib.Path):
        return str(obj)  # filesystem paths travel as strings
    if isinstance(obj, bytes):
        # a Binary cell, or an array column's stored byte form as returned by compute()
        return {_TAG: 'bytes', **_ref_fields(sink.add_scalar_bytes(obj, '.bin'))}
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)  # .npy carries dtype and shape
        return {_TAG: 'ndarray', **_ref_fields(sink.add_scalar_bytes(buf.getvalue(), '.npy'))}
    if isinstance(obj, PIL.Image.Image):
        # an in-memory image; file-backed media travels as a path
        if obj.mode in PNG_MODES and obj.width > 0 and obj.height > 0:
            buf = io.BytesIO()
            save_image(obj, buf, format='PNG')
            return {_TAG: 'image', 'format': obj.format, **_ref_fields(sink.add_media_bytes(buf.getvalue(), '.png'))}
        # raw pixels round-trip any image, including an empty one or one in mode HSV
        return {
            _TAG: 'rawimage',
            'format': obj.format,
            'mode': obj.mode,
            'size': list(obj.size),
            'palette': None if obj.palette is None else [obj.palette.mode, obj.getpalette(obj.palette.mode)],
            **_ref_fields(sink.add_media_bytes(obj.tobytes(), '.bin')),
        }
    if isinstance(obj, LocalFile):
        # carry the original file name so the receiver can restore it in error messages (its temp copy uses an
        # opaque name) and preserve the extension for media-type detection
        file_tag = {_TAG: 'file', 'name': pathlib.Path(obj.path).name, **_ref_fields(sink.add_media_file(obj.path))}
        if obj.as_image:
            file_tag['image'] = True
        return file_tag
    if isinstance(obj, MediaPath):
        return {_TAG: 'mediapath', 'v': obj.path}
    if isinstance(obj, list):
        return [_serialize(x, sink) for x in obj]
    if isinstance(obj, tuple):
        return {_TAG: 'tuple', 'v': [_serialize(x, sink) for x in obj]}
    if isinstance(obj, dict):
        if _TAG in obj or any(not isinstance(k, str) for k in obj):
            # store as ordered key/value pairs, which keeps a key colliding with the reserved tag out of the top
            # level and preserves keys that json cannot represent (json object keys are always strings)
            return {_TAG: 'rawdict', 'v': [[_serialize(k, sink), _serialize(val, sink)] for k, val in obj.items()]}
        return {k: _serialize(v, sink) for k, v in obj.items()}
    raise AssertionError(f'cannot serialize {type(obj).__name__} for the proxy protocol')


def _check_valid_fn(fn: func.Function) -> func.Function:
    if isinstance(fn, func.InvalidFunction):
        raise excs.NotFoundError(
            excs.ErrorCode.FUNCTION_NOT_FOUND,
            f'{exprs.function_call.FunctionValidationError(fn.self_path, fn.error_msg).protocol_error_msg()}\n'
            'You can use `pxt db update` to deploy a new version of the UDF to the remote database.',
        )
    return fn


def _check_valid_expr(expr: exprs.Expr) -> exprs.Expr:
    if not expr.is_valid:
        raise excs.NotFoundError(
            excs.ErrorCode.FUNCTION_NOT_FOUND,
            f'{expr.validation_error.protocol_error_msg()}\n'
            'You can use `pxt db update` to deploy a new version of the UDF to the remote database.',
        )
    return expr


def _check_valid_gfc(gfc: func.GeneratingFunctionCall) -> func.GeneratingFunctionCall:
    if not gfc.is_valid:
        raise excs.NotFoundError(
            excs.ErrorCode.FUNCTION_NOT_FOUND,
            f'{gfc.validation_error.protocol_error_msg()}\n'
            'You can use `pxt db update` to deploy a new version of the iterator to the remote database.',
        )
    return gfc


def check_query(query: 'Query') -> 'Query':
    for e in query._component_exprs():
        _check_valid_expr(e)
    return query


def _deserialize(
    obj: Any,
    binary_parts: list[bytes],
    uploaded_names: dict[str, str] | None = None,
    remote_parts: dict[tuple[str, str | None], str] | None = None,
) -> Any:
    """Inverse of _serialize(). When uploaded_names is provided, each 'file' arg maps its temp path to the
    original filename in it. remote_parts maps each out-of-band part's (object key, member name) to a
    pre-downloaded local temp path.

    A container whose values all come back unchanged is returned as it was, so a large result that holds no
    encoded value is walked rather than rebuilt."""
    if isinstance(obj, list):
        deserialized_list: list[Any] | None = None
        for i, elem in enumerate(obj):
            deserialized_elem = _deserialize(elem, binary_parts, uploaded_names, remote_parts)
            if deserialized_elem is not elem:
                if deserialized_list is None:
                    deserialized_list = list(obj)
                deserialized_list[i] = deserialized_elem
        return obj if deserialized_list is None else deserialized_list

    if isinstance(obj, dict):
        tag = obj.get(_TAG)
        if not isinstance(tag, str) or 'v' not in obj:
            decoded: dict[Any, Any] | None = None
            for k, val in obj.items():
                d = _deserialize(val, binary_parts, uploaded_names, remote_parts)
                if d is not val:
                    if decoded is None:
                        decoded = dict(obj)
                    decoded[k] = d
            return obj if decoded is None else decoded

        v = obj['v']
        if tag == 'float':
            return float(v)  # nan/inf
        if tag == 'rawdict':
            return {
                _deserialize(k, binary_parts, uploaded_names, remote_parts): _deserialize(
                    val, binary_parts, uploaded_names, remote_parts
                )
                for k, val in v
            }
        if tag == 'tuple':
            return tuple(_deserialize(x, binary_parts, uploaded_names, remote_parts) for x in v)
        if tag == 'bytes':
            # a str v is an object key of an out-of-band part, resolved to a pre-downloaded local path
            if isinstance(v, str):
                with open(_remote_part_path(obj, remote_parts), 'rb') as f:
                    return f.read()
            return binary_parts[v]
        if tag == 'ndarray':
            buf: str | io.BytesIO = (
                _remote_part_path(obj, remote_parts) if isinstance(v, str) else io.BytesIO(binary_parts[v])
            )
            return np.load(buf, allow_pickle=False)
        if tag == 'image':
            # PNG data, which includes the mode, size and palette
            # a str v is an object key of an out-of-band media part, resolved to a pre-downloaded local path
            img = PIL.Image.open(
                _remote_part_path(obj, remote_parts) if isinstance(v, str) else io.BytesIO(binary_parts[v])
            )
            img.load()  # read pixels now so the result doesn't depend on the transient buffer/file
            # PIL.Image.open() sets format to 'PNG'; restore the sender's format
            img.format = obj['format']  # type: ignore[misc]
            return img
        if tag == 'rawimage':
            # pixels from Image.tobytes(); the mode, size and palette come from the tag
            if isinstance(v, str):
                with open(_remote_part_path(obj, remote_parts), 'rb') as f:
                    data = f.read()
            else:
                data = binary_parts[v]
            img = PIL.Image.frombytes(obj['mode'], tuple(obj['size']), data)
            if obj['palette'] is not None:
                palette_mode, palette = obj['palette']
                img.putpalette(palette, palette_mode)
            img.format = obj['format']  # type: ignore[misc]
            return img
        if tag == 'file':
            if isinstance(v, str):
                # an object key of an out-of-band media part; return its pre-downloaded local path
                dest_str = _remote_part_path(obj, remote_parts)
            else:
                # write the sent bytes to an opaque temp path (extension preserved for media-type detection);
                # an inlining sink serves the local daemon and every response, so this branch stays
                dest = TempStore.create_path(extension=pathlib.Path(obj['name']).suffix)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, 'wb') as f:
                    f.write(binary_parts[v])
                dest_str = str(dest)
            # record the original file name so an error can reference it rather than the temp path
            if uploaded_names is not None:
                uploaded_names[dest_str] = obj['name']
            if obj.get('image', False):
                return PIL.Image.open(dest_str)
            return dest_str
        if tag == 'mediapath':
            # persisted daemon media; the client localizes it from the daemon's /media endpoint (see ProxyClient)
            return MediaPath(v)
        if tag == 'IfExistsParam':
            return IfExistsParam[v]
        if tag == 'IfNotExistsParam':
            return IfNotExistsParam[v]
        if tag == 'MediaValidation':
            return MediaValidation[v]
        if tag == 'ColumnType':
            return ts.ColumnType.from_dict(v)
        if tag == 'Path':
            return Path.from_components(tuple(v['components']), version=v['version'])
        if tag == 'TableVersionMd':
            return TableVersionMd.from_dict(v)
        if tag == 'TablePathKey':
            return TableVersionPath.from_key(TablePathKey.from_dict(v))
        if tag == 'Expr':
            return _check_valid_expr(exprs.Expr.from_dict(v))
        if tag == 'SampleClause':
            return SampleClause.from_dict(v)
        if tag == 'Function':
            return _check_valid_fn(func.Function.from_dict(v))
        if tag == 'GeneratingFunctionCall':
            return _check_valid_gfc(func.GeneratingFunctionCall.from_dict(v))
        if tag == 'EmbeddingIndex':
            return EmbeddingIndex(**{name: _deserialize(val, []) for name, val in v.items()})
        if tag == 'BtreeIndex':
            return BtreeIndex(**{name: _deserialize(val, []) for name, val in v.items()})
        if tag == 'DirEntry':
            table = v['table']
            return DirEntry(
                dir=schema.Dir(md={}) if v['is_dir'] else None,
                dir_entries={
                    name: _deserialize(child, binary_parts, uploaded_names, remote_parts)
                    for name, child in v['dir_entries'].items()
                },
                table=None
                if table is None
                else schema.Table(
                    id=_deserialize(table['id'], binary_parts, uploaded_names, remote_parts), md=table['md']
                ),
                table_error_count=v['table_error_count'],
                base_path=_deserialize(v['base_path'], binary_parts, uploaded_names, remote_parts),
            )
        if tag == 'UpdateStatus':
            d = dict(v)
            d['rows'] = _deserialize(d['rows'], binary_parts)
            for field in ('row_count_stats', 'cascade_row_count_stats'):
                # md_from_dict() ignores the unknown fields of a RowCountStats from an older server
                d[field] = schema.md_from_dict(RowCountStats, d[field])
            return UpdateStatus(**d)
        if tag == 'RowBatch':
            return RowBatch(
                [tuple(_deserialize(val, binary_parts, uploaded_names) for val in row_data) for row_data in v['rows']],
                {name: ts.ColumnType.from_dict(t) for name, t in v['schema'].items()},
                errors=v['errors'],
                index_values=[
                    {name: _deserialize(val, binary_parts, uploaded_names) for name, val in iv.items()}
                    for iv in v['index_values']
                ],
            )
        if tag == 'Dir':
            return Dir(UUID(v))
        if tag == 'UUID':
            return UUID(v)
        if tag == 'datetime':
            return datetime.datetime.fromisoformat(v)
        if tag == 'date':
            return datetime.date.fromisoformat(v)
        # a json value of its own that happens to carry the reserved key
        return {k: _deserialize(val, binary_parts, uploaded_names, remote_parts) for k, val in obj.items()}
    return obj


def _remote_part_path(tag: dict[str, Any], remote_parts: dict[tuple[str, str | None], str] | None) -> str:
    """Resolve an out-of-band part's tag to its pre-downloaded local path."""
    key, member = tag['v'], tag.get('member')
    label = repr(key) if member is None else f'{key!r} (member {member!r})'
    if remote_parts is None:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'Cannot localize uploaded object {label}: this receiver has no access to uploaded objects',
        )
    path = remote_parts.get((key, member))
    if path is None:
        raise excs.NotFoundError(
            excs.ErrorCode.STORAGE_NOT_FOUND,
            f'Cannot localize uploaded object {label}: object was not prefetched on this receiver',
        )
    return path


# the tags whose 'v' is an object key when the value went out of band, and a part index when it did not
_BINARY_TAGS = ('file', 'image', 'rawimage', 'bytes', 'ndarray')


def collect_remote_keys(args: Any) -> list[tuple[str, str | None]]:
    """Return the (object key, member name) of every out-of-band binary part in serialized args, deduplicated
    in encounter order. The member name is None for a part uploaded as an object of its own."""
    keys: dict[tuple[str, str | None], None] = {}

    def walk(obj: Any) -> None:
        if isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if obj.get(_TAG) in _BINARY_TAGS and isinstance(obj.get('v'), str):
                member = obj.get('member')
                if member is not None and not isinstance(member, str):
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_ARGUMENT,
                        f'Invalid archive member name: expected a string, got {type(member).__name__}',
                    )
                keys[obj['v'], member] = None
            else:
                for value in obj.values():
                    walk(value)

    walk(args)
    return list(keys)


# tags whose values _deserialize() builds without loading catalog metadata
_MD_FREE_TAGS = frozenset(
    {
        'float',
        'rawdict',
        'tuple',
        'bytes',
        'ndarray',
        'image',
        'rawimage',
        'file',
        'mediapath',
        'IfExistsParam',
        'IfNotExistsParam',
        'MediaValidation',
        'ColumnType',
        'Path',
        'UUID',
        'datetime',
        'date',
    }
)


def requires_md_read(args: Any) -> bool:
    """True if deserializing the serialized args may load catalog metadata (e.g. for an Expr or a Function)."""
    if isinstance(args, list):
        return any(requires_md_read(item) for item in args)
    if isinstance(args, dict):
        tag = args.get(_TAG)
        if isinstance(tag, str) and 'v' in args:
            return tag not in _MD_FREE_TAGS or requires_md_read(args['v'])
        return any(requires_md_read(value) for value in args.values())
    return False


def serialize_args(args: dict[str, Any], sink: PartSink) -> dict[str, Any]:
    """Encode a request's args for the wire; binary values go to sink (see _serialize())."""
    try:
        wire_args = _serialize(args, sink)
        assert isinstance(wire_args, dict)
        sink.flush()  # an out-of-band sink defers its transfers to here, where they can run concurrently
    except BaseException:
        sink.abort()
        raise
    return wire_args


def deserialize_request(request: ProxyRequest) -> dict[str, Any]:
    """Decode request.args, recording each uploaded file's temp-path-to-original-name mapping on the request."""
    return _deserialize(request.args, request._binary_parts, request._uploaded_names, request._remote_parts or None)


def encode_local_path(value: Any) -> Any:
    """Encode local file paths as LocalFile/MediaPath."""
    if not isinstance(value, str):
        return value
    path = parse_local_file_path(value)
    if path is None:
        return value  # remote URL: the client fetches it directly
    if TempStore.contains_path(path):
        return LocalFile(str(path))
    media_dir = Env.get().media_dir.resolve()
    resolved = path.resolve()
    if resolved == media_dir or media_dir in resolved.parents:
        return MediaPath(resolved.relative_to(media_dir).as_posix())
    cache_dir = Env.get().file_cache_dir.resolve()
    if resolved == cache_dir or cache_dir in resolved.parents:
        # a file-cache copy of remote media (e.g. from .localpath): send its bytes, since the daemon's local
        # path can't be resolved by the client
        # TODO: send the url and have the client fetch it directly?
        return LocalFile(str(path))
    return value


def encode_media_files(value: Any, col_type: ts.ColumnType | None) -> Any:
    """Wrap the local media files in value, a value of col_type, as LocalFile references.

    For an image opened from a file, the file itself is sent, so any changes to the image since it was opened are lost.
    """
    if value is None or col_type is None:
        return value
    if col_type.is_image_type() and isinstance(value, PIL.ImageFile.ImageFile) and value.filename != '':
        return LocalFile(os.fsdecode(value.filename), as_image=True)
    if col_type.is_media_type() and isinstance(value, str):
        path = parse_local_file_path(value)
        return value if path is None else LocalFile(str(path))
    if isinstance(col_type, ts.JsonType) and col_type.type_schema is not None:
        spec = col_type.type_schema.type_spec
        if isinstance(spec, list) and isinstance(value, list):
            variadic_type = col_type.type_schema.variadic_type
            return [
                encode_media_files(elem, spec[i] if i < len(spec) else variadic_type) for i, elem in enumerate(value)
            ]
        if isinstance(spec, dict) and isinstance(value, dict):
            return {key: encode_media_files(elem, spec.get(key)) for key, elem in value.items()}
    return value


def deserialize_value(value: Any, parts: list[bytes]) -> Any:
    """Decode a value carried by a response, resolving its binary references from parts."""
    return _deserialize(value, parts)


_dumps = json.JSONEncoder(separators=(',', ':')).encode


def value_encoder(sink: PartSink) -> Callable[[Any], str]:
    """A json encoder that writes what json can and hands the rest to _serialize().

    Faster than encoding a _serialize()ed copy, since json walks the value in C. A value json writes itself
    reaches the receiver in json's form: nan and inf as NaN and Infinity, a tuple as an array, a dict key as
    a string. json writes a dict as-is, tag key and all, and an inlined object inside it never reaches the
    hook, so a caller runs serialize_value() over a value that can hold json of its own.
    """
    return json.JSONEncoder(separators=(',', ':'), default=lambda obj: _serialize(obj, sink)).encode


def escape_json(value: Any) -> Any:
    """Rewrite the dicts in a json value that json cannot write as data: the ones carrying the reserved tag
    key, and the ones with a key json would coerce to a string. Returns value itself if there is nothing to
    rewrite, so an ordinary value costs no allocation.

    An inlined object needs no rewriting: json cannot write it either way, so it reaches _serialize() through
    the encoder's hook.
    """
    if isinstance(value, dict):
        if _TAG in value or not all(isinstance(k, str) for k in value):
            return {_TAG: 'rawdict', 'v': [[k, escape_json(v)] for k, v in value.items()]}
        escaped: dict[str, Any] | None = None
        for k, v in value.items():
            e = escape_json(v)
            if e is not v:
                if escaped is None:
                    escaped = dict(value)
                escaped[k] = e
        return value if escaped is None else escaped
    if isinstance(value, list):
        escaped_list: list[Any] | None = None
        for i, v in enumerate(value):
            e = escape_json(v)
            if e is not v:
                if escaped_list is None:
                    escaped_list = list(value)
                escaped_list[i] = e
        return value if escaped_list is None else escaped_list
    return value


def response_body(
    result_json: bytes,
    parts: list[bytes],
    *,
    error_json: bytes = b'null',
    current_md_json: bytes = b'null',
    is_stale_md: bool = False,
    prohibited_write: bool = False,
) -> bytes:
    """The wire body for a response whose fields are already encoded.

    Both the generic path and a caller that encodes its own result (see Query._collect_content()) write their
    body here, so the head has one layout.
    """
    head = bytearray(b'{"result":')
    head += result_json
    head += b',"error":'
    head += error_json
    head += b',"current_md":'
    head += current_md_json
    head += b',"is_stale_md":'
    head += b'true' if is_stale_md else b'false'
    head += b',"prohibited_write":'
    head += b'true' if prohibited_write else b'false'
    head += b'}'
    return encode_body(bytes(head), parts)


def encode_response(response: ProxyResponse) -> bytes:
    """The wire body for a response, moving any binary values in it out to the body's parts."""
    sink = InlinePartSink()
    result_json = _dumps(_serialize(response.get('result'), sink)).encode()
    current_md_json = _dumps(_serialize(response.get('current_md'), sink)).encode()
    error = response.get('error')
    return response_body(
        result_json,
        sink.binary_parts,
        error_json=b'null' if error is None else _dumps(error).encode(),
        current_md_json=current_md_json,
        is_stale_md=response.get('is_stale_md', False),
        prohibited_write=response.get('prohibited_write', False),
    )


def encode_dir_tree(dir_path: pathlib.Path) -> list[dict[str, Any]]:
    """Encode a local directory tree for transport: one {relpath, file} entry per file. relpath includes
    dir_path's own name as its first component, so decode_dir_tree() rebuilds the tree under a directory of the
    same name (which source-format detection keys on, e.g. a *.parquet directory)."""
    return [
        {'relpath': path.relative_to(dir_path.parent).as_posix(), 'file': LocalFile(str(path))}
        for path in sorted(dir_path.rglob('*'))
        if path.is_file()
    ]


def decode_dir_tree(files: list[dict[str, Any]], root: pathlib.Path, uploaded_paths: Collection[str]) -> pathlib.Path:
    """Inverse of encode_dir_tree(): rebuild the entries under root and return the reassembled tree's top-level
    directory (named after the original source directory). The caller owns root and removes it to clean up.

    The entries come off the wire, so all of them are checked before anything is moved: each file must be one of
    uploaded_paths, the temp paths of the files sent with the request, and each destination must resolve to a path
    under root, all of them sharing one top-level directory.
    """
    for entry in files:
        if entry['file'] not in uploaded_paths:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT, 'A sent directory tree may only contain files sent with the request'
            )
    resolved_root = root.resolve()
    dests = [_dir_tree_dest(entry['relpath'], resolved_root) for entry in files]
    tops = {dest.relative_to(resolved_root).parts[0] for dest in dests}
    if len(tops) != 1:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_ARGUMENT,
            f'A sent directory tree must have exactly one top-level directory, got {sorted(tops)}',
        )
    for entry, dest in zip(files, dests):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(entry['file'], dest)
    return root / next(iter(tops))


def _dir_tree_dest(relpath: Any, root: pathlib.Path) -> pathlib.Path:
    """Where relpath lands under the resolved root, or raise RequestError if it lands outside it or on root itself."""
    if isinstance(relpath, str):
        dest = (root / relpath).resolve()
        if dest != root and dest.is_relative_to(root):
            return dest
    raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, f'Invalid path in a sent directory tree: {relpath!r}')


_U32 = struct.Struct('>I')


def encode_body(head: bytes, binary_parts: list[bytes]) -> bytes:
    out = [_U32.pack(len(head)), head, _U32.pack(len(binary_parts))]
    for part in binary_parts:
        out.append(_U32.pack(len(part)))
        out.append(part)
    return b''.join(out)


def decode_body(body: bytes) -> tuple[bytes, list[bytes]]:
    view = memoryview(body)
    offset = 0

    def take(n: int) -> bytes:
        nonlocal offset
        chunk = view[offset : offset + n]
        if len(chunk) != n:
            raise ValueError('truncated framed body')
        offset += n
        return bytes(chunk)

    def take_u32() -> int:
        return _U32.unpack(take(4))[0]

    head = take(take_u32())
    n_parts = take_u32()
    binary_parts = [take(take_u32()) for _ in range(n_parts)]
    if offset != len(view):
        raise ValueError('trailing bytes after framed body')
    return head, binary_parts


# On macOS a socket write of more than INT_MAX bytes fails, so bodies are written in slices of this size.
_BODY_CHUNK_SIZE = 16 * 2**20

# How long the proxy daemon keeps an idle connection open. The margin over the client's idle limit (_MAX_IDLE_S in
# proxy_client) is how long a stall of either process can delay a request on a reused connection without a reset.
KEEP_ALIVE_S = 60


def iter_body_chunks(body: bytes) -> Iterator[memoryview]:
    """Slice an encoded body, without copying it, for writing to the socket one slice at a time."""
    view = memoryview(body)
    for offset in range(0, len(view), _BODY_CHUNK_SIZE):
        yield view[offset : offset + _BODY_CHUNK_SIZE]
