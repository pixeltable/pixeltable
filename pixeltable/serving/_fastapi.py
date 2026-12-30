from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import inspect
import logging
import math
import mimetypes
import os
import re
import secrets
import shutil
import threading
import time
import urllib.parse
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Callable,
    Literal,
    Mapping,
    NamedTuple,
    Sequence,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import fastapi
import httpx
import numpy as np
import PIL.Image
import pydantic
import sqlalchemy as sql
from fastapi import Body, File, Form, HTTPException, Query as QueryParam, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic.fields import FieldInfo
from typing_extensions import TypeForm

import pixeltable as pxt
from pixeltable import catalog, exceptions as excs, exprs, func, telemetry, type_system as ts
from pixeltable.catalog import fold_identifier, model
from pixeltable.catalog.model.query import ModelQuery
from pixeltable.config import Config
from pixeltable.env import Env
from pixeltable.exec.globals import INLINED_OBJECT_MD_KEY
from pixeltable.plan import Planner
from pixeltable.runtime import close_threadpool_runtimes
from pixeltable.service.proxy_protocol import PxtStorePartSink
from pixeltable.serving import SqlExport
from pixeltable.serving.globals import SqlExporter
from pixeltable.utils import image as image_utils
from pixeltable.utils.app_module import validate_models
from pixeltable.utils.http import fetch_url
from pixeltable.utils.local_store import LocalStore, TempStore
from pixeltable.utils.misc import replace_paths
from pixeltable.utils.object_stores import ObjectOps, ObjectPath, StorageTarget
from pixeltable_cli.types import RouteSpec, ServiceSpec

# The columns of a route definition, given either as names or as references.
# TODO: make this work for TableModels. A model's column attribute is a ColumnRefByName at runtime, but a type checker
# sees the column's declared value type, so a model-defined route does not satisfy this annotation yet.
ColumnsParam = Union[list[str], list[exprs.ColumnRef], list[exprs.ColumnRefByName]]

RouteTarget = Union[pxt.Table, model.TableModelMeta]


def _route_target_error(error_prefix: str, verb: str, path: catalog.TablePath, is_write: bool) -> pxt.RequestError:
    """Return the error for a route on the view or snapshot at path, which does not support it."""
    kind = _path_kind(path)
    msg = f'{error_prefix}: cannot {verb} {kind} {path.tbl_name()!r}'
    if kind == 'snapshot':
        return pxt.RequestError(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, f"{msg}: a snapshot's rows do not change." if is_write else f'{msg}.'
        )
    return pxt.RequestError(
        pxt.ErrorCode.UNSUPPORTED_OPERATION,
        f"{msg}. Add the route on its base table instead; the view's rows follow from the base table's rows.",
    )


def _path_kind(path: catalog.TablePath) -> str:
    """What kind of table a path denotes, in the words get_metadata() uses."""
    if path.is_snapshot():
        return 'snapshot'
    return 'view' if path.is_view() else 'table'


def _col_names(cols: ColumnsParam | None) -> list[str] | None:
    """The names of the columns a route definition lists."""
    if cols is None:
        return None
    return [_col_name(c) for c in cols]


def _col_name(col: str | exprs.ColumnRef | exprs.ColumnRefByName) -> str:
    """The column name of a column argument."""
    if isinstance(col, str):
        return col
    if isinstance(col, exprs.ColumnRefByName):
        return col.name
    if isinstance(col, exprs.ColumnRef):
        # col_md, not col: resolving the Column goes to the local catalog, which holds no hosted table
        return col.col_md.name
    raise pxt.RequestError(pxt.ErrorCode.INVALID_ARGUMENT, f'expected a column name or a column reference, got {col!r}')


_logger = logging.getLogger(__name__)


class BackgroundJobResponse(pydantic.BaseModel):
    id: str
    job_url: str


class DeleteResponse(pydantic.BaseModel):
    """Response from a delete endpoint."""

    num_rows: int


class JobStatusResponse(pydantic.BaseModel):
    """Status of a background job."""

    status: Literal['pending', 'done', 'error']

    # only set for status == 'error'
    error: str | None = None

    error_detail: Any | None = None

    # the per-route response_model produced by add_insert_route(); typed as Any since it varies by route
    # only set for status == 'done'
    result: Any | None = None


# Name used to register the /media/{path:path} route. Insert routes use this name with
# request.url_for(_MEDIA_ROUTE_NAME, path=...) to build absolute media URLs at request time.
_MEDIA_ROUTE_NAME = 'pxt_serve_media'
_JOB_STATUS_ROUTE_NAME = 'pxt_serve_job_status'

# Pixeltable serves its own routes under this reserved segment
_PXT_SEGMENT = '/_pxt'

_EMBEDDED_OBJECT_TYPES: tuple[type, ...] = (np.ndarray, np.generic, PIL.Image.Image, bytes)

# how many background requests a router runs at a time
_N_BACKGROUND_WORKERS = 16

# unfinished background jobs per router; a submit beyond it answers 503
_MAX_PENDING_JOBS = 4 * _N_BACKGROUND_WORKERS

# how long a finished job's result is kept, and how long after the first poll that returned it
_JOB_RESULT_TTL_S = 600.0
_JOB_FETCHED_TTL_S = 60.0

# how long a drain waits for a poll of a finished job's result
_DRAIN_COLLECT_S = 30.0

# Retry-After values, in seconds
_PENDING_RETRY_AFTER_S = 2
_FORWARD_RETRY_AFTER_S = 2
_JOB_LIMIT_RETRY_AFTER_S = 5
_DRAINING_RETRY_AFTER_S = 1

# _job_status() sets it to the router's instance
_JOB_INSTANCE_HEADER = 'X-Pxt-Job-Instance'
_FORWARD_TIMEOUT = httpx.Timeout(5.0, connect=1.0)
# not forwarded with a job poll: the hop-by-hop headers, and the ones httpx sets itself, except Host
_UNFORWARDED_HEADERS = frozenset(
    (
        'connection',
        'keep-alive',
        'proxy-authorization',
        'te',
        'trailer',
        'transfer-encoding',
        'upgrade',
        'content-length',
        'accept-encoding',
    )
)

_UNKNOWN_JOB = 'unknown or expired job'
_STOPPED_INSTANCE = 'the service instance that ran this job has stopped'

_INSTANCE_RE = re.compile(r'[0-9a-f]{16}')
_UUID_RE = re.compile(r'[0-9a-f]{32}')


@dataclasses.dataclass
class _Job:
    """A background job submitted to a router."""

    future: Future
    uploads: dict[Path, str]  # temp path -> client's file name, or a description if it has none
    finished_at: float | None = None  # time.monotonic()
    fetched_at: float | None = None  # time.monotonic() of the first poll that returned the final status

    def is_expired(self, now: float) -> bool:
        if self.fetched_at is not None and now - self.fetched_at > _JOB_FETCHED_TTL_S:
            return True
        return self.finished_at is not None and now - self.finished_at > _JOB_RESULT_TTL_S

    def is_collected(self, now: float) -> bool:
        """Return whether the job finished and its result was fetched or has been kept for _DRAIN_COLLECT_S."""
        if self.finished_at is None:
            return False
        return self.fetched_at is not None or now - self.finished_at > _DRAIN_COLLECT_S


class _JobIds:
    """Issues and parses a router's background job ids; each id identifies the router instance that runs its job.

    An id is <instance>.<uuid>, or <instance>.<addr>.<uuid>.<mac> once forwarding is enabled: the other instances of
    the service forward a poll to addr, and the MAC keeps a client from choosing that address.
    """

    instance: str  # random, 16 hex digits
    addr: str | None  # host:port of this process for the other instances of its service; None without forwarding
    _key: bytes | None  # MAC key, shared by the instances of the service; set together with addr

    def __init__(self) -> None:
        self.instance = secrets.token_hex(8)
        self.addr = None
        self._key = None

    def enable_forwarding(self, addr: str, secret: str, service_path: str) -> None:
        """Issue ids that the other instances of the service at service_path forward to addr.

        All instances of the service derive the same MAC key from secret and service_path; another service derives
        a different one.
        """
        self.addr = addr
        self._key = hmac.new(secret.encode(), f'pxt-job-id:{service_path}'.encode(), hashlib.sha256).digest()

    def new_id(self) -> str:
        job_uuid = uuid.uuid4().hex
        if self.addr is None:
            return f'{self.instance}.{job_uuid}'
        # <instance>.<addr>.<uuid>.<mac>, e.g. for addr 10.0.0.7:8000:
        # 3f2a9c1e5b7d4a60.MTAuMC4wLjc6ODAwMA.9b2e4c7a1f0d4e8b8c6a5d3f2e1b0a97.4a917dd7ad72ac47d91ed15ec0b5e600
        signed = f'{self.instance}.{self._encode_addr(self.addr)}.{job_uuid}'
        return f'{signed}.{self._mac(signed)}'

    def owner(self, job_id: str) -> tuple[str, str | None] | None:
        """Return the instance and the address in job_id; None if job_id is malformed or its MAC is wrong."""
        parts = job_id.split('.')
        addr: str | None = None
        if len(parts) == 2:
            # <instance>.<uuid>, from a router that does not forward polls
            instance, job_uuid = parts
        elif len(parts) == 4 and self._key is not None:
            # <instance>.<addr>.<uuid>.<mac>
            instance, addr_b64, job_uuid, mac = parts
            # a forged id, or one from another service, has the wrong MAC
            expected_mac = self._mac(f'{instance}.{addr_b64}.{job_uuid}')
            # bytes: compare_digest() raises TypeError for a str with non-ASCII characters
            if not hmac.compare_digest(mac.encode(), expected_mac.encode()):
                return None
            try:
                addr = self._decode_addr(addr_b64)
            except ValueError:
                return None
        else:
            # a forwarding id at a router without forwarding, or no job id at all
            return None
        # the <instance>.<uuid> form has no MAC that vouches for its parts
        if _INSTANCE_RE.fullmatch(instance) is None or _UUID_RE.fullmatch(job_uuid) is None:
            return None
        return instance, addr

    def _mac(self, signed: str) -> str:
        """Return the MAC of signed, a job id up to its MAC, such as 3f2a9c1e5b7d4a60.MTAuMC4wLjc6ODAwMA.9b2e...97."""
        assert self._key is not None
        # HMAC-SHA256, truncated to 128 bits (32 hex digits) to keep the id short
        return hmac.new(self._key, signed.encode(), hashlib.sha256).hexdigest()[:32]

    def _encode_addr(self, addr: str) -> str:
        # URL-safe base64 without the '=' padding, which is redundant: the length determines it
        return base64.urlsafe_b64encode(addr.encode()).decode().rstrip('=')

    def _decode_addr(self, addr_b64: str) -> str:
        # urlsafe_b64decode() requires the padding: append '=' until the length is a multiple of 4
        return base64.urlsafe_b64decode(addr_b64 + '=' * (-len(addr_b64) % 4)).decode()


@dataclasses.dataclass(frozen=True)
class _RegisteredRoute:
    """A route as it is registered on a router: the specification it defines, plus what that names.

    A specification names what the route operates on (a model's table name, or a catalog path); the objects
    those names resolve to live here.
    """

    route_id: int

    spec: RouteSpec

    # the route as it reads in a diff, eg 'POST /v1/ingest': the method and the path the router serves it at
    display_name: str

    # what the definition names: at most one of these is set, and a query route sets model_cls only if its
    # query is written against a model
    tbl: pxt.Table | None
    model_cls: model.TableModelMeta | None

    # the defined shape of the table the route operates on; None for a query route written against tables
    table_path: catalog.TablePath | None

    # query routes only: the columns the route's query references
    query_cols: tuple[str, ...]

    @property
    def has_table_target(self) -> bool:
        """Whether the route operates on a table; False for a query route."""
        return self.spec.route_type != 'query'

    @property
    def needs_binding(self) -> bool:
        """Whether the route is defined against a model rather than against the table(s) it serves."""
        return self.model_cls is not None


def _route_table_path(target: RouteTarget) -> catalog.TablePath:
    if isinstance(target, model.TableModelMeta):
        return target.table_path()
    return target._tbl_path


@telemetry.spanned('pixeltable.route.check_schema', nest_children=True)
def _validate_registered_schema(tbl: pxt.Table, schema_version: int) -> None:
    """Raise 409 if the table's schema changed since the route's contract was frozen.

    A schema bump shows up as a different schema_version; a drop (or drop-and-recreate at the same path under
    a new id) makes the metadata lookup raise TABLE_NOT_FOUND. Both mean the frozen request/response contract
    is stale, so the caller should restart the service.
    """
    try:
        changed = tbl.get_metadata()['schema_version'] != schema_version
    except pxt.Error as exc:
        if exc.error_code is not pxt.ErrorCode.TABLE_NOT_FOUND:
            raise
        changed = True
    if changed:
        raise HTTPException(
            status_code=409, detail='table schema changed since route was registered; please restart the service'
        )


def _check_route_output_schema(output_cols: list[catalog.ColumnVersionMd], error_prefix: str) -> None:
    """Reject output column types whose values can't be served by FastAPI today.

    Array and Binary cells materialize into coalesced side files that the /media route can't serve as single units,
    or come through compute as raw ndarray/bytes that can't be serialized to json.
    """
    for col in output_cols:
        if col.col_type.is_array_type() or col.col_type.is_binary_type():
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                (
                    f'{error_prefix}: output column {col.name!r} has type {col.col_type._to_base_str()}, '
                    'which is not supported. List the columns to return in `outputs`, leaving out Array and Binary '
                    'columns: without `outputs`, the route returns every column.'
                ),
            )


def _check_json_value_servable(val: Any, col_name: str) -> None:
    """
    Raise HTTPException if a json cell value contains content the FastAPI layer can't serve
    (embedded references to side files, embedded objects that can't be serialized to json).
    """
    if isinstance(val, dict):
        if INLINED_OBJECT_MD_KEY in val:
            raise HTTPException(
                status_code=500,
                detail=(
                    f'output column {col_name!r}: JSON value contains an embedded array/binary/image, '
                    'which is not supported.'
                ),
            )
        for v in val.values():
            _check_json_value_servable(v, col_name)
    elif isinstance(val, list):
        for v in val:
            _check_json_value_servable(v, col_name)
    elif isinstance(val, _EMBEDDED_OBJECT_TYPES):
        # Report the base PIL type ('Image'), not the concrete decoder subclass (e.g. PngImageFile), whose
        # name depends on how the image was decoded.
        type_name = 'Image' if isinstance(val, PIL.Image.Image) else type(val).__name__
        raise HTTPException(
            status_code=500,
            detail=(
                f'output column {col_name!r}: JSON value contains an embedded {type_name}, which is not supported.'
            ),
        )


def _get_type_hints(user_fn: Callable, fn_name: str, error_prefix: str) -> dict[str, Any]:
    """Return type hints dict, if available."""
    try:
        return get_type_hints(user_fn)
    except NameError as e:
        raise pxt.RequestError(
            pxt.ErrorCode.INVALID_ARGUMENT, f'{error_prefix}: {fn_name!r}: cannot resolve type annotations: {e}'
        ) from e


def _validate_type_hint(annot: TypeForm, col_type: ts.ColumnType, *, subject: str, error_prefix: str) -> None:
    """Check that a type annotation is interpretable and compatible with a ColumnType."""
    # media values are served as /media URL strings
    expected_col_type = ts.StringType(nullable=col_type.nullable) if col_type.is_media_type() else col_type
    if col_type.is_media_type():
        str_annot = 'str | None' if col_type.nullable else 'str'
        fix = f'The route passes a media value as a URL string, so annotate it with `{str_annot}`.'
    else:
        fix = f'Annotate it with a type that accepts {expected_col_type}.'

    annot_col_type = ts.ColumnType.from_python_type(annot)
    if annot_col_type is None:
        raise pxt.RequestError(
            pxt.ErrorCode.INVALID_TYPE,
            f'{error_prefix}: {subject}: cannot interpret annotation {annot!r} as a Pixeltable type. {fix}',
            guide='serving',
        )
    if not annot_col_type.is_supertype_of(expected_col_type):
        raise pxt.RequestError(
            pxt.ErrorCode.TYPE_MISMATCH,
            f'{error_prefix}: {subject} has annotation {annot!r} '
            f'({annot_col_type}), which is incompatible with column type {expected_col_type}. {fix}',
            guide='serving',
        )


def _validated_response_model(hints: dict[str, Any], fn_name: str, error_prefix: str) -> type[pydantic.BaseModel]:
    """The return annotation of a decorated route function, which must be a pydantic model."""
    return_annot = hints.get('return')
    if not (isinstance(return_annot, type) and issubclass(return_annot, pydantic.BaseModel)):
        raise pxt.RequestError(
            pxt.ErrorCode.INVALID_ARGUMENT,
            f'{error_prefix}: {fn_name!r} must have a return annotation that is a pydantic.BaseModel subclass; '
            f'got {return_annot!r}',
        )
    return return_annot


def _flush_image(val: Any) -> Any:
    """Flush a PIL image to a temp file and return its local file:// uri; pass other values through."""
    if not isinstance(val, PIL.Image.Image):
        return val
    fmt = image_utils.default_format(val)
    dest = TempStore.create_path(extension=f'.{fmt}')
    image_utils.save(val, dest, fmt)
    return dest.as_uri()


def _single_row(rows: Sequence[Mapping[str, Any]], raise_not_found: bool = False) -> Mapping[str, Any]:
    """The single row of a DML result; error on any other count."""
    if len(rows) == 0 and raise_not_found:
        raise HTTPException(status_code=404, detail='compute() produced no output row (dropped by a view filter)')
    if len(rows) != 1:
        raise HTTPException(
            status_code=500, detail=f'operation returned unexpected row count ({len(rows)}), expected 1'
        )
    return rows[0]


def _at_most_one_row(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return rows (expected to hold at most one element) as a list ([] or [row]); error if it holds more."""
    if len(rows) > 1:
        raise HTTPException(
            status_code=500, detail=f'operation returned unexpected row count ({len(rows)}), expected at most 1'
        )
    return list(rows)


# ColumnType.Type -> json-Schema contentMediaType
# .../*: tell OpenAPI tooling to render the URL as a media link without committing to a specific subtype
_MEDIA_CONTENT_TYPES: dict[ts.ColumnType.Type, str] = {
    ts.ColumnType.Type.IMAGE: 'image/*',
    ts.ColumnType.Type.VIDEO: 'video/*',
    ts.ColumnType.Type.AUDIO: 'audio/*',
    ts.ColumnType.Type.DOCUMENT: 'application/octet-stream',
}


T = TypeVar('T')


class _ResponseMedia:
    """Turns the local media files of one response into urls the client can fetch.

    A local service serves the file from its /media route. A service in a hosted pod has no route a client
    can reach, so it stages the file in the database's home bucket and signs a url for the object; flush()
    finishes those uploads, concurrently, once the response has been built.
    """

    _home_dir: Path
    _sink: PxtStorePartSink | None  # one per request, so its uploads share one store client
    _media_url_base: str  # local service: the /media route's url prefix

    def __init__(self, request: Request, home_dir: Path) -> None:
        self._home_dir = home_dir
        hosted = Env.get().hosted_db()
        if hosted is None:
            self._sink = None
            sample_url = str(request.url_for(_MEDIA_ROUTE_NAME, path='_'))
            self._media_url_base = sample_url[:-1]
        else:
            org, db = hosted
            # its keys fall under uploads/, which the bucket expires
            self._sink = PxtStorePartSink(org, db)

    def url_for(self, rel_path: str) -> str:
        if self._sink is None:
            return f'{self._media_url_base}{urllib.parse.quote(rel_path, safe="/")}'
        # PxtStorePartSink uploads every part as an object of its own
        key = cast(str, self._sink.add_media_file(str(self._home_dir / rel_path)))
        # signed for an hour, so a client has time to fetch the media after reading the response
        return ObjectOps.presigned_url(self._sink.object_uri(key), expiration_seconds=3600)

    def flush(self) -> None:
        if self._sink is not None:
            self._sink.flush()


def _restore_client_names(text: str, uploads: dict[Path, str]) -> str:
    """Replace the temp path of each upload in text with the client's file name, and remove the media directory from
    paths of stored files."""
    text = replace_paths(text, {str(path): client_name for path, client_name in uploads.items()})
    for path, client_name in uploads.items():
        # an error from a table proxy has only the name of the temp file
        text = text.replace(path.name, client_name)
    return text.replace(f'{Env.get().media_dir}{os.sep}', '')


def _unlink_uploads(uploads: dict[Path, str]) -> None:
    for p in uploads:
        try:
            p.unlink(missing_ok=True)
        except Exception:
            _logger.warning(f'failed to delete tmp file: {p}', exc_info=True)


def _run_endpoint_op(
    endpoint_op: Callable[..., T],
    route: _RegisteredRoute,
    kwargs: dict[str, Any],
    uploads: dict[Path, str],
    media: _ResponseMedia,
    telemetry_ctx: telemetry.CtxSnapshot | None = None,
) -> T:
    # a background job runs on an executor thread, so it restores the request's context to join its trace
    ctx_token = telemetry.restore_context(telemetry_ctx)
    try:
        # an operation span, so that the route's work outside its table operation (eg the schema check before an
        # insert) is traced rather than dropped
        with telemetry.span('pixeltable.route', set_current=True, route=route.display_name):
            result = endpoint_op(kwargs, media.url_for)
            # the response carries the urls before the client can fetch them, so the uploads only need to finish here
            media.flush()
        if route.spec.route_type in ('insert', 'update'):
            # the response of any other route can refer to an upload
            _unlink_uploads(uploads)
        return result
    except Exception as e:
        _unlink_uploads(uploads)
        if isinstance(e, pxt.Error):
            raise _http_exception(e, uploads) from e
        raise
    finally:
        telemetry.exit_context(ctx_token)


def _http_exception(e: pxt.Error, uploads: dict[Path, str] | None = None) -> HTTPException:
    """The response for e: its status, its to_dict() as detail, and Retry-After when it has a retry_after.

    The detail has the client's file names in place of the temp paths of uploads.
    """
    detail = e.to_dict()
    for key in ('message', 'cause'):
        if key in detail:
            detail[key] = _restore_client_names(detail[key], uploads or {})
    # Retry-After takes whole seconds
    headers = None if e.retry_after is None else {'Retry-After': str(math.ceil(e.retry_after))}
    return HTTPException(status_code=e.http_status, detail=detail, headers=headers)


class PxtEndpoint:
    # FastAPI publishes an endpoint's __doc__ as its route's OpenAPI description.

    router: FastAPIRouter
    route: _RegisteredRoute
    endpoint_op: Callable[..., Any]

    def __init__(
        self,
        router: FastAPIRouter,
        name: str,
        signature: inspect.Signature,
        route: _RegisteredRoute,
        endpoint_op: Callable[..., Any],
    ) -> None:
        self.router = router
        self.route = route
        self.endpoint_op = endpoint_op

        # FastAPI needs the correct signature and a name
        self.__signature__ = signature
        self.__name__ = name

    @property
    def route_id(self) -> int:
        return self.route.route_id

    @property
    def route_type(self) -> Literal['insert', 'update', 'delete', 'compute', 'query']:
        return self.route.spec.route_type

    def __call__(self, request: Request, **kwargs: Any) -> Any:
        media = _ResponseMedia(request, self.router._home_dir)

        # write out uploads while the request is still alive
        uploads: dict[Path, str] = {}  # temp path -> client's file name, or a description if it has none
        if len(self.route.spec.uploadfile_inputs) > 0:
            # list(...): make sure that the sequence of name/val pairs can't change underneath us
            for input_name, val in list(kwargs.items()):
                # val is None: the request left out a nullable input
                if input_name in self.route.spec.uploadfile_inputs and val is not None:
                    path = self.router._write_to_temp(val)
                    has_name = val.filename is not None and val.filename != ''
                    uploads[path] = val.filename if has_name else f'upload for {input_name!r}'
                    kwargs[input_name] = str(path)

        if self.route.spec.background:
            job_id = self.router._job_ids.new_id()
            job_url = str(request.url_for(self.router._job_route_name, job_id=job_id))
            public_origin = os.environ.get('PIXELTABLE_PUBLIC_ORIGIN')
            if public_origin is not None:
                origin = urllib.parse.urlsplit(public_origin)
                if origin.scheme != 'https' or not origin.netloc or origin.path or origin.query or origin.fragment:
                    raise ValueError('PIXELTABLE_PUBLIC_ORIGIN must be an HTTPS origin')
                job_url = f'{public_origin}{urllib.parse.urlsplit(job_url).path}'
            self.router._submit_job(job_id, self.endpoint_op, self.route, kwargs, uploads, media)
            return BackgroundJobResponse(id=job_id, job_url=job_url)
        else:
            return _run_endpoint_op(self.endpoint_op, self.route, kwargs, uploads, media)


class FastAPIRouter(fastapi.APIRouter):
    """
    A FastAPI `APIRouter` that exposes Pixeltable table operations as HTTP endpoints.

    A `FastAPIRouter` declares routes over Pixeltable tables or models. Use `pxt service` from the CLI
    to run it as a standalone server, or call `bind()` and then `include_router()` to mount it inside
    an existing FastAPI app. Learn more here: [HTTP Serving](https://docs.pixeltable.com/howto/deployment/serving).

    An app can include several routers with background routes if at most one of them is unnamed.
    """

    _executor: ThreadPoolExecutor
    _jobs: dict[str, _Job]  # background requests, keyed by job id
    _jobs_lock: threading.Lock
    _job_ids: _JobIds
    _job_route_name: str  # the name of the route that polls this router's jobs, unique per router name
    _server_root_path: str  # the server's root_path, which uvicorn prepends to scope['raw_path']; '' without forwarding
    _draining: bool  # set by _start_drain(); new background jobs are refused
    _has_run_jobs: bool  # a background job ran; stays set after the job expires from _jobs
    _is_shut_down: bool
    _home_dir: Path
    _allowed_media_dirs: list[Path]
    _engine_cache: dict[str, sql.Engine]  # keyed by SqlExport.db_connect; shared across routes
    _base_path: str | None  # the path the router was bound at; None until bind() runs
    _name: str | None  # the service name; None if no name was provided

    _routes: list[_RegisteredRoute]

    # the table each route serves, keyed by route_id; a route defined against a Table is resolved as soon
    # as it is defined, one defined against a model when the router is bound
    _route_bindings: dict[int, tuple[pxt.Table, int]]

    # the executable query each query route runs, keyed by route_id, and the queries still waiting to be
    # resolved to the tables they run against
    _query_bindings: dict[int, pxt.Query]
    _unbound_queries: dict[int, ModelQuery]

    def __init__(self, *args: Any, name: str | None = None, **kwargs: Any) -> None:
        if name is not None and not catalog.is_valid_identifier(name, allow_hyphens=True):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'FastAPIRouter(): {name!r} is not a valid service name; use letters, digits, underscores and '
                'hyphens, starting with a letter or digit',
            )
        self._name = name
        self._job_route_name = _JOB_STATUS_ROUTE_NAME if name is None else f'{_JOB_STATUS_ROUTE_NAME}.{name}'
        super().__init__(*args, **kwargs)
        self._executor = ThreadPoolExecutor(
            max_workers=_N_BACKGROUND_WORKERS, thread_name_prefix='pxt-serve-background'
        )
        self._jobs = {}
        self._jobs_lock = threading.Lock()
        self._job_ids = _JobIds()
        self._server_root_path = ''
        self._draining = False
        self._has_run_jobs = False
        self._is_shut_down = False
        self._home_dir = Config.get().home.resolve()
        self._allowed_media_dirs = [
            Env.get().media_dir.resolve(),
            Env.get().tmp_dir.resolve(),
            Env.get().file_cache_dir.resolve(),
        ]
        self._engine_cache = {}
        self._routes = []
        self._route_bindings = {}
        self._query_bindings = {}
        self._unbound_queries = {}
        self._base_path = None
        self._register_media_route()
        # Shut down the worker pool when the parent app's lifespan ends. include_router()
        # merges this handler into the app's on_shutdown list, so it fires on app shutdown.
        self.add_event_handler('shutdown', self.__shutdown)
        # A router with unresolved model targets cannot serve. include_router() merges this into the app's
        # on_startup list, so a service that forgot to bind fails to start instead of failing per request.
        self.add_event_handler('startup', self.__check_bound)

    @property
    def name(self) -> str | None:
        """The service name given to the constructor, or None if it was omitted."""
        return self._name

    def route_models(self) -> dict[str, model.TableModelMeta]:
        """The models referenced by routes, keyed by their table names."""
        return {
            route.model_cls.__table_spec__['name']: route.model_cls
            for route in self._routes
            if route.model_cls is not None
        }

    def _validate_model_routes(self, base_path: str = '') -> None:
        """Check that every model a route references describes the table it names under `base_path`."""
        referenced = self.route_models()
        if len(referenced) == 0:
            return  # every route is already resolved to the table it serves
        reason = validate_models(referenced, base_path)
        if reason is not None:
            raise excs.RequestError(excs.ErrorCode.SCHEMA_MISMATCH, reason)

    def service_spec(self, name: str | None = None) -> ServiceSpec:
        """The service this router defines, as a record that can be serialized, stored and compared.

        Args:
            name: The service name to record, for a router that was not constructed with one.
        """
        service_name = self._name if self._name is not None else name
        if service_name is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                'service_spec(): this router has no name; pass one, or construct the router with '
                'FastAPIRouter(name=...)',
            )
        return ServiceSpec(
            name=service_name,
            # the router's own prefix is part of every path it serves, so each route records it
            routes=[
                route.spec.model_copy(update={'path': f'{self.prefix}{route.spec.path}'}) for route in self._routes
            ],
        )

    def bind(self, base_path: str = '') -> None:
        """Resolve every route defined against a model to the table it names under `base_path`.

        A router that defines any of its routes against a model cannot serve until it is bound to an actual table.
        Routes defined against a `Table` are already resolved and are left alone.

        Raises if a table a model names is missing, or if it no longer matches the model that names it.

        Args:
            base_path: The catalog directory the models bind against.
        """
        if self._base_path is not None and self._base_path != base_path:
            raise excs.RequestError(
                excs.ErrorCode.ALREADY_BOUND,
                f'This router is already bound at {self._base_path!r}; it cannot also be bound at {base_path!r}.',
            )

        self._validate_model_routes(base_path)

        for route in self._routes:
            if not route.needs_binding or self._is_bound(route):
                continue
            assert route.model_cls is not None
            if route.spec.route_type == 'query':
                self._query_bindings[route.route_id] = self._media_rewritten(
                    self._unbound_queries[route.route_id].bind(base_path),
                    return_fileresponse=route.spec.return_fileresponse,
                )
            else:
                tbl = route.model_cls._bind(base_path)
                self._route_bindings[route.route_id] = (tbl, tbl.get_metadata()['schema_version'])
        self._base_path = base_path

    def _register_route(
        self,
        target: RouteTarget | None,
        *,
        method: Literal['GET', 'POST'],
        path: str,
        route_type: Literal['insert', 'update', 'delete', 'compute', 'query'],
        defined_path: catalog.TablePath | None,
        inputs: Sequence[str] = (),
        outputs: Sequence[str] = (),
        match_columns: Sequence[str] = (),
        uploadfile_inputs: Sequence[str] = (),
        background: bool = False,
        return_fileresponse: bool = False,
        export_sql: SqlExport | None = None,
        query_fn: str | None = None,
        one_row: bool = False,
        query_cols: Sequence[str] = (),
    ) -> _RegisteredRoute:
        if '{' in path or '}' in path:
            # a path parameter matches the paths of the routes registered after this one
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                f'{path!r}: a route path takes no parameter. A route reads its inputs from the request body '
                'or query string, named by inputs=.',
            )
        if path == _PXT_SEGMENT or path.startswith(f'{_PXT_SEGMENT}/'):
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                f'{path!r}: {_PXT_SEGMENT!r} is reserved for the routes Pixeltable serves itself.',
            )
        is_model = isinstance(target, model.TableModelMeta)
        model_cls = cast(model.TableModelMeta, target) if is_model else None
        tbl = None if is_model else cast(pxt.Table | None, target)
        spec = RouteSpec(
            method=method,
            path=path,
            route_type=route_type,
            model=None if model_cls is None else model_cls.__table_spec__['name'],
            table=None if tbl is None else str(tbl._path()),
            inputs=list(inputs),
            uploadfile_inputs=list(uploadfile_inputs),
            outputs=list(outputs),
            match_columns=list(match_columns),
            background=background,
            return_fileresponse=return_fileresponse,
            one_row=one_row,
            export_sql=None if export_sql is None else export_sql.display_dict(),
            query=query_fn,
        )
        route = _RegisteredRoute(
            route_id=len(self._routes),
            spec=spec,
            display_name=f'{method} {self.prefix}{path}',
            tbl=tbl,
            model_cls=model_cls,
            table_path=defined_path,
            query_cols=tuple(query_cols),
        )
        if background and not any(r.spec.background for r in self._routes):
            # only a router that starts jobs serves the route that polls them: in an application that includes
            # several routers, the others' copies would shadow its path and duplicate it in the schema
            self._register_jobs_route()
        self._routes.append(route)
        if tbl is not None:
            self._route_bindings[route.route_id] = (tbl, tbl.get_metadata()['schema_version'])
        return route

    def _is_bound(self, route: _RegisteredRoute) -> bool:
        """Whether the route has what it needs to serve requests."""
        if route.spec.route_type == 'query':
            return route.route_id in self._query_bindings
        return route.route_id in self._route_bindings

    def _not_bound_error(self, route: _RegisteredRoute) -> HTTPException:
        """The 503 for a request to a route whose model was never resolved to a table."""
        assert route.model_cls is not None
        return HTTPException(
            status_code=503,
            detail=(
                f'route {route.display_name!r} is defined against model `{route.model_cls.__name__}`, '
                'and this router has not been bound; call bind() before serving requests'
            ),
        )

    def _route_binding(self, route_id: int) -> tuple[pxt.Table, int]:
        """The table a route serves. Raises 503 if the router was never bound."""
        binding = self._route_bindings.get(route_id)
        if binding is None:
            raise self._not_bound_error(self._routes[route_id])
        return binding

    def _query_binding(self, route_id: int) -> pxt.Query:
        """The query a query route runs, over the tables it runs against. Raises 503 if the router was never bound."""
        query = self._query_bindings.get(route_id)
        if query is None:
            raise self._not_bound_error(self._routes[route_id])
        return query

    def _media_rewritten(self, query: pxt.Query, *, return_fileresponse: bool) -> pxt.Query:
        """The query with each media-typed select-list column replaced by the file property that is served for it."""
        select_list = query._effective_select_list
        rewritten: list[exprs.Expr] = []
        for e, _ in select_list:
            prop: exprs.ColumnPropertyRef.Property | None = None
            if e.is_column_ref:
                if return_fileresponse and e.col_type.is_media_type():
                    # serve from a local path even if the media file is stored externally
                    prop = exprs.ColumnPropertyRef.Property.LOCALPATH
                elif e.col_type.is_media_type():
                    prop = exprs.ColumnPropertyRef.Property.FILEURL
            if prop is None:
                rewritten.append(e)
            else:
                rewritten.append(exprs.ColumnPropertyRef(cast(exprs.ColumnRef | exprs.ColumnRefByName, e), prop))
        if all(new is old for new, (old, _) in zip(rewritten, select_list)):
            return query
        return query._replace_select_list(rewritten)

    def __check_bound(self) -> None:
        unbound = [route.display_name for route in self._routes if route.needs_binding and not self._is_bound(route)]
        if len(unbound) > 0:
            raise excs.RequestError(
                excs.ErrorCode.NOT_BOUND,
                'This router defines routes against models that are not bound to tables: '
                f'{", ".join(repr(name) for name in unbound)}.\nCall bind() before serving.',
            )

    def add_api_route(self, path: str, *args: Any, **kwargs: Any) -> None:
        """Wrap FastAPI's add_api_route with a duplicate (path, method) check."""
        # FastAPI's APIRoute normalizes methods to uppercase; match its contract.
        new_methods = {m.upper() for m in (kwargs.get('methods') or ['GET'])}
        # FastAPI stores routes under self.prefix + path; compare against the prefixed form
        prefixed_path = self.prefix + path
        for route in self.routes:
            if not isinstance(route, fastapi.routing.APIRoute) or route.path != prefixed_path:
                continue
            if len(overlap := route.methods & new_methods) == 0:
                continue
            conflict = ', '.join(sorted(overlap))
            raise excs.AlreadyExistsError(
                excs.ErrorCode.PATH_ALREADY_EXISTS, f'route already registered: {conflict} {prefixed_path!r}'
            )
        super().add_api_route(path, *args, **kwargs)

    def __shutdown(self) -> None:
        # FastAPI calls this more than once per app shutdown
        if self._is_shut_down:
            return
        self._is_shut_down = True
        if self._has_run_jobs:
            # cancel what we can, to speed up close_threadpool_runtimes()
            for job in list(self._jobs.values()):
                job.future.cancel()
            # a background job ran, so a worker thread has a runtime to close; the calls queue behind the
            # in-flight requests, so that the loops and clients are closed only after workers stop using them
            close_threadpool_runtimes(self._executor, _N_BACKGROUND_WORKERS)
        # wait until in-flight requests are done and won't access _engine_cache
        self._executor.shutdown(wait=True, cancel_futures=True)
        for eng in self._engine_cache.values():
            eng.dispose()
        self._engine_cache.clear()

    def _get_sql_engine(self, db_connect: str) -> sql.Engine:
        eng = self._engine_cache.get(db_connect)
        if eng is None:
            eng = sql.create_engine(db_connect)
            self._engine_cache[db_connect] = eng
        return eng

    def add_compute_route(
        self,
        t: RouteTarget,
        *,
        path: str,
        inputs: ColumnsParam | None = None,
        uploadfile_inputs: ColumnsParam | None = None,
        outputs: ColumnsParam | None = None,
        return_fileresponse: bool = False,
        export_sql: SqlExport | None = None,
        background: bool = False,
    ) -> None:
        """
        Add a POST endpoint that materializes the computed columns of `t` and returns the result.

        The endpoint runs [`Table.compute()`][pixeltable.Table.compute] on the request body without
        persisting anything. This is identical to
        [`add_insert_route()`][pixeltable.serving.FastAPIRouter.add_insert_route], except that no data
        is actually inserted into the table. `t` may be a view; the request body then carries a row for
        the view's base table.

        The response shape follows the target:

        - a base table, or a view whose path has no iterator, produces at most one output row: the
          response is that row as a JSON object, or `null` when a view filter drops the input row
        - a view whose path contains an iterator can produce several rows per input row: the response
          is a JSON array (empty when a filter drops the input row)

        Args:
            t: The table or view over which to compute rows, or the model that defines it.
            path: The URL path for the endpoint.
            inputs: Columns to accept as request fields. Defaults to all non-computed columns
                (of the base table, if `t` is a view). Together with `uploadfile_inputs`, they must include
                every required (non-nullable, non-computed) column that the `outputs` depend on.
            uploadfile_inputs: Columns to accept as
                [`UploadFile`](https://fastapi.tiangolo.com/tutorial/request-files/) fields
                (must be media-typed). These are sent as multipart form data; all other inputs
                become [`Form`](https://fastapi.tiangolo.com/tutorial/request-forms/) fields.
            outputs: Columns to include in the response. Defaults to all columns (including inputs).
                Only these columns and the columns they depend on are computed.
            return_fileresponse: If True, return the single media-typed output column as a
                [`FileResponse`](https://fastapi.tiangolo.com/advanced/custom-response/#fileresponse).
                Requires exactly one media-typed output column, and the computation must produce
                exactly one row: the endpoint returns 404 if the input row is dropped by a view's
                filter, and an error if it produces multiple rows.
            export_sql: If set, export each computed row into an external RDBMS table after the
                computation succeeds. See [`SqlExport`][pixeltable.serving.SqlExport] for the
                target specification and supported `method` values. The exported rows are the
                response body. See [`add_insert_route()`][pixeltable.serving.FastAPIRouter.add_insert_route]
                for the schema-compatibility rules.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run
                the computation in a background thread. Poll `job_url` for the result.
                A poll answers 410 after the instance that ran the job stops.

        Examples:
            JSON request/response (no row stored):

            >>> router.add_compute_route(t, path='/preview', inputs=['prompt'], outputs=['result'])

            ```bash
            curl -X POST http://localhost:8000/preview \\
              -H 'Content-Type: application/json' \\
              -d '{"prompt": "a sunset over the ocean"}'
            # [{"prompt": "a sunset over the ocean", "result": "..."}]
            ```

            Compute the rows of a view `frames` (defined over `t` using `frame_iterator()`) for a
            given base table row:

            >>> router.add_compute_route(frames, path='/frames', outputs=['pos', 'frame'])

            ```bash
            curl -X POST http://localhost:8000/frames \\
              -H 'Content-Type: application/json' \\
              -d '{"video": "http://example.com/clip.mp4"}'
            # [{"pos": 0, "frame": "http://.../media/..."}, {"pos": 1, "frame": "..."}, ...]
            ```

            File upload with `FileResponse`:

            >>> router.add_compute_route(
            ...     t, path='/resize', inputs=['width', 'height'],
            ...     uploadfile_inputs=['image'], outputs=['resized'], return_fileresponse=True,
            ... )

            ```bash
            curl -X POST http://localhost:8000/resize \\
              -F image=@photo.jpg -F width=640 -F height=480 \\
              --output resized.jpg
            # saves the resized image to resized.jpg; no row is inserted into `t`
            ```

            Export each computed row into an external RDBMS table:

            >>> router.add_compute_route(
            ...     t,
            ...     path='/preview',
            ...     inputs=['prompt'],
            ...     outputs=['prompt', 'result'],
            ...     export_sql=SqlExport(
            ...         db_connect='postgresql+psycopg://user:pw@host/analytics',
            ...         table='previews',
            ...     ),
            ... )

            Each successful POST computes the rows and appends them (columns: `prompt`, `result`)
            to `public.previews`. The Pixeltable table is not modified.

            Background processing:

            >>> router.add_compute_route(t, path='/slow', background=True)

            >>> import time
            >>> import httpx
            >>> job = httpx.post('http://localhost:8000/slow', json={'prompt': 'hello'}).json()
            >>> while (status := httpx.get(job['job_url']).json())['status'] == 'pending':
            ...     time.sleep(2)
        """
        target = t
        inputs, uploadfile_inputs, outputs = _col_names(inputs), _col_names(uploadfile_inputs), _col_names(outputs)
        self._add_insert_compute_route(
            target,
            path=path,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            return_fileresponse=return_fileresponse,
            export_sql=export_sql,
            background=background,
            route_type='compute',
        )

    def add_insert_route(
        self,
        t: RouteTarget,
        *,
        path: str,
        inputs: ColumnsParam | None = None,
        uploadfile_inputs: ColumnsParam | None = None,
        outputs: ColumnsParam | None = None,
        return_fileresponse: bool = False,
        export_sql: SqlExport | None = None,
        background: bool = False,
    ) -> None:
        """
        Add a POST endpoint that inserts a single row into `t` and returns the resulting row.

        The request body contains the input column values as JSON fields (or as
        [multipart form data](https://fastapi.tiangolo.com/tutorial/request-files/) when
        `uploadfile_inputs` is used). The response is a JSON object with the output column values,
        or a [`FileResponse`](https://fastapi.tiangolo.com/advanced/custom-response/#fileresponse)
        when `return_fileresponse=True`.

        Args:
            t: The table to insert into, or the model that defines it.
            path: The URL path for the endpoint.
            inputs: Columns to accept as request fields. Defaults to all non-computed columns. Together with
                `uploadfile_inputs`, they must include every required (non-nullable, non-computed) column.
            uploadfile_inputs: Columns to accept as
                [`UploadFile`](https://fastapi.tiangolo.com/tutorial/request-files/) fields
                (must be media-typed). These are sent as multipart form data; all other inputs
                become [`Form`](https://fastapi.tiangolo.com/tutorial/request-forms/) fields.
            outputs: Columns to include in the response. Defaults to all columns (including inputs).
            return_fileresponse: If True, return the single media-typed output column as a
                [`FileResponse`](https://fastapi.tiangolo.com/advanced/custom-response/#fileresponse).
                Requires exactly one media-typed output column.
            export_sql: If set, export each inserted row into an external RDBMS table after the
                Pixeltable insert succeeds. See [`SqlExport`][pixeltable.serving.SqlExport] for
                the target specification and supported `method` values.

                The row written is the response body: same columns as `outputs`, with media-typed
                columns rendered as URL strings (so the corresponding target columns must be
                string-typed).

                Schema compatibility against the response columns is validated once at
                registration time; the target table must already exist or registration fails.
                Mutually exclusive with `return_fileresponse`. Compatible with `background=True`
                (the SQL write runs in the worker thread).

                Note: when paired with `method='update'`, a Pixeltable insert triggers a
                target-side update -- this is intentional, supporting the append-only-source /
                current-state-view pattern.

                If the external write fails after the Pixeltable insert has already succeeded,
                the request fails with HTTP 500; no rollback is performed.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run
                the insert in a background thread. Poll `job_url` for the result.
                A poll answers 410 after the instance that ran the job stops.
                Mutually exclusive with `return_fileresponse`.

        Examples:
            JSON request/response:

            >>> router.add_insert_route(t, path='/generate', inputs=['prompt'], outputs=['result'])

            ```bash
            curl -X POST http://localhost:8000/generate \\
              -H 'Content-Type: application/json' \\
              -d '{"prompt": "a sunset over the ocean"}'
            # {"prompt": "a sunset over the ocean", "result": "..."}
            ```

            File upload with `FileResponse`:

            >>> router.add_insert_route(
            ...     t, path='/resize', inputs=['width', 'height'],
            ...     uploadfile_inputs=['image'], outputs=['resized'], return_fileresponse=True,
            ... )

            ```bash
            curl -X POST http://localhost:8000/resize \\
              -F image=@photo.jpg -F width=640 -F height=480 \\
              --output resized.jpg
            # saves the resized image to resized.jpg
            ```

            Export each inserted row into an external RDBMS table:

            >>> router.add_insert_route(
            ...     t,
            ...     path='/generate',
            ...     inputs=['prompt'],
            ...     outputs=['prompt', 'result'],
            ...     export_sql=SqlExport(
            ...         db_connect='postgresql+psycopg://user:pw@host/analytics',
            ...         table='generations',
            ...         db_schema='public',
            ...     ),
            ... )

            Each successful POST inserts a row into the Pixeltable table and then inserts the
            same row (columns: `prompt`, `result`) to `public.generations` in the target database.

            Background processing:

            >>> router.add_insert_route(t, path='/slow', background=True)

            >>> import time
            >>> import httpx
            >>> job = httpx.post('http://localhost:8000/slow', json={'prompt': 'hello'}).json()
            >>> while (status := httpx.get(job['job_url']).json())['status'] == 'pending':
            ...     time.sleep(2)
        """
        target = t
        inputs, uploadfile_inputs, outputs = _col_names(inputs), _col_names(uploadfile_inputs), _col_names(outputs)
        self._add_insert_compute_route(
            target,
            path=path,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            return_fileresponse=return_fileresponse,
            export_sql=export_sql,
            background=background,
            route_type='insert',
        )

    def _add_insert_compute_route(
        self,
        target: RouteTarget,
        *,
        path: str,
        inputs: list[str] | None,
        uploadfile_inputs: list[str] | None,
        outputs: list[str] | None,
        return_fileresponse: bool,
        export_sql: SqlExport | None,
        background: bool,
        route_type: Literal['insert', 'compute'],
    ) -> None:
        """Shared implementation of add_insert_route()/add_compute_route()."""
        error_prefix = f'add_{route_type}_route()'
        defined_path = _route_table_path(target)
        _, input_col_names, output_col_names, cols_by_name = self._validate_dml_args(
            target,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            return_fileresponse=return_fileresponse,
            background=background,
            error_prefix=error_prefix,
            route_type=route_type,
        )
        uploadfile_inputs = uploadfile_inputs or []
        output_cols = [cols_by_name[name] for name in output_col_names]
        _check_route_output_schema(output_cols, error_prefix)
        json_output_col_names = [n for n in output_col_names if cols_by_name[n].col_type.is_json_type()]

        sql_exporter = self._make_schema_sql_exporter(
            export_sql,
            return_fileresponse=return_fileresponse,
            schema={name: cols_by_name[name].col_type for name in output_col_names},
            error_prefix=error_prefix,
        )

        path_str = ''.join(el.capitalize() for el in path.split('/') if len(el) > 0)
        output_model = self._create_model(f'{path_str}Response', output_cols=output_cols)

        # a compute route for a view whose path contains an iterator can produce multiple rows
        array_response = route_type == 'compute' and not return_fileresponse and defined_path.has_iterator()

        def rows_processor(rows: Sequence[Mapping[str, Any]], url_for_media: Callable[[str], str]) -> Any:
            if return_fileresponse or route_type == 'insert':
                rows = [_single_row(rows, raise_not_found=route_type == 'compute')]
            elif not array_response:
                rows = _at_most_one_row(rows)
            for row in rows:
                for name in json_output_col_names:
                    _check_json_value_servable(row.get(name), name)
            output = self._create_output(rows, output_col_names, output_model, return_fileresponse, url_for_media)
            if return_fileresponse:
                return output
            assert isinstance(output, list)
            if sql_exporter is not None:
                for result in output:
                    assert isinstance(result, pydantic.BaseModel)
                    sql_exporter.export_row(result)
            if array_response:
                return output
            # single object: the one row, or null when a view filter dropped the input row
            return output[0] if len(output) > 0 else None

        response_model: Any
        if array_response:
            response_model = list[output_model]  # type: ignore[valid-type]
        elif route_type == 'compute':
            # a non-iterator compute can return null when a filter drops the row
            response_model = output_model | None
        else:
            response_model = output_model

        self._add_dml_route(
            target,
            path=path,
            pk_col_names=[],
            input_col_names=input_col_names,
            output_col_names=output_col_names,
            uploadfile_inputs=uploadfile_inputs,
            return_fileresponse=return_fileresponse,
            background=background,
            export_sql=export_sql,
            endpoint_name=f'{route_type}_{path.strip("/").replace("/", "_") or "root"}',
            rows_processor=rows_processor,
            response_model=response_model,
            route_type=route_type,
        )

    def compute_route(
        self,
        t: RouteTarget,
        *,
        path: str,
        inputs: ColumnsParam | None = None,
        uploadfile_inputs: ColumnsParam | None = None,
        outputs: ColumnsParam | None = None,
        export_sql: SqlExport | None = None,
        background: bool = False,
    ) -> Callable[[Callable[..., pydantic.BaseModel]], Callable[..., pydantic.BaseModel]]:
        """
        Decorator that registers a POST endpoint that materializes the computed columns of `t` and
        passes the resulting rows to the decorated function.

        The endpoint runs [`Table.compute()`][pixeltable.Table.compute] on the request body
        and passes the materialized rows to the decorated function, whose return value (a pydantic
        model) is the HTTP response. This is identical to
        [`insert_route()`][pixeltable.serving.FastAPIRouter.insert_route], except that no data is
        actually inserted into the table.

        `t` may be a view; the request body then carries a row for the view's base table, and the
        decorated function receives the view's output rows for that input row (zero if the view's
        filter drops it, several if an iterator view fans it out).

        The decorated function can take one of two forms:

        - Per-column: one keyword-only parameter per output column (`def fn(*, caption: str, ...)`).
          The computation must produce exactly one row; the endpoint returns 404 if the input row
          is dropped by a view's filter, and an error if it fans out to multiple rows.
        - Batch: a single parameter annotated `list[M]`, with `M` a pydantic model that has one
          field per output column (`def fn(rows: list[FrameRow])`). The function is called with all
          output rows -- including an empty list -- and can aggregate them into a single response.
          Only allowed when `t`'s path contains an iterator (the only case that can produce multiple
          rows); on a base table or a non-iterator view, use the per-column form.

        In both forms, media-typed outputs (image, video, audio, document) are delivered as `/media/`
        URL strings -- annotate them as `str` (or `str | None` if the column is nullable).

        Args:
            t: The table or view over which to compute rows, or the model that defines it.
            path: The URL path for the endpoint.
            inputs: Columns to accept as request fields. Defaults to all non-computed columns
                (of the base table, if `t` is a view). Together with `uploadfile_inputs`, they must include
                every required (non-nullable, non-computed) column that the `outputs` depend on.
            uploadfile_inputs: Columns to accept as
                [`UploadFile`](https://fastapi.tiangolo.com/tutorial/request-files/) fields
                (must be media-typed). These are sent as multipart form data; all other inputs
                become [`Form`](https://fastapi.tiangolo.com/tutorial/request-forms/) fields.
            outputs: Columns from the computed rows to pass to the decorated function.
                Defaults to all columns (including inputs). Only these columns and the columns they
                depend on are computed.
            export_sql: If set, export the decorated function's return value into an external
                RDBMS table after the computation succeeds. See
                [`SqlExport`][pixeltable.serving.SqlExport] for the target specification and
                supported `method` values. See
                [`@insert_route`][pixeltable.serving.FastAPIRouter.insert_route] for the schema-compatibility rules.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run
                the computation plus post-processing in a background thread. Poll `job_url` for the
                result; the decorated function's return value is delivered as the job result.
                A poll answers 410 after the instance that ran the job stops.

        Examples:
            Per-column form:

            >>> class PreviewResponse(pydantic.BaseModel):
            ...     caption: str
            ...     score: float
            ...
            ... @router.compute_route(
            ...     t, path='/preview', inputs=['prompt'], outputs=['caption', 'score'],
            ... )
            ... def format_response(*, caption: str, score: float) -> PreviewResponse:
            ...     return PreviewResponse(caption=caption.strip(), score=round(score, 3))

            ```bash
            curl -X POST http://localhost:8000/preview \\
              -H 'Content-Type: application/json' \\
              -d '{"prompt": "a sunset over the ocean"}'
            # {"caption": "orange sky above calm water", "score": 0.932}
            ```

            Nothing is inserted into `t`; the computed row is passed only to `format_response`.

            Batch form, aggregating the rows of a view `frames` (defined over `t` using
            `frame_iterator()`) for a given base table row:

            >>> class FrameRow(pydantic.BaseModel):
            ...     pos: int
            ...     frame: str
            ...
            ... class FramesResponse(pydantic.BaseModel):
            ...     n_frames: int
            ...     frame_urls: list[str]
            ...
            ... @router.compute_route(frames, path='/frames', outputs=['pos', 'frame'])
            ... def summarize(rows: list[FrameRow]) -> FramesResponse:
            ...     return FramesResponse(n_frames=len(rows), frame_urls=[r.frame for r in rows])

            Export the post-processed response into an external RDBMS table:

            >>> @router.compute_route(
            ...     t, path='/preview', inputs=['prompt'], outputs=['caption', 'score'],
            ...     export_sql=SqlExport(
            ...         db_connect='postgresql+psycopg://user:pw@host/analytics',
            ...         table='preview_captions',
            ...     ),
            ... )
            ... def format_response(*, caption: str, score: float) -> PreviewResponse:
            ...     return PreviewResponse(caption=caption.strip(), score=round(score, 3))

            Each successful POST computes the row and appends the response (fields `caption`,
            `score`) to `preview_captions`. The Pixeltable table is not modified.
        """
        target = t
        inputs, uploadfile_inputs, outputs = _col_names(inputs), _col_names(uploadfile_inputs), _col_names(outputs)
        return self._insert_compute_route(
            target,
            path=path,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            export_sql=export_sql,
            background=background,
            route_type='compute',
        )

    def insert_route(
        self,
        t: RouteTarget,
        *,
        path: str,
        inputs: ColumnsParam | None = None,
        uploadfile_inputs: ColumnsParam | None = None,
        outputs: ColumnsParam | None = None,
        export_sql: SqlExport | None = None,
        background: bool = False,
    ) -> Callable[[Callable[..., pydantic.BaseModel]], Callable[..., pydantic.BaseModel]]:
        """
        Decorator that registers a POST endpoint performing a `Table.insert()` followed by user-defined post-processing.

        The request body carries the input column values (JSON, or multipart form data when `uploadfile_inputs` is
        used). After inserting the row, the decorated function is called with the requested output columns as
        keyword arguments (parameter names and Pixeltable types must match `outputs`). Its return value must be a
        Pydantic model and is returned as the HTTP response body.

        Media-typed outputs (image, video, audio, document) are delivered to the function as `/media/` URL
        strings -- annotate those parameters as `str` (or `str | None` if the column is nullable), not as
        `pxt.Image` / `pxt.Video` / etc.

        Args:
            t: The table to insert into, or the model that defines it.
            path: The URL path for the endpoint.
            inputs: Columns to accept as request fields. Defaults to all non-computed columns. Together with
                `uploadfile_inputs`, they must include every required (non-nullable, non-computed) column.
            uploadfile_inputs: Columns to accept as
                [`UploadFile`](https://fastapi.tiangolo.com/tutorial/request-files/) fields
                (must be media-typed). These are sent as multipart form data; all other inputs
                become [`Form`](https://fastapi.tiangolo.com/tutorial/request-forms/) fields.
            outputs: Columns from the inserted row to pass to the decorated function as keyword
                arguments. Defaults to all columns.
            export_sql: If set, export the decorated function's return value into an external
                RDBMS table after the Pixeltable insert succeeds. See
                [`SqlExport`][pixeltable.serving.SqlExport] for the target specification and
                supported `method` values.

                The row written is the user function's pydantic return value (its fields, not the
                source columns), so the target table schema must match those fields. Media-typed
                fields are modeled as strings (URL form).

                Schema compatibility is validated once at registration time; the target table
                must already exist or registration fails. Compatible with `background=True` (the
                SQL write runs in the worker thread).

                If the external write fails after the Pixeltable insert has already succeeded,
                the request fails with HTTP 500; no rollback is performed.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run
                the insert plus post-processing in a background thread. Poll `job_url` for the
                result; the decorated function's return value is delivered as the job result.
                A poll answers 410 after the instance that ran the job stops.

        Examples:
            >>> class GenerateResponse(pydantic.BaseModel):
            ...     caption: str
            ...     score: float
            ...
            ... @router.insert_route(
            ...     t, path='/generate', inputs=['prompt'], outputs=['caption', 'score'], background=False
            ... )
            ... def format_response(*, caption: str, score: float) -> GenerateResponse:
            ...     return GenerateResponse(caption=caption.strip(), score=round(score, 3))

            ```bash
            curl -X POST http://localhost:8000/generate \\
              -H 'Content-Type: application/json' \\
              -d '{"prompt": "a sunset over the ocean"}'
            # {"caption": "orange sky above calm water", "score": 0.932}
            ```

            Export the post-processed response into an external RDBMS table:

            >>> @router.insert_route(
            ...     t, path='/generate', inputs=['prompt'], outputs=['caption', 'score'],
            ...     export_sql=SqlExport(
            ...         db_connect='postgresql+psycopg://user:pw@host/analytics',
            ...         table='captions',
            ...     ),
            ... )
            ... def format_response(*, caption: str, score: float) -> GenerateResponse:
            ...     return GenerateResponse(caption=caption.strip(), score=round(score, 3))

            Each successful POST inserts a row into the Pixeltable table and then appends a row
            with columns `caption`, `score` (the response model fields) to `captions`.
        """
        target = t
        inputs, uploadfile_inputs, outputs = _col_names(inputs), _col_names(uploadfile_inputs), _col_names(outputs)
        return self._insert_compute_route(
            target,
            path=path,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            export_sql=export_sql,
            background=background,
            route_type='insert',
        )

    def _insert_compute_route(
        self,
        target: RouteTarget,
        *,
        path: str,
        inputs: list[str] | None,
        uploadfile_inputs: list[str] | None,
        outputs: list[str] | None,
        export_sql: SqlExport | None,
        background: bool,
        route_type: Literal['insert', 'compute'],
    ) -> Callable[[Callable[..., pydantic.BaseModel]], Callable[..., pydantic.BaseModel]]:
        """Shared implementation of insert_route()/compute_route()."""
        error_prefix = f'{route_type}_route()'
        defined_path = _route_table_path(target)
        _, input_col_names, output_col_names, cols_by_name = self._validate_dml_args(
            target,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            return_fileresponse=False,
            background=background,
            error_prefix=error_prefix,
            route_type=route_type,
        )
        uploadfile_inputs = uploadfile_inputs or []

        def decorator(user_fn: Callable[..., pydantic.BaseModel]) -> Callable[..., pydantic.BaseModel]:
            output_schema = {col_name: cols_by_name[col_name].col_type for col_name in output_col_names}
            # a compute_route() function can take the entire batch of computed rows instead of per-column
            # values of a single row; the two forms are distinguished by the function signature
            batch_row_model = (
                self._batch_row_model(user_fn, error_prefix=error_prefix) if route_type == 'compute' else None
            )
            batch_param_name: str | None = None
            if batch_row_model is not None:
                if not defined_path.has_iterator():
                    raise pxt.RequestError(
                        pxt.ErrorCode.UNSUPPORTED_OPERATION,
                        f'{error_prefix}: the batch form (a single list[M] parameter) requires a view whose path '
                        'contains an iterator; this target produces at most one row, so use one keyword-only '
                        'parameter per output column',
                    )
                batch_param_name, response_model = self._validate_batch_fn(
                    user_fn, batch_row_model, output_schema=output_schema, error_prefix=error_prefix
                )
            else:
                response_model = self._validate_per_column_fn(
                    user_fn, output_schema=output_schema, error_prefix=error_prefix
                )

            sql_exporter = self._make_model_sql_exporter(
                export_sql, response_model=response_model, error_prefix=error_prefix
            )

            def rows_processor(rows: Sequence[Mapping[str, Any]], url_for_media: Callable[[str], str]) -> Any:
                if batch_row_model is None:
                    rows = [_single_row(rows, raise_not_found=route_type == 'compute')]
                output_rows = [
                    # compute() returns image outputs in-memory; flush them so they convert to /media URLs
                    {name: self._convert_media_val(_flush_image(row[name]), url_for_media) for name in output_col_names}
                    for row in rows
                ]

                result: Any
                if batch_row_model is not None:
                    assert batch_param_name is not None
                    result = user_fn(**{batch_param_name: [batch_row_model(**row) for row in output_rows]})
                else:
                    assert len(output_rows) == 1
                    result = user_fn(**output_rows[0])
                if sql_exporter is not None:
                    sql_exporter.export_row(result)
                return result

            self._add_dml_route(
                target,
                path=path,
                pk_col_names=[],
                input_col_names=input_col_names,
                output_col_names=output_col_names,
                uploadfile_inputs=uploadfile_inputs,
                return_fileresponse=False,
                background=background,
                export_sql=export_sql,
                endpoint_name=f'{route_type}_{path.strip("/").replace("/", "_") or "root"}',
                rows_processor=rows_processor,
                response_model=response_model,
                route_type=route_type,
            )
            return user_fn

        return decorator

    def add_update_route(
        self,
        t: RouteTarget,
        *,
        path: str,
        inputs: ColumnsParam | None = None,
        uploadfile_inputs: ColumnsParam | None = None,
        outputs: ColumnsParam | None = None,
        return_fileresponse: bool = False,
        export_sql: SqlExport | None = None,
        background: bool = False,
    ) -> None:
        """
        Add a POST endpoint that updates a single row in `t` and returns the updated row.
        The row to update is identified by its primary key, which must be included in the
        request body alongside the input column values. The update is performed via a
        single-row [`batch_update()`][pixeltable.Table.batch_update] call, using the primary
        key columns to identify the row and the columns referenced in `inputs` as the values
        to set.

        The request body contains values for the primary key columns plus the input columns
        as JSON fields (or as [multipart form data](https://fastapi.tiangolo.com/tutorial/request-files/)
        when `uploadfile_inputs` is used). The response is a JSON object with the output column values, or a
        [`FileResponse`](https://fastapi.tiangolo.com/advanced/custom-response/#fileresponse)
        when `return_fileresponse=True`.

        A media-typed column (image, video, audio, document) in `inputs` is a URL string. If the URL
        can't be downloaded, the request fails and the row keeps its values.

        Args:
            t: The table to update, or the model that defines it.
            path: The URL path for the endpoint.
            inputs: Columns to accept as request fields, excluding primary key columns. Defaults to
                all non-computed, non-primary-key, non-media columns, or to none if `uploadfile_inputs` is set;
                list a media column to accept it. A request that leaves out a nullable input sets it to null.
            uploadfile_inputs: Columns to accept as
                [`UploadFile`](https://fastapi.tiangolo.com/tutorial/request-files/) fields
                (must be media-typed). These are sent as multipart form data; all other inputs
                become [`Form`](https://fastapi.tiangolo.com/tutorial/request-forms/) fields.
            outputs: Columns to include in the response. Defaults to all columns (including
                inputs).
            return_fileresponse: If True, return the single media-typed output column as a
                [`FileResponse`](https://fastapi.tiangolo.com/advanced/custom-response/#fileresponse).
                Requires exactly one media-typed output column.
            export_sql: If set, export each updated row into an external RDBMS table after the
                Pixeltable update succeeds. See [`SqlExport`][pixeltable.serving.SqlExport] for
                the target specification and supported `method` values.

                The row written is the response body: same columns as `outputs`, with media-typed
                columns rendered as URL strings (so the corresponding target columns must be
                string-typed).

                Schema compatibility is validated once at registration time; the target table
                must already exist or registration fails. Mutually exclusive with
                `return_fileresponse`. Compatible with `background=True`.

                Note: with `method='insert'` (the default), every update appends a new row to the
                target table -- the target acts as an audit log, not a current-state view. Use
                `method='update'` to keep the target as a current-state view keyed on the
                target's primary key.

                If the external write fails after the Pixeltable update has already succeeded,
                the request fails with HTTP 500; no rollback is performed.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run
                the update in a background thread. Poll `job_url` for the result.
                A poll answers 410 after the instance that ran the job stops.
                Mutually exclusive with `return_fileresponse`.

        Examples:
            JSON request/response (table has primary key `id`):

            >>> router.add_update_route(t, path='/update', inputs=['prompt'], outputs=['prompt', 'result'])

            ```bash
            curl -X POST http://localhost:8000/update \\
              -H 'Content-Type: application/json' \\
              -d '{"id": 1, "prompt": "a sunset over the ocean"}'
            # {"prompt": "a sunset over the ocean", "result": "..."}
            ```

            Append every update to an external audit table:

            >>> router.add_update_route(
            ...     t, path='/update', inputs=['prompt'], outputs=['id', 'prompt', 'result'],
            ...     export_sql=SqlExport(
            ...         db_connect='postgresql+psycopg://user:pw@host/analytics',
            ...         table='update_log',
            ...     ),
            ... )

            Background processing:

            >>> router.add_update_route(t, path='/slow-update', background=True)

            >>> import time
            >>> import httpx
            >>> job = httpx.post('http://localhost:8000/slow-update', json={'id': 1, 'prompt': 'hello'}).json()
            >>> while (status := httpx.get(job['job_url']).json())['status'] == 'pending':
            ...     time.sleep(2)
        """
        target = t
        inputs, uploadfile_inputs, outputs = _col_names(inputs), _col_names(uploadfile_inputs), _col_names(outputs)
        pk_col_names, input_col_names, output_col_names, cols_by_name = self._validate_dml_args(
            target,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            return_fileresponse=return_fileresponse,
            background=background,
            error_prefix='add_update_route()',
            route_type='update',
        )
        upload_col_names = uploadfile_inputs or []
        output_cols = [cols_by_name[name] for name in output_col_names]
        _check_route_output_schema(output_cols, 'add_update_route()')
        json_output_col_names = [n for n in output_col_names if cols_by_name[n].col_type.is_json_type()]

        sql_exporter = self._make_schema_sql_exporter(
            export_sql,
            return_fileresponse=return_fileresponse,
            schema={name: cols_by_name[name].col_type for name in output_col_names},
            error_prefix='add_update_route()',
        )

        path_str = ''.join(el.capitalize() for el in path.split('/') if len(el) > 0)
        update_response_model = self._create_model(f'{path_str}Response', output_cols=output_cols)

        def rows_processor(rows: Sequence[Mapping[str, Any]], url_for_media: Callable[[str], str]) -> Any:
            row = _single_row(rows)
            for name in json_output_col_names:
                _check_json_value_servable(row.get(name), name)
            output = self._create_output(
                [row], output_col_names, update_response_model, return_fileresponse, url_for_media
            )
            result = output[0] if isinstance(output, list) else output
            if sql_exporter is not None:
                assert isinstance(result, pydantic.BaseModel)
                sql_exporter.export_row(result)
            return result

        self._add_dml_route(
            target,
            path=path,
            pk_col_names=pk_col_names,
            input_col_names=input_col_names,
            output_col_names=output_col_names,
            uploadfile_inputs=upload_col_names,
            return_fileresponse=return_fileresponse,
            background=background,
            export_sql=export_sql,
            endpoint_name=f'update_{path.strip("/").replace("/", "_") or "root"}',
            rows_processor=rows_processor,
            response_model=update_response_model,
            route_type='update',
        )

    def update_route(
        self,
        t: RouteTarget,
        *,
        path: str,
        inputs: ColumnsParam | None = None,
        uploadfile_inputs: ColumnsParam | None = None,
        outputs: ColumnsParam | None = None,
        export_sql: SqlExport | None = None,
        background: bool = False,
    ) -> Callable[[Callable[..., pydantic.BaseModel]], Callable[..., pydantic.BaseModel]]:
        """
        Decorator that registers a POST endpoint performing a `Table.batch_update()` followed by
        user-defined post-processing.

        The request body carries values for the primary key columns (to identify the row) plus the
        input column values as JSON fields. After updating the row, the decorated function is called
        with the requested output columns as keyword arguments (parameter names and Pixeltable types
        must match `outputs`). Its return value must be a Pydantic model and is returned as the HTTP
        response body.

        Media-typed outputs (image, video, audio, document) are delivered to the function as `/media/` URL
        strings -- annotate those parameters as `str` (or `str | None` if the column is nullable), not as
        `pxt.Image` / `pxt.Video` / etc.

        If the row does not exist, the endpoint returns HTTP 404 without calling the decorated
        function.

        Primary key columns cannot be used as `inputs`: they are always part of the request body for
        row identification. A media-typed column (image, video, audio, document) in `inputs` is a URL
        string.

        Args:
            t: The table to update, or the model that defines it.
            path: The URL path for the endpoint.
            inputs: Columns to accept as update fields. Defaults to all non-computed, non-primary-key,
                non-media columns, or to none if `uploadfile_inputs` is set; list a media column to accept
                it. A request that leaves out a nullable input sets it to null.
            uploadfile_inputs: Columns to accept as
                [`UploadFile`](https://fastapi.tiangolo.com/tutorial/request-files/) fields
                (must be media-typed). These are sent as multipart form data; all other inputs
                become [`Form`](https://fastapi.tiangolo.com/tutorial/request-forms/) fields.
            outputs: Columns from the updated row to pass to the decorated function as keyword
                arguments. Defaults to all columns.
            export_sql: If set, export the decorated function's return value into an external
                RDBMS table after the Pixeltable update succeeds. See
                [`SqlExport`][pixeltable.serving.SqlExport] for the target specification and
                supported `method` values.

                The row written is the user function's pydantic return value (its fields, not the
                source columns), so the target table schema must match those fields. Media-typed
                fields are modeled as strings (URL form).

                Schema compatibility is validated once at registration time; the target table
                must already exist or registration fails. Compatible with `background=True`.

                Note: with `method='insert'` (the default), every update appends a new row to the
                target table -- the target acts as an audit log, not a current-state view. Use
                `method='update'` to keep the target as a current-state view keyed on the
                target's primary key.

                If the external write fails after the Pixeltable update has already succeeded,
                the request fails with HTTP 500; no rollback is performed.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run the
                update plus post-processing in a background thread. Poll `job_url` for the result;
                the decorated function's return value is delivered as the job result.
                A poll answers 410 after the instance that ran the job stops.

        Examples:
            >>> class ItemResponse(pydantic.BaseModel):
            ...     id: int
            ...     summary: str
            ...     score: float
            ...
            ... @router.update_route(
            ...     t, path='/update', inputs=['text'], outputs=['id', 'text', 'score']
            ... )
            ... def format_response(*, id: int, text: str, score: float) -> ItemResponse:
            ...     return ItemResponse(id=id, summary=text[:100], score=round(score, 3))

            ```bash
            curl -X POST http://localhost:8000/update \\
              -H 'Content-Type: application/json' \\
              -d '{"id": 42, "text": "new content"}'
            # {"id": 42, "summary": "new content", "score": 0.871}
            ```

            Append every post-processed update into an external audit table:

            >>> @router.update_route(
            ...     t, path='/update', inputs=['text'], outputs=['id', 'text', 'score'],
            ...     export_sql=SqlExport(
            ...         db_connect='postgresql+psycopg://user:pw@host/analytics',
            ...         table='item_log',
            ...     ),
            ... )
            ... def format_response(*, id: int, text: str, score: float) -> ItemResponse:
            ...     return ItemResponse(id=id, summary=text[:100], score=round(score, 3))

            Background processing:

            >>> @router.update_route(t, path='/slow-update', background=True)
            ... def format_response(*, id: int, result: str) -> MyResponse:
            ...     return MyResponse(id=id, result=result.strip())

            >>> import time
            >>> import httpx
            >>> job = httpx.post('http://localhost:8000/slow-update', json={'id': 1, 'text': 'hello'}).json()
            >>> while (status := httpx.get(job['job_url']).json())['status'] == 'pending':
            ...     time.sleep(2)
        """
        target = t
        inputs, uploadfile_inputs, outputs = _col_names(inputs), _col_names(uploadfile_inputs), _col_names(outputs)
        pk_col_names, input_col_names, output_col_names, cols_by_name = self._validate_dml_args(
            target,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            return_fileresponse=False,
            background=background,
            error_prefix='update_route()',
            route_type='update',
        )
        upload_col_names = uploadfile_inputs or []

        def decorator(user_fn: Callable[..., pydantic.BaseModel]) -> Callable[..., pydantic.BaseModel]:
            response_model = self._validate_per_column_fn(
                user_fn,
                output_schema={col_name: cols_by_name[col_name].col_type for col_name in output_col_names},
                error_prefix='update_route()',
            )

            sql_exporter = self._make_model_sql_exporter(
                export_sql, response_model=response_model, error_prefix='update_route()'
            )

            def rows_processor(rows: Sequence[Mapping[str, Any]], url_for_media: Callable[[str], str]) -> Any:
                row = _single_row(rows)
                kwargs = {name: self._convert_media_val(row[name], url_for_media) for name in output_col_names}
                result = user_fn(**kwargs)
                if sql_exporter is not None:
                    sql_exporter.export_row(result)
                return result

            self._add_dml_route(
                target,
                path=path,
                pk_col_names=pk_col_names,
                input_col_names=input_col_names,
                output_col_names=output_col_names,
                uploadfile_inputs=upload_col_names,
                return_fileresponse=False,
                background=background,
                export_sql=export_sql,
                endpoint_name=f'update_{path.strip("/").replace("/", "_") or "root"}',
                rows_processor=rows_processor,
                response_model=response_model,
                route_type='update',
            )
            return user_fn

        return decorator

    def add_delete_route(
        self, t: RouteTarget, *, path: str, match_columns: ColumnsParam | None = None, background: bool = False
    ) -> None:
        """
        Add a POST endpoint that deletes rows from `t` matching the given match column values.

        The request body contains the match column values as JSON fields. The endpoint deletes every row
        where each match column equals the provided value, and returns the number of rows affected.

        Args:
            t: The table to delete from, or the model that defines it.
            path: The URL path for the endpoint.
            match_columns: Columns to match on (AND-ed equality). Defaults to the table's primary key.
                Must be non-empty.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run the
                operation in a background thread. Poll `job_url` for the result.
                A poll answers 410 after the instance that ran the job stops.

        Examples:
            >>> router.add_delete_route(t, path='/delete')

            ```bash
            curl -X POST http://localhost:8000/delete \\
              -H 'Content-Type: application/json' \\
              -d '{"id": 42}'
            # {"num_rows": 1}
            ```
        """
        target = t
        defined_path = _route_table_path(target)
        kind = _path_kind(defined_path)
        if kind != 'table':
            raise _route_target_error('add_delete_route()', 'delete from', defined_path, is_write=True)

        # a new name, not a reassignment: the endpoint below closes over it, and a closure sees a parameter's
        # declared type rather than what it was narrowed to
        match_col_names = _col_names(match_columns)
        if match_col_names is not None:
            match_col_names = [fold_identifier(name) for name in match_col_names]
        if match_col_names is None:
            pk = [c.name for c in defined_path.column_md() if c.is_pk and c.name is not None]
            if not pk:
                raise pxt.RequestError(
                    pxt.ErrorCode.UNSUPPORTED_OPERATION,
                    'add_delete_route(): table has no primary key; specify `match_columns` explicitly',
                )
            match_col_names = pk
        if len(match_col_names) == 0:
            raise pxt.RequestError(
                pxt.ErrorCode.MISSING_REQUIRED, 'add_delete_route(): `match_columns` must be non-empty'
            )
        cols_by_name = {col.name: col for col in defined_path.column_md() if col.name is not None}
        for name in match_col_names:
            if name not in cols_by_name:
                raise pxt.NotFoundError(pxt.ErrorCode.COLUMN_NOT_FOUND, f'add_delete_route(): unknown column {name!r}')

        endpoint_model: type[pydantic.BaseModel] = BackgroundJobResponse if background else DeleteResponse

        route = self._register_route(
            target,
            method='POST',
            path=path,
            route_type='delete',
            defined_path=defined_path,
            match_columns=match_col_names,
            background=background,
        )

        def run_delete(
            row_kwargs: dict[str, Any],
            url_for_media: Callable[[str], str],  # unused; part of the endpoint_op contract
        ) -> DeleteResponse:
            # Table references are thread-safe, so the binding is shared across requests
            tbl, schema_version = self._route_binding(route.route_id)
            _validate_registered_schema(tbl, schema_version)

            where_expr: exprs.Expr | None = None
            for name in match_col_names:
                predicate = tbl[name] == row_kwargs[name]
                where_expr = predicate if where_expr is None else (where_expr & predicate)
            status = tbl.delete(where=where_expr)
            return DeleteResponse(num_rows=status.num_rows)

        # use the metadata path (works for both local and hosted tables); skip system columns (name is None)
        cols_by_name = {col.name: col for col in defined_path.column_md() if col.name is not None}
        match_cols = [cols_by_name[name] for name in match_col_names]
        sig = self._create_endpoint_signature(input_cols=match_cols)
        endpoint = PxtEndpoint(
            self, f'delete_{path.strip("/").replace("/", "_") or "root"}', sig, route=route, endpoint_op=run_delete
        )
        self.add_api_route(path, endpoint, methods=['POST'], response_model=endpoint_model)

    def add_query_route(
        self,
        *,
        path: str,
        query: pxt.Function,
        inputs: ColumnsParam | None = None,
        uploadfile_inputs: ColumnsParam | None = None,
        return_fileresponse: bool = False,
        background: bool = False,
        method: Literal['get', 'post'] = 'post',
    ) -> None:
        """
        Add an endpoint that executes a `@pxt.query` or `pxt.retrieval_udf` and returns the results.

        By default the endpoint accepts POST requests with a JSON
        [`Body`](https://fastapi.tiangolo.com/tutorial/body/).
        Use `method='get'` for
        [`Query`](https://fastapi.tiangolo.com/tutorial/query-params/) parameters instead.

        The response depends on the shape of the query. A query returns at most one row if it aggregates without
        `group_by()` or has `limit(1)`; otherwise it returns multiple rows.
        Only a literal `limit(1)` counts: `limit(n)` with a parameter returns multiple rows, even when `n` is 1.

        - Multiple rows, selecting a single unnamed expression, as in `select(t.text)`: a JSON array of values.
        - Multiple rows, with any other select list: `{"rows": [{...}, ...]}`, with a JSON object per row.
        - At most one row, selecting a single unnamed expression: the value itself.
        - At most one row, with any other select list: the row as a JSON object.

        To get JSON objects for a single expression, name it, as in `select(text=t.text)`.
        If a query that returns at most one row finds no row, the response is a 404.

        Args:
            path: The URL path for the endpoint.
            query: The query to execute, created with `@pxt.query` or `pxt.retrieval_udf()`.
            inputs: Parameters to accept as request fields. Defaults to all query parameters.
            uploadfile_inputs: Parameters to accept as
                [`UploadFile`](https://fastapi.tiangolo.com/tutorial/request-files/) fields
                (must be media-typed).
            return_fileresponse: If True, return the single media-typed result column as a
                [`FileResponse`](https://fastapi.tiangolo.com/advanced/custom-response/#fileresponse).
                Requires a query that returns one row; no row produces a 404.
                Mutually exclusive with `background`.
            background: If True, return immediately with `{"id": ..., "job_url": ...}` and run
                the query in a background thread. Poll `job_url` for the result.
                A poll answers 410 after the instance that ran the job stops.
                Mutually exclusive with `return_fileresponse`.
            method: HTTP method for the endpoint (`'get'` or `'post'`).

        Examples:
            A search; the response contains a JSON object per result row under `rows`:

            >>> @pxt.query
            ... def search_docs(query_text: str) -> pxt.Query:
            ...     sim = docs.text.similarity(string=query_text)
            ...     return docs.order_by(sim, asc=False).select(docs.id, docs.text, score=sim)
            >>> router.add_query_route(path='/search', query=search_docs)

            ```bash
            curl -X POST http://localhost:8000/search \\
              -H 'Content-Type: application/json' \\
              -d '{"query_text": "hello"}'
            # {"rows": [{"id": 1, "text": "hello world", "score": 0.95}, ...]}
            ```

            The same search over a single unnamed expression; the response is a JSON array of values:

            >>> @pxt.query
            ... def search_texts(query_text: str) -> pxt.Query:
            ...     sim = docs.text.similarity(string=query_text)
            ...     return docs.order_by(sim, asc=False).select(docs.text)
            >>> router.add_query_route(path='/search-texts', query=search_texts)

            ```bash
            curl -X POST http://localhost:8000/search-texts -d '{"query_text": "hello"}'
            # ["hello world", ...]
            ```

            A lookup with `limit(1)`; the response is a single JSON object, or a 404 if there is no row:

            >>> @pxt.query
            ... def lookup_by_id(id: int) -> pxt.Query:
            ...     return users.where(users.id == id).limit(1)
            >>> router.add_query_route(path='/lookup', query=lookup_by_id)

            ```bash
            curl -X POST http://localhost:8000/lookup -d '{"id": 42}'
            # {"id": 42, "name": "Alice", "email": "alice@example.com"}
            ```

            The same lookup with query-string parameters; the response is again a single JSON object:

            >>> router.add_query_route(path='/lookup', query=lookup_by_id, method='get')

            ```bash
            curl 'http://localhost:8000/lookup?id=42'
            # {"id": 42, "name": "Alice", "email": "alice@example.com"}
            ```

            An aggregation without `group_by()`; the response is the value itself:

            >>> @pxt.query
            ... def user_count(min_age: int) -> pxt.Query:
            ...     return users.where(users.age >= min_age).select(pxtf.count(users.id))
            >>> router.add_query_route(path='/user-count', query=user_count)

            ```bash
            curl -X POST http://localhost:8000/user-count -d '{"min_age": 21}'
            # 1234
            ```

            A `FileResponse`; the query returns at most one row, and the response is the file itself, or a 404 if
            there is no row:

            >>> @pxt.query
            ... def get_thumbnail(id: int) -> pxt.Query:
            ...     return images.where(images.id == id).select(images.thumbnail).limit(1)
            >>> router.add_query_route(
            ...     path='/thumbnail', query=get_thumbnail, return_fileresponse=True,
            ... )

            ```bash
            curl -X POST http://localhost:8000/thumbnail -d '{"id": 1}' --output thumb.jpg
            # saves the thumbnail image to thumb.jpg
            ```
        """
        inputs, uploadfile_inputs = _col_names(inputs), _col_names(uploadfile_inputs)
        if not isinstance(query, func.QueryTemplateFunction):
            raise pxt.RequestError(
                pxt.ErrorCode.TYPE_MISMATCH,
                f'add_query_route(): `query` must be a @pxt.query or retrieval_udf, not {type(query).__name__}',
            )
        if return_fileresponse and background:
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                'add_query_route(): return_fileresponse and background are mutually exclusive',
            )
        single_row = query.single_row
        if return_fileresponse and not single_row:
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                f'add_query_route(): return_fileresponse requires a query that returns one row, such as one with '
                f'limit(1); {query.name!r} returns a list',
            )
        uploadfile_inputs = uploadfile_inputs or []

        if method == 'get' and len(uploadfile_inputs) > 0:
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                f'add_query_route(): GET endpoints cannot have uploadfile_inputs (got {uploadfile_inputs})',
            )

        # Freeze the response schema at registration time by resolving SELECT * against the
        # current columns. Subsequent requests use this materialized query, so adding or
        # dropping columns on the underlying table doesn't silently change the API contract.
        template_query = query.template_query
        template_query = template_query._replace_select_list([e for e, _ in template_query._effective_select_list])

        query_params = dict(query.signature.parameters)
        query_schema = {p.name: p.col_type for p in query_params.values()}
        result_schema = dict(template_query.schema)

        input_param_names, _ = self._validate_args(
            input_schema=query_schema,
            output_schema=result_schema,
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=None,
            return_fileresponse=return_fileresponse,
            error_prefix='add_query_route()',
            input_item_str='parameter',
            output_item_str='column',
        )
        # restrict the schema to validated inputs so the endpoint only accepts the defined parameters
        input_schema = {name: query_schema[name] for name in input_param_names}
        # extract Python-level defaults so they appear in the endpoint signature and OpenAPI spec
        input_defaults = {
            name: query_params[name].default.val for name in input_param_names if query_params[name].has_default()
        }

        return_scalar = query.return_scalar
        scalar_col_name = next(iter(result_schema)) if return_scalar else None

        # build pydantic models for the response
        output_model: type[pydantic.BaseModel] | None  # what's returned by run_query(); None for scalars
        query_result_model: type[pydantic.BaseModel] | None = None
        if return_scalar:
            output_model = None
        else:
            path_elements = path.split('/')
            path_str = ''.join(el.capitalize() for el in path_elements if len(el) > 0)
            query_result_model = self._create_model(name=f'{path_str}RowResponse', output_schema=result_schema)
            if single_row:
                output_model = query_result_model
            else:
                # Multi-row: wrap per-row models in a response with a rows field.
                output_model = pydantic.create_model(
                    f'{path_str}Response',
                    rows=(list[query_result_model], pydantic.Field(description='Query result rows')),  # type: ignore[valid-type]
                )

        # endpoint_model: what FastAPI advertises as the response type
        endpoint_model: Any
        if background:
            endpoint_model = BackgroundJobResponse
        elif return_fileresponse:
            endpoint_model = None
        elif return_scalar:
            scalar_py_type = next(iter(result_schema.values())).to_pydantic_type()
            endpoint_model = scalar_py_type if single_row else list[scalar_py_type]  # type: ignore[valid-type]
        else:
            endpoint_model = output_model

        # a query written against a model names the columns of a table that may not exist yet, so the route is
        # registered against the model, and its query resolved once the router is bound
        declared_query = template_query if isinstance(template_query, ModelQuery) else None
        route = self._register_route(
            None if declared_query is None else declared_query.model_cls,
            method='GET' if method == 'get' else 'POST',
            path=path,
            route_type='query',
            defined_path=None if declared_query is None else declared_query._from_clause.tbls[0],
            inputs=list(input_schema.keys()),
            outputs=list(result_schema.keys()),
            uploadfile_inputs=uploadfile_inputs,
            background=background,
            return_fileresponse=return_fileresponse,
            query_fn=query.self_path,
            one_row=single_row,
            query_cols=() if declared_query is None else sorted(declared_query.referenced_column_names()),
        )
        if isinstance(template_query, ModelQuery):
            self._unbound_queries[route.route_id] = template_query
        else:
            # a template that names no model queries tables that exist
            assert isinstance(template_query, pxt.Query), type(template_query)
            # the media rewrites run after validation, so that _validate_args sees the original media-typed schema
            self._query_bindings[route.route_id] = self._media_rewritten(
                template_query, return_fileresponse=return_fileresponse
            )

        # the query's operation span, with the tables and row count that Query.collect() records
        @telemetry.spanned('pixeltable.collect', set_current=True)
        def collect(call_kwargs: dict[str, Any]) -> pxt.ResultSet:
            query = self._query_binding(route.route_id)
            result_set = query._collect(args=call_kwargs)
            query._record_query_attrs(len(result_set))
            return result_set

        def run_query(call_kwargs: dict[str, Any], url_for_media: Callable[[str], str]) -> Any:
            rows = list(collect(call_kwargs))

            if single_row and len(rows) == 0:
                raise HTTPException(status_code=404, detail='query returned no rows')

            output = self._create_output(
                rows,
                output_names=list(result_schema.keys()),
                output_model=None if return_scalar else query_result_model,
                return_fileresponse=return_fileresponse,
                url_for_media=url_for_media,
            )
            if return_fileresponse:
                return output
            elif return_scalar:
                # output is list[dict]; extract the single column value from each row
                assert isinstance(output, list)
                scalars = [row[scalar_col_name] for row in output]  # type: ignore[index]
                return scalars[0] if single_row else scalars
            elif single_row:
                assert isinstance(output, list)
                return output[0]
            else:
                return output_model(rows=output)

        sig = self._create_endpoint_signature(
            input_schema=input_schema,
            upload_col_names=uploadfile_inputs,
            is_post=(method == 'post'),
            defaults=input_defaults,
        )
        endpoint = PxtEndpoint(
            self, f'query_{path.strip("/").replace("/", "_") or "root"}', sig, route=route, endpoint_op=run_query
        )

        api_kwargs: dict[str, Any] = {'methods': [method.upper()]}
        if endpoint_model is not None:
            api_kwargs['response_model'] = endpoint_model
        if return_fileresponse:
            api_kwargs['response_class'] = FileResponse
            api_kwargs['responses'] = {200: {'content': {'*/*': {'schema': {'type': 'string', 'format': 'binary'}}}}}
        self.add_api_route(path, endpoint, **api_kwargs)

    def _make_schema_sql_exporter(
        self,
        export_sql: SqlExport | None,
        *,
        return_fileresponse: bool,
        schema: dict[str, ts.ColumnType],
        error_prefix: str,
    ) -> SqlExporter | None:
        if export_sql is None:
            return None
        if return_fileresponse:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'{error_prefix}: export_sql and return_fileresponse are mutually exclusive',
            )
        return SqlExporter(
            export_sql,
            engine=self._get_sql_engine(export_sql.db_connect),
            output_schema=schema,
            error_prefix=error_prefix,
        )

    def _make_model_sql_exporter(
        self, export_sql: SqlExport | None, *, response_model: type[pydantic.BaseModel], error_prefix: str
    ) -> SqlExporter | None:
        if export_sql is None:
            return None
        sql_output_schema: dict[str, ts.ColumnType] = {}
        for fname, finfo in response_model.model_fields.items():
            ct = ts.ColumnType.from_python_type(finfo.annotation, infer_pydantic_json=True)
            if ct is None:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_TYPE,
                    f'{error_prefix}: cannot interpret response field {fname!r} annotation '
                    f'{finfo.annotation!r} as a Pixeltable type for export_sql',
                )
            sql_output_schema[fname] = ct
        return SqlExporter(
            export_sql,
            engine=self._get_sql_engine(export_sql.db_connect),
            output_schema=sql_output_schema,
            error_prefix=error_prefix,
        )

    def _add_dml_route(
        self,
        target: RouteTarget,
        *,
        path: str,
        pk_col_names: list[str],
        input_col_names: list[str],
        output_col_names: list[str],
        uploadfile_inputs: list[str],
        return_fileresponse: bool,
        background: bool,
        export_sql: SqlExport | None,
        endpoint_name: str,
        rows_processor: Callable[[Sequence[Mapping[str, Any]], Callable[[str], str]], Any],
        response_model: Any | None,
        route_type: Literal['insert', 'update', 'compute'],
    ) -> None:
        """Create endpoint for insert/compute/update.

        The endpoint signature is the PK columns (for row identification, update only) followed by
        the input columns. rows_processor is called with the operation's output rows and url_for_media
        and produces the response body. For insert routes, pk_col_names must be [].
        """
        defined_path = _route_table_path(target)
        route = self._register_route(
            target,
            method='POST',
            path=path,
            route_type=route_type,
            defined_path=defined_path,
            inputs=pk_col_names + input_col_names,
            outputs=output_col_names,
            uploadfile_inputs=uploadfile_inputs,
            background=background,
            return_fileresponse=return_fileresponse,
            export_sql=export_sql,
        )

        # use the metadata path (works for both local and hosted tables); skip system columns (name is None)
        cols_by_name = {col.name: col for col in defined_path.column_md() if col.name is not None}
        pk_cols = [cols_by_name[name] for name in pk_col_names]
        # compute-route inputs conform to the insertable base's schema (see _validate_dml_args)
        input_cols_by_name = (
            {col.name: col for col in defined_path.root.column_md() if col.name is not None}
            if route_type == 'compute'
            else cols_by_name
        )
        input_cols = [input_cols_by_name[name] for name in input_col_names]

        def run_dml(row_kwargs: dict[str, Any], url_for_media: Callable[[str], str]) -> Any:
            # Table references are thread-safe, so the binding is shared across requests
            tbl, schema_version = self._route_binding(route.route_id)
            _validate_registered_schema(tbl, schema_version)
            rows: Sequence[Mapping[str, Any]]
            if route_type == 'update':
                status = tbl.batch_update([row_kwargs], if_not_exists='ignore', return_rows=True)
                if status.num_rows == 0:
                    raise HTTPException(status_code=404, detail='row not found')
                rows = status.rows or []
            elif route_type == 'compute':
                rows = tbl.compute([row_kwargs], outputs=output_col_names)
            else:  # 'insert'
                status = tbl.insert([row_kwargs], return_rows=True)
                rows = status.rows or []
            return rows_processor(rows, url_for_media)

        sig = self._create_endpoint_signature(input_cols=pk_cols + input_cols, upload_col_names=uploadfile_inputs)
        endpoint = PxtEndpoint(self, endpoint_name, sig, route=route, endpoint_op=run_dml)
        api_kwargs: dict[str, Any] = {'methods': ['POST']}
        if background:
            api_kwargs['response_model'] = BackgroundJobResponse
        elif not return_fileresponse:
            assert response_model is not None
            api_kwargs['response_model'] = response_model
        if return_fileresponse:
            api_kwargs['response_class'] = FileResponse
            api_kwargs['responses'] = {200: {'content': {'*/*': {'schema': {'type': 'string', 'format': 'binary'}}}}}

        self.add_api_route(path, endpoint, **api_kwargs)

    def _validate_per_column_fn(
        self, user_fn: Callable, *, output_schema: dict[str, ts.ColumnType], error_prefix: str
    ) -> type[pydantic.BaseModel]:
        """Validate the per-column form of a decorated route function; return the resolved response model."""
        sig = inspect.signature(user_fn)
        fn_name = getattr(user_fn, '__name__', repr(user_fn))
        hints = _get_type_hints(user_fn, fn_name, error_prefix)

        param_names: set[str] = set()
        output_col_names = list(output_schema.keys())
        for p in sig.parameters.values():
            if p.kind != inspect.Parameter.KEYWORD_ONLY:
                raise pxt.RequestError(
                    pxt.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{error_prefix}: {fn_name!r} parameter {p.name!r} must be keyword-only '
                    '(place parameters after `*` in the signature)',
                )

            if p.name not in output_col_names:
                raise pxt.RequestError(
                    pxt.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{error_prefix}: {fn_name!r} parameter {p.name!r} is not in the defined outputs '
                    f'{output_col_names}',
                )

            if p.name not in hints:
                raise pxt.RequestError(
                    pxt.ErrorCode.INVALID_ARGUMENT,
                    f'{error_prefix}: {fn_name!r} parameter {p.name!r} has no type annotation',
                )

            _validate_type_hint(
                hints[p.name],
                output_schema[p.name],
                subject=f'{fn_name!r} parameter {p.name!r}',
                error_prefix=error_prefix,
            )
            param_names.add(p.name)

        missing = [n for n in output_col_names if n not in param_names]
        if missing:
            raise pxt.RequestError(
                pxt.ErrorCode.MISSING_REQUIRED,
                f'{error_prefix}: {fn_name!r} is missing parameters for outputs {missing}; every defined '
                'output must appear as a keyword-only parameter',
            )

        return _validated_response_model(hints, fn_name, error_prefix)

    def _batch_row_model(self, user_fn: Callable, *, error_prefix: str) -> type[pydantic.BaseModel] | None:
        """The row model M if user_fn has the batch form (a single parameter annotated list[M], with M a pydantic
        model), otherwise None. Detection only: it does not check M's fields against the defined outputs.
        """
        sig = inspect.signature(user_fn)
        params = list(sig.parameters.values())
        if len(params) != 1 or params[0].kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return None
        fn_name = getattr(user_fn, '__name__', repr(user_fn))
        annot = _get_type_hints(user_fn, fn_name, error_prefix).get(params[0].name)
        if get_origin(annot) is not list:
            return None
        annot_args = get_args(annot)
        if len(annot_args) != 1 or not (
            isinstance(annot_args[0], type) and issubclass(annot_args[0], pydantic.BaseModel)
        ):
            return None
        return annot_args[0]

    def _validate_batch_fn(
        self,
        user_fn: Callable,
        row_model: type[pydantic.BaseModel],
        *,
        output_schema: dict[str, ts.ColumnType],
        error_prefix: str,
    ) -> tuple[str, type[pydantic.BaseModel]]:
        """Validate the batch form of a compute_route() function and return (parameter name, response model).

        The sole parameter's name must not collide with an output column, and row_model's fields must cover the
        defined outputs with compatible types.
        """
        sig = inspect.signature(user_fn)
        fn_name = getattr(user_fn, '__name__', repr(user_fn))
        hints = _get_type_hints(user_fn, fn_name, error_prefix)
        param_name = next(iter(sig.parameters))

        if param_name in output_schema:
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                f'{error_prefix}: {fn_name!r} parameter {param_name!r} matches an output column name, which is '
                'ambiguous; rename the parameter or use one keyword-only parameter per output column',
            )

        # validate the row model's fields against the output columns, like per-column parameters
        for field_name, field in row_model.model_fields.items():
            if field_name not in output_schema:
                raise pxt.RequestError(
                    pxt.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{error_prefix}: {fn_name!r} row model field {field_name!r} is not in the defined outputs '
                    f'{list(output_schema.keys())}',
                )
            if field.annotation is None:
                raise pxt.RequestError(
                    pxt.ErrorCode.INVALID_ARGUMENT,
                    f'{error_prefix}: {fn_name!r} row model field {field_name!r} has no type annotation',
                )
            _validate_type_hint(
                field.annotation,
                output_schema[field_name],
                subject=f'{fn_name!r} row model field {field_name!r}',
                error_prefix=error_prefix,
            )
        missing = [n for n in output_schema if n not in row_model.model_fields]
        if missing:
            raise pxt.RequestError(
                pxt.ErrorCode.MISSING_REQUIRED,
                f'{error_prefix}: {fn_name!r} row model is missing fields for outputs {missing}; every defined '
                'output must appear as a row model field',
            )

        return param_name, _validated_response_model(hints, fn_name, error_prefix)

    class DmlArgsValidationResult(NamedTuple):
        pk_col_names: list[str]
        input_col_names: list[str]
        output_col_names: list[str]
        cols_by_name: dict[str, catalog.ColumnVersionMd]

    def _validate_dml_args(
        self,
        target: RouteTarget,
        *,
        inputs: list[str] | None,
        uploadfile_inputs: list[str] | None,
        outputs: list[str] | None,
        return_fileresponse: bool,
        background: bool,
        error_prefix: str,
        route_type: Literal['insert', 'update', 'compute'],
    ) -> DmlArgsValidationResult:
        """
        Validate insert-/update-route args. Returns (pk_col_names, input_col_names, output_col_names, cols_by_name).
        """
        inputs = None if inputs is None else [fold_identifier(name) for name in inputs]
        uploadfile_inputs = None if uploadfile_inputs is None else [fold_identifier(name) for name in uploadfile_inputs]
        outputs = None if outputs is None else [fold_identifier(name) for name in outputs]

        defined_path = _route_table_path(target)
        verb = 'insert into' if route_type == 'insert' else route_type
        kind = _path_kind(defined_path)
        allowed_kinds = ('table', 'view') if route_type == 'compute' else ('table',)
        if kind not in allowed_kinds:
            raise _route_target_error(error_prefix, verb, defined_path, is_write=route_type != 'compute')
        if route_type == 'compute':
            # mirrors the restrictions of Table.compute()
            if defined_path.has_snapshot():
                raise pxt.RequestError(
                    pxt.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{error_prefix}: cannot compute view {defined_path.tbl_name()!r}: '
                    'its base hierarchy contains a snapshot',
                )
            if defined_path.has_sample_clause():
                raise pxt.RequestError(
                    pxt.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{error_prefix}: cannot compute view {defined_path.tbl_name()!r}: '
                    'it is defined with a sample clause',
                )
        if return_fileresponse and background:
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                f'{error_prefix}: return_fileresponse and background are mutually exclusive',
            )

        # skip system columns (name is None)
        cols_by_name = {col.name: col for col in defined_path.column_md() if col.name is not None}
        pk_col_names = [name for name, c in cols_by_name.items() if c.is_pk]
        if route_type == 'update' and not pk_col_names:
            raise pxt.RequestError(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                f'{error_prefix}: table has no primary key. An update route finds the row by its primary key; a '
                'primary key is declared when the table is created.',
                guide='tables',
            )
        # compute() takes rows conforming to the insertable base table's schema, instead of the view schema
        input_cols_by_name = (
            {col.name: col for col in defined_path.root.column_md() if col.name is not None}
            if route_type == 'compute'
            else cols_by_name
        )
        pk_set = set(pk_col_names)

        for name in [*(inputs or []), *(uploadfile_inputs or [])]:
            # computed columns cannot be inputs
            if name in input_cols_by_name and input_cols_by_name[name].is_computed:
                raise pxt.RequestError(
                    pxt.ErrorCode.INVALID_ARGUMENT,
                    f'{error_prefix}: {name!r} is a computed column and cannot be used as input',
                )

            # PK columns cannot be inputs for an update route
            if route_type == 'update' and name in pk_set:
                raise pxt.RequestError(
                    pxt.ErrorCode.INVALID_ARGUMENT,
                    f'{error_prefix}: {name!r} is a primary key column and cannot be used as input. Leave it out of '
                    '`inputs`: the request body of an update route always has the primary key fields.',
                )

        # input_schema: non-computed columns; for updates, also exclude PK columns
        input_schema = {
            c.name: c.col_type
            for c in input_cols_by_name.values()
            if not c.is_computed and not (route_type == 'update' and c.name in pk_set)
        }
        if route_type == 'update' and inputs is None:
            # a nullable input missing from the request is set to null: a route for uploads must not erase other
            # columns, and any other route must not erase media files
            if uploadfile_inputs is not None and len(uploadfile_inputs) > 0:
                inputs = []
            else:
                inputs = [name for name, col_type in input_schema.items() if not col_type.is_media_type()]
        input_col_names, output_col_names = self._validate_args(
            input_schema=input_schema,
            output_schema={c.name: c.col_type for c in cols_by_name.values()},
            inputs=inputs,
            uploadfile_inputs=uploadfile_inputs,
            outputs=outputs,
            return_fileresponse=return_fileresponse,
            error_prefix=error_prefix,
            input_item_str='column',
            output_item_str='column',
        )
        if route_type != 'update':
            output_md = None if route_type == 'insert' else [cols_by_name[name] for name in output_col_names]
            required_names = [
                c.name for c in Planner.required_input_columns(defined_path, output_md) if c.name is not None
            ]
            missing = [name for name in required_names if name not in input_col_names]
            if len(missing) > 0:
                remedy = (
                    '' if route_type == 'insert' else ', or restrict `outputs` to columns that do not depend on them'
                )
                raise pxt.RequestError(
                    pxt.ErrorCode.MISSING_REQUIRED,
                    f'{error_prefix}: inputs must include the required column(s) {", ".join(missing)}; '
                    f'add them to `inputs`{remedy}',
                )
        return self.DmlArgsValidationResult(pk_col_names, input_col_names, output_col_names, cols_by_name)

    def _validate_args(
        self,
        input_schema: dict[str, ts.ColumnType],
        output_schema: dict[str, ts.ColumnType],
        inputs: list[str] | None,
        uploadfile_inputs: list[str] | None,
        outputs: list[str] | None,
        return_fileresponse: bool,
        error_prefix: str,
        input_item_str: str,
        output_item_str: str,
    ) -> tuple[list[str], list[str]]:
        """
        Validates inputs/uploadfile_inputs/outputs against input_/output_schema.
        input_schema and output_schema are allowed to overlap.
        Returns (complete list of input column names, complete list of output column names).
        """
        # validate inputs
        input_cols: list[str]
        if inputs is None:
            # default: all input columns
            input_cols = list(input_schema.keys())
        else:
            input_cols = []
            for name in inputs:
                if name not in input_schema:
                    raise pxt.NotFoundError(
                        pxt.ErrorCode.COLUMN_NOT_FOUND, f'{error_prefix}: unknown input {input_item_str} {name!r}'
                    )
                input_cols.append(name)

        # validate uploadfile_inputs
        if uploadfile_inputs is not None:
            for name in uploadfile_inputs:
                if name not in input_schema:
                    raise pxt.NotFoundError(
                        pxt.ErrorCode.COLUMN_NOT_FOUND,
                        f'{error_prefix}: unknown uploadfile input {input_item_str} {name!r}',
                    )
                col_type = input_schema[name]
                if not col_type.is_media_type():
                    raise pxt.RequestError(
                        pxt.ErrorCode.UNSUPPORTED_OPERATION,
                        f'{error_prefix}: uploadfile input {input_item_str} {name!r} is not a media {input_item_str}',
                    )
                if inputs is not None and name in inputs:
                    raise pxt.RequestError(
                        pxt.ErrorCode.INVALID_ARGUMENT,
                        f'{error_prefix}: {name!r} appears in both `inputs` and `uploadfile_inputs`',
                    )
                if name not in input_cols:
                    input_cols.append(name)

        # validate outputs
        output_cols: list[str]
        if outputs is None:
            output_cols = list(output_schema.keys())
        else:
            output_cols = []
            for name in outputs:
                if name not in output_schema:
                    raise pxt.NotFoundError(
                        pxt.ErrorCode.COLUMN_NOT_FOUND, f'{error_prefix}: unknown output {output_item_str} {name!r}'
                    )
                output_cols.append(name)

        if return_fileresponse and (len(output_cols) != 1 or not output_schema[output_cols[0]].is_media_type()):
            raise pxt.RequestError(
                pxt.ErrorCode.INVALID_ARGUMENT,
                f'{error_prefix}: return_fileresponse=True requires exactly one media-typed output {output_item_str}',
            )

        return input_cols, output_cols

    def _create_model(
        self,
        name: str,
        output_schema: dict[str, ts.ColumnType] | None = None,
        output_cols: list[catalog.ColumnVersionMd] | None = None,
    ) -> type[pydantic.BaseModel]:
        assert (output_schema is None) != (output_cols is None)
        fields: dict[str, tuple[Any, FieldInfo]]
        if output_cols is not None:
            fields = {col.name: self._build_response_field(col.col_type, comment=col.comment) for col in output_cols}
        else:
            fields = {col_name: self._build_response_field(col_type) for col_name, col_type in output_schema.items()}
        return pydantic.create_model(name, **fields)  # type: ignore[call-overload]

    def _create_endpoint_signature(
        self,
        input_cols: list[catalog.ColumnVersionMd] | None = None,
        input_schema: dict[str, ts.ColumnType] | None = None,
        defaults: dict[str, Any] | None = None,  # input name -> default value
        upload_col_names: list[str] | None = None,
        is_post: bool = True,
    ) -> inspect.Signature:
        assert (input_cols is None) != (input_schema is None)

        # the first parameter is request, which FastAPI auto-injects (it doesn't appear in the request body / OpenAPI
        # inputs); we need it to resolve media URLs via request.url_for().
        params: list[inspect.Parameter] = [
            inspect.Parameter('request', inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Request)
        ]

        # if any upload is present, we have to use multipart/form-data (every non-UploadFile parameter needs Form(...))
        upload_col_names = upload_col_names or []
        has_uploads = len(upload_col_names) > 0
        assert is_post or not has_uploads
        defaults = defaults or {}

        input_cols_by_name = {c.name: c for c in input_cols} if input_cols is not None else {}
        schema: dict[str, ts.ColumnType]
        if input_schema is not None:
            schema = input_schema
        else:
            schema = {name: col.col_type for name, col in input_cols_by_name.items()}

        for name, col_type in schema.items():
            annotation: Any
            # propagate the column comment (if any) as the OpenAPI field description
            desc = input_cols_by_name[name].comment if name in input_cols_by_name else None
            if name in upload_col_names:
                annotation = Annotated[UploadFile, File(..., description=desc)]
            elif not is_post:
                py_type = col_type.to_pydantic_type()
                annotation = Annotated[py_type, QueryParam(description=desc)]
            else:
                py_type = col_type.to_pydantic_type()
                if has_uploads:
                    annotation = Annotated[py_type, Form(description=desc)]
                else:
                    annotation = Annotated[py_type, Body(embed=True, description=desc)]

            if name in defaults:
                param_default = defaults[name]
            elif col_type.nullable:
                param_default = None
            else:
                param_default = inspect.Parameter.empty
            params.append(
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=annotation, default=param_default)
            )

        return inspect.Signature(parameters=params)

    def _create_output(
        self,
        rows: Sequence[Mapping[str, Any]],
        output_names: list[str],
        output_model: type[pydantic.BaseModel] | None,
        return_fileresponse: bool,
        url_for_media: Callable[[str], str],
    ) -> FileResponse | list[pydantic.BaseModel] | list[dict[str, Any]]:
        """
        Converts rows by turning PIL images and local media uris into fetchable urls.

        Returns:
        - a FileResponse, if return_fileresponse is True
        - a list of pydantic model instances, if output_model is not None
        - otherwise a list of row dicts
        """

        rows = [{col_name: _flush_image(val) for col_name, val in row.items()} for row in rows]

        if return_fileresponse:
            assert len(output_names) == 1 and len(rows) == 1
            output_name = output_names[0]
            val = rows[0][output_name]
            if val is None:
                raise HTTPException(status_code=500, detail=f'output column {output_name!r} is null')
            local_path: Path
            if val.startswith('file:'):
                local_path = LocalStore.file_url_to_path(val) or Path(val)
            elif os.path.isabs(val):
                local_path = Path(val)
            else:
                # a remote reference (the proxy daemon's media, or an external s3/http url): fetch it to a local
                # file so it can be returned as a FileResponse
                local_path = fetch_url(val)
            if not local_path.exists() or not local_path.is_file():
                raise HTTPException(status_code=500, detail=f'output file not found: {output_name!r}')
            media_type, _ = mimetypes.guess_type(local_path)
            return FileResponse(local_path, media_type=media_type or 'application/octet-stream')

        converted = [{name: self._convert_media_val(row[name], url_for_media) for name in output_names} for row in rows]
        if output_model is not None:
            return [output_model(**row) for row in converted]
        else:
            return converted

    def _is_allowed_media_path(self, resolved: Path) -> bool:
        return any(resolved == d or d in resolved.parents for d in self._allowed_media_dirs)

    def _register_media_route(self) -> None:
        """Register a GET /media/{path:path} route that serves Pixeltable media and tmp files"""

        def serve_media(path: str) -> FileResponse:
            resolved = (self._home_dir / path).resolve()
            if not self._is_allowed_media_path(resolved):
                raise HTTPException(status_code=404, detail='not found')
            if not resolved.is_file():
                raise HTTPException(status_code=404, detail='not found')
            media_type, _ = mimetypes.guess_type(str(resolved))
            return FileResponse(resolved, media_type=media_type or 'application/octet-stream')

        # name=...: we need to be able to refer to this route in Request.url_for()
        self.add_api_route(
            f'{_PXT_SEGMENT}/media/{{path:path}}',
            serve_media,
            methods=['GET'],
            response_class=FileResponse,
            name=_MEDIA_ROUTE_NAME,
            include_in_schema=False,
        )

    def _register_jobs_route(self) -> None:
        async def get_job_status(job_id: str, request: Request, response: fastapi.Response) -> Any:
            if _UUID_RE.fullmatch(job_id) is not None:
                # a plain uuid: an id from an earlier pixeltable version
                # TODO: remove
                raise HTTPException(status_code=410, detail=_STOPPED_INSTANCE)
            owner = self._job_ids.owner(job_id)
            if owner is None:
                raise HTTPException(status_code=404, detail=_UNKNOWN_JOB)
            instance, addr = owner
            if instance == self._job_ids.instance:
                return self._job_status(job_id, response)
            if addr is None or addr == self._job_ids.addr:
                # the owner served alone and its server restarted, or this process now has the owner's address
                raise HTTPException(status_code=410, detail=_STOPPED_INSTANCE)
            return await self._forward_job_poll(addr, instance, request)

        # with its name in the path, a router's poll route stays apart from those of other routers in the app, also
        # under one prefix
        path = (
            f'{_PXT_SEGMENT}/jobs/{{job_id}}' if self._name is None else f'{_PXT_SEGMENT}/jobs/{self._name}/{{job_id}}'
        )
        self.add_api_route(
            path, get_job_status, methods=['GET'], response_model=JobStatusResponse, name=self._job_route_name
        )

    def _configure_job_forwarding(self, addr: str, secret: str, root_path: str) -> None:
        """Issue job ids that the other instances of the service forward to addr, signed with a key from secret.

        root_path, the server's root_path, also identifies the service in the key.
        """
        self._job_ids.enable_forwarding(addr, secret, root_path)
        self._server_root_path = root_path

    def _submit_job(
        self,
        job_id: str,
        endpoint_op: Callable[..., Any],
        route: _RegisteredRoute,
        kwargs: dict[str, Any],
        uploads: dict[Path, str],
        media: _ResponseMedia,
    ) -> None:
        """Run endpoint_op as the background job job_id. Raises a 503 if this router takes no more jobs."""
        # captured on the request thread, so that the job's spans join the request's trace
        telemetry_ctx = telemetry.capture_context()
        refusal: HTTPException | None = None
        with self._jobs_lock:
            self._prune_jobs(time.monotonic())
            if self._draining:
                refusal = _http_exception(
                    excs.ServiceUnavailableError(
                        excs.ErrorCode.JOB_REFUSED,
                        'the service instance is shutting down',
                        retry_after=_DRAINING_RETRY_AFTER_S,
                    )
                )
            elif sum(1 for job in self._jobs.values() if job.finished_at is None) >= _MAX_PENDING_JOBS:
                refusal = _http_exception(
                    excs.ServiceUnavailableError(
                        excs.ErrorCode.JOB_REFUSED,
                        f'the service instance is at its limit of {_MAX_PENDING_JOBS} unfinished background jobs',
                        retry_after=_JOB_LIMIT_RETRY_AFTER_S,
                    )
                )
            else:
                job = _Job(
                    self._executor.submit(_run_endpoint_op, endpoint_op, route, kwargs, uploads, media, telemetry_ctx),
                    uploads,
                )
                self._jobs[job_id] = job
                self._has_run_jobs = True
        if refusal is not None:
            _unlink_uploads(uploads)
            raise refusal
        # outside the lock: for a finished future, add_done_callback() calls _finish_job() at once, which takes the lock
        job.future.add_done_callback(lambda _: self._finish_job(job))

    def _finish_job(self, job: _Job) -> None:
        with self._jobs_lock:
            job.finished_at = time.monotonic()

    def _prune_jobs(self, now: float) -> None:
        """Drop the jobs whose results expired."""
        assert self._jobs_lock.locked()
        for job_id in [job_id for job_id, job in self._jobs.items() if job.is_expired(now)]:
            del self._jobs[job_id]

    def _job_status(self, job_id: str, response: fastapi.Response) -> JobStatusResponse:
        """Answer a poll for a job of this router."""
        headers = {_JOB_INSTANCE_HEADER: self._job_ids.instance}
        now = time.monotonic()
        with self._jobs_lock:
            self._prune_jobs(now)
            job = self._jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=_UNKNOWN_JOB, headers=headers)
            if job.future.done() and job.fetched_at is None:
                job.fetched_at = now

        response.headers.update(headers)
        if not job.future.done():
            response.headers['Retry-After'] = str(_PENDING_RETRY_AFTER_S)
            return JobStatusResponse(status='pending')
        exc = job.future.exception()
        if exc is not None:
            # _run_endpoint_op() already turned a Pixeltable error into its HTTPException
            error_detail = exc.detail if isinstance(exc, HTTPException) else None
            error = _restore_client_names(str(exc), job.uploads)
            return JobStatusResponse(status='error', error=error, error_detail=error_detail)
        # FileResponse cannot be JSON-serialized; only response_model instances make it here
        # in practice (background+return_fileresponse is rejected at registration).
        return JobStatusResponse(status='done', result=job.future.result())

    async def _forward_job_poll(self, addr: str, instance: str, request: Request) -> fastapi.Response:
        """Forward the poll to the job's owner at addr and relay its answer."""
        assert self._job_ids.addr is not None
        # the path as this server received it: the owner's server prepends root_path again
        path = request.scope['raw_path'].decode().removeprefix(self._server_root_path)
        # the owner's route dependencies and middleware see the client's headers; httpx keeps the client's Host while it
        # connects to addr
        headers = [(k, v) for k, v in request.headers.items() if k not in _UNFORWARDED_HEADERS]
        try:
            async with httpx.AsyncClient(timeout=_FORWARD_TIMEOUT) as client:
                owner_resp = await client.get(f'http://{addr}{path}', headers=headers)
        except (
            httpx.ReadTimeout,
            httpx.WriteTimeout,
            httpx.PoolTimeout,
            httpx.ReadError,
            httpx.WriteError,
            httpx.RemoteProtocolError,
        ) as exc:
            # the owner accepted the connection and may still run the job: a retry reaches it, or fails to connect
            raise HTTPException(
                status_code=503,
                detail='the service instance that runs this job did not answer',
                headers={'Retry-After': str(_FORWARD_RETRY_AFTER_S)},
            ) from exc
        except httpx.TransportError as exc:
            # no connection, ConnectTimeout included: the owner is gone, and a retry would fail the same way
            raise HTTPException(status_code=410, detail=_STOPPED_INSTANCE) from exc

        # _job_status() puts the instance header on its 404s: a 404 without it comes from another process at the owner's
        # address. Any other answer is the owner's, including a rejection by its app's middleware.
        if owner_resp.status_code == 404 and owner_resp.headers.get(_JOB_INSTANCE_HEADER) != instance:
            raise HTTPException(status_code=410, detail=_STOPPED_INSTANCE)
        retry_after = owner_resp.headers.get('Retry-After')
        return fastapi.Response(
            content=owner_resp.content,
            status_code=owner_resp.status_code,
            media_type=owner_resp.headers.get('Content-Type'),
            headers=None if retry_after is None else {'Retry-After': retry_after},
        )

    def _start_drain(self) -> None:
        """Refuse new background jobs; jobs already submitted keep running and can be polled."""
        with self._jobs_lock:
            self._draining = True

    def _wait_drained(self, deadline: float) -> None:
        """Wait until every job is collected (_Job.is_collected()) or until deadline, a time.monotonic() value."""
        while (now := time.monotonic()) < deadline:
            with self._jobs_lock:
                if all(job.is_collected(now) for job in self._jobs.values()):
                    return
            time.sleep(0.2)

    def _build_response_field(self, col_type: ts.ColumnType, *, comment: str | None = None) -> tuple[Any, FieldInfo]:
        """Build a (annotation, FieldInfo) pair for pydantic.create_model() from a ColumnType."""
        py_type = col_type.to_pydantic_type()
        field_kwargs: dict[str, Any] = {}
        if comment is not None:
            field_kwargs['description'] = comment
        if col_type.is_media_type():
            json_extra: dict[str, Any] = {'format': 'uri'}
            content_type = _MEDIA_CONTENT_TYPES.get(col_type._type)
            if content_type is not None:
                json_extra['contentMediaType'] = content_type
            field_kwargs['json_schema_extra'] = json_extra
        if col_type.nullable:
            return py_type, pydantic.Field(default=None, **field_kwargs)
        else:
            return py_type, pydantic.Field(**field_kwargs)

    def _convert_media_val(self, val: Any, url_for_media: Callable[[str], str]) -> Any:
        """
        If val is a local media file (a file:// uri or a bare absolute path) under an allowed media directory,
        converts it to a fetchable url of the /media endpoint. An object-store uri (pxt://, s3://, ...) is
        converted to a presigned HTTP url. Otherwise returns val unchanged.

        Media values reach here in either form: a file:// uri (e.g. a column's fileurl) or a bare local path
        (e.g. a ResultSet's localpath, or a proxy-fetched file in the FileCache).
        """
        if not isinstance(val, str):
            return val
        if val.startswith('file:'):
            file_path = LocalStore.file_url_to_path(val)
        elif os.path.isabs(val):
            file_path = Path(val)
        else:
            try:
                soa = ObjectPath.parse_object_storage_addr(val, allow_obj_name=True)
            except ValueError:
                return val  # not a uri Pixeltable knows how to read; leave for the client
            if soa.storage_target in (StorageTarget.LOCAL_STORE, StorageTarget.HTTP_STORE):
                return val  # a relative path, or an http url the client can fetch as is
            # signed for an hour, so a client has time to fetch the media after reading the response
            return ObjectOps.presigned_url(val, expiration_seconds=3600)
        if file_path is None:
            return val
        resolved = file_path.resolve()
        if not self._is_allowed_media_path(resolved):
            return val
        # ensure forward slashes in the URL regardless of OS
        rel_path = resolved.relative_to(self._home_dir).as_posix()
        return url_for_media(rel_path)

    def _write_to_temp(self, upload: UploadFile) -> Path:
        """Write an UploadFile into TempStore"""
        ext = ''
        if upload.filename is not None:
            ext = os.path.splitext(upload.filename)[1]
        if len(ext) == 0 and upload.content_type is not None:
            ext = mimetypes.guess_extension(upload.content_type) or ''
        dest = TempStore.create_path(extension=ext)
        with open(dest, 'wb') as out:
            upload.file.seek(0)
            shutil.copyfileobj(upload.file, out)
        return dest
