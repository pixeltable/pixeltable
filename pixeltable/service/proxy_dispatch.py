"""Server-side dispatch for the proxy service.

Routes a request on (class, method) to a handler that runs the operation against the local catalog and
returns a serializable result; errors are returned as excs.Error.to_dict().
"""

from __future__ import annotations

import contextlib
import logging
import pathlib
import shutil
import tarfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, Iterator, cast
from uuid import UUID, uuid4

import sqlalchemy as sql

from pixeltable import exceptions as excs, telemetry, telemetry_schemas
from pixeltable._query import Query
from pixeltable._version import __version__
from pixeltable.catalog import (
    Catalog,
    InsertableTable,
    LocalTable,
    Path,
    ProhibitedWriteError,
    TablePathKey,
    TableVersionKey,
    retry_md_read_loop,
    table_copy,
)
from pixeltable.config import Config
from pixeltable.env import Env
from pixeltable.io.data_sources import SqlDataSource
from pixeltable.metadata import VERSION as MD_SCHEMA_VERSION
from pixeltable.row import RowBatch
from pixeltable.runtime import get_runtime
from pixeltable.utils.local_store import TempStore
from pixeltable.utils.object_stores import ObjectOps, home_bucket_uri

from . import proxy_protocol
from .proxy_protocol import PROTOCOL_VERSION, ProxyRequest, protocol_mismatch_message

_logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from pixeltable.catalog.types import TableVersionMd
    from pixeltable.catalog.update_status import UpdateStatus


def handle(request_json: str, request_parts: list[bytes], *, include_error_detail: bool = False) -> bytes:
    """Entry point for an incoming proxy request; always returns an encoded response body."""
    request = ProxyRequest.model_validate_json(request_json)
    request._binary_parts = request_parts
    path_label = request.path_key.get('tbl_key', request.path_key) if request.path_key else ''
    _logger.debug('%s.%s %s', request.class_name, request.method, path_label)
    key = (request.class_name, request.method)
    # the client sends any class_name and method, and an unknown pair maps to 'unsupported' so that the metric
    # has a bounded set of method values
    method = f'{request.class_name}.{request.method}' if key in _HANDLERS or key in _TABLE_HANDLERS else 'unsupported'
    t0 = time.monotonic()
    # set_current: catalog work before the operation itself (path resolution, the staleness check) nests here
    rpc_span = telemetry.span_start('pixeltable.rpc', set_current=True, attrs={'pxt.method': method})
    error: Exception | None = None
    try:
        if request.protocol_version != PROTOCOL_VERSION:
            config = Config.get()
            org = config.get_string_value('org', section='pxtcloud')
            db = config.get_string_value('db', section='pxtcloud')
            catalog_uri = (
                Path(org=org, db=db)
                if org and db
                else Path(org='local', db=config.get_string_value('db') or 'pixeltable')
            )
            mismatch = excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                protocol_mismatch_message(request.protocol_version, PROTOCOL_VERSION, catalog_uri),
            )
            # The request already carries protocol_version. These two ints are the mismatch, so a client
            # does not read them out of the sentence. A daemon from before this leaves them off.
            error_dict = mismatch.to_dict()
            error_dict['client_protocol_version'] = request.protocol_version
            error_dict['server_protocol_version'] = PROTOCOL_VERSION
            _logger.info('%s.%s error (%.2fs)', request.class_name, request.method, time.monotonic() - t0)
            error = mismatch
            return proxy_protocol.encode_response({'error': error_dict})
        with Catalog.freeze() if request.catalog_frozen else contextlib.nullcontext():
            return _dispatch(request, key, path_label, t0)

    except excs.Error as e:
        error = e
        if e.detail is not None:
            # Log error details in the server log
            _logger.info('Error detail handling %s.%s:\n%s', request.class_name, request.method, e.detail)
        _logger.info('%s.%s error (%.2fs)', request.class_name, request.method, time.monotonic() - t0)
        error_dict = e.to_dict(with_detail=include_error_detail)
        error_dict['message'] = _restore_upload_names(error_dict['message'], request._uploaded_names)
        if 'cause' in error_dict:
            error_dict['cause'] = _restore_upload_names(error_dict['cause'], request._uploaded_names)
        return proxy_protocol.encode_response({'error': error_dict})

    except ProhibitedWriteError as e:
        error = e
        _logger.info('%s.%s prohibited write (%.2fs)', request.class_name, request.method, time.monotonic() - t0)
        return proxy_protocol.encode_response({'prohibited_write': True})

    except Exception as e:
        error = e
        # An unexpected server-side failure. Log the full traceback for debugging, but return only a short
        # reference id to the client: server internals (stack frames, filesystem paths) must not cross the wire unless
        # include_error_detail is True (enabled in test mode).
        ref = uuid4().hex
        tb = traceback.format_exc()
        _logger.error(
            'Internal error (ref %s) handling %s.%s (%.2fs):\n%s',
            ref,
            request.class_name,
            request.method,
            time.monotonic() - t0,
            tb,
        )
        err = excs.InternalError(excs.ErrorCode.INTERNAL_ERROR, f'Internal proxy error (ref: {ref})')
        error_dict = err.to_dict()
        if include_error_detail:
            error_dict['detail'] = tb
        return proxy_protocol.encode_response({'error': error_dict})

    finally:
        telemetry.span_end(rpc_span, exc=error)
        telemetry_schemas.rpc_duration.record(time.monotonic() - t0, method=method, error=error is not None)
        # best-effort removal of this request's uploaded temp files; missing_ok covers a file that a handler moved
        # into a reassembled directory (those directories are removed by the handler that creates them) or that
        # tbl.insert() moved into the media store
        for temp_path in (*request._uploaded_names, *request._remote_parts.values()):
            try:
                pathlib.Path(temp_path).unlink(missing_ok=True)
            except OSError:
                pass


def _dispatch(request: ProxyRequest, key: tuple[str, str], path_label: Any, t0: float) -> bytes:
    """Run the handler for key and return the encoded response body."""
    table_handler = _TABLE_HANDLERS.get(key)
    if table_handler is not None:
        # Table method
        assert request.path_key is not None and request.snapshot_path_key is not None
        cat = get_runtime().catalog
        tbl = _resolve_tbl(TablePathKey.from_dict(request.path_key))
        is_mutation = request.method in _MUTATION_METHODS
        if is_mutation:
            # refuse to run if the client's snapshot_path_key is behind the current schema
            snapshot_key = TablePathKey.from_dict(request.snapshot_path_key)
            with cat.begin_md_read_xact():
                md = cat.read_md_for_export(tbl)
            if snapshot_key != _current_key(md):
                # return the current md and is_stale_md=True so the client refreshes and retries
                return proxy_protocol.encode_response({'current_md': md, 'is_stale_md': True})

        _prefetch_remote_parts(request)
        result = _convert_result(key, table_handler(request, tbl))
        if not is_mutation:
            # a read leaves the schema unchanged, so the client's md stays valid; no need to send it back
            return proxy_protocol.encode_response({'result': result})

        # a mutation bumps the table version; return the new md so the client's path refreshes
        with cat.begin_md_read_xact():
            md = cat.read_md_for_export(tbl)
        _logger.debug('%s.%s %s (%.2fs)', request.class_name, request.method, path_label, time.monotonic() - t0)
        return proxy_protocol.encode_response({'result': result, 'current_md': md})

    handler = _HANDLERS.get(key)
    if handler is None:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION, f'Unsupported proxy method: {request.class_name}.{request.method}'
        )
    # _import_table() localizes the uploaded files one chunk at a time, so that the temp disk contains the media files
    # of only one chunk
    if key != ('CatalogBase', 'import_table'):
        _prefetch_remote_parts(request)
    result = handler(request)
    body: bytes
    if key in _BODY_METHODS:
        body = result
    else:
        body = proxy_protocol.encode_response({'result': _convert_result(key, result)})
    _logger.debug('%s.%s (%.2fs)', request.class_name, request.method, time.monotonic() - t0)
    return body


# each archive being localized occupies temp disk twice: the archive itself and its extracted members
_MAX_ARCHIVE_DOWNLOADS = 4
# shared by all requests, so the bound holds across concurrent inserts
_archive_download_slots = threading.BoundedSemaphore(_MAX_ARCHIVE_DOWNLOADS)


def _prefetch_remote_parts(request: ProxyRequest) -> None:
    """Localize the request's out-of-band binary parts (object store keys) into TempStore before dispatch."""
    _localize_remote_parts(request, request.args)


def _localize_remote_parts(request: ProxyRequest, args: Any) -> None:
    """Localize the out-of-band binary parts (object store keys) of args into TempStore, and record their temp paths
    in request._remote_parts. args is request.args or a part of it, so that a request with many large files can
    download them one part at a time and the temp disk holds the files of only one part.

    A part is either an object of its own or a member of an archive (see PxtArchivePartSink). Each archive is
    downloaded once, and only the members referenced by the request are extracted from it.

    Should be called outside of a db transaction so that object-store I/O never holds a db connection.
    """
    parts = proxy_protocol.collect_remote_keys(args)
    if len(parts) == 0:
        return
    objects: list[str] = []
    archives: dict[str, list[str]] = {}  # archive key -> member names
    for key, member in parts:
        # only client uploads may be localized; anything else (e.g. 'pixeltable/data/...' store objects)
        # must not be readable through this daemon
        if not key.startswith('uploads/'):
            raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, f'Invalid uploaded object key: {key!r}')
        if member is None:
            objects.append(key)
        else:
            archives.setdefault(key, []).append(member)
    org, db = Env.get().hosted_db(required=True)
    store = ObjectOps.get_store(home_bucket_uri(org, db, 'uploads/'), False)

    # record every destination before downloading so handle() also cleans up a partial download
    for key, member in parts:
        request._remote_parts[key, member] = str(TempStore.create_path(extension=pathlib.Path(member or key).suffix))

    def download(key: str, dest: pathlib.Path) -> None:
        try:
            # the store re-prepends its 'uploads/' prefix to the given path
            store.copy_object_to_local_file(key[len('uploads/') :], dest)
        except excs.NotFoundError as e:
            # the stock 404 message blames the bucket, which is wrong here: the bucket exists, the object is
            # gone (expired via the uploads/ lifecycle rule) or was never fully uploaded
            raise excs.NotFoundError(
                excs.ErrorCode.STORAGE_NOT_FOUND,
                f'Uploaded object {key!r} not found (upload expired or incomplete); retry the operation',
            ) from e

    def extract(archive_key: str, members: list[str]) -> None:
        archive_path = TempStore.create_path(extension='.tar')
        try:
            with _archive_download_slots:
                download(archive_key, archive_path)
                with tarfile.open(archive_path, 'r:') as tf:
                    infos = {info.name: info for info in tf.getmembers()}
                    for member in members:
                        info = infos.get(member)
                        if info is None:
                            raise excs.NotFoundError(
                                excs.ErrorCode.STORAGE_NOT_FOUND,
                                f'Uploaded archive {archive_key!r} is missing member {member!r}',
                            )
                        # a sparse member extracts to more bytes than the archive stores
                        src = tf.extractfile(info) if info.isfile() and not info.issparse() else None
                        if src is None:
                            raise excs.RequestError(
                                excs.ErrorCode.INVALID_DATA_FORMAT,
                                f'Uploaded archive {archive_key!r}: member {member!r} is not a regular, '
                                'non-sparse file',
                            )
                        # a member name never reaches the filesystem: each part extracts to its own temp path
                        with src, open(request._remote_parts[archive_key, member], 'wb') as dest:
                            shutil.copyfileobj(src, dest)
        except tarfile.TarError as e:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_DATA_FORMAT, f'Uploaded archive {archive_key!r} is not a valid tar file'
            ) from e
        finally:
            archive_path.unlink(missing_ok=True)

    # concurrent downloads are safe: boto3 clients are thread-safe
    with telemetry.span('pixeltable.media.prefetch', num_parts=len(parts)):
        if len(objects) > 0:
            with ThreadPoolExecutor(
                max_workers=min(16, len(objects)), thread_name_prefix='pxt-part-download'
            ) as executor:
                list(executor.map(lambda key: download(key, pathlib.Path(request._remote_parts[key, None])), objects))
        if len(archives) > 0:
            with ThreadPoolExecutor(
                max_workers=min(_MAX_ARCHIVE_DOWNLOADS, len(archives)), thread_name_prefix='pxt-archive-download'
            ) as executor:
                list(executor.map(lambda item: extract(*item), archives.items()))


def _convert_result(key: tuple[str, str], result: Any) -> Any:
    """Apply this method's registered output converter (if any) to prepare its result for the wire."""
    converter = _RESULT_CONVERTERS.get(key)
    return result if converter is None else converter(result)


def _restore_upload_names(text: str, uploaded_names: dict[str, str]) -> str:
    """Replace any uploaded-file temp path in text with the client's original filename."""
    for temp_path, original_name in uploaded_names.items():
        text = text.replace(temp_path, original_name)
    return text


def _deserialize_args(request: ProxyRequest) -> dict:
    """Deserialize the request's args inside a read transaction.

    Rebuilding Expr/Query/Function values from the wire loads table-version metadata, which needs a retry loop.
    Handlers that carry such values must deserialize through here rather than calling
    proxy_protocol.deserialize_request() directly.
    """

    @retry_md_read_loop()
    def deserialize() -> dict:
        return proxy_protocol.deserialize_request(request)

    return deserialize()


def _create_table(request: ProxyRequest) -> tuple[list, bool]:
    kwargs = _deserialize_args(request)
    cat = get_runtime().catalog
    tbl, was_created = cat.create_table(**kwargs)
    with cat.begin_md_read_xact():
        md = cat.read_md_for_export(tbl)
    return md, was_created


def _create_view(request: ProxyRequest) -> tuple[list, bool]:
    kwargs = _deserialize_args(request)
    cat = get_runtime().catalog
    tbl, was_created = cat.create_view(**kwargs)
    with cat.begin_md_read_xact():
        md = cat.read_md_for_export(tbl)
    return md, was_created


def _create_from_model(request: ProxyRequest) -> tuple[list, bool]:
    kwargs = _deserialize_args(request)
    base_dict = kwargs.pop('base')

    @retry_md_read_loop()
    def build_base() -> Any:
        return None if base_dict is None else Query.from_dict(base_dict)

    cat = get_runtime().catalog
    tbl, was_created = cat.create_from_model(base=build_base(), **kwargs)
    with cat.begin_md_read_xact():
        md = cat.read_md_for_export(tbl)
    return md, was_created


def _update_from_model(request: ProxyRequest) -> None:
    # Deserialize through the read-transaction path, since each Updates carries Exprs (column value expressions).
    kwargs = _deserialize_args(request)
    get_runtime().catalog.update_from_model(kwargs['updates'])


def _get_table(request: ProxyRequest) -> list | None:
    kwargs = _deserialize_args(request)
    cat = get_runtime().catalog
    tbl = cat.get_table(**kwargs)
    if tbl is None:
        return None
    with cat.begin_md_read_xact():
        return cat.read_md_for_export(tbl)


def _get_table_by_id(request: ProxyRequest) -> list | None:
    kwargs = _deserialize_args(request)
    cat = get_runtime().catalog

    @retry_md_read_loop()
    def load() -> list | None:
        tbl = cat.get_table_by_id(**kwargs)
        return None if tbl is None else cat.read_md_for_export(tbl)

    return load()


def _import_table(request: ProxyRequest) -> tuple[list, bool]:
    # md becomes the metadata of the copy and must have the metadata version of this database
    if request.schema_version != MD_SCHEMA_VERSION:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'Cannot copy a table into this database: the client uses metadata version {request.schema_version}, and '
            f'the database runs Pixeltable {__version__} with metadata version {MD_SCHEMA_VERSION}. Install Pixeltable '
            f'{__version__} on the client.',
        )
    # The daemon downloads the files of one chunk at a time, so that the temp disk holds the media files of only one
    # chunk. deserialize_request() needs the downloaded files, so each chunk is deserialized after its download.
    kwargs = proxy_protocol.deserialize_request(
        request, {name: arg for name, arg in request.args.items() if name != 'chunks'}
    )
    if kwargs['md'].tbl_md.view_md is not None:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_ARGUMENT, 'import_table(): md must be the metadata of a base table'
        )

    def localize_chunks() -> Iterator[table_copy.CopyChunk]:
        for chunk_args in request.args['chunks']:
            _localize_remote_parts(request, chunk_args)
            chunk = proxy_protocol.deserialize_request(request, chunk_args)
            # The SDK always uploads the rows and media files, but a hand-made request can give a plain path instead.
            # Refuse it, so that a caller cannot make the daemon read an arbitrary file on the daemon machine.
            uploaded = request._uploaded_names.keys()
            if chunk['rows_file'] not in uploaded or not uploaded >= set(chunk['media'].values()):
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_ARGUMENT, 'import_table(): the rows and media files must be uploaded files'
                )
            yield table_copy.CopyChunk(
                pathlib.Path(chunk['rows_file']), {url: pathlib.Path(path) for url, path in chunk['media'].items()}
            )

    cat = get_runtime().catalog
    tbl, was_created = cat.import_table(**kwargs, chunks=localize_chunks())
    with cat.begin_md_read_xact():
        md = cat.read_md_for_export(tbl)
    return md, was_created


def _get_table_paths_md(request: ProxyRequest) -> list:
    return get_runtime().catalog.get_table_paths_md_export(**proxy_protocol.deserialize_request(request))


def _catalog_method(request: ProxyRequest) -> Any:
    """Generic handler for catalog methods whose return value is directly serializable."""
    method = getattr(get_runtime().catalog, request.method)
    return method(**proxy_protocol.deserialize_request(request))


def _resolve_tbl(path_key: TablePathKey) -> LocalTable:
    tbl_id, effective_version = path_key.keys[0].tbl_id, path_key.keys[0].effective_version
    cat = get_runtime().catalog

    @retry_md_read_loop()
    def resolve() -> LocalTable | None:
        return cat.get_table_by_id(tbl_id, effective_version)

    tbl = resolve()
    if tbl is None:
        raise excs.table_was_dropped(tbl_id)
    return tbl


def _current_key(md: list[TableVersionMd]) -> TablePathKey:
    return TablePathKey(tuple(TableVersionKey(UUID(m.tbl_md.tbl_id), m.version_md.version) for m in md))


def _get_metadata(request: ProxyRequest, tbl: LocalTable) -> Any:
    return tbl.get_metadata()


def _list_views(request: ProxyRequest, tbl: LocalTable) -> Any:
    return tbl.list_views(recursive=proxy_protocol.deserialize_request(request)['recursive'])


def _get_versions(request: ProxyRequest, tbl: LocalTable) -> Any:
    return tbl.get_versions(proxy_protocol.deserialize_request(request)['n'])


def _insert(request: ProxyRequest, tbl: LocalTable) -> Any:
    # only an InsertableTableProxy dispatches 'insert', so a non-InsertableTable here is an internal error
    assert isinstance(tbl, InsertableTable), tbl
    kwargs = _deserialize_args(request)
    return tbl.insert(
        kwargs['rows'],
        on_error=kwargs['on_error'],
        if_exists=kwargs['if_exists'],
        print_stats=kwargs['print_stats'],
        return_rows=kwargs['return_rows'],
    )


def _insert_source(request: ProxyRequest, tbl: LocalTable) -> Any:
    assert isinstance(tbl, InsertableTable), tbl
    kwargs = _deserialize_args(request)
    # 'source' is a local temp path (a sent file), a remote URL string, or a directory tree (a sent directory).
    # tbl.insert() reads a local path or a URL directly; a directory tree is reassembled here.
    source = kwargs['source']
    root: pathlib.Path | None = None
    try:
        if isinstance(source, list):
            root = TempStore.create_path()
            source = str(proxy_protocol.decode_dir_tree(source, root, request._uploaded_names))
        return tbl.insert(
            source,
            source_format=kwargs['source_format'],
            schema_overrides=kwargs['schema_overrides'],
            on_error=kwargs['on_error'],
            if_exists=kwargs['if_exists'],
            print_stats=kwargs['print_stats'],
            return_rows=kwargs['return_rows'],
            **(kwargs['extra_fields'] or {}),
        )
    finally:
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)


def _insert_hf_dataset(request: ProxyRequest, tbl: LocalTable) -> Any:
    import datasets  # type: ignore[import-untyped]

    assert isinstance(tbl, InsertableTable), tbl
    kwargs = _deserialize_args(request)
    # reassemble the sent save_to_disk() directory tree and load it back
    root = TempStore.create_path()
    try:
        dataset_dir = proxy_protocol.decode_dir_tree(kwargs['files'], root, request._uploaded_names)
        dataset = datasets.load_from_disk(str(dataset_dir))
        return tbl.insert(
            dataset,
            schema_overrides=kwargs['schema_overrides'],
            on_error=kwargs['on_error'],
            if_exists=kwargs['if_exists'],
            print_stats=kwargs['print_stats'],
            return_rows=kwargs['return_rows'],
            **(kwargs['extra_fields'] or {}),
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _insert_sql_source(request: ProxyRequest, tbl: LocalTable) -> Any:
    # only an InsertableTableProxy with send_connect_url=True dispatches this, so a non-InsertableTable is an
    # internal error
    assert isinstance(tbl, InsertableTable), tbl
    kwargs = _deserialize_args(request)
    # the daemon connects to the source database itself and streams it in through the normal SqlDataNode path
    engine = sql.create_engine(kwargs['connect_url'])
    try:
        with engine.connect() as conn:
            # text(...) executes like a SELECT here; SqlDataNode reads its rows positionally by col_names
            sql_source = SqlDataSource(
                select_stmt=cast(Any, sql.text(kwargs['sql_text'])), col_names=kwargs['col_names'], conn=conn
            )
            return tbl._insert_sql_source(
                sql_source,
                on_error=kwargs['on_error'],
                print_stats=kwargs['print_stats'],
                return_rows=kwargs['return_rows'],
            )
    finally:
        engine.dispose()


def _insert_query(request: ProxyRequest, tbl: LocalTable) -> Any:
    # only an InsertableTableProxy dispatches 'insert_query', so a non-InsertableTable here is an internal error
    assert isinstance(tbl, InsertableTable), tbl
    kwargs = _deserialize_args(request)

    # from_dict() loads the query's table metadata, which is disallowed inside a plain transaction
    @retry_md_read_loop()
    def build() -> Query:
        return Query.from_dict(kwargs['query'])

    return tbl.insert(
        build(),
        on_error=kwargs['on_error'],
        if_exists=kwargs['if_exists'],
        print_stats=kwargs['print_stats'],
        return_rows=kwargs['return_rows'],
    )


def _compute(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.compute(kwargs['rows'], outputs=kwargs['outputs'], on_error=kwargs['on_error'])


def _update(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.update(kwargs['value_spec'], where=kwargs['where'], return_rows=kwargs['return_rows'])


def _batch_update(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.batch_update(kwargs['rows'], if_not_exists=kwargs['if_not_exists'], return_rows=kwargs['return_rows'])


def _delete(request: ProxyRequest, tbl: LocalTable) -> Any:
    return tbl.delete(where=_deserialize_args(request)['where'])


def _revert(request: ProxyRequest, tbl: LocalTable) -> None:
    tbl.revert()


def _add_columns(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.add_columns(kwargs['schema'], if_exists=kwargs['if_exists'])


def _add_column(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.add_column(if_exists=kwargs['if_exists'], **kwargs['columns'])


def _add_computed_column(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.add_computed_column(
        stored=kwargs['stored'],
        destination=kwargs['destination'],
        custom_metadata=kwargs['custom_metadata'],
        comment=kwargs['comment'],
        print_stats=kwargs['print_stats'],
        on_error=kwargs['on_error'],
        if_exists=kwargs['if_exists'],
        **kwargs['columns'],
    )


def _alter_computed_column(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.alter_computed_column(recompute=kwargs['recompute'], **kwargs['columns'])


def _drop_column(request: ProxyRequest, tbl: LocalTable) -> None:
    kwargs = _deserialize_args(request)
    tbl.drop_column(kwargs['column'], if_not_exists=kwargs['if_not_exists'])


def _rename_column(request: ProxyRequest, tbl: LocalTable) -> None:
    kwargs = _deserialize_args(request)
    tbl.rename_column(kwargs['old_name'], kwargs['new_name'])


def _alter_column(request: ProxyRequest, tbl: LocalTable) -> None:
    kwargs = _deserialize_args(request)
    tbl.alter_column(kwargs['column'], type_=kwargs['type_'])


def _add_btree_index(request: ProxyRequest, tbl: LocalTable) -> None:
    kwargs = _deserialize_args(request)
    tbl.add_btree_index(kwargs['column'], idx_name=kwargs['idx_name'], if_exists=kwargs['if_exists'])


def _add_embedding_index(request: ProxyRequest, tbl: LocalTable) -> None:
    kwargs = _deserialize_args(request)
    tbl.add_embedding_index(
        kwargs['column'],
        idx_name=kwargs['idx_name'],
        embedding=kwargs['embedding'],
        string_embed=kwargs['string_embed'],
        image_embed=kwargs['image_embed'],
        metric=kwargs['metric'],
        precision=kwargs['precision'],
        if_exists=kwargs['if_exists'],
    )


def _drop_embedding_index(request: ProxyRequest, tbl: LocalTable) -> None:
    kwargs = _deserialize_args(request)
    tbl.drop_embedding_index(
        column=kwargs['column'], idx_name=kwargs['idx_name'], if_not_exists=kwargs['if_not_exists']
    )


def _drop_index(request: ProxyRequest, tbl: LocalTable) -> None:
    kwargs = _deserialize_args(request)
    tbl.drop_index(column=kwargs['column'], idx_name=kwargs['idx_name'], if_not_exists=kwargs['if_not_exists'])


def _recompute_columns(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl.recompute_columns(*kwargs['columns'], where=kwargs['where'], errors_only=kwargs['errors_only'])


def _check_recompute(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl._check_recompute(*kwargs['columns'], errors_only=kwargs['errors_only'])


def _get_path(request: ProxyRequest, tbl: LocalTable) -> Any:
    return tbl._path()


def _copy(request: ProxyRequest, tbl: LocalTable) -> tuple[list, bool]:
    assert isinstance(tbl, InsertableTable), tbl
    new_tbl, was_created = tbl._copy(**proxy_protocol.deserialize_request(request))
    assert isinstance(new_tbl, LocalTable), new_tbl
    cat = get_runtime().catalog
    with cat.begin_md_read_xact():
        md = cat.read_md_for_export(new_tbl)
    return md, was_created


def _describe(request: ProxyRequest, tbl: LocalTable) -> Any:
    # rebase the title onto the client's catalog so it shows the table's full pxt:// path
    args = proxy_protocol.deserialize_request(request)
    catalog_uri = Path.parse(args['catalog_uri'], allow_empty_path=True)
    display_path = tbl._path().with_catalog(catalog_uri)
    helper = tbl._descriptors(path=display_path)
    return {'str': helper.to_string(), 'html': helper.to_html()}


def _column_description(request: ProxyRequest, tbl: LocalTable) -> Any:
    kwargs = _deserialize_args(request)
    return tbl._column_description(
        kwargs['column'], kwargs['html'], Path.parse(kwargs['catalog_uri'], allow_empty_path=True)
    )


def _build_query(query_dict: dict) -> Query:
    # from_dict() loads metadata
    @retry_md_read_loop()
    def build() -> Query:
        return Query.from_dict(query_dict)

    return proxy_protocol.check_query(build())


def _query_collect(request: ProxyRequest) -> bytes:
    payload = proxy_protocol.deserialize_request(request)
    query = _build_query(payload['query'])
    return query._collect_content(args=payload.get('args'))


def _query_count(request: ProxyRequest) -> int:
    return _build_query(proxy_protocol.deserialize_request(request)['query']).count()


def _encode_row_media(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converter for row dicts containing references to local files."""
    for row in rows:
        for name in row:
            row[name] = proxy_protocol.encode_local_path(row[name])
    return rows


def _encode_row_batch(batch: RowBatch) -> RowBatch:
    """Converter for a RowBatch containing references to local files."""
    return batch._map_values(proxy_protocol.encode_local_path)


def _encode_update_status(status: UpdateStatus) -> UpdateStatus:
    """Converter for handlers returning an UpdateStatus with rows."""
    if status.rows is not None:
        _encode_row_media(status.rows)  # mutates the row dicts in place (UpdateStatus is frozen)
    return status


# Catalog methods: handler(request) -> serializable result.
_HANDLERS: dict[tuple[str, str], Callable[[ProxyRequest], Any]] = {
    ('CatalogBase', 'create_table'): _create_table,
    ('CatalogBase', 'create_view'): _create_view,
    ('CatalogBase', 'create_from_model'): _create_from_model,
    ('CatalogBase', 'update_from_model'): _update_from_model,
    ('CatalogBase', 'get_table'): _get_table,
    ('CatalogBase', 'get_table_by_id'): _get_table_by_id,
    ('CatalogBase', 'get_table_paths_md'): _get_table_paths_md,
    ('CatalogBase', 'move'): _catalog_method,
    ('CatalogBase', 'drop_table'): _catalog_method,
    ('CatalogBase', 'get_dir_contents'): _catalog_method,
    ('CatalogBase', 'create_dir'): _catalog_method,
    ('CatalogBase', 'drop_dir'): _catalog_method,
    ('CatalogBase', 'import_table'): _import_table,
    ('Query', 'collect'): _query_collect,
    ('Query', 'count'): _query_count,
}

# Mutations are gated on schema-version staleness (handle() withholds + returns current_md if the client's
# snapshot_path_key is behind); reads run unconditionally.
_MUTATION_METHODS: frozenset[str] = frozenset(
    {
        'alter_column',
        'insert',
        'insert_source',
        'insert_hf_dataset',
        'insert_sql_source',
        'insert_query',
        'update',
        'delete',
        'batch_update',
        'revert',
        'add_columns',
        'add_column',
        'add_computed_column',
        'alter_computed_column',
        'drop_column',
        'rename_column',
        'add_btree_index',
        'add_embedding_index',
        'drop_embedding_index',
        'drop_index',
        'recompute_columns',
    }
)

# methods whose handler returns the encoded response body, rather than a value for encode_response()
_BODY_METHODS: frozenset[tuple[str, str]] = frozenset({('Query', 'collect')})

# Path-bearing Table methods: handler(request, tbl) -> result; handle() resolves tbl and sends current md back.
_TABLE_HANDLERS: dict[tuple[str, str], Callable[[ProxyRequest, 'LocalTable'], Any]] = {
    ('Table', 'alter_column'): _alter_column,
    ('Table', 'get_metadata'): _get_metadata,
    ('Table', '_path'): _get_path,
    ('Table', '_copy'): _copy,
    ('Table', 'describe'): _describe,
    ('Table', '_column_description'): _column_description,
    ('Table', 'list_views'): _list_views,
    ('Table', 'get_versions'): _get_versions,
    ('Table', 'insert'): _insert,
    ('Table', 'insert_source'): _insert_source,
    ('Table', 'insert_hf_dataset'): _insert_hf_dataset,
    ('Table', 'insert_sql_source'): _insert_sql_source,
    ('Table', 'insert_query'): _insert_query,
    ('Table', 'compute'): _compute,
    ('Table', 'update'): _update,
    ('Table', 'delete'): _delete,
    ('Table', 'batch_update'): _batch_update,
    ('Table', 'revert'): _revert,
    ('Table', 'add_columns'): _add_columns,
    ('Table', 'add_column'): _add_column,
    ('Table', 'add_computed_column'): _add_computed_column,
    ('Table', 'alter_computed_column'): _alter_computed_column,
    ('Table', 'drop_column'): _drop_column,
    ('Table', 'rename_column'): _rename_column,
    ('Table', 'add_btree_index'): _add_btree_index,
    ('Table', 'add_embedding_index'): _add_embedding_index,
    ('Table', 'drop_embedding_index'): _drop_embedding_index,
    ('Table', 'drop_index'): _drop_index,
    ('Table', 'recompute_columns'): _recompute_columns,
    ('Table', '_check_recompute'): _check_recompute,
}

# (class, method) -> output converter, for the methods whose result can carry media. handle() applies the
# converter (if any) to a handler's return value before serialization.
_RESULT_CONVERTERS: dict[tuple[str, str], Callable[[Any], Any]] = {
    ('Table', 'insert'): _encode_update_status,
    ('Table', 'insert_source'): _encode_update_status,
    ('Table', 'insert_hf_dataset'): _encode_update_status,
    ('Table', 'insert_sql_source'): _encode_update_status,
    ('Table', 'insert_query'): _encode_update_status,
    ('Table', 'compute'): _encode_row_batch,
    ('Table', 'update'): _encode_update_status,
    ('Table', 'batch_update'): _encode_update_status,
}
