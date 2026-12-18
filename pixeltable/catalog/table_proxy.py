from __future__ import annotations

import builtins
import functools
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence, TypeVar
from uuid import UUID

import pydantic
from typing_extensions import TypeForm

import pixeltable.exceptions as excs
from pixeltable import type_system as ts
from pixeltable.utils import parse_local_file_path
from pixeltable.utils.object_stores import warn_if_pxtfs_destination

from ..exprs import ColumnRef
from .globals import normalize_schema
from .path import Path as CatalogPath
from .table import Table
from .table_path import TableMdPath, TablePathKey
from .types import TableVersionKey, TableVersionMd
from .utils import rebase_table_md

if TYPE_CHECKING:
    from pathlib import Path

    import torch.utils.data

    from pixeltable import exprs
    from pixeltable.func.function import Function
    from pixeltable.io.table_data_conduit import PydanticTableDataConduit
    from pixeltable.row import RowBatch
    from pixeltable.service.proxy_client import ProxyClient
    from pixeltable.types import ColumnSpec

    from ..globals import TableDataSource
    from .table_metadata import TableMetadata, VersionMetadata
    from .update_status import UpdateStatus


class StaleMdError(Exception):
    """Raised by ProxyClient.dispatch_table_method() when the server refused a mutation whose args were prepared against
    a schema that is no longer current. The caller's md has been refreshed; see retries_on_stale_md()."""


_retry_scope = threading.local()

F = TypeVar('F', bound=Callable[..., Any])


def retries_on_stale_md(method: F) -> F:
    """Run a mutation method again after StaleMdError, so that it prepares its args against the refreshed md.

    Iterator arguments are materialized first, so that a repeated run sees the same values. Only the outermost
    decorated call retries; nested ones let StaleMdError through to it.
    """

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if getattr(_retry_scope, 'active', False):
            return method(*args, **kwargs)
        args = tuple(list(a) if isinstance(a, Iterator) else a for a in args)
        kwargs = {k: list(v) if isinstance(v, Iterator) else v for k, v in kwargs.items()}
        _retry_scope.active = True
        try:
            while True:
                try:
                    return method(*args, **kwargs)
                except StaleMdError:
                    continue
        finally:
            _retry_scope.active = False

    return wrapper  # type: ignore[return-value]


class TableProxy(Table):
    """A handle to a hosted table.

    Backed by a TableMdPath obtained from the dispatch server, so schema introspection works locally.

    Thread-safe.
    """

    # self._id + self._effective_version uniquely identify the schema entity
    _effective_version: int | None

    _path_key: TablePathKey  # reflects tbl_md_path; immutable; shared read-only across threads
    _local: threading.local  # per-thread tbl_md_path; seeded by the constructing thread, else lazily fetched
    _client: 'ProxyClient'
    _catalog_uri: CatalogPath  # the hosted catalog this proxy lives in; stamped onto md paths for query routing

    def __init__(self, id: UUID, effective_version: int | None, tbl_md_path: TableMdPath, client: 'ProxyClient'):
        super().__init__(id)
        self._effective_version = effective_version
        self._path_key = tbl_md_path.key()
        self._local = threading.local()
        self._local.tbl_md_path = tbl_md_path
        self._client = client
        self._catalog_uri = tbl_md_path.catalog_uri

    @property
    def _tbl_md_path(self) -> TableMdPath:
        md_path = getattr(self._local, 'tbl_md_path', None)
        if md_path is None:
            md_path = self._fetch_md_path()
            self._local.tbl_md_path = md_path
        return md_path

    @property
    def _is_anon_snapshot(self) -> bool:
        return self._effective_version is not None

    def _fetch_md_path(self) -> TableMdPath:
        # reach the table by id; the leaf's effective version pins the right version for a snapshot proxy
        md = self._client.send_request(
            'CatalogBase', 'get_table_by_id', {'tbl_id': self._id, 'version': self._effective_version}
        )
        if md is None:
            raise excs.table_was_dropped(self._id)
        return TableMdPath.from_md(md, self._is_anon_snapshot, self._catalog_uri)

    def _refresh_md_path(self, md: list[TableVersionMd]) -> None:
        self._local.tbl_md_path = TableMdPath.from_md(md, self._is_anon_snapshot, catalog_uri=self._catalog_uri)

    @staticmethod
    def _dispatch_args(local_vars: dict[str, Any]) -> dict[str, Any]:
        """Build a server-dispatch args dict from a method's locals().

        Must be called as the first statement of the method (before any other local is bound), so that local_vars
        contains exactly the method's parameters. Callers then mutate the returned dict for any args that need
        transforming before dispatch.
        """
        return {k: v for k, v in local_vars.items() if k != 'self'}

    def _dispatch(self, method: str, args: dict[str, Any]) -> Any:
        tbl_key = TableVersionKey(self._id, self._effective_version)
        try:
            return self._client.dispatch_table_method(
                method,
                args,
                path_key=TablePathKey((tbl_key,)),
                tbl_schema_versions=self._tbl_md_path.schema_versions(),
                refresh=self._refresh_md_path,
            )
        except StaleMdError:
            assert getattr(_retry_scope, 'active', False), f'{method} must be called through @retries_on_stale_md'
            raise

    def _name(self) -> str:
        return self._tbl_md_path.tbl_name()

    def __eq__(self, other: object) -> bool:
        # two proxy handles denote the same table when they share a table id; built fresh per call (unlike
        # local handles, which the catalog caches), so identity comparison would be wrong
        return isinstance(other, TableProxy) and other._id == self._id

    def __hash__(self) -> int:
        return hash(self._id)

    def _get_version(self) -> int | None:
        return self._tbl_md_path.version()

    def _is_data_versioned(self) -> bool:
        return self._tbl_md_path.is_data_versioned()

    def _dir_id(self) -> UUID | None:
        raise NotImplementedError

    def _path(self) -> CatalogPath:
        # the server returns the in-db path (org/db dropped on the wire); rebase onto this proxy's catalog
        return self._dispatch('_path', {}).with_catalog(self._catalog_uri)

    @property
    def _tbl_path(self) -> TableMdPath:
        return self._tbl_md_path

    def get_metadata(self) -> 'TableMetadata':
        return rebase_table_md(self._dispatch('get_metadata', {}), self._catalog_uri)

    def __getattr__(self, name: str) -> 'exprs.ColumnRef':
        if name.startswith('_'):
            # an internal/dunder attribute miss is never a column; raise now to avoid recursing via _tbl_md_path
            raise AttributeError(name)
        col_md = self._tbl_path.get_column_md_by_name(name)
        if col_md is None:
            raise AttributeError(f'Unknown column: {name}')
        return ColumnRef(col_md, self._tbl_path.is_validate_on_read(col_md))

    def __getitem__(self, name: str) -> 'exprs.ColumnRef':
        return getattr(self, name)

    def list_views(self, *, recursive: bool = True) -> list[str]:
        return self._dispatch('list_views', self._dispatch_args(locals()))

    def columns(self) -> list[str]:
        return [col_md.name for col_md in self._tbl_path.column_md() if col_md.name is not None]

    def describe(self) -> None:
        if getattr(builtins, '__IPYTHON__', False):
            from IPython.display import Markdown, display

            display(Markdown(self._repr_html_()))
        else:
            print(repr(self))

    def __repr__(self) -> str:
        # send the uri as a string: proxy_protocol drops org/db from wire Paths, which is exactly what describe needs
        return self._dispatch('describe', {'catalog_uri': self._catalog_uri.uri_str})['str']

    def _repr_html_(self) -> str:
        return self._dispatch('describe', {'catalog_uri': self._catalog_uri.uri_str})['html']

    def _column_description(self, column: ColumnRef, html: bool) -> str:
        return self._dispatch(
            '_column_description', {'column': column, 'html': html, 'catalog_uri': self._catalog_uri.uri_str}
        )

    def to_pytorch_dataset(self, image_format: str = 'pt') -> 'torch.utils.data.IterableDataset':
        raise self._unsupported_export('to_pytorch_dataset()')

    def to_coco_dataset(self) -> Path:
        raise self._unsupported_export('to_coco_dataset()')

    @staticmethod
    def _unsupported_export(method: str) -> excs.RequestError:
        return excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'{method} is not supported for hosted tables yet; select() the rows you need, collect() them and build '
            'the result from them instead.',
        )

    @retries_on_stale_md
    def add_columns(
        self,
        schema: Mapping[str, TypeForm | ColumnSpec],
        if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
    ) -> UpdateStatus:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('add columns to')
        self._validate_column_schema(schema)
        bound_args['schema'] = normalize_schema(schema)
        return self._dispatch('add_columns', bound_args)

    @retries_on_stale_md
    def add_column(
        self,
        *,
        if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
        **kwargs: TypeForm | ColumnSpec,
    ) -> UpdateStatus:
        self._check_single_column_kwarg('add_column', '`col_name=col_type`', kwargs)
        bound_args = self._dispatch_args(locals())
        self._check_mutable('add columns to')
        self._validate_column_schema(kwargs)
        bound_args['columns'] = normalize_schema(bound_args.pop('kwargs'))
        return self._dispatch('add_column', bound_args)

    @retries_on_stale_md
    def add_computed_column(
        self,
        *,
        stored: bool | None = None,
        destination: str | Path | None = None,
        custom_metadata: Any = None,
        comment: str = '',
        print_stats: bool = False,
        on_error: Literal['abort', 'ignore'] = 'abort',
        if_exists: Literal['error', 'ignore', 'replace'] = 'error',
        **kwargs: exprs.Expr,
    ) -> UpdateStatus:
        bound_args = self._dispatch_args(locals())
        self._check_single_column_kwarg('add_computed_column', '`col_name=col_type` or `col_name=expression`', kwargs)
        self._check_mutable('add columns to')
        # the daemon validates the column, where none of the caller's code runs
        warn_if_pxtfs_destination(next(iter(kwargs)), destination)
        bound_args['columns'] = bound_args.pop('kwargs')
        return self._dispatch('add_computed_column', bound_args)

    @retries_on_stale_md
    def alter_computed_column(self, *, recompute: bool = True, **kwargs: exprs.Expr) -> UpdateStatus:
        bound_args = self._dispatch_args(locals())
        self._check_single_column_kwarg('alter_computed_column', '`col_name=expression`', kwargs)
        self._check_mutable('alter columns of')
        bound_args['columns'] = bound_args.pop('kwargs')
        return self._dispatch('alter_computed_column', bound_args)

    @retries_on_stale_md
    def drop_column(self, column: str | ColumnRef, if_not_exists: Literal['error', 'ignore'] = 'error') -> None:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('drop columns from')
        self._dispatch('drop_column', bound_args)

    @retries_on_stale_md
    def rename_column(self, old_name: str, new_name: str) -> None:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('rename columns of')
        self._dispatch('rename_column', bound_args)

    @retries_on_stale_md
    def alter_column(self, column: str | ColumnRef, *, type_: TypeForm) -> None:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('alter columns of')

        # normalize type_ to a ColumnType so that it can be serialized
        bound_args['type_'] = ts.ColumnType.normalize_type(type_, allow_builtin_types=False)
        self._dispatch('alter_column', bound_args)

    @retries_on_stale_md
    def add_btree_index(
        self, column: str | ColumnRef, *, idx_name: str | None = None, if_exists: Literal['error', 'ignore'] = 'error'
    ) -> None:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('add an index to')
        self._dispatch('add_btree_index', bound_args)

    @retries_on_stale_md
    def add_embedding_index(
        self,
        column: str | ColumnRef,
        *,
        idx_name: str | None = None,
        embedding: Function | None = None,
        string_embed: Function | None = None,
        image_embed: Function | None = None,
        audio_embed: Function | None = None,
        video_embed: Function | None = None,
        document_embed: Function | None = None,
        metric: Literal['cosine', 'ip', 'l2'] = 'cosine',
        precision: Literal['fp16', 'fp32'] = 'fp16',
        if_exists: Literal['error', 'ignore', 'replace', 'replace_force'] = 'error',
    ) -> None:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('add an index to')
        self._validate_embedding_args(embedding, string_embed, image_embed)
        self._dispatch('add_embedding_index', bound_args)

    @retries_on_stale_md
    def drop_embedding_index(
        self,
        *,
        column: str | ColumnRef | None = None,
        idx_name: str | None = None,
        if_not_exists: Literal['error', 'ignore'] = 'error',
    ) -> None:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('drop an index from')
        self._dispatch('drop_embedding_index', bound_args)

    @retries_on_stale_md
    def drop_index(
        self,
        *,
        column: str | ColumnRef | None = None,
        idx_name: str | None = None,
        if_not_exists: Literal['error', 'ignore'] = 'error',
    ) -> None:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('drop an index from')
        self._dispatch('drop_index', bound_args)

    def insert(
        self,
        source: TableDataSource | None = None,
        /,
        *,
        source_format: Literal['csv', 'excel', 'parquet', 'json'] | None = None,
        schema_overrides: dict[str, ts.ColumnType] | None = None,
        on_error: Literal['abort', 'ignore'] = 'abort',
        if_exists: Literal['error', 'ignore'] = 'error',
        print_stats: bool = False,
        return_rows: bool = False,
        **kwargs: Any,
    ) -> UpdateStatus: ...

    def compute(
        self,
        source: Sequence[dict[str, Any]] | Sequence[pydantic.BaseModel],
        /,
        *,
        outputs: Sequence[str | ColumnRef] | None = None,
        on_error: Literal['abort', 'ignore'] = 'abort',
    ) -> RowBatch:
        # str/bytes are technically Sequences; reject them explicitly (with a clear message) rather than letting
        # them fall through to the element-type check or be interpreted as paths/URLs
        if isinstance(source, (str, bytes)) or not isinstance(source, Sequence) or len(source) == 0:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                'compute() requires a non-empty sequence of dicts or pydantic models',
            )
        if not all(isinstance(row, (dict, pydantic.BaseModel)) for row in source):
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, 'compute() requires a sequence of dicts or pydantic models'
            )
        self._validate_compute()
        output_md = self._resolve_compute_outputs(outputs)
        rows = self._convert_local_paths(self._prepare_rows(list(source)))
        output_names = None if output_md is None else [md.name for md in output_md]
        return self._dispatch('compute', {'rows': rows, 'outputs': output_names, 'on_error': on_error})

    def _media_column_names(self) -> set[str]:
        return {
            col_md.name
            for col_md in self._tbl_md_path.column_md()
            if col_md.name is not None and col_md.col_type.is_media_type()
        }

    def _convert_local_paths(self, rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert local file path values of media columns to LocalFile for correct request serialization."""
        from pixeltable.service.proxy_protocol import LocalFile

        rows = list(rows)
        media_cols = self._media_column_names()
        if len(media_cols) == 0:
            return rows

        converted: list[dict[str, Any]] = []
        for row in rows:
            new_row = row
            for name in media_cols & row.keys():
                val = row[name]
                if isinstance(val, str):
                    p = parse_local_file_path(val)
                    if p is not None:
                        if new_row is row:
                            new_row = dict(row)
                        new_row[name] = LocalFile(str(p))
            converted.append(new_row)
        return converted

    def _prepare_rows(self, source: list[Any]) -> list[dict[str, Any]]:
        """
        Validate and normalize a non-empty list of dict/pydantic source rows for the hosted catalog:
        - pydantic models are validated and converted to dicts on the client (the model classes aren't
          importable on the server); the server's compute plan checks for required columns
        - plain dicts are sent as-is
        """
        if isinstance(source[0], pydantic.BaseModel):
            from pixeltable.io.table_data_conduit import PydanticTableDataConduit

            source = self._pydantic_to_rows(PydanticTableDataConduit(source), check_required=False)
        rows: list[dict[str, Any]] = []
        for source_row in source:
            if not isinstance(source_row, dict):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, 'Hosted table rows must be dicts or pydantic models.'
                )
            rows.append(source_row)
        return rows

    def _pydantic_to_rows(
        self, converter: PydanticTableDataConduit, *, check_required: bool = True
    ) -> list[dict[str, Any]]:
        """Validate pydantic models against this table's schema and convert them to insertable dicts."""
        converter.add_table_info(self)
        if not check_required:
            converter.reqd_col_names.clear()
        converter.prepare_for_insert_into_table()
        # TODO: this materializes all rows to send them in one request; streaming them to the daemon would bound the
        # client's memory
        return list(converter.rows())

    @retries_on_stale_md
    def update(
        self, value_spec: dict[str, Any], where: 'exprs.Expr' | None = None, *, return_rows: bool = False
    ) -> UpdateStatus:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('update')
        self._validate_update_value_spec(value_spec)
        self._validate_where(where)
        return self._dispatch('update', bound_args)

    @retries_on_stale_md
    def batch_update(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        if_not_exists: Literal['error', 'ignore', 'insert'] = 'error',
        return_rows: bool = False,
    ) -> UpdateStatus:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('update')
        bound_args['rows'] = list(rows)
        return self._dispatch('batch_update', bound_args)

    @retries_on_stale_md
    def recompute_columns(
        self, *columns: str | ColumnRef, where: 'exprs.Expr' | None = None, errors_only: bool = False
    ) -> UpdateStatus:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('recompute columns of')
        bound_args['columns'] = list(columns)
        return self._dispatch('recompute_columns', bound_args)

    def _check_recompute(self, *columns: str | ColumnRef, errors_only: bool = False) -> list[str]:
        bound_args = self._dispatch_args(locals())
        self._check_mutable('recompute columns of')
        bound_args['columns'] = list(columns)
        return self._dispatch('_check_recompute', bound_args)

    @retries_on_stale_md
    def revert(self) -> None:
        self._check_mutable('revert')
        self._dispatch('revert', {})

    def get_versions(self, n: int | None = None) -> list[VersionMetadata]:
        return self._dispatch('get_versions', self._dispatch_args(locals()))
