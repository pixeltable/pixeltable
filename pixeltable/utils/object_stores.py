from __future__ import annotations

import dataclasses
import enum
import os
import re
import sys
import urllib.parse
import urllib.request
import uuid
import warnings
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from uuid import UUID

from tenacity import RetryCallState, retry, stop_after_attempt, wait_exponential_jitter

from pixeltable import env, exceptions as excs
from pixeltable.config import Config
from pixeltable.utils.http import DOWNLOAD_USER_AGENT, is_retryable_error, retry_if_retryable_error


@dataclasses.dataclass(frozen=True)
class FileDestination:
    """A file destination: the final URL plus exactly one store-specific identifier.

    Self-contained (no catalog references), so instances can be passed across threads.
    """

    url: str  # final URL of the persisted file (returned to the caller on success)

    # Store-specific destination identifier; exactly one is set, depending on store type.
    local_path: Path | None = None  # LocalStore: filesystem destination
    remote_key: str | None = None  # cloud stores: object key / blob name within the bucket / container


class StorageTarget(enum.Enum):
    """Enumeration of storage kinds."""

    LOCAL_STORE = 'os'  # Local file system
    S3_STORE = 's3'  # Amazon S3
    R2_STORE = 'r2'  # Cloudflare R2
    B2_STORE = 'b2'  # Backblaze B2
    TIGRIS_STORE = 'tigris'  # Tigris
    GCS_STORE = 'gs'  # Google Cloud Storage
    AZURE_STORE = 'az'  # Azure Blob Storage
    HTTP_STORE = 'http'  # HTTP/HTTPS
    PIXELTABLE_STORE = 'pxtfs'  # Pixeltable storage

    def __str__(self) -> str:
        return self.value


# S3-compatible targets that use boto3
S3_COMPATIBLE_TARGETS = frozenset(
    {StorageTarget.S3_STORE, StorageTarget.R2_STORE, StorageTarget.B2_STORE, StorageTarget.TIGRIS_STORE}
)

# a pxt://<org>:<db> path under this root directory addresses one of the database's storage buckets; any other
# pxt:// path is a catalog path
PXT_BUCKETS_DIR = 'buckets'


class StorageObjectAddress(NamedTuple):
    """Contains components of an object address.
    Unused components are empty strings.
    """

    storage_target: StorageTarget  # The kind of storage referenced. This is NOT the same as the scheme.
    scheme: str  # The scheme parsed from the source
    account: str = ''  # Account number parsed from the source when applicable
    account_extension: str = ''  # Account extension parsed from the source when applicable
    container: str = ''  # Container / bucket name parsed from the source
    key: str = ''  # Key parsed from the source (prefix + object_name)
    prefix: str = ''  # Prefix (within the bucket) parsed from the source
    object_name: str = ''  # Object name parsed from the source (if requested and applicable)
    path: Path | None = None

    @property
    def has_object(self) -> bool:
        return len(self.object_name) > 0

    @property
    def is_http_readable(self) -> bool:
        return self.scheme.startswith('http') and self.has_object

    @property
    def is_azure_scheme(self) -> bool:
        return self.scheme in ('wasb', 'wasbs', 'abfs', 'abfss')

    @property
    def has_valid_storage_target(self) -> bool:
        return self.storage_target in (
            StorageTarget.LOCAL_STORE,
            StorageTarget.S3_STORE,
            StorageTarget.R2_STORE,
            StorageTarget.B2_STORE,
            StorageTarget.TIGRIS_STORE,
            StorageTarget.GCS_STORE,
            StorageTarget.AZURE_STORE,
            StorageTarget.HTTP_STORE,
            StorageTarget.PIXELTABLE_STORE,
        )

    @property
    def prefix_free_uri(self) -> str:
        """Return the URI without any prefixes."""
        if self.storage_target == StorageTarget.PIXELTABLE_STORE:
            return f'{self.container_free_uri}{self.container}/'
        if self.is_azure_scheme:
            return f'{self.scheme}://{self.container}@{self.account}.{self.account_extension}/'
        if self.account and self.account_extension:
            return f'{self.scheme}://{self.account}.{self.account_extension}/{self.container}/'
        if self.account_extension:
            return f'{self.scheme}://{self.account_extension}/{self.container}/'
        return f'{self.scheme}://{self.container}/'

    @property
    def container_free_uri(self) -> str:
        """Return the URI without any prefixes."""
        assert not self.is_azure_scheme, 'Azure storage requires a container name'
        if self.storage_target == StorageTarget.PIXELTABLE_STORE:
            return f'{self.scheme}://{self.account}:{self.account_extension}/{PXT_BUCKETS_DIR}/'
        if self.account and self.account_extension:
            return f'{self.scheme}://{self.account}.{self.account_extension}/'
        if self.account_extension:
            return f'{self.scheme}://{self.account_extension}/'
        return f'{self.scheme}://'

    @property
    def to_path(self) -> Path:
        assert self.storage_target == StorageTarget.LOCAL_STORE
        assert self.path is not None
        return self.path

    def __str__(self) -> str:
        """A debug aid to override default str representation. Not to be used for any purpose."""
        if self.storage_target == StorageTarget.PIXELTABLE_STORE:
            return f'{self.storage_target}..{self.prefix_free_uri}{self.prefix}{self.object_name}'
        return f'{self.storage_target}..{self.scheme}://{self.account}.{self.account_extension}/{self.container}/{self.prefix}{self.object_name}'

    def __repr__(self) -> str:
        """A debug aid to override default repr representation. Not to be used for any purpose."""
        return (
            f'SObjectAddress(client: {self.storage_target!r}, s: {self.scheme!r}, a: {self.account!r}, '
            f'ae: {self.account_extension!r}, c: {self.container!r}, '
            f'p: {self.prefix!r}, o: {self.object_name!r})'
        )


class ObjectPath:
    PATTERN = re.compile(r'([0-9a-fA-F]+)_(\d+)_(\d+)_([0-9a-fA-F]+)')  # tbl_id, col_id, version, uuid

    @classmethod
    def table_prefix(cls, tbl_id: UUID) -> str:
        """Construct a unique unix-style prefix for objects in a table (without leading/trailing slashes)."""
        assert isinstance(tbl_id, uuid.UUID)
        return tbl_id.hex

    @classmethod
    def create_prefix_raw(cls, tbl_id: UUID, col_id: int, tbl_version: int, ext: str | None = None) -> tuple[str, str]:
        """Construct a unique unix-style prefix and filename for a persisted file.
        The results are derived from table, col, and version specs.
        Returns:
            prefix: a unix-style prefix for the file without leading/trailing slashes
            filename: a unique filename for the file without leading slashes
        """
        table_prefix = cls.table_prefix(tbl_id)
        id_hex = uuid.uuid4().hex
        prefix = f'{table_prefix}/{id_hex[:2]}/{id_hex[:4]}'
        filename = f'{table_prefix}_{col_id}_{tbl_version}_{id_hex}{ext or ""}'
        return prefix, filename

    @classmethod
    def is_table_object(cls, url: str, tbl_id: UUID) -> bool:
        """Return True if url has the prefix and filename that create_prefix_raw() creates for a file of tbl_id."""
        table_prefix = cls.table_prefix(tbl_id)
        url_path = PurePosixPath(urllib.parse.urlparse(url).path)
        return table_prefix in url_path.parent.parts and url_path.name.startswith(f'{table_prefix}_')

    @classmethod
    def separate_prefix_object(cls, path_and_object: str, may_contain_object_name: bool) -> tuple[str, str]:
        path = path_and_object
        object_name = ''
        if not may_contain_object_name or path.endswith('/'):
            prefix = path.rstrip('/')
        elif '/' in path:
            # If there are slashes in the path, separate into prefix and object
            prefix, object_name = path.rsplit('/', 1)
            prefix = prefix.rstrip('/')
        else:
            # If no slashes, the entire path is the object name
            prefix = ''
            object_name = path
        if len(prefix) > 0 and not prefix.endswith('/'):
            prefix += '/'
        return prefix, object_name

    @classmethod
    def parse_object_storage_addr1(cls, src_addr: str) -> StorageObjectAddress:
        """
        Parses a cloud storage URI into its scheme, bucket, and key.

        Args:
            uri (str): The cloud storage URI (e.g., "gs://my-bucket/path/to/object.txt").

        Returns:
            StorageObjectAddress: A NamedTuple containing components of the address.

        Formats:
            s3://container/<optional prefix>/<optional object>
            gs://container/<optional prefix>/<optional object>
            wasb[s]://container@account.blob.core.windows.net/<optional prefix>/<optional object>
            abfs[s]://container@account.dfs.core.windows.net/<optional prefix>/<optional object>
            https://account.blob.core.windows.net/container/<optional prefix>/<optional object>
            https://account.r2.cloudflarestorage.com/container/<optional prefix>/<optional object>
            https://raw.github.com/pixeltable/pixeltable/main/docs/resources/images/000000000030.jpg
            pxt://org:db/buckets/home/<optional prefix>/<optional object>
            pxtfs://org:db/home/<optional prefix>/<optional object> (the older spelling of the same address)
        """
        parsed = urllib.parse.urlparse(src_addr)
        scheme = parsed.scheme.lower()
        account_name = ''
        account_extension = ''
        container = ''
        key = ''
        path = None

        # len(parsed.scheme) == 1 occurs for Windows drive letters like C:\
        if not parsed.scheme or len(parsed.scheme) == 1:
            # If no scheme, treat as local file path; this will be further validated before use
            storage_target = StorageTarget.LOCAL_STORE
            scheme = 'file'
            path = Path(src_addr)

        elif scheme == 'file':
            storage_target = StorageTarget.LOCAL_STORE
            pth = parsed.path
            if parsed.netloc:
                # This is a UNC path, ie, file://host/share/path/to/file
                pth = f'\\\\{parsed.netloc}{pth}'
            path = Path(urllib.parse.unquote(urllib.request.url2pathname(pth)))
            key = str(parsed.path).lstrip('/')

        elif scheme in ('s3', 'gs'):
            storage_target = StorageTarget.S3_STORE if scheme == 's3' else StorageTarget.GCS_STORE
            container = parsed.netloc
            key = parsed.path.lstrip('/')

        elif scheme in ('wasb', 'wasbs', 'abfs', 'abfss'):
            # Azure-specific URI schemes
            # wasb[s]://container@account.blob.core.windows.net/<optional prefix>/<optional object>
            # abfs[s]://container@account.dfs.core.windows.net/<optional prefix>/<optional object>
            storage_target = StorageTarget.AZURE_STORE
            container_and_account = parsed.netloc
            if '@' in container_and_account:
                container, account_host = container_and_account.split('@', 1)
                account_name = account_host.split('.')[0]
                account_extension = account_host.split('.', 1)[1]
            else:
                raise ValueError(f'Invalid Azure URI format: {src_addr}')
            key = parsed.path.lstrip('/')

        elif scheme in ('http', 'https'):
            # Standard HTTP(S) URL format
            # https://account.blob.core.windows.net/container/<optional path>/<optional object>
            # https://account.r2.cloudflarestorage.com/container/<optional path>/<optional object>
            # https://s3.us-west-004.backblazeb2.com/container/<optional path>/<optional object>
            # https://t3.storage.dev/container/<optional path>/<optional object> (Tigris)
            # and possibly others
            key = parsed.path
            if 'cloudflare' in parsed.netloc:
                storage_target = StorageTarget.R2_STORE
            elif 'backblazeb2' in parsed.netloc:
                storage_target = StorageTarget.B2_STORE
            elif 'windows' in parsed.netloc:
                storage_target = StorageTarget.AZURE_STORE
            elif 't3.storage.dev' in parsed.netloc:
                storage_target = StorageTarget.TIGRIS_STORE
            else:
                storage_target = StorageTarget.HTTP_STORE
            if storage_target in (
                StorageTarget.S3_STORE,
                StorageTarget.AZURE_STORE,
                StorageTarget.R2_STORE,
                StorageTarget.B2_STORE,
                StorageTarget.TIGRIS_STORE,
            ):
                account_name = parsed.netloc.split('.', 1)[0]
                account_extension = parsed.netloc.split('.', 1)[1]
                path_parts = key.lstrip('/').split('/', 1)
                container = path_parts[0] if path_parts else ''
                key = path_parts[1] if len(path_parts) > 1 else ''
            else:
                account_extension = parsed.netloc
            key = key.lstrip('/')
        elif scheme in ('pxtfs', 'pxt'):
            # pxt://org:db/buckets/<bucket>[/optional/prefix], also spelled pxtfs://org:db/<bucket>[/optional/prefix]
            # Currently only 'home' bucket is supported.
            # 'home' is a logical name resolved to a physical R2 bucket name at runtime via the management API.
            storage_target = StorageTarget.PIXELTABLE_STORE
            netloc_parts = parsed.netloc.split(':')
            if len(netloc_parts) != 2 or not netloc_parts[0] or not netloc_parts[1]:
                raise ValueError(
                    f"Invalid {scheme}:// store URI '{parsed.geturl()}': netloc must be 'org:db', got '{src_addr}'"
                )
            account_name, account_extension = netloc_parts  # org, db
            raw_path = parsed.path.lstrip('/')
            if scheme == 'pxt':
                # catalog paths share the scheme; only the buckets/ directory addresses storage
                buckets_dir, _, raw_path = raw_path.partition('/')
                if buckets_dir != PXT_BUCKETS_DIR:
                    raise ValueError(
                        f"Invalid pxt:// store URI '{src_addr}': a storage address has the form "
                        f"'pxt://<org>:<db>/{PXT_BUCKETS_DIR}/home[/<key>]'; other pxt:// paths are catalog paths"
                    )
            path_parts = raw_path.split('/', 1)
            container = path_parts[0]
            if not container:
                raise ValueError(
                    f"Invalid {scheme}:// store URI '{parsed.geturl()}': bucket segment is required, got '{src_addr}'"
                )
            if container != 'home':
                raise ValueError(
                    f"Invalid {scheme}:// store URI '{parsed.geturl()}': only 'home' bucket is supported, "
                    f"got '{container}'"
                )
            key = path_parts[1] if len(path_parts) > 1 else ''
            # both spellings give the pxt address, so the store, its keys and the URLs it writes are the same
            scheme = 'pxt'
        else:
            raise ValueError(f'Unsupported URI scheme: {parsed.scheme}')

        r = StorageObjectAddress(storage_target, scheme, account_name, account_extension, container, key, '', '', path)
        assert r.has_valid_storage_target
        return r

    @classmethod
    def parse_object_storage_addr(cls, src_addr: str, allow_obj_name: bool) -> StorageObjectAddress:
        """
        Parses a cloud storage URI into its scheme, bucket, prefix, and object name.

        Args:
            uri (str): The cloud storage URI (e.g., "gs://my-bucket/path/to/object.txt").

        Returns:
            StorageObjectAddress: A NamedTuple containing components of the address.

        Formats:
            s3://container/<optional prefix>/<optional object>
            gs://container/<optional prefix>/<optional object>
            wasb[s]://container@account.blob.core.windows.net/<optional prefix>/<optional object>
            abfs[s]://container@account.dfs.core.windows.net/<optional prefix>/<optional object>
            https://account.blob.core.windows.net/container/<optional prefix>/<optional object>
            https://account.r2.cloudflarestorage.com/container/<optional prefix>/<optional object>
            https://raw.github.com/pixeltable/pixeltable/main/docs/resources/images/000000000030.jpg
            pxt://org:db/buckets/home/<optional prefix>/<optional object>
            pxtfs://org:db/home/<optional prefix>/<optional object> (the older spelling of the same address)
        """
        soa = cls.parse_object_storage_addr1(src_addr)
        prefix, object_name = cls.separate_prefix_object(soa.key, allow_obj_name)
        assert not object_name.endswith('/')
        r = soa._replace(prefix=prefix, object_name=object_name)
        return r

    @classmethod
    def canonical_uri(cls, uri: str) -> str:
        """uri, with a home-bucket address spelled pxt://<org>:<db>/buckets/home[/<key>], as stored objects are.

        Any other uri, including one the parser refuses, is returned unchanged.
        """
        try:
            soa = cls.parse_object_storage_addr1(uri)
        except ValueError:
            return uri
        if soa.storage_target != StorageTarget.PIXELTABLE_STORE:
            return uri
        return f'{soa.prefix_free_uri}{soa.key}' if len(soa.key) > 0 else soa.prefix_free_uri.rstrip('/')


def home_bucket_uri(org: str, db: str, key: str = '') -> str:
    """The address of key in the home bucket of hosted database org:db, or of the bucket itself if key is empty."""
    bucket_uri = StorageObjectAddress(
        StorageTarget.PIXELTABLE_STORE, 'pxt', account=org, account_extension=db, container='home'
    ).prefix_free_uri
    return f'{bucket_uri}{key}' if len(key) > 0 else bucket_uri.rstrip('/')


# a warning names the first caller outside these packages
_PIXELTABLE_PACKAGES = frozenset({'pixeltable', 'pixeltable_cli'})


def warn_if_pxtfs(dest: object, setting: str) -> None:
    """Warn that dest, the value a user chose for setting, spells a home-bucket address the deprecated pxtfs:// way.

    Call it only where a user's configuration or argument enters Pixeltable, never for a stored value. The warning
    names the user's line that led here, so the warnings registry shows it once per line.
    """
    if not isinstance(dest, str) or urllib.parse.urlparse(dest).scheme.lower() != 'pxtfs':
        return
    uri = ObjectPath.canonical_uri(dest)
    if uri == dest:
        return  # not a home-bucket address; validating the destination reports that
    warnings.warn(
        f'{setting} {dest!r} uses the deprecated pxtfs:// spelling; write {uri!r} instead. Values already stored as '
        'pxtfs:// keep reading.',
        excs.PixeltableDeprecationWarning,
        stacklevel=_first_caller_outside_pixeltable(),
    )


def warn_if_pxtfs_destination(col_name: str, dest: object) -> None:
    """warn_if_pxtfs() for dest, the destination a user chose for column col_name."""
    # one column operation can reach this from more than one caller, and the warnings registry shows the warning once
    # only because its text is the same
    warn_if_pxtfs(dest, f'Column {col_name!r}: destination')


def reject_local_dest_in_project(dest: str, setting: str, error_code: excs.ErrorCode) -> None:
    """Raise if dest is a local directory inside the project root."""
    project_root = Config.get().project_root
    if project_root is None:
        return
    addr = ObjectPath.parse_object_storage_addr(dest, allow_obj_name=False)
    if addr.storage_target == StorageTarget.LOCAL_STORE and addr.to_path.resolve().is_relative_to(project_root):
        raise excs.RequestError(
            error_code,
            f'{setting} {dest!r} is inside the project directory {project_root}, which `pxt db update` uploads. '
            'Use a directory outside the project, or an object store URL such as `s3://bucket/prefix`.',
            guide='tables',
        )


def _first_caller_outside_pixeltable() -> int:
    """The stacklevel for which warnings.warn(), called by this function's caller, names the first frame whose module
    is not part of Pixeltable, or the outermost frame if every one is."""
    frame = sys._getframe(1)
    level = 1
    while frame.f_back is not None and frame.f_globals.get('__name__', '').partition('.')[0] in _PIXELTABLE_PACKAGES:
        frame = frame.f_back
        level += 1
    return level


class ObjectStoreBase:
    def validate(self, error_prefix: str) -> str | None:
        """Check the store configuration. Returns base URI if store is accessible.

        Args:
            error_col_name: a string of the form 'Column {name}: ' used when raising errors

        Returns:
            Base URI for the store. This value is stored in any Column attached to the store.
        """
        raise AssertionError

    def resolve_destination(
        self, tbl_id: UUID, col_id: int, tbl_version: int, ext: str | None = None
    ) -> FileDestination:
        """Caller-thread side: compute a destination for a new file.

        Returns a FileDestination that captures everything a worker thread needs to
        perform the write, with no further catalog access required.
        """
        raise AssertionError

    def move_local_file(self, src_path: Path, dest: FileDestination) -> str | None:
        """Worker-thread side: attempt to move a local file to the destination.

        Returns the new file URL on success, or None if move is not supported (in which case
        the caller should fall back to copy_local_file). The default returns None;
        only stores that can perform an atomic move (e.g., LocalStore via filesystem rename)
        override this.
        """
        return None

    def copy_local_file(self, src_path: Path, dest: FileDestination) -> str:
        """Worker-thread side: copy a local file to the destination, returning the new file URL."""
        raise AssertionError

    def copy_object(self, src: StorageObjectAddress, dest: FileDestination) -> str | None:
        """Worker-thread side: copy the object src to the destination without a download, returning the new file URL.

        Returns None if this store cannot copy src itself, for example because src is in another bucket. The caller
        then downloads the object and stores the downloaded file. The default returns None.
        """
        return None

    def copy_object_to_local_file(self, src_path: str, dest_path: Path) -> None:
        """Copies an object from the store to a local media file.

        Args:
            src_path: The URI of the object in the store
            dest_path: The desired Path to the local file
        """
        raise AssertionError

    def count(self, tbl_id: UUID, tbl_version: int | None = None) -> int:
        """Return the number of objects in the store associated with the given tbl_id

        Args:
            tbl_id: Only count objects associated with a given table
            tbl_version: Only count objects associated with a specific table version

        Returns:
            Number of objects found with the specified criteria
        """
        raise AssertionError

    def delete(self, tbl_id: UUID, tbl_version: int | None = None) -> int | None:
        """Delete objects in the destination for a given table ID, table version.

        Args:
            tbl_id: Only count objects associated with a given table
            tbl_version: Only count objects associated with a specific table version

        Returns:
            Number of objects deleted or None if the store does not count deletions.
        """
        raise AssertionError

    def list_objects(self, return_uri: bool, n_max: int = 10) -> list[str]:
        """Return a list of objects in the store.

        Args:
            return_uri: If True, returns a full URI for each object, otherwise just the path to the object.
            n_max: Maximum number of objects to list
        """
        raise AssertionError

    def create_presigned_url(self, soa: StorageObjectAddress, expiration_seconds: int) -> str:
        """Create a presigned URL for downloading an object from the store.

        Args:
            soa: StorageObjectAddress containing the object location
            expiration_seconds: Time in seconds for the URL to remain valid

        Returns:
            A presigned HTTP URL that can be used to access the object
        """
        raise AssertionError


class ObjectOps:
    @classmethod
    def get_store(
        cls,
        dest: str | StorageObjectAddress | None,
        allow_obj_name: bool,
        col_name: str | None = None,
        *,
        scope_credentials: bool = False,
    ) -> ObjectStoreBase:
        from pixeltable.env import Env
        from pixeltable.utils.local_store import LocalStore

        dest = dest or str(Env.get().media_dir)  # Use local media dir as fallback
        soa = (
            dest
            if isinstance(dest, StorageObjectAddress)
            else ObjectPath.parse_object_storage_addr(dest, allow_obj_name=allow_obj_name)
        )
        if soa.storage_target == StorageTarget.LOCAL_STORE:
            return LocalStore(soa)
        if soa.storage_target == StorageTarget.PIXELTABLE_STORE:
            from pixeltable.utils.pxt_store import PxtStore

            return PxtStore(soa, scope_credentials=scope_credentials)
        if soa.storage_target in (
            StorageTarget.S3_STORE,
            StorageTarget.R2_STORE,
            StorageTarget.B2_STORE,
            StorageTarget.TIGRIS_STORE,
        ):
            from pixeltable.utils.s3_store import S3Store

            return S3Store(soa)
        if soa.storage_target == StorageTarget.GCS_STORE and soa.scheme == 'gs':
            env.Env.get().require_package('google.cloud.storage')
            from pixeltable.utils.gcs_store import GCSStore

            return GCSStore(soa)
        if soa.storage_target == StorageTarget.AZURE_STORE:
            env.Env.get().require_package('azure.storage.blob')
            from pixeltable.utils.azure_store import AzureBlobStore

            return AzureBlobStore(soa)
        if soa.storage_target == StorageTarget.HTTP_STORE and soa.is_http_readable:
            return HTTPStore(soa)
        error_col_name = f'Column {col_name!r}: ' if col_name is not None else ''
        raise excs.RequestError(
            excs.ErrorCode.INVALID_ARGUMENT,
            f'{error_col_name}`destination` must be a valid reference to a supported destination, got {dest!r}',
        )

    @classmethod
    def validate_destination(
        cls, dest: str | Path | None, col_name: str | None = None, *, allow_local: bool = True
    ) -> str:
        """Convert a Column destination parameter to a URI, else raise errors.
        Args:
            dest: The requested destination
            col_name: Used to raise error messages
            allow_local: If False, a local-filesystem destination is rejected
        Returns:
            URI of destination, or raises an error
        """
        error_col_str = f'column {col_name!r}' if col_name is not None else ''

        # General checks on any destination
        if isinstance(dest, Path):
            dest = str(dest)
        if dest is not None and not isinstance(dest, str):
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH, f'{error_col_str}: `destination` must be a string or path; got {dest!r}'
            )

        if not allow_local and dest is not None:
            soa = ObjectPath.parse_object_storage_addr(dest, allow_obj_name=False)
            if soa.storage_target == StorageTarget.LOCAL_STORE:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_ARGUMENT,
                    f'{error_col_str}: a local filesystem `destination` is not supported for a hosted table. Omit '
                    '`destination=` to use the default destination, or pass an object store URL such as '
                    '`s3://bucket/prefix`.',
                    guide='tables',
                )
        if dest is not None:
            reject_local_dest_in_project(dest, f'{error_col_str}: `destination`', excs.ErrorCode.INVALID_ARGUMENT)

        # Specific checks for storage backends
        store = cls.get_store(dest, False, col_name)
        dest2 = store.validate(error_col_str)
        if dest2 is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'{error_col_str}: `destination` must be a supported destination; got {dest!r}',
            )
        return dest2

    @classmethod
    def presigned_url(cls, uri: str, expiration_seconds: int) -> str:
        """An HTTP URL that reads the object at an object-store uri without credentials. An HTTP uri is returned
        as is; a local file uri is rejected, since it cannot be served over HTTP."""
        soa = ObjectPath.parse_object_storage_addr(uri, allow_obj_name=True)
        if soa.storage_target == StorageTarget.HTTP_STORE:
            return uri
        if soa.storage_target == StorageTarget.LOCAL_STORE:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                'Cannot generate presigned URL for local file:// URLs. '
                'Please use cloud storage (S3, GCS, Azure) for presigned URLs.',
            )
        store = cls.get_store(soa, allow_obj_name=True)
        return store.create_presigned_url(soa, expiration_seconds)

    @classmethod
    def copy_object_to_local_file(cls, src_uri: str, dest_path: Path) -> None:
        """Copy an object from a URL to a local Path. Thread safe.
        Raises an exception if the download fails or the scheme is not supported
        """
        soa = ObjectPath.parse_object_storage_addr(src_uri, allow_obj_name=True)
        store = cls.get_store(src_uri, True)
        store.copy_object_to_local_file(soa.object_name, dest_path)

    @classmethod
    def put_file(
        cls,
        destination: str | None,
        tbl_id: UUID,
        col_id: int,
        tbl_version: int,
        col_name: str,
        src_path: Path,
        relocate_or_delete: bool,
    ) -> str:
        """Move or copy a file to the destination, returning the file's URL within the destination.
        If relocate_or_delete is True and the file is in the TempStore, the file will be deleted after the operation.
        """
        store = cls.get_store(destination, False, col_name)
        dest = store.resolve_destination(tbl_id, col_id, tbl_version, ext=src_path.suffix)
        return cls.put_file_resolved(store, src_path, dest, relocate_or_delete)

    @classmethod
    def put_file_resolved(
        cls, store: ObjectStoreBase, src_path: Path, dest: FileDestination, relocate_or_delete: bool
    ) -> str:
        """Worker-thread version of put_file: performs move-or-copy with no catalog access."""
        from pixeltable.utils.local_store import TempStore

        if not relocate_or_delete:
            return store.copy_local_file(src_path, dest)

        assert TempStore.contains_path(src_path)
        try:
            moved_url = store.move_local_file(src_path, dest)
            if moved_url is not None:
                return moved_url
            return store.copy_local_file(src_path, dest)
        finally:
            if src_path.exists():
                TempStore.delete_media_file(src_path)

    @classmethod
    def copy_object_resolved(cls, store: ObjectStoreBase, src_uri: str, dest: FileDestination) -> str:
        """Worker-thread side: copy the object at src_uri to dest in store, returning the new file URL. The store
        copies the object itself if it can. Otherwise the object is downloaded and uploaded."""
        from pixeltable.utils.local_store import TempStore

        src = ObjectPath.parse_object_storage_addr(src_uri, allow_obj_name=True)
        copied_url = store.copy_object(src, dest)
        if copied_url is not None:
            return copied_url
        tmp_path = TempStore.create_path(extension=PurePosixPath(src.object_name).suffix)
        try:
            cls.copy_object_to_local_file(src_uri, tmp_path)
        except BaseException:
            # a failed download can leave a partial file
            if tmp_path.exists():
                TempStore.delete_media_file(tmp_path)
            raise
        return cls.put_file_resolved(store, tmp_path, dest, relocate_or_delete=True)

    @classmethod
    def delete(cls, dest: str | None, tbl_id: UUID, tbl_version: int | None = None) -> int | None:
        """Delete objects in the destination for a given table ID, table version.
        Returns:
            Number of objects deleted or None
        """
        store = cls.get_store(dest, False)
        return store.delete(tbl_id, tbl_version)

    @classmethod
    def count(
        cls,
        tbl_id: UUID,
        tbl_version: int | None = None,
        dest: str | None = None,
        default_input_dest: bool = False,
        default_output_dest: bool = False,
    ) -> int:
        """
        Return the count of objects in the destination for a given table ID.

        At most one of dest, default_input, default_output may be specified. If none are specified, the fallback is the
        local media directory.

        Args:
            tbl_id: Table ID for which to count objects
            tbl_version: If specified, only counts objects for a specific table version
            dest: The destination to count objects in
            default_input_dest: If `True`, use the default input media destination
            default_output_dest: If `True`, use the default output media destination
        """
        assert sum((dest is not None, default_input_dest, default_output_dest)) <= 1, (
            'At most one of dest, default_input, default_output may be specified'
        )
        if default_input_dest:
            dest = env.Env.get().default_input_media_dest
        if default_output_dest:
            dest = env.Env.get().default_output_media_dest
        store = cls.get_store(dest, False)
        return store.count(tbl_id, tbl_version)

    @classmethod
    def list_objects(cls, dest: str | None, return_uri: bool, n_max: int = 10) -> list[str]:
        """Return a list of objects found in the specified destination bucket.
        The dest specification string must not contain an object name.
        Each returned object includes the full set of prefixes.
        if return_uri is True, full URI's are returned; otherwise, just the object keys.
        """
        store = cls.get_store(dest, False)
        return store.list_objects(return_uri, n_max)

    @classmethod
    def list_uris(cls, source_uri: str, n_max: int = 10) -> list[str]:
        """Return a list of URIs found within the specified uri"""
        return cls.list_objects(source_uri, True, n_max)


def _wait_retry_after(retry_state: RetryCallState) -> float:
    """Honors the server-requested Retry-After delay (capped at 60s), falling back to exponential backoff."""
    exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
    retry_after = is_retryable_error(exc)[1] if isinstance(exc, Exception) else None
    if retry_after is not None:
        return min(retry_after, 60.0)
    return wait_exponential_jitter(initial=1.0, max=16.0)(retry_state)


class HTTPStore(ObjectStoreBase):
    base_url: str

    def __init__(self, soa: StorageObjectAddress):
        self.base_url = f'{soa.scheme}://{soa.account_extension}/{soa.prefix}'
        if not self.base_url.endswith('/'):
            self.base_url += '/'

    @retry(retry=retry_if_retryable_error, wait=_wait_retry_after, stop=stop_after_attempt(4), reraise=True)
    def copy_object_to_local_file(self, src_path: str, dest_path: Path) -> None:
        url = self.base_url + src_path
        req = urllib.request.Request(url, headers={'User-Agent': DOWNLOAD_USER_AGENT})
        with urllib.request.urlopen(req) as resp, open(dest_path, 'wb') as f:
            data = resp.read()
            f.write(data)
            f.flush()  # Ensures Python buffers are written to OS
            os.fsync(f.fileno())  # Forces OS to write to physical storage

    def create_presigned_url(self, soa: StorageObjectAddress, expiration_seconds: int) -> str:
        """Create a presigned URL for HTTP storage (returns the HTTP URL as-is).

        Args:
            soa: StorageObjectAddress containing the object location
            expiration_seconds: Time in seconds for the URL to remain valid (ignored for HTTP)

        Returns:
            The HTTP URL as-is since it's already servable
        """
        if not soa.has_object:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'StorageObjectAddress does not contain an object name: {soa}'
            )

        # Construct the full HTTP URL from the StorageObjectAddress
        return f'{soa.scheme}://{soa.account_extension}/{soa.key}'
