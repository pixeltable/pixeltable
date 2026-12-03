"""Pixeltable Cloud home storage (``pxt://org:db/buckets/<bucket>/...``).

``pxtfs://org:db/<bucket>/...``, the older spelling, names the same objects.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import botocore
import botocore.credentials
from boto3.resources.base import ServiceResource
from botocore.client import BaseClient
from botocore.credentials import CredentialResolver, RefreshableCredentials
from botocore.session import get_session as get_botocore_session

from pixeltable import ErrorCode, exceptions as excs
from pixeltable.env import Env
from pixeltable.utils.cloud_utils import get_bucket_credentials, get_presigned_url_from_cloud
from pixeltable.utils.object_stores import (
    PXT_BUCKETS_DIR,
    S3_COMPATIBLE_TARGETS,
    FileDestination,
    ObjectStoreBase,
    StorageObjectAddress,
    StorageTarget,
)
from pixeltable.utils.s3_store import S3Store

_logger = logging.getLogger(__name__)

_PXT_URI_PATTERN = re.compile(rf'^pxt://[^/]+/{PXT_BUCKETS_DIR}/([^/?#]+)(.*)$')

# how often a write rejected for lack of space checks the quota again
_QUOTA_RECHECK_INTERVAL_S = 60.0


@dataclass
class _PxtStoreCacheEntry:
    """Boto3 client/resource and quota state for a bucket, or for a prefix within it."""

    client: BaseClient | None  # populated after boto3 session is built
    resource: ServiceResource | None  # populated after boto3 session is built
    physical_bucket_name: str
    endpoint_url: str
    storage_provider: str
    prefix: str | None = None  # the credentials' scope; None for the whole bucket
    no_space_left: bool = False
    no_space_detail: str | None = None  # the control plane's text for no_space_left, if it sent one
    no_space_warned: bool = False  # tracks whether warning has been issued for no space left in pixeltable store
    quota_checked_at: float = field(default_factory=time.monotonic)  # when no_space_left was last fetched


# guards the check-then-insert on the cached pxt_store entries: building one fetches credentials from the cloud,
# so two threads must not build the same entry
_pxt_store_entries_lock = threading.Lock()


class _PxtStoreCredentialProvider(botocore.credentials.CredentialProvider):
    """Supplies RefreshableCredentials to a botocore session via the CredentialResolver chain."""

    METHOD = 'pxt-store'
    CANONICAL_NAME = 'custom-pxt-store'

    def __init__(self, creds: RefreshableCredentials) -> None:
        self._creds = creds

    def load(self) -> RefreshableCredentials:
        return self._creds


def _handle_no_space_warning(no_space_left: bool, entry: _PxtStoreCacheEntry, org: str, db: str, bucket: str) -> None:
    if no_space_left:
        if entry.no_space_warned:
            return
        warnings.warn(
            entry.no_space_detail
            or f'Pixeltable store for pxt://{org}:{db}/buckets/{bucket} has no space left. '
            'Only read and delete operations are allowed.',
            category=excs.PixeltableWarning,
            stacklevel=3,
        )
        entry.no_space_warned = True
    else:
        entry.no_space_warned = False


def _refresh_credentials(org: str, db: str, bucket: str, entry: _PxtStoreCacheEntry) -> dict[str, str]:
    """Fetch fresh credentials and update the cache entry"""
    creds = get_bucket_credentials(org, db, bucket, entry.prefix)
    expiry_time = datetime.now(tz=timezone.utc) + timedelta(seconds=creds.ttl_seconds)

    entry.no_space_left = creds.no_space_left
    entry.no_space_detail = creds.no_space_detail
    entry.quota_checked_at = time.monotonic()
    if creds.resolved_bucket_name:
        entry.physical_bucket_name = creds.resolved_bucket_name

    _handle_no_space_warning(creds.no_space_left, entry, org, db, bucket)

    _logger.info(
        'Refreshed bucket credentials for %s:%s (ttl=%ds, no_space_left=%s)',
        org,
        db,
        creds.ttl_seconds,
        creds.no_space_left,
    )
    return {
        'access_key': creds.access_key_id,
        'secret_key': creds.secret_access_key,
        'token': creds.session_token,
        'expiry_time': expiry_time.isoformat(),
    }


def _build_pxt_store_entry(org: str, db: str, bucket: str, prefix: str | None = None) -> _PxtStoreCacheEntry:
    """Fetch credentials and build a boto3 session for the bucket, or for `prefix` within it."""
    creds = get_bucket_credentials(org, db, bucket, prefix)

    entry = _PxtStoreCacheEntry(
        client=None,
        resource=None,
        physical_bucket_name=creds.resolved_bucket_name,
        endpoint_url=creds.endpoint_url,
        no_space_left=creds.no_space_left,
        no_space_detail=creds.no_space_detail,
        storage_provider=creds.storage_provider,
        prefix=prefix,
    )

    _handle_no_space_warning(creds.no_space_left, entry, org, db, bucket)

    # Build RefreshableCredentials from the initial fetch, reusing its result
    # to avoid a redundant management API call.
    expiry_time = datetime.now(tz=timezone.utc) + timedelta(seconds=creds.ttl_seconds)
    initial_metadata = {
        'access_key': creds.access_key_id,
        'secret_key': creds.secret_access_key,
        'token': creds.session_token,
        'expiry_time': expiry_time.isoformat(),
    }

    # keeps credentials fresh without triggering botocore's immediate-refresh behavior.
    refreshable_creds = RefreshableCredentials.create_from_metadata(
        metadata=initial_metadata,
        refresh_using=lambda: _refresh_credentials(org, db, bucket, entry),
        method='pxt-store',
        advisory_timeout=60,  # start refreshing 60s before expiry (non-blocking, best-effort)
        mandatory_timeout=30,  # block and force refresh if credentials expire within 30s
    )

    # Use a fresh botocore session with our credential provider as the sole entry in the
    # resolver chain, preventing fallthrough to env vars, config files, or instance metadata.
    botocore_session = get_botocore_session()
    resolver = CredentialResolver(providers=[_PxtStoreCredentialProvider(refreshable_creds)])
    botocore_session.register_component('credential_provider', resolver)
    boto3_session = boto3.Session(botocore_session=botocore_session)

    entry.client = boto3_session.client(
        's3',
        endpoint_url=creds.endpoint_url,
        region_name='auto',
        config=botocore.config.Config(
            max_pool_connections=30,
            connect_timeout=15,
            read_timeout=30,
            retries={'max_attempts': 3, 'mode': 'adaptive'},
            signature_version='s3v4',
            s3={'addressing_style': 'path'},
            user_agent_extra='pixeltable',
        ),
    )
    entry.resource = boto3_session.resource('s3', endpoint_url=creds.endpoint_url, region_name='auto')

    _logger.info(f'Initialized session for pxt://{org}:{db}/buckets/{bucket}/{prefix or ""}')
    return entry


def _get_or_create_pxt_store_entry(org: str, db: str, bucket: str) -> _PxtStoreCacheEntry:
    """Return the cached entry for org:db:bucket"""
    # one session per bucket, with credentials for the whole bucket: media files sit in random shard directories,
    # so a session per prefix would mean one per read
    cache_key = f'{org}:{db}:{bucket}'
    pxt_store_client_dict = Env.get().object_store_clients(StorageTarget.PIXELTABLE_STORE)
    with _pxt_store_entries_lock:
        entry = pxt_store_client_dict.clients.get(cache_key)
        if entry is None:
            entry = _build_pxt_store_entry(org, db, bucket)
            pxt_store_client_dict.clients[cache_key] = entry
    return entry


class PxtStore(ObjectStoreBase):
    """Wraps a provider-specific store with management API credential refresh."""

    soa: StorageObjectAddress
    _pxt_store_entry: _PxtStoreCacheEntry
    _store: ObjectStoreBase  # underlying provider store (S3Store, AzureBlobStore, GCSStore, etc.)

    def __init__(self, soa: StorageObjectAddress, *, scope_credentials: bool = False) -> None:
        """
        Args:
            scope_credentials: If True, the store gets credentials limited to `soa.prefix`, in a session of its own
                that is not cached: such a prefix, like `uploads/<request>/`, is not reused.
        """
        assert soa.storage_target == StorageTarget.PIXELTABLE_STORE

        self.soa = soa
        org, db, bucket = soa.account, soa.account_extension, soa.container
        if scope_credentials:
            self._pxt_store_entry = _build_pxt_store_entry(org, db, bucket, soa.prefix)
        else:
            self._pxt_store_entry = _get_or_create_pxt_store_entry(org, db, bucket)
        physical_soa = soa._replace(container=self._pxt_store_entry.physical_bucket_name)
        self._store = self._build_store(physical_soa)

    def _build_store(self, soa: StorageObjectAddress) -> ObjectStoreBase:
        """Instantiate the correct underlying store based on the resolved provider."""
        assert self._pxt_store_entry.client is not None
        assert self._pxt_store_entry.resource is not None
        assert self._pxt_store_entry.storage_provider is not None

        try:
            storage_target = StorageTarget(self._pxt_store_entry.storage_provider)
        except ValueError:
            supported = ', '.join(t.name for t in StorageTarget)
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Invalid storage provider {self._pxt_store_entry.storage_provider!r}. Supported: {supported}',
            ) from None

        if storage_target not in S3_COMPATIBLE_TARGETS:
            supported = ', '.join(t.name for t in S3_COMPATIBLE_TARGETS)
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Storage target {storage_target.value!r} not supported. Supported: {supported}',
            )

        return S3Store(soa, client=self._pxt_store_entry.client, resource=self._pxt_store_entry.resource)

    def _to_logical_uri(self, store_object_uri: str) -> str:
        """Create object uri with logical bucket name, store_object_uri is a pxt:// uri with physical bucket name."""
        assert store_object_uri.startswith('pxt://')
        physical, logical = self._pxt_store_entry.physical_bucket_name, self.soa.container

        matched = _PXT_URI_PATTERN.match(store_object_uri)
        assert matched, f'Unexpected pxt URI shape in {store_object_uri!r}'

        bucket, path = matched.group(1), matched.group(2)
        if bucket == logical:
            return store_object_uri
        assert bucket == physical, (
            f'Unexpected bucket segment {bucket!r} in {store_object_uri!r} (expected {physical!r} or {logical!r})'
        )
        return f'{self.soa.container_free_uri}{logical}{path}'

    def validate(self, error_col_name: str) -> str | None:
        """Probe the store's prefix and return the logical base URI on success."""
        assert isinstance(self._store, S3Store)

        try:
            _ = self._store.list_objects(return_uri=False, n_max=1)
            return self._to_logical_uri(self._store.base_uri)
        except excs.ExternalServiceError:
            # Re-raise bucket specific errors (connection issues, permission denied, etc.)
            raise
        except excs.NotFoundError:
            # Handle not found gracefully
            _logger.warning(f'Bucket not found during validation for {error_col_name}')
            return None
        except Exception as e:
            # Catch any unexpected errors
            raise excs.ExternalServiceError(
                excs.ErrorCode.PROVIDER_ERROR,
                f'Unexpected error validating storage for {error_col_name}: {e}',
                provider=self._pxt_store_entry.storage_provider,
            ) from e

    def resolve_destination(
        self, tbl_id: uuid.UUID, col_id: int, tbl_version: int, ext: str | None = None
    ) -> FileDestination:
        inner = self._store.resolve_destination(tbl_id, col_id, tbl_version, ext=ext)
        return FileDestination(url=self._to_logical_uri(inner.url), remote_key=inner.remote_key)

    def _check_space(self) -> None:
        """Raise an error if the store has no space left for a new object."""
        entry = self._pxt_store_entry
        now = time.monotonic()
        if entry.no_space_left and now - entry.quota_checked_at >= _QUOTA_RECHECK_INTERVAL_S:
            # the flag otherwise updates only when botocore refreshes the credentials, which a rejected write never
            # triggers; the window starts before the call, so a failed check also waits it out
            entry.quota_checked_at = now
            try:
                _refresh_credentials(self.soa.account, self.soa.account_extension, self.soa.container, entry)
            except excs.ExternalServiceError as e:
                _logger.warning('Could not check the quota of %s: %s', self.soa.prefix_free_uri, e)
        if entry.no_space_left and entry.no_space_detail is not None:
            # the error raise_if_refused() raises for the control plane's STORE_FULL refusal of an upload URL
            raise excs.ExternalServiceError(
                ErrorCode.PROVIDER_BAD_REQUEST,
                entry.no_space_detail,
                provider='pixeltable_cloud',
                provider_error_code='STORE_FULL',
            )
        if entry.no_space_left:
            raise excs.ServiceUnavailableError(
                ErrorCode.STORE_UNAVAILABLE,
                'No space left in Pixeltable store. Only read and delete operations are allowed.',
            )

    def copy_local_file(self, src_path: Path, dest: FileDestination) -> str:
        self._check_space()
        # Inner S3 store reads dest.remote_key for the upload and returns dest.url; since
        # dest.url is already the logical (pxt://) URL, we can pass dest through unchanged.
        return self._store.copy_local_file(src_path, dest)

    def copy_object(self, src: StorageObjectAddress, dest: FileDestination) -> str | None:
        if src.prefix_free_uri != self.soa.prefix_free_uri:
            return None
        self._check_space()
        # src spells the logical bucket name, and the inner store copies inside the physical bucket
        return self._store.copy_object(src._replace(container=self._pxt_store_entry.physical_bucket_name), dest)

    def copy_object_to_local_file(self, src_path: str, dest_path: Path) -> None:
        return self._store.copy_object_to_local_file(src_path, dest_path)

    def count(self, tbl_id: uuid.UUID, tbl_version: int | None = None) -> int:
        return self._store.count(tbl_id, tbl_version)

    def delete(self, tbl_id: uuid.UUID, tbl_version: int | None = None) -> int | None:
        return self._store.delete(tbl_id, tbl_version)

    def list_objects(self, return_uri: bool, n_max: int = 10) -> list[str]:
        results = self._store.list_objects(return_uri, n_max)
        if return_uri:
            return [self._to_logical_uri(r) for r in results]
        return results

    def create_presigned_url(self, soa: StorageObjectAddress, expiration_seconds: int) -> str:
        """Request a presigned GET URL from the management API."""
        if not soa.has_object:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'StorageObjectAddress does not contain an object name: {soa}'
            )
        return get_presigned_url_from_cloud(
            org=soa.account,
            db=soa.account_extension or '',
            bucket=soa.container,
            key=soa.key,
            method='get',
            expiration=expiration_seconds,
        )
