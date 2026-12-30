from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

from pixeltable import exceptions as excs
from pixeltable.runtime import get_runtime

from .table_version import TableVersion
from .types import TableVersionKey

if TYPE_CHECKING:
    from pixeltable.catalog import Column


class TableVersionHandle:
    """
    Indirection mechanism for TableVersion instances, which get resolved against the catalog at runtime.

    Thread-safe: no mutable state.
    """

    key: TableVersionKey

    # creation timestamp of the pinned version; tells it apart from a later version that reuses its number after a
    # revert. None if live or unknown (eg, reconstructed from a key).
    created_at: float | None

    def __init__(self, key: TableVersionKey, *, created_at: float | None = None):
        self.key = key
        self.created_at = created_at

    def __deepcopy__(self, memo: dict[int, object] | None = None) -> TableVersionHandle:
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TableVersionHandle):
            return False
        return self.id == other.id and self.effective_version == other.effective_version

    def __hash__(self) -> int:
        return hash((self.id, self.effective_version))

    def __repr__(self) -> str:
        return f'TableVersionHandle(id={self.id!r}, effective_version={self.effective_version})'

    @property
    def id(self) -> UUID:
        return self.key.tbl_id

    @property
    def effective_version(self) -> int | None:
        return self.key.effective_version

    @property
    def is_snapshot(self) -> bool:
        return self.effective_version is not None

    def get(self) -> TableVersion:
        """
        Resolve this handle to the TableVersion instance from the catalog.

        Inside a transaction, always defers to the catalog, which returns the version consistent with the
        transaction's view. Outside a transaction, a snapshot version can be served from the catalog's cache without
        starting a transaction; a live version (effective_version is None) is always fetched from the database.

        Raises if the version was reverted, including when a later operation reused its number.
        """
        tv = self._resolve()
        if self.created_at is not None and tv.created_at != self.created_at:
            raise excs.NotFoundError(
                excs.ErrorCode.TABLE_NOT_FOUND, f'Version {self.effective_version} of table {self.id} does not exist'
            )
        return tv

    def _resolve(self) -> TableVersion:
        runtime = get_runtime()
        cat = runtime.catalog
        if runtime.in_xact:
            # disable validation because we can get here during the TableVersion initialization while the instance is
            # not yet valid.
            return cat._get_tbl_version(self.key, validate_initialized=False)

        # TODO: a pinned handle must also raise after another process reverts its version
        if self.effective_version is not None:
            cached_tv = cat._tbl_versions.get(self.key)
            if cached_tv is not None:
                cat._tbl_versions.move_to_end(self.key)
                return cached_tv

        return cat.get_tbl_version(self.key)

    def as_dict(self) -> dict:
        return self.key.as_dict()

    @classmethod
    def from_dict(cls, d: dict) -> TableVersionHandle:
        return cls(TableVersionKey.from_dict(d))


@dataclass(frozen=True)
class ColumnHandle:
    """
    Indirection mechanism for Column instances, which get resolved against the catalog at runtime.

    Thread-safe: stateless beyond the underlying TableVersionHandle.
    """

    tbl_version: TableVersionHandle
    col_id: int

    def get(self) -> 'Column':
        tv = self.tbl_version.get()
        if self.col_id not in tv.cols_by_id:
            drop_info = ''
            if tv.is_data_versioned:
                schema_version_drop = tv._tbl_md.column_md[self.col_id].schema_version_drop
                drop_info = f'; it was dropped in table version {schema_version_drop}'
            raise excs.NotFoundError(
                excs.ErrorCode.COLUMN_NOT_FOUND,
                f'Column was dropped (no record for column ID {self.col_id} in table {tv.versioned_name!r}{drop_info})',
            )
        return tv.cols_by_id[self.col_id]

    def as_dict(self) -> dict:
        return {'tbl_version': self.tbl_version.as_dict(), 'col_id': self.col_id}

    @classmethod
    def from_dict(cls, d: dict) -> ColumnHandle:
        return cls(tbl_version=TableVersionHandle.from_dict(d['tbl_version']), col_id=d['col_id'])
