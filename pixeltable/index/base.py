from __future__ import annotations

import abc
from typing import Iterable

import sqlalchemy as sql

import pixeltable.catalog as catalog
import pixeltable.exceptions as excs
import pixeltable.exprs as exprs
import pixeltable.type_system as ts


class IndexBase(abc.ABC):
    """
    Internal interface used by the catalog and runtime system to interact with indices:
    - types and expressions needed to create and populate the index value column
    - creating/dropping the index
    This doesn't cover querying the index, which is dependent on the index semantics and handled by
    the specific subclass.
    """

    @property
    @abc.abstractmethod
    def uses_value_col(self) -> bool:
        """True if the index is created on a dedicated index value column, rather than on the indexed column itself.

        Only an index that uses a value column needs create_value_expr(), records_value_errors() and
        get_index_sa_type(); those aren't called otherwise.
        """

    @abc.abstractmethod
    def create_value_expr(self, c: catalog.ColumnVersionMd) -> exprs.Expr:
        """
        Validates that the index can be created on column c and returns an expression that computes the index value.
        """

    @abc.abstractmethod
    def records_value_errors(self) -> bool:
        """True if index_value_expr() can raise errors"""

    @abc.abstractmethod
    def get_index_sa_type(self, value_col_type: ts.ColumnType) -> sql.types.TypeEngine:
        """Return the sqlalchemy type of the index value column"""

    @abc.abstractmethod
    def sa_create_stmt(self, store_index_name: str, sa_col: sql.Column) -> sql.Compiled:
        """Return a sqlalchemy statement for creating the index on sa_col"""

    def sa_drop_stmt(self, store_index_name: str) -> sql.Executable:
        """Return a sqlalchemy statement for dropping the index"""
        return sql.text(f'DROP INDEX IF EXISTS {store_index_name}')

    @classmethod
    @abc.abstractmethod
    def display_name(cls) -> str: ...

    @classmethod
    def not_found_error(cls, col_name: str) -> excs.NotFoundError:
        """Return the error for a column with no index of this class."""
        return excs.NotFoundError(
            excs.ErrorCode.INDEX_NOT_FOUND,
            f'No {cls.display_name()} index found for column {col_name!r}. Add one with '
            f"`add_{cls.display_name()}_index()`, or list `pxt.{cls.__name__}` in the model's `__indexes__` and run "
            '`pxt schema update`.',
            guide='indexes',
        )

    @classmethod
    def ambiguous_error(cls, col_name: str, idx_names: Iterable[str]) -> excs.RequestError:
        """Return the error for a column with several indexes of this class, idx_names, and no index name given."""
        return excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'Column {col_name!r} has multiple {cls.display_name()} indices '
            f'({", ".join(repr(name) for name in idx_names)}); select one with `idx=`',
        )

    @classmethod
    def name_not_found_error(cls, idx_name: str, col_name: str) -> excs.NotFoundError:
        """Return the error for an index name idx_name that matches no index of column col_name."""
        return excs.NotFoundError(
            excs.ErrorCode.INDEX_NOT_FOUND, f'Index {idx_name!r} not found for column {col_name!r}'
        )

    @abc.abstractmethod
    def as_dict(self) -> dict: ...

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, d: dict) -> IndexBase: ...
