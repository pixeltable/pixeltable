from __future__ import annotations

import enum
from typing import Any

import sqlalchemy as sql

import pixeltable.type_system as ts
from pixeltable import catalog
from pixeltable.row import CellError

from .column_ref import ColumnRef
from .column_ref_by_name import ColumnRefByName
from .data_row import DataRow, StoredError
from .expr import Expr
from .row_builder import RowBuilder
from .sql_element_cache import SqlElementCache


class ColumnPropertyRef(Expr):
    """A reference to a property of a table column

    The properties themselves are type-specific and may or may not need to reference the underlying column data.
    """

    class Property(enum.Enum):
        ERRORTYPE = 0
        ERRORMSG = 1
        FILEURL = 2
        LOCALPATH = 3
        CELLMD = 4  # JSON metadata for the cell, e.g. errortype, errormsg for media columns

    def __init__(self, col_ref: ColumnRef | ColumnRefByName, prop: Property):
        super().__init__(ts.StringType(nullable=True))
        self.components = [col_ref]
        self.prop = prop
        self._expr_id = self._create_id()

    def default_column_name(self) -> str | None:
        return str(self).replace('.', '_')

    def _equals(self, other: ColumnPropertyRef) -> bool:
        return self.prop == other.prop

    def _id_attrs(self) -> list[tuple[str, Any]]:
        return [*super()._id_attrs(), ('prop', self.prop.value)]

    @property
    def col_ref(self) -> ColumnRef:
        col_ref = self.components[0]
        assert isinstance(col_ref, ColumnRef)
        return col_ref

    def __repr__(self) -> str:
        # Render from the component directly (not `self.col_ref`, which requires a real `ColumnRef`): a pre-
        # substitution model value expression may carry a placeholder ColumnRefByName here, which renders as its
        # bare column name, identically to the `ColumnRef` it stands in for.
        return f'{self.components[0]!s}.{self.prop.name.lower()}'

    def is_cellmd_prop(self) -> bool:
        return self.prop in (self.Property.ERRORTYPE, self.Property.ERRORMSG, self.Property.CELLMD)

    def sql_expr(self, sql_elements: SqlElementCache) -> sql.ColumnElement | None:
        if not isinstance(self.components[0], ColumnRef):
            # in an insert from a query, the operand is the value that the insert stores in the column
            return None
        col = self.col_ref.col
        if not col.is_stored:
            return None

        # the errortype/-msg properties of a read-validated media column need to be extracted from the DataRow
        if (
            col.col_type.is_media_type()
            and col.media_validation == catalog.MediaValidation.ON_READ
            and self.is_cellmd_prop()
        ):
            return None

        if self.prop == self.Property.ERRORTYPE:
            return col.sa_cellmd_col.op('->>')('errortype')
        if self.prop == self.Property.ERRORMSG:
            return col.sa_cellmd_col.op('->>')('errormsg')
        if self.prop == self.Property.CELLMD:
            assert col.sa_cellmd_col is not None
            return col.sa_cellmd_col
        if self.prop == self.Property.FILEURL:
            # the file url is stored as the column value
            return sql_elements.get(self.col_ref)
        return None

    @classmethod
    def create_cellmd_exc(cls, exc: Exception) -> CellError:
        """Create a cellmd value from an exception."""
        if isinstance(exc, StoredError):
            return {'errortype': exc.errortype, 'errormsg': exc.errormsg}
        return {'errortype': type(exc).__name__, 'errormsg': str(exc)}

    def eval(self, data_row: DataRow, row_builder: RowBuilder) -> None:
        operand_idx = self.components[0].slot_idx
        if self.prop == self.Property.FILEURL:
            assert data_row.has_val[operand_idx]
            data_row[self.slot_idx] = data_row.file_urls[operand_idx]
            return
        elif self.prop == self.Property.LOCALPATH:
            assert data_row.has_val[operand_idx]
            data_row[self.slot_idx] = data_row.file_paths[operand_idx]
            return
        elif self.is_cellmd_prop():
            exc = data_row.get_exc(operand_idx)
            if exc is None:
                data_row[self.slot_idx] = None
            elif self.prop == self.Property.ERRORTYPE:
                data_row[self.slot_idx] = type(exc).__name__
            elif self.prop == self.Property.ERRORMSG:
                data_row[self.slot_idx] = str(exc)
            elif self.prop == self.Property.CELLMD:
                data_row[self.slot_idx] = self.create_cellmd_exc(exc)
            else:
                raise AssertionError(f'Unknown property {self.prop}')
            return
        else:
            raise AssertionError()

    def _as_dict(self) -> dict:
        return {'prop': self.prop.value, **super()._as_dict()}

    @classmethod
    def _from_dict(cls, d: dict, components: list[Expr], tbl_versions: Any = None) -> ColumnPropertyRef:
        assert 'prop' in d
        return cls(components[0], cls.Property(d['prop']))  # type: ignore[arg-type]
