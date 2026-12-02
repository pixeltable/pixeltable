from __future__ import annotations

from typing import Any

import pixeltable.exceptions as excs
from pixeltable import catalog
from pixeltable.catalog.globals import invalid_value_detail
from pixeltable.utils.local_store import TempStore

from .data_row import DataRow
from .expr import Expr
from .row_builder import RowBuilder


class InputValue(Expr):
    """
    The value of an expr as the input value of a column, which an insert from a query stores.

    Converts the value as a row insert does and raises if it doesn't conform to the column type. With `validate`, it
    also validates the media file and records an invalid one as the exception of the slot, as a validating ColumnRef
    does.
    """

    col: catalog.Column
    validate: bool

    def __init__(self, e: Expr, col: catalog.Column, validate: bool):
        super().__init__(col.col_type)
        self.components = [e]
        self.col = col
        self.validate = validate
        self._expr_id = self._create_id()

    def __repr__(self) -> str:
        return str(self.components[0])

    def _id_attrs(self) -> list[tuple[str, Any]]:
        return [*super()._id_attrs(), ('col_qid', self.col.qid), ('validate', self.validate)]

    def _equals(self, other: InputValue) -> bool:
        return self.col.qid == other.col.qid and self.validate == other.validate

    def eval(self, data_row: DataRow, row_builder: RowBuilder) -> None:
        col_type = self.col.col_type
        src_idx = self.components[0].slot_idx
        src_url = data_row.file_urls[src_idx] if col_type.is_media_type() else None
        val = src_url if src_url is not None else data_row[src_idx]
        try:
            val = col_type.with_closed_dicts().create_literal(val)
        except TypeError as e:
            detail, guide = invalid_value_detail(e, val, col_type)
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION, f'Error in column {self.col.name}: {detail}', guide=guide
            ) from e

        if src_url is not None:
            # keep the source's file, which a CachePrefetchNode may have downloaded
            data_row.vals[self.slot_idx] = data_row.vals[src_idx]
            data_row.file_urls[self.slot_idx] = src_url
            data_row.file_paths[self.slot_idx] = data_row.file_paths[src_idx]
            data_row.has_val[self.slot_idx] = True
        else:
            if col_type.is_image_type() and isinstance(val, bytes):
                # saved as a file, which validate_media() can read
                path, _ = TempStore.save_media_object(
                    val, self.col.tbl_handle.id, self.col.id, self.col.get_tbl().version, format=None
                )
                val = str(path)
            data_row[self.slot_idx] = val

        path = data_row.file_paths[self.slot_idx]
        if self.validate and path is not None:
            try:
                col_type.validate_media(path)
            except excs.Error as exc:
                row_builder.set_exc(data_row, self.slot_idx, exc)
