from __future__ import annotations

import pixeltable.exceptions as excs

from .data_row import DataRow
from .expr import Expr
from .row_builder import RowBuilder


class MediaValidation(Expr):
    """Validates the media file of its operand's value, as on-write media validation does.

    The slot gets the operand's value, file path and URL. An invalid file becomes the slot's exception, which a media
    column records as a cell error. A value without a file, such as an image that a UDF returns, is passed on
    unchecked.

    Only the planner creates a MediaValidation, which is never persisted.
    """

    def __init__(self, e: Expr):
        assert e.col_type.is_media_type()
        super().__init__(e.col_type)
        self.components = [e]
        self._expr_id = self._create_id()

    def __repr__(self) -> str:
        return str(self.components[0])

    def _equals(self, other: MediaValidation) -> bool:
        return True

    def eval(self, data_row: DataRow, row_builder: RowBuilder) -> None:
        src_idx = self.components[0].slot_idx
        path = data_row.file_paths[src_idx]
        url = data_row.file_urls[src_idx]
        # a remote file is downloaded before its value gets validated
        assert url is None or path is not None
        # vals, not data_row[src_idx], which would decode an image
        val = data_row.vals[src_idx]
        try:
            if path is not None:
                self.col_type.validate_media(path)
            elif isinstance(val, bytes) and self.col_type.is_image_type():
                self.col_type.validate_media(val)
        except excs.Error as exc:
            row_builder.set_exc(data_row, self.slot_idx, exc)
            return
        data_row.vals[self.slot_idx] = val
        data_row.has_val[self.slot_idx] = True
        data_row.file_paths[self.slot_idx] = path
        data_row.file_urls[self.slot_idx] = url
