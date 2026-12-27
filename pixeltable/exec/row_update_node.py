import contextlib
from typing import Any, AsyncGenerator, Literal

from pixeltable import catalog, exprs

from .data_row_batch import DataRowBatch
from .exec_node import ExecNode
from .row_data_node import input_slot_val

RowKey = Literal['rowid', 'pk']


class RowUpdateNode(ExecNode):
    """
    Writes the constant new values of an update into the input rows, looked up by each row's key.

    A row's key is its rowid, its primary key, or the empty key () if key is None. A primary key lookup reads the key
    from DataRow.cell_vals. Records the keys it matched.
    """

    output_col_slot_idxs: dict[
        catalog.Column, int
    ]  # the slot of each column it writes; vals_by_key can contain more columns
    key: RowKey | None
    row_dicts: dict[tuple, dict[catalog.Column, Any]]  # row key -> new values of the rows with that key
    pk_columns: list[catalog.Column]
    num_rowid_cols: int
    matched_key_vals: set[tuple]

    def __init__(
        self,
        tbl: catalog.TableVersionPath,
        row_builder: exprs.RowBuilder,
        col_slot_idxs: dict[catalog.Column, int],
        key: RowKey | None,
        vals_by_key: dict[tuple, dict[catalog.Column, Any]],
        input: ExecNode,
    ):
        super().__init__(row_builder, [], [], input)
        self.output_col_slot_idxs = col_slot_idxs
        self.key = key
        self.row_dicts = vals_by_key
        self.pk_columns = tbl.tbl_version.get().primary_key_columns()
        self.num_rowid_cols = len(tbl.tbl_version.get().store_tbl.rowid_columns())
        self._init_exec_state()

    def _init_exec_state(self) -> None:
        self.matched_key_vals = set()

    def _open(self) -> None:
        self._init_exec_state()

    async def __aiter__(self) -> AsyncGenerator[DataRowBatch, None]:
        async with contextlib.aclosing(aiter(self.input)) as input_iter:
            async for batch in input_iter:
                for row in batch:
                    key_vals = self._key_vals(row)
                    vals = self.row_dicts.get(key_vals)
                    if vals is None:
                        continue
                    self.matched_key_vals.add(key_vals)
                    for col, slot_idx in self.output_col_slot_idxs.items():
                        row[slot_idx] = input_slot_val(col, vals[col])
                yield batch

    def _key_vals(self, row: exprs.DataRow) -> tuple:
        if self.key is None:
            return ()
        if self.key == 'rowid':
            return row.pk[: self.num_rowid_cols]
        return tuple(row.cell_vals[col.id] for col in self.pk_columns)

    def unmatched_rows(self) -> list[dict[str, Any]]:
        """Return rows that didn't get used in the updates as a list of dicts compatible with TableVersion.insert()."""
        assert self.key is not None
        result: list[dict[str, Any]] = []
        for key_vals, vals in self.row_dicts.items():
            if key_vals in self.matched_key_vals:
                continue
            row = {col.name: val for col, val in zip(self.pk_columns, key_vals)}
            row.update({col.name: val for col, val in vals.items()})
            result.append(row)
        return result
