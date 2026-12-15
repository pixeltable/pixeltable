from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self
from uuid import UUID

import numpy as np
import sqlalchemy as sql

import pixeltable.catalog as catalog
import pixeltable.exceptions as excs
import pixeltable.type_system as ts

from ..runtime import get_runtime
from .data_row import DataRow
from .expr import Expr
from .literal import Literal
from .row_builder import RowBuilder
from .sql_element_cache import SqlElementCache
from .variable import Variable

if TYPE_CHECKING:
    from pixeltable.catalog.table_version import TableVersion


class SimilarityExpr(Expr):
    """
    A similarity expression against an embedding index.
    """

    table_version_key: catalog.TableVersionKey
    idx_name: str | None = None  # index name; None if not specified by the user
    qcol_id: catalog.QColumnId | None = None  # identifies the indexed column
    _embedding: np.ndarray | None = None  # populated by prepare()

    def __init__(
        self, item: Expr, idx_name: str | None, qcol_id: catalog.QColumnId, table_version_key: catalog.TableVersionKey
    ) -> None:
        super().__init__(ts.FloatType())
        self.components = [item]
        # we remember the index name in order to resolve it at execution time
        self.idx_name = idx_name
        self.qcol_id = qcol_id
        self.table_version_key = table_version_key
        self._expr_id = self._create_id()

    def __repr__(self) -> str:
        idx_str = f'{self.idx_name!r}' if self.idx_name is not None else '<no index>'
        try:
            col_md = self._tbl_path().get_column_md(self.qcol_id)
        except excs.Error:
            return f'<invalid>.similarity({self.components[0]!s}, {idx_str})'
        return f'{col_md.name}.similarity({self.components[0]!s}, {idx_str})'

    def _tbl_path(self) -> catalog.TablePath:
        """The path for the indexed table"""
        tbl = get_runtime().get_table_by_id(
            self.table_version_key.tbl_id, version=self.table_version_key.effective_version
        )
        assert tbl is not None
        return tbl._tbl_path

    def _id_attrs(self) -> list[tuple[str, Any]]:
        return [
            *super()._id_attrs(),
            ('table_version_key', self.table_version_key),
            ('qcol_id', self.qcol_id),
            ('idx_name', self.idx_name),
        ]

    def _equals(self, other: 'SimilarityExpr') -> bool:
        return (
            self.table_version_key == other.table_version_key
            and self.qcol_id == other.qcol_id
            and self.idx_name == other.idx_name
        )

    def tbl_keys(self) -> set[catalog.TableVersionKey]:
        return {self.table_version_key} | super().tbl_keys()

    @classmethod
    def get_refd_column_ids(cls, expr_dict: dict[str, Any]) -> set[catalog.QColumnId]:
        result = super().get_refd_column_ids(expr_dict)
        if 'qcol_id' in expr_dict:
            result.add(
                catalog.QColumnId(tbl_id=UUID(expr_dict['qcol_id']['tbl_id']), col_id=expr_dict['qcol_id']['col_id'])
            )
        return result

    def is_bound_by(self, tbls: list[catalog.TablePath], siblings: list[catalog.Column] | None = None) -> bool:
        # qcol_id identifies the indexed column; a column dropped from every path resolves to no match.
        return any(tbl.has_column(self.qcol_id) for tbl in tbls) or any(
            self.qcol_id == col.qid for col in (siblings or [])
        )

    def _retarget(self, tbl_versions: dict[UUID, catalog.TableVersion]) -> Self:
        super()._retarget(tbl_versions)
        tv = tbl_versions.get(self.table_version_key.tbl_id)
        if tv is not None:
            self.table_version_key = tv.key
        return self

    def default_column_name(self) -> str:
        return 'similarity'

    @property
    def _bind_name(self) -> str:
        assert self._expr_id is not None
        # 'pxt_system:' for system binds, 'pxt:<identifier>' for user Variable binds: keep the two namespaces disjoint
        return f'pxt_system:sim_{self._expr_id}'

    def prepare(self, args: dict[str, Any], bound_args: dict[str, Any]) -> None:
        super().prepare(args, bound_args)
        # Only the Variable path needs to register a value: sql_expr() emits a bindparam in that
        # case, and we resolve the embedding from the bound Variable here. The Literal path inlines
        # the embedding directly in sql_expr() and never reads from bound_args.
        item = self.components[0]
        if isinstance(item, Variable):
            from pixeltable.index import EmbeddingIndex

            idx_info = self._resolve_idx()
            assert isinstance(idx_info.idx, EmbeddingIndex)
            self._embedding = idx_info.idx.compute_query_embedding(
                item._bound_val, item.col_type, idx_info.val_col.col_type
            )
            bound_args[self._bind_name] = self._embedding

    def _query_element(self) -> sql.ColumnElement:
        """Build the query operand for the similarity SQL clause.

        For Literals, compute the embedding now and inline it into the SQL. For Variables, emit a
        bindparam whose value is supplied by bound_args at execute time (populated in prepare()).
        """
        from pixeltable.index import EmbeddingIndex

        idx_info = self._resolve_idx()
        assert isinstance(idx_info.idx, EmbeddingIndex)
        item = self.components[0]
        if isinstance(item, Literal):
            embedding = idx_info.idx.compute_query_embedding(item.val, item.col_type, idx_info.val_col.col_type)
            return sql.literal(embedding, type_=idx_info.val_col.sa_col.type)
        if isinstance(item, Variable):
            return sql.bindparam(self._bind_name, type_=idx_info.val_col.sa_col.type)
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            'similarity(): requires a value, not an expression. Pass a constant, such as '
            "`similarity(string='red apple')`, or a `@pxt.query` parameter; to search once per row, call such a "
            '`@pxt.query` in a computed column.',
            guide='indexes',
        )

    def sql_expr(self, _: SqlElementCache) -> sql.ColumnElement | None:
        from pixeltable.index import EmbeddingIndex

        idx_info = self._resolve_idx()
        assert isinstance(idx_info.idx, EmbeddingIndex)
        return idx_info.idx.similarity_clause(idx_info.val_col, self._query_element())

    def as_order_by_clause(self, is_asc: bool) -> sql.ColumnElement | None:
        from pixeltable.index import EmbeddingIndex

        idx_info = self._resolve_idx()
        assert isinstance(idx_info.idx, EmbeddingIndex)
        return idx_info.idx.order_by_clause(idx_info.val_col, self._query_element(), is_asc)

    def _resolve_idx(self, validate_initialized: bool = True) -> 'TableVersion.IndexInfo':
        """Resolve the embedding index; validate_initialized=False is used during schema initialization."""
        from pixeltable.index import EmbeddingIndex

        tbl_version = get_runtime().catalog.get_tbl_version(
            self.table_version_key, validate_initialized=validate_initialized
        )
        col = tbl_version.lookup_column(self.qcol_id)
        if col is None:
            raise excs.NotFoundError(
                excs.ErrorCode.INDEX_NOT_FOUND,
                f'Embedding index {self.idx_name!r} no longer exists because the indexed column was dropped',
            )
        # get_idx() raises if the index no longer exists (e.g. it was dropped)
        idx_info = tbl_version.get_idx(col, self.idx_name, EmbeddingIndex)
        assert isinstance(idx_info.idx, EmbeddingIndex)
        return idx_info

    def eval(self, data_row: DataRow, row_builder: RowBuilder) -> None:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            'similarity(): cannot be used in a computed column. To search once per row, define a `@pxt.query` '
            'that passes its parameter to `similarity()`, and call that query in the computed column.',
            guide='indexes',
        )

    def _as_dict(self) -> dict:
        return {
            'idx_name': self.idx_name,
            'table_version_key': self.table_version_key.as_dict(),
            'qcol_id': {'tbl_id': str(self.qcol_id.tbl_id), 'col_id': self.qcol_id.col_id},
            **super()._as_dict(),
        }

    @classmethod
    def _from_dict(
        cls, d: dict, components: list[Expr], tbl_versions: dict[UUID, catalog.TableVersion] | None = None
    ) -> 'SimilarityExpr':
        tvk_from_dict = catalog.TableVersionKey.from_dict(d['table_version_key'])
        if tbl_versions is not None:
            # Ignore table version key from the dict, retarget to the provided table version instead
            table_version_key = tbl_versions[tvk_from_dict.tbl_id].key
        else:
            table_version_key = tvk_from_dict
        idx_name = d.get('idx_name')
        qcol_id = catalog.QColumnId(tbl_id=UUID(d['qcol_id']['tbl_id']), col_id=d['qcol_id']['col_id'])
        return cls(item=components[0], idx_name=idx_name, table_version_key=table_version_key, qcol_id=qcol_id)
