"""The query a model defines, before that model is bound to a table."""

from __future__ import annotations

from typing import Any, Self

import pixeltable as pxt
from pixeltable import catalog, exceptions as excs, exprs
from pixeltable._query_base import QueryBase
from pixeltable.exprs import ColumnRefByName
from pixeltable.query_clauses import FromClause

from .definition import MODEL_BY_DEFINED_TBL_ID, TableModelMeta, bind_query_templates
from .resolution import resolve_query_columns


class ModelQuery(QueryBase):
    """A query defined over a model, before that model is bound to a table.

    Its from-clause is the shape the model defines, so it carries every clause a query can, but nothing
    that runs one: the columns it references belong to a table that does not exist yet. bind() produces the
    equivalent query over a real table.
    """

    @property
    def model_cls(self) -> TableModelMeta:
        """The model whose defined shape this query is written against."""
        model_cls = MODEL_BY_DEFINED_TBL_ID.get(self._from_clause.tbls[0].tbl_id)
        assert model_cls is not None, self._from_clause.tbls[0].tbl_id
        return model_cls

    @classmethod
    def for_model(cls, model_cls: TableModelMeta) -> ModelQuery:
        """A query over everything model_cls defines."""
        return cls(from_clause=FromClause(tbls=[model_cls.table_path()]))

    def as_dict(self) -> dict[str, Any]:
        """Refuses: a query over a model has no serialized form.

        The shape it queries is synthesized from the model and carries no durable table identity, so a
        serialized one could not be read back. bind() produces the query that can be stored.
        """
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'A query over model `{self.model_cls.__name__}` can only be used in a TableModel or a query route; '
            'to use it elsewhere, write the query over a table (for example `pxt.get_table(...)`) '
            'instead of the model.',
        )

    @property
    def _effective_select_list(self) -> list[tuple[exprs.Expr, str]]:
        """The select list with an implicit select * expanded, as references to the model's columns by name."""
        if self.select_list is not None:
            return super()._effective_select_list
        defined_path = self._from_clause.tbls[0]
        return [
            (ColumnRefByName(col_md.name, col_md.col_type), col_md.name)
            for col_md in defined_path.column_md()
            if col_md.name is not None
        ]

    def referenced_column_names(self) -> set[str]:
        """The names of the model columns this query references, across all of its clauses."""
        all_exprs = [*(e for e, _ in self._effective_select_list), *self._component_exprs()]
        result = {e.name for expr in all_exprs for e in expr.subexprs(ColumnRefByName)}
        # a similarity expression identifies the column it is indexed on, rather than referencing it by name
        defined_path = self._from_clause.tbls[0]
        for sim in (s for expr in all_exprs for s in expr.subexprs(exprs.SimilarityExpr)):
            assert sim.qcol_id is not None
            col_name = defined_path.get_column_md(sim.qcol_id).name
            assert col_name is not None
            result.add(col_name)
        return result

    def validate(self, model_name: str) -> None:
        """Validate that this query can be used to define a view."""
        from ..view import View

        View.validate_view_query(self, error_prefix=f'{model_name}: ')

        # a view model turns each select() item into a class attribute, so every item needs a name
        if self.select_list is None:
            return
        for item, name in self.select_list:
            if name is None and not item.is_column_ref:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_ARGUMENT,
                    f'{model_name}: `base` select() list may contain only direct column references '
                    f'or named expressions, but contains an anonymous compound expression: {item!s}\n'
                    f'Use kwargs syntax to give it an explicit name: select(my_name=...)',
                )

    def to_defined_query(self) -> pxt.Query:
        """The equivalent query whose column references identify the columns of the model's defined shape.

        Metadata assembly distinguishes a column reference from a computed expression, which a query that only
        names its columns cannot support.
        """
        defined_path = self._from_clause.tbls[0]
        subst: exprs.ExprDict[exprs.Expr] = exprs.ExprDict()
        for col_md in defined_path.column_md():
            if col_md.name is not None:
                subst[ColumnRefByName(col_md.name)] = exprs.ColumnRef(col_md)
        return self._substituted(defined_path, subst, None)

    def bind(self, catalog_dir: str) -> pxt.Query:
        """The equivalent Query over the table of this query's model under catalog_dir."""
        return resolve_query_columns(self.bind_unresolved(catalog_dir))

    def bind_unresolved(self, catalog_dir: str) -> pxt.Query:
        """The Query over the table of this query's model under catalog_dir, with each ColumnRefByName left in place."""
        # _resolve_tbl() rather than _bind(): binding the model here would fix its columns to the schema the
        # table has now, and update_all() may still be about to migrate it.
        tbl = self.model_cls._resolve_tbl(catalog.Path.dir_prefix(catalog_dir), if_not_exists='error')
        assert tbl is not None
        return self._substituted(tbl._tbl_path, exprs.ExprDict(), catalog_dir)

    def _substituted(
        self, path: catalog.TablePath, subst: exprs.ExprDict[exprs.Expr], catalog_dir: str | None
    ) -> pxt.Query:
        """A plain Query over path, with this query's clauses rewritten by subst."""
        # a similarity expression names its indexed column and the table version holding the index, neither of
        # which a substitution by column name reaches
        defined_path = self._from_clause.tbls[0]
        for sim in {s._expr_id: s for e in self._component_exprs() for s in e.subexprs(exprs.SimilarityExpr)}.values():
            assert sim.qcol_id is not None
            if sim.qcol_id.tbl_id == path.tbl_id:
                continue  # already indexed against this path
            col_name = defined_path.get_column_md(sim.qcol_id).name
            assert col_name is not None
            new_md = path.get_column_md_by_name(col_name)
            if new_md is None:
                raise excs.NotFoundError(
                    excs.ErrorCode.COLUMN_NOT_FOUND,
                    f'Table {path.tbl_name()!r} has no column {col_name!r}, which a similarity() call references.',
                )
            subst[sim] = exprs.SimilarityExpr(
                sim.components[0].substitute(subst),
                idx_name=sim.idx_name,
                qcol_id=new_md.qcolid,
                table_version_key=catalog.TableVersionKey(new_md.qcolid.tbl_id, new_md.col_effective_version),
            )

        def rebound(e: exprs.Expr) -> exprs.Expr:
            return bind_query_templates(e.substitute(subst), catalog_dir)

        return pxt.Query._from_query(self, from_clause=FromClause(tbls=[path]), substitution_fn=rebound)

    def join(self, *args: Any, **kwargs: Any) -> Self:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'join(): a query over model `{self.model_cls.__name__}` cannot be joined; '
            'join the tables the models are bound to instead.',
        )

    def __getattr__(self, item: str) -> Any:
        """Raise a RequestError if this is a reference to a Query method."""
        if hasattr(pxt.Query, item):
            model_name = self.model_cls.__name__
            if self.model_cls.is_bound:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{item}(): this query was built before `{model_name}` was bound to a table; '
                    f'build it again from `{model_name}`.',
                )
            raise self.model_cls._not_bound_error(f'{item}(): ')
        raise AttributeError(item)
