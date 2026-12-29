from typing import Any

import sqlalchemy as sql

import pixeltable.exceptions as excs
import pixeltable.type_system as ts
from pixeltable.exprs import Expr, FunctionCall
from pixeltable.func import AggregateFunction, FunctionRegistry
from pixeltable.utils.misc import closest_name

from .data_row import DataRow
from .row_builder import RowBuilder
from .sql_element_cache import SqlElementCache


class MethodRef(Expr):
    """
    A method reference. This represents a `Function` instance with its
    first parameter bound to a base expression.

    When a `MethodRef` is called, it returns a `FunctionCall` with the base expression as the first argument.
    The effective arity of a `MethodRef` is one less than the arity of the underlying `Function`.
    """

    # TODO: Should this even be an `Expr`? It can't actually be evaluated directly (it has to be first
    #   converted to a `FunctionCall` by binding any remaining parameters).

    def __init__(self, base_expr: Expr, method_name: str) -> None:
        super().__init__(ts.InvalidType())  # The `MethodRef` is untyped until it is called.
        self.base_expr = base_expr
        self.method_name = method_name
        self.fn = FunctionRegistry.get().lookup_type_method(base_expr.col_type.type_enum, method_name)
        if self.fn is None:
            # This has to be an `AttributeError`, or tab-completion won't work properly in ipython.
            hint = ''
            if not base_expr.col_type.is_invalid_type():
                methods = {fn.name: fn for fn in FunctionRegistry.get().get_type_methods(base_expr.col_type.type_enum)}
                suggestion = closest_name(method_name, methods)
                if self._is_aggregate(base_expr, method_name):
                    hint = f'. To aggregate the values of all rows, call `pxtf.{method_name}(...)` on the expression.'
                elif suggestion is not None:
                    parens = '' if methods[suggestion].is_property else '()'
                    hint = f'. Did you mean `{suggestion}{parens}`?'
                else:
                    hint = '.'
                type_name = base_expr.col_type.type_name()
                hint += f' `pxt functions --on {type_name}` lists the methods and properties of {type_name}.'
            raise AttributeError(f'Unknown method (of type {base_expr.col_type}): {method_name}{hint}')
        self.components = [base_expr]
        self._expr_id = self._create_id()

    def _is_aggregate(self, base_expr: Expr, name: str) -> bool:
        """Return True if name is an aggregate in pixeltable.functions that accepts base_expr."""
        from pixeltable.functions import globals

        fn = getattr(globals, name, None)
        if not isinstance(fn, AggregateFunction):
            return False
        try:
            fn(base_expr)
        except excs.Error:
            return False
        return True

    def _as_dict(self) -> dict:
        return {'method_name': self.method_name, **super()._as_dict()}

    @classmethod
    def _from_dict(cls, d: dict, components: list[Expr], tbl_versions: Any = None) -> 'MethodRef':
        assert 'method_name' in d
        assert len(components) == 1
        return cls(components[0], d['method_name'])

    def __call__(self, *args: Any, **kwargs: Any) -> FunctionCall:
        result = self.fn(*[self.base_expr, *args], **kwargs)
        assert isinstance(result, FunctionCall)
        result.is_method_call = True
        return result

    def _equals(self, other: 'MethodRef') -> bool:
        return self.base_expr._expr_id == other.base_expr._expr_id and self.method_name == other.method_name

    def _id_attrs(self) -> list[tuple[str, Any]]:
        return [*super()._id_attrs(), ('method_name', self.method_name)]

    def sql_expr(self, _: SqlElementCache) -> sql.ColumnElement | None:
        return None

    def eval(self, data_row: DataRow, row_builder: RowBuilder) -> None:
        raise AssertionError('MethodRef cannot be evaluated directly')

    def __repr__(self) -> str:
        return f'{self.base_expr!s}.{self.method_name}'
