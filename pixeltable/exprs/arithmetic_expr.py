from __future__ import annotations

from typing import Any

import sqlalchemy as sql

from pixeltable import exceptions as excs, type_system as ts

from .data_row import DataRow
from .expr import Expr
from .literal import Literal
from .operators import ArithmeticOperator
from .row_builder import RowBuilder
from .sql_element_cache import SqlElementCache
from .string_op import concat_hint


class ArithmeticExpr(Expr):
    """
    Allows arithmetic exprs on json paths
    """

    operator: ArithmeticOperator

    def __init__(self, operator: ArithmeticOperator, op1: Expr, op2: Expr):
        if op1.col_type.is_json_type() or op2.col_type.is_json_type() or operator == ArithmeticOperator.DIV:
            # a json operand has an unknown runtime type, and true division always produces a float
            super().__init__(ts.FloatType(nullable=(op1.col_type.nullable or op2.col_type.nullable)))
        elif operator == ArithmeticOperator.POW:
            # int ** int is an int only when the exponent is a statically non-negative int
            if (
                op1.col_type.is_int_type()
                and op2.col_type.is_int_type()
                and isinstance(op2, Literal)
                and op2.val is not None
                and op2.val >= 0
            ):
                super().__init__(ts.IntType(nullable=(op1.col_type.nullable or op2.col_type.nullable)))
            else:
                super().__init__(ts.FloatType(nullable=(op1.col_type.nullable or op2.col_type.nullable)))
        else:
            super().__init__(op1.col_type.supertype(op2.col_type))
        self.operator = operator
        self.components = [op1, op2]

        # do typechecking after initialization in order for __str__() to work
        if operator == ArithmeticOperator.SUB and op1.col_type.is_timestamp_type() and op2.col_type.is_timestamp_type():
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'{self!s}: - is not defined for two Timestamps; `end.seconds_since(start)` returns their difference '
                'in seconds',
            )
        for side, operand, other in (('left', op1, op2), ('right', op2, op1)):
            if not operand.col_type.is_numeric_type() and not operand.col_type.is_json_type():
                msg = f'{self!s}: {operator} requires numeric types, but {side} operand has type `{operand.col_type}`'
                hint, guide = self._operand_hint(operand.col_type, other.col_type)
                raise excs.RequestError(
                    excs.ErrorCode.TYPE_MISMATCH, msg if hint == '' else f'{msg}. {hint}', guide=guide
                )

        self._expr_id = self._create_id()

    def _operand_hint(
        self, operand_type: ts.ColumnType, other_type: ts.ColumnType
    ) -> tuple[str, excs.GuideTopic | None]:
        """Return the hint for an operand of operand_type that is not numeric, with the guide that explains it."""
        if operand_type.is_string_type() and self.operator == ArithmeticOperator.ADD:
            return concat_hint(other_type)
        if operand_type.is_date_type() and other_type.is_date_type() and self.operator == ArithmeticOperator.SUB:
            return '`d2.toordinal() - d1.toordinal()` returns the days between two Dates.', 'expressions'
        is_add_or_sub = self.operator in (ArithmeticOperator.ADD, ArithmeticOperator.SUB)
        if operand_type.is_timestamp_type() and is_add_or_sub:
            return (
                'Shift a Timestamp with a timedelta, as in `ts + timedelta(hours=1)`, or with `ts.add_seconds(n)`.',
                'expressions',
            )
        if operand_type.is_date_type() and is_add_or_sub:
            return (
                'Shift a Date with a timedelta of whole days, as in `d + timedelta(days=1)`, or with `d.add_days(n)`.',
                'expressions',
            )
        if operand_type.is_bool_type():
            return 'Cast a Bool to a number with `astype(pxt.Int)` first.', 'expressions'
        return '', None

    @property
    def _op1(self) -> Expr:
        return self.components[0]

    @property
    def _op2(self) -> Expr:
        return self.components[1]

    def __repr__(self) -> str:
        # add parentheses around operands that are ArithmeticExprs to express precedence
        op1_str = f'({self._op1!s})' if isinstance(self._op1, ArithmeticExpr) else str(self._op1)
        op2_str = f'({self._op2!s})' if isinstance(self._op2, ArithmeticExpr) else str(self._op2)
        return f'{op1_str} {self.operator} {op2_str}'

    def _equals(self, other: ArithmeticExpr) -> bool:
        return self.operator == other.operator

    def _id_attrs(self) -> list[tuple[str, Any]]:
        return [*super()._id_attrs(), ('operator', self.operator.value)]

    def sql_expr(self, sql_elements: SqlElementCache) -> sql.ColumnElement | None:
        assert self.col_type.is_int_type() or self.col_type.is_float_type() or self.col_type.is_json_type()
        left = sql_elements.get(self._op1)
        right = sql_elements.get(self._op2)
        if left is None or right is None:
            return None
        if self.operator in (ArithmeticOperator.ADD, ArithmeticOperator.SUB, ArithmeticOperator.MUL):
            if self.operator == ArithmeticOperator.ADD:
                return left + right
            if self.operator == ArithmeticOperator.SUB:
                return left - right
            if self.operator == ArithmeticOperator.MUL:
                return left * right

        if self.operator == ArithmeticOperator.DIV:
            assert self.col_type.is_float_type()
            # Avoid division by zero errors by converting any zero divisor to NULL.
            # TODO: Should we cast the NULLs to NaNs when they are retrieved back into Python?
            # These casts cause the computation to take place in float units, rather than DECIMAL.
            zero = sql.cast(0, self._op2.col_type.to_sa_type())
            nullif = sql.cast(sql.func.nullif(right, zero), self.col_type.to_sa_type())
            return sql.cast(left, self.col_type.to_sa_type()) / nullif

        if self.operator == ArithmeticOperator.MOD:
            if self.col_type.is_int_type():
                # Avoid division by zero errors by converting any zero divisor to NULL.
                zero = sql.cast(0, self._op2.col_type.to_sa_type())
                nullif1 = sql.cast(sql.func.nullif(right, zero), self.col_type.to_sa_type())
                # Postgres' % takes the sign of the dividend (truncated division), Python's takes the sign of the
                # divisor (floored division); adjust the remainder so that the result matches Python's %.
                rem = left % nullif1
                return sql.case((sql.and_(rem != 0, (rem < 0) != (nullif1 < 0)), rem + nullif1), else_=rem)
            if self.col_type.is_float_type():
                # Postgres does not support modulus for floats
                return None

        if self.operator == ArithmeticOperator.FLOORDIV:
            # Postgres has a DIV operator, but it behaves differently from Python's // operator
            # (Postgres rounds toward 0, Python rounds toward negative infinity)
            # We need the behavior to be consistent, so that expressions will evaluate the same way
            # whether or not their operands can be translated to SQL. These SQL clauses should
            # mimic the behavior of Python's // operator.
            # Avoid division by zero errors by converting any zero divisor to NULL.
            zero = sql.cast(0, self._op2.col_type.to_sa_type())
            nullif = sql.cast(sql.func.nullif(right, zero), self.col_type.to_sa_type())
            # without type_, SQLAlchemy leaves the element's type as NullType
            return sql.func.floor(sql.cast(left, self.col_type.to_sa_type()) / nullif, type_=self.col_type.to_sa_type())

        if self.operator == ArithmeticOperator.POW:
            if not self.col_type.is_float_type():
                # an int result is evaluated in Python: Postgres pow() returns double precision, so casting back to
                # supertype an integer would lose precision for large values (Python's arbitrary-precision ** is exact)
                # TODO: is there a workaround?
                return None
            # without type_, SQLAlchemy leaves the element's type as NullType
            return sql.func.pow(sql.cast(left, self.col_type.to_sa_type()), right, type_=self.col_type.to_sa_type())
        raise AssertionError()

    def eval(self, data_row: DataRow, row_builder: RowBuilder) -> None:
        op1_val = data_row[self._op1.slot_idx]
        op2_val = data_row[self._op2.slot_idx]

        # if one or both columns is JsonTyped, we need a dynamic check that they are numeric
        if self._op1.col_type.is_json_type() and op1_val is not None and not isinstance(op1_val, (int, float)):
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'{self.operator} requires numeric types, but left operand has type `{type(op1_val).__name__}`',
            )
        if self._op2.col_type.is_json_type() and op2_val is not None and not isinstance(op2_val, (int, float)):
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'{self.operator} requires numeric types, but right operand has type `{type(op2_val).__name__}`',
            )

        data_row[self.slot_idx] = self.eval_nullable(op1_val, op2_val)

    def eval_nullable(self, op1_val: float | None, op2_val: float | None) -> float | None:
        """
        Return the result of evaluating the expression on two nullable int/float operands,
        None is interpreted as SQL NULL
        """
        if op1_val is None or op2_val is None:
            return None
        return self.eval_non_null(op1_val, op2_val)

    def eval_non_null(self, op1_val: float, op2_val: float) -> float:
        """
        Return the result of evaluating the expression on two int/float operands
        """
        if self.operator == ArithmeticOperator.ADD:
            return op1_val + op2_val
        elif self.operator == ArithmeticOperator.SUB:
            return op1_val - op2_val
        elif self.operator == ArithmeticOperator.MUL:
            return op1_val * op2_val
        elif self.operator == ArithmeticOperator.DIV:
            return op1_val / op2_val
        elif self.operator == ArithmeticOperator.MOD:
            return op1_val % op2_val
        elif self.operator == ArithmeticOperator.FLOORDIV:
            return op1_val // op2_val
        elif self.operator == ArithmeticOperator.POW:
            return op1_val**op2_val if self.col_type.is_int_type() else float(op1_val**op2_val)

    def as_literal(self) -> Literal | None:
        op1_lit = self._op1.as_literal()
        if op1_lit is None:
            return None
        op2_lit = self._op2.as_literal()
        if op2_lit is None:
            return None
        op1_val = op1_lit.val
        assert op1_lit.col_type.is_numeric_type() or op1_val is None
        op2_val = op2_lit.val
        assert op2_lit.col_type.is_numeric_type() or op2_val is None

        return Literal(self.eval_nullable(op1_val, op2_val), self.col_type)  # type: ignore[arg-type]

    def _as_dict(self) -> dict:
        return {'operator': self.operator.value, **super()._as_dict()}

    @classmethod
    def _from_dict(cls, d: dict, components: list[Expr], tbl_versions: Any = None) -> ArithmeticExpr:
        assert 'operator' in d
        assert len(components) == 2
        return cls(ArithmeticOperator(d['operator']), components[0], components[1])
