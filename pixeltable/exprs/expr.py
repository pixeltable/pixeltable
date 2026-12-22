from __future__ import annotations

import abc
import datetime
import hashlib
import importlib
import inspect
import json
import sys
import typing
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, NoReturn, Self, TypeVar, overload
from uuid import UUID

import numpy as np
import sqlalchemy as sql
from deprecated import deprecated
from typing_extensions import TypeForm

from pixeltable import catalog, exceptions as excs, type_system as ts

from .data_row import DataRow
from .literal_types import LiteralPythonTypes
from .operators import ArithmeticOperator, ComparisonOperator, LogicalOperator, StringOperator

if TYPE_CHECKING:
    from pixeltable import exprs, func

    from .expr_dict import ExprDict


class ValidationError:
    @abc.abstractmethod
    def catalog_error_msg(self) -> str:
        """The error to display if this invalid Expr was deserialized from a stored catalog."""

    @abc.abstractmethod
    def protocol_error_msg(self) -> str:
        """The error to display if this invalid Expr was deserialized from a proxy server request."""


UDF_MODULE_HINT = 'Define the function with `@pxt.udf` at the top level of a project module, and import it.'


class ExprScope:
    """
    Representation of the scope in which an Expr needs to be evaluated. Used to determine nesting of scopes.
    parent is None: outermost scope
    """

    def __init__(self, parent: ExprScope | None):
        self.parent = parent

    def is_contained_in(self, other: ExprScope) -> bool:
        if self == other:
            return True
        if self.parent is None:
            return False
        return self.parent.is_contained_in(other)


_GLOBAL_SCOPE = ExprScope(None)


class Expr(abc.ABC):
    """
    A Pixeltable expression.

    All Pixeltable expressions, including [column references][pixeltable.exprs.ColumnRef] (such as `t.col`),
    UDF calls (`t.my_string.lower()`), and compound expressions (`t.col + 5`) are instances of this class.

    Not thread-safe: Expr and subclasses contain execution state and are never thread-safe.

    String formatting:
    - `__format__()` raises
    - motivation: user code such as `f'Hello {t.name}'` would otherwise produce one constant string for every row
    - to put an expression into a message, use `{expr!s}` or `str(expr)`
    """

    # Rules for using state in subclasses:
    # - all state except for components and slot_idx is shared between copies of an Expr
    # - slot_idx is set during analysis (Query.show())
    # - during eval(), components can only be accessed via self.components; any Exprs outside of that won't
    #   have slot_idx set

    col_type: ts.ColumnType

    # the subexprs are needed to construct this expr
    components: list[Expr]

    # each instance has an id that is used for equality comparisons
    # - set by the subclass's __init__()
    # - produced by _create_id()
    # - not expected to survive a serialize()/deserialize() roundtrip
    # - underscored: an attribute named id would hide the JSON key id, as in t.reply.id
    _expr_id: int | None

    # whether col_type contributes to the id; a subclass sets this to False if two of its instances that compare
    # equal can differ in col_type
    _id_includes_col_type: bool = True

    # index of the expr's value in the data row:
    # - set for all materialized exprs
    # - None: not executable
    # - not set for subexprs that don't need to be materialized because the parent can be materialized via SQL
    slot_idx: int | None

    T = TypeVar('T', bound='Expr')

    def __init__(self, col_type: ts.ColumnType):
        self.col_type = col_type
        self.components = []
        self._expr_id = None
        self.slot_idx = None

    def dependencies(self) -> list[Expr]:
        """
        Returns all exprs that need to have been evaluated before eval() can be called on this one.
        """
        return self.components

    def scope(self) -> ExprScope:
        # by default this is the innermost scope of any of our components
        result = _GLOBAL_SCOPE
        for c in self.components:
            c_scope = c.scope()
            if c_scope.is_contained_in(result):
                result = c_scope
        return result

    def bind_rel_paths(self) -> None:
        """
        Binds relative (= un-anchored) JsonPaths to their enclosing mapper.
        This is a separate phase after __init__(), because a relative root's mapper is only established once the
        surrounding map expression has been fully constructed.
        """
        self._bind_rel_paths()
        has_rel_path = self._has_relative_path()
        assert not has_rel_path, self._expr_tree()
        assert not self._has_relative_path(), self._expr_tree()

    def _bind_rel_paths(self, mapper: 'exprs.JsonMapperDispatch' | None = None) -> None:
        for c in self.components:
            c._bind_rel_paths(mapper)

    def _expr_tree(self) -> str:
        """Returns a string representation of this expression as a multi-line tree. Useful for debugging."""
        buf: list[str] = []
        self._expr_tree_r(0, buf)
        return '\n'.join(buf)

    def _expr_tree_r(self, indent: int, buf: list[str]) -> None:
        buf.append(f'{" " * indent}{type(self).__name__}: {self!s}'.replace('\n', '\\n'))
        for c in self.components:
            c._expr_tree_r(indent + 2, buf)

    def default_column_name(self) -> str | None:
        """
        Returns:
            None if this expression lacks a default name,
            or a valid identifier (according to catalog.is_valid_identifer) otherwise.
        """
        return None

    @property
    def is_column_ref(self) -> bool:
        """Whether this expression refers to a single column, whether by identity or by name."""
        return False

    @property
    def validation_error(self) -> ValidationError | None:
        """
        Subclasses can override this to indicate that validation has failed after a catalog load.

        If an Expr (or any of its transitive components) is invalid, then it cannot be evaluated, but its metadata
        will still be preserved in the catalog (so that the user can take appropriate corrective action).
        """
        for c in self.components:
            error = c.validation_error
            if error is not None:
                return error
        return None

    @property
    def is_valid(self) -> bool:
        return self.validation_error is None

    @property
    def is_deterministic(self) -> bool:
        """
        Returns False if this expression's value can change even if all of its dependencies are unchanged.
        """
        return all(c.is_deterministic for c in self.components)

    def equals(self, other: Expr) -> bool:
        """
        Subclass-specific comparison. Implemented as a function because __eq__() is needed to construct Comparisons.
        """
        if type(self) is not type(other):
            return False
        if len(self.components) != len(other.components):
            return False
        for i in range(len(self.components)):
            if not self.components[i].equals(other.components[i]):
                return False
        return self._equals(other)

    def _equals(self, other: Self) -> bool:
        # we already compared the type and components in equals(); subclasses that require additional comparisons
        # override this
        return True

    def _id_attrs(self) -> list[tuple[str, Any]]:
        """Returns attribute name/value pairs that are used to construct the instance id.

        Attribute values must be immutable and have str() defined.
        """
        return [('classname', self.__class__.__name__)]

    def _create_id(self) -> int:
        hasher = hashlib.sha256()
        for attr, value in self._id_attrs():
            hasher.update(attr.encode('utf-8'))
            hasher.update(str(value).encode('utf-8'))
        if self._id_includes_col_type:
            # Include the col_type of the expression to avoid expressions with identical str() representations
            # but different types being considered the same expression, e.g. str(int(4)) == "4"
            hasher.update(repr(self.col_type).encode('utf-8'))
        for expr in self.components:
            hasher.update(str(expr._expr_id).encode('utf-8'))
        # truncate to machine's word size
        return int(hasher.hexdigest(), 16) & sys.maxsize

    def __hash__(self) -> int:
        assert self._expr_id is not None
        return self._expr_id

    @classmethod
    def list_equals(cls, a: list[Expr], b: list[Expr]) -> bool:
        if len(a) != len(b):
            return False
        return all(a[i].equals(b[i]) for i in range(len(a)))

    def copy(self) -> Self:
        """
        Creates a copy that can be evaluated separately: it doesn't share any eval context (slot_idx)
        but shares everything else (catalog objects, etc.)
        """
        return self._with_components([c.copy() for c in self.components])

    def _with_components(self, components: list[Expr]) -> Self:
        """Return a copy of this expr with the given components."""
        cls = self.__class__
        result = cls.__new__(cls)
        result.__dict__.update(self.__dict__)
        result.slot_idx = None
        result.components = components
        return result

    @classmethod
    def copy_list(cls, expr_list: list[Expr] | None) -> list[Expr] | None:
        if expr_list is None:
            return None
        return [e.copy() for e in expr_list]

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Expr:
        # we don't need to create an actual deep copy because all state other than execution state is read-only
        if memo is None:
            memo = {}
        result = self.copy()
        memo[id(self)] = result
        return result

    def substitute(self, spec: ExprDict[Expr]) -> Expr:
        """Return a copy of this expr, with each subexpression matching a key of spec replaced by the key's value."""
        from .literal import Literal

        if isinstance(self, Literal):
            return self.copy()
        for old, new in spec.items():
            if self.equals(old):
                return new.copy()
        result = self._with_components([c.substitute(spec) for c in self.components]).maybe_literal()
        result._expr_id = result._create_id()
        return result

    @classmethod
    def list_substitute(cls, expr_list: list[Expr], spec: ExprDict[Expr]) -> None:
        for i in range(len(expr_list)):
            expr_list[i] = expr_list[i].substitute(spec)

    def resolve_computed_cols(self, resolve_cols: set[catalog.Column] | None = None) -> Expr:
        """
        Recursively replace ColRefs to unstored computed columns with their value exprs.
        Also replaces references to stored computed columns in resolve_cols.
        """
        from .column_ref import ColumnRef
        from .expr_dict import ExprDict
        from .expr_set import ExprSet

        if resolve_cols is None:
            resolve_cols = set()
        resolve_qcolids = {col.qid for col in resolve_cols}
        result = self
        while True:
            target_col_refs = ExprSet(
                [
                    e
                    for e in result.subexprs()
                    if isinstance(e, ColumnRef)
                    and e.column_md.is_computed
                    and (not e.column_md.is_stored or e.col_md.qcolid in resolve_qcolids)
                ]
            )
            if len(target_col_refs) == 0:
                return result
            result = result.substitute(ExprDict((ref, ref.col.value_expr) for ref in target_col_refs))

    def is_bound_by(self, tbls: list[catalog.TablePath], siblings: list[catalog.Column] | None = None) -> bool:
        """Returns True if this expr can be evaluated in the context of tbls."""
        return len(self.unbound_columns(tbls, siblings)) == 0

    def unbound_columns(
        self, tbls: list[catalog.TablePath], siblings: list[catalog.Column] | None = None
    ) -> list[catalog.ColumnVersionMd]:
        """Return the columns of this expr that are missing from tbls and siblings."""
        from .column_ref import ColumnRef

        if siblings is None:
            siblings = []

        def is_in(col_md: catalog.ColumnVersionMd, tbl: catalog.TablePath) -> bool:
            # the column must be physically present *and* pinned to the same version: the same physical column
            # of a snapshot and of its live table share a qcolid but have different col_effective_versions.
            if not tbl.has_column(col_md.qcolid):
                return False
            return tbl.get_column_md(col_md.qcolid).col_effective_version == col_md.col_effective_version

        return [
            col_ref.col_md
            for col_ref in self.subexprs(ColumnRef)
            if not any(is_in(col_ref.col_md, tbl) for tbl in tbls)
            and not any(col_ref.col_md.qcolid == col.qid for col in siblings)
        ]

    def retarget(self, tbl_versions: dict[UUID, catalog.TableVersion]) -> Self:
        """Retarget ColumnRefs in this expr to the given TableVersion instances (keyed by table id)."""
        return self._retarget(tbl_versions)

    def retarget_path(self, tbl: catalog.TableVersionPath) -> Self:
        """Retarget ColumnRefs in this expr to the specific TableVersions in tbl."""
        return self.retarget(tbl.tbl_versions())

    @classmethod
    def retarget_path_list(cls, expr_list: list[Expr], tbl: catalog.TableVersionPath) -> None:
        """Retarget ColumnRefs in expr_list to the specific TableVersions in tbl."""
        tbl_versions = tbl.tbl_versions()
        for i in range(len(expr_list)):
            expr_list[i] = expr_list[i].retarget(tbl_versions)

    def _retarget(self, tbl_versions: dict[UUID, catalog.TableVersion]) -> Self:
        for i in range(len(self.components)):
            self.components[i] = self.components[i]._retarget(tbl_versions)
        return self

    def __repr__(self) -> str:
        return f'<Expression of type {type(self)}>'

    def display_str(self, inline: bool = True) -> str:
        """
        inline: if False, use line breaks where appropriate; otherwise don't use linebreaks
        """
        return str(self)

    @classmethod
    def print_list(cls, expr_list: list[Any]) -> str:
        if len(expr_list) == 1:
            return str(expr_list[0])
        return f'({", ".join(str(e) for e in expr_list)})'

    # `subexprs` has two forms: one that takes an explicit subclass of `Expr` as an argument and returns only
    # instances of that subclass; and another that returns all subexpressions that match the given filter.
    # In order for type checking to behave correctly on both forms, we provide two overloaded signatures.

    @overload
    def subexprs(
        self, *, filter: Callable[[Expr], bool] | None = None, traverse_matches: bool = True
    ) -> Iterator[Expr]: ...

    @overload
    def subexprs(
        self, expr_class: type[T], filter: Callable[[Expr], bool] | None = None, traverse_matches: bool = True
    ) -> Iterator[T]: ...

    def subexprs(
        self,
        expr_class: type[T] | None = None,
        filter: Callable[[Expr], bool] | None = None,
        traverse_matches: bool = True,
    ) -> Iterator[T]:
        """
        Iterate over all subexprs, including self.
        """
        is_match = isinstance(self, expr_class) if expr_class is not None else True
        # apply filter after checking for expr_class
        if filter is not None and is_match:
            is_match = filter(self)
        if not is_match or traverse_matches:
            for c in self.components:
                yield from c.subexprs(expr_class=expr_class, filter=filter, traverse_matches=traverse_matches)
        if is_match:
            yield self  # type: ignore[misc]

    @overload
    @classmethod
    def list_subexprs(
        cls, expr_list: Iterable[Expr], *, filter: Callable[[Expr], bool] | None = None, traverse_matches: bool = True
    ) -> Iterator[Expr]: ...

    @overload
    @classmethod
    def list_subexprs(
        cls,
        expr_list: Iterable[Expr],
        expr_class: type[T],
        filter: Callable[[Expr], bool] | None = None,
        traverse_matches: bool = True,
    ) -> Iterator[T]: ...

    @classmethod
    def list_subexprs(
        cls,
        expr_list: Iterable[Expr],
        expr_class: type[T] | None = None,
        filter: Callable[[Expr], bool] | None = None,
        traverse_matches: bool = True,
    ) -> Iterator[T]:
        """Produce subexprs for all exprs in list. Can contain duplicates."""
        for e in expr_list:
            yield from e.subexprs(expr_class=expr_class, filter=filter, traverse_matches=traverse_matches)

    @classmethod
    def list_contains(
        cls,
        expr_list: Iterable[Expr],
        expr_class: type[Expr] | None = None,
        filter: Callable[[Expr], bool] | None = None,
    ) -> bool:
        return any(e.contains_(expr_class, filter) for e in expr_list)

    def contains_(self, cls: type[Expr] | None = None, filter: Callable[[Expr], bool] | None = None) -> bool:
        """
        Returns True if any subexpr is an instance of cls and/or matches filter.

        This is named 'contains_' to avoid a name conflict with the contains(s: str, ...) udf.
        """
        assert cls is not None or filter is not None
        try:
            _ = next(self.subexprs(expr_class=cls, filter=filter, traverse_matches=False))
            return True
        except StopIteration:
            return False

    def validate_storable(self, context: str) -> None:
        """Raise if this expr references a Function that cannot be persisted."""
        from pixeltable import func

        from .function_call import FunctionCall

        for fn_call in self.subexprs(FunctionCall):
            if isinstance(fn_call.fn, func.InvalidFunction):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{context} uses a UDF this process cannot resolve: {fn_call.fn.error_msg}',
                )
            if isinstance(fn_call.fn, func.QueryTemplateFunction) and not fn_call.fn.queries_tables:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{context} calls `{fn_call.fn.display_name}()`, which queries a model rather than a table. '
                    'A query over a model can only be stored once the model is bound to a table.',
                )
            if not fn_call.fn.is_storable:
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'{context} uses `{fn_call.fn.display_name}()`, which has no module path that Pixeltable can '
                    f'import, because it was made with `.apply()` or from a lambda. {UDF_MODULE_HINT}',
                    guide='udfs',
                )

    def check_method_refs(self, error_prefix: str = '') -> None:
        """Raise if this expr contains an uncalled method reference."""
        from .method_ref import MethodRef

        method_ref = next(self.subexprs(MethodRef), None)
        if method_ref is None:
            return
        json_hint = (
            f', or use {method_ref.base_expr!s}[{method_ref.method_name!r}] for the JSON field'
            if method_ref.base_expr.col_type.is_json_type()
            else ''
        )
        raise excs.RequestError(
            excs.ErrorCode.INVALID_EXPRESSION,
            f'{error_prefix}{method_ref!s} is the method {method_ref.method_name}(); '
            f'call it to get a value{json_hint}.',
        )

    def _has_relative_path(self) -> bool:
        return any(c._has_relative_path() for c in self.components)

    def tbl_keys(self) -> set[catalog.TableVersionKey]:
        """Returns the table versions referenced by this expr."""
        from .column_ref import ColumnRef
        from .rowid_ref import RowidRef

        col_ref_keys = {
            catalog.TableVersionKey(ref.col_md.qcolid.tbl_id, ref.col_md.col_effective_version)
            for ref in self.subexprs(ColumnRef)
        }
        rowid_keys = {ref.tbl_key for ref in self.subexprs(RowidRef)}
        return col_ref_keys | rowid_keys

    def tbl_ids(self) -> set[UUID]:
        """Returns the ids of the tables referenced by this expr."""
        return {key.tbl_id for key in self.tbl_keys()}

    @classmethod
    def list_tbl_keys(cls, exprs_: Iterable[Expr]) -> set[catalog.TableVersionKey]:
        return {key for e in exprs_ for key in e.tbl_keys()}

    @classmethod
    def list_tbl_ids(cls, exprs_: Iterable[Expr]) -> set[UUID]:
        return {tbl_id for e in exprs_ for tbl_id in e.tbl_ids()}

    @classmethod
    def get_refd_column_ids(cls, expr_dict: dict[str, Any]) -> set[catalog.QColumnId]:
        """Return Columns referenced by expr_dict."""
        result: set[catalog.QColumnId] = set()
        assert '_classname' in expr_dict
        from .column_ref import ColumnRef

        if expr_dict['_classname'] == 'ColumnRef':
            result.add(ColumnRef.get_column_id(expr_dict))
        if 'components' in expr_dict:
            for component_dict in expr_dict['components']:
                result.update(cls.get_refd_column_ids(component_dict))
        return result

    def as_literal(self) -> Expr | None:
        """
        Return a Literal expression if this expression can be evaluated to a constant value, otherwise return None.
        """
        return None

    @classmethod
    def from_array(cls, elements: Iterable) -> Expr | None:
        from .inline_expr import InlineArray
        from .literal import Literal

        if isinstance(elements, np.ndarray):
            pxttype = ts.ArrayType.from_literal(elements)
            if pxttype is not None:
                return Literal(elements, col_type=pxttype)

        inline_array = InlineArray(elements)
        return inline_array.maybe_literal()

    def maybe_literal(self: Expr) -> Expr:
        """
        Return a Literal if this expression can be evaluated to a constant value, otherwise return the expression.
        """
        lit_expr = self.as_literal()
        if lit_expr is not None:
            return lit_expr
        else:
            return self

    @classmethod
    def from_object(cls, o: object) -> Expr | None:
        """
        Try to turn a literal object into an Expr.
        """
        from pixeltable.config import ConfigVar

        from .inline_expr import InlineDict, InlineList
        from .literal import Literal

        if isinstance(o, ConfigVar):
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                'ConfigVars cannot be used in an expression. Use a literal value instead.',
            )

        # Try to create a literal. We need to check for InlineList/InlineDict
        # first, to prevent them from inappropriately being interpreted as JsonType
        # literals.
        if isinstance(o, Literal):
            return o

        if isinstance(o, (list, tuple, dict, Expr)):
            expr: Expr
            if isinstance(o, (list, tuple)):
                expr = InlineList(o)
            elif isinstance(o, dict):
                expr = InlineDict(o)
            else:
                expr = o

            return expr.maybe_literal()
        else:
            # convert scalar to a literal
            obj_type = ts.ColumnType.infer_literal_type(o)
            if obj_type is not None:
                return Literal(o, col_type=obj_type)
        return None

    def sql_expr(self, sql_elements: 'exprs.SqlElementCache') -> sql.ColumnElement | None:
        """
        If this expr can be materialized directly in SQL:
        - returns a ColumnElement
        - eval() will not be called (exception: Literal)
        Otherwise
        - returns None
        - eval() will be called
        """
        return None

    @abc.abstractmethod
    def eval(self, data_row: DataRow, row_builder: 'exprs.RowBuilder') -> None:
        """
        Compute the expr value for data_row and store the result in data_row[slot_idx].
        Not called if sql_expr() != None (exception: Literal).
        """

    def eval_without_row(self) -> Any:
        """Evaluate this expression, which references no column, and return its value, or raise the exception of a
        failed evaluation."""
        from pixeltable.exprs import ColumnRef, RowBuilder

        assert not self.contains_(cls=ColumnRef)
        row_builder = RowBuilder(output_exprs=[self], columns=[], input_exprs=[])
        row = row_builder.make_row()
        row_builder.eval(row, ctx=row_builder.default_eval_ctx, ignore_errors=True)
        slot_idx = row_builder.get_output_exprs()[0].slot_idx
        if row.has_exc(slot_idx):
            exc = row.get_exc(slot_idx)
            assert exc is not None
            raise exc
        return row[slot_idx]

    def prepare(self, args: dict[str, Any], bound_args: dict[str, Any]) -> None:
        """
        Create execution state. Called before each iteration begins.

        args: Variable name -> value (already coerced via ColumnType.create_literal).
        bound_args: out-param. Subclasses register name -> value entries that the executor needs at
        run time (e.g. Variable values for slot population, SQL bindparam values for conn.execute).
        """
        for c in self.components:
            c.prepare(args, bound_args)

    @classmethod
    def prepare_list(cls, expr_list: Iterable[Expr], args: dict[str, Any], bound_args: dict[str, Any]) -> None:
        for e in expr_list:
            e.prepare(args, bound_args)

    def release(self) -> None:
        """
        Allow Expr class to tear down execution state. This is called after the last eval() call.
        """
        for c in self.components:
            c.release()

    @classmethod
    def release_list(cls, expr_list: Iterable[Expr]) -> None:
        for e in expr_list:
            e.release()

    def serialize(self) -> str:
        return json.dumps(self.as_dict())

    def as_dict(self) -> dict:
        """
        Turn Expr object into a dict that can be passed to json.dumps().
        Subclasses override _as_dict().
        """
        return {'_classname': self.__class__.__name__, **self._as_dict()}

    @classmethod
    def as_dict_list(cls, expr_list: list[Expr]) -> list[dict]:
        return [e.as_dict() for e in expr_list]

    def _as_dict(self) -> dict:
        if len(self.components) > 0:
            return {'components': [c.as_dict() for c in self.components]}
        return {}

    @classmethod
    def deserialize(cls, dict_str: str) -> Expr:
        return cls.from_dict(json.loads(dict_str))

    @classmethod
    def from_dict(cls, d: dict, tbl_versions: dict[UUID, catalog.TableVersion] | None = None) -> Self:
        """
        Turn dict that was produced by calling Expr.as_dict() into an instance of the correct Expr subclass.

        tbl_versions: when deserializing snapshot expressions, pass a mapping of table UUID to the
        target TableVersion so that ColumnRefs are resolved directly to the correct version without creating references
        to columns that were later dropped. This allows us to create immediately correct ColumnRefs that don't need
        further retargeting.
        """
        assert '_classname' in d
        exprs_module = importlib.import_module(cls.__module__.rsplit('.', 1)[0])
        type_class = getattr(exprs_module, d['_classname'])
        components: list[Expr] = []
        if 'components' in d:
            components = [cls.from_dict(component_dict, tbl_versions) for component_dict in d['components']]
        return type_class._from_dict(d, components, tbl_versions)

    @classmethod
    def from_dict_list(cls, dict_list: list[dict]) -> list[Expr]:
        return [cls.from_dict(d) for d in dict_list]

    @classmethod
    def _from_dict(
        cls, d: dict, components: list[Expr], tbl_versions: dict[UUID, catalog.TableVersion] | None = None
    ) -> Self:
        raise AssertionError(f'not implemented: {cls.__name__}')

    def isin(self, value_set: Any) -> 'exprs.InPredicate':
        """
        Return a new, boolean-valued expression that is `True` whenever this expression is in `value_set`.

        Args:
            value_set: Either another expression that evaluates to a set of values, or a constant collection of
                values. If the latter, can be any `Iterable`.

        Examples:
            These examples assume that `t` is a table with a column `int_col` of type `pxt.Int`, and another column
            `list_col` of type `pxt.Json`, containing lists of integers.

            Select all rows where `int_col` is in the constant set `{1, 3, 22}`:

            >>> t.where(t.int_col.isin({1, 3, 22})).select()

            Select all rows where `int_col` is in the set of values in that row's `list_col`:

            >>> t.where(t.int_col.isin(t.list_col)).select()
        """

        from .in_predicate import InPredicate

        if isinstance(value_set, Expr):
            return InPredicate(self, value_set_expr=value_set)
        else:
            return InPredicate(self, value_set_literal=value_set)

    def astype(self, new_type: ts.ColumnType | TypeForm) -> 'exprs.TypeCast':
        """
        Return a new expression that casts this expression to a different type.

        Some casts also convert the value:

        - Bool to Int or Float: `False` and `True` become 0 and 1.
        - Int to Float.
        - String to Timestamp or Date: an ISO 8601 string is parsed, and a timestamp without a time zone is in the
          default time zone. For other formats, use [`timestamp.strptime()`][pixeltable.functions.timestamp.strptime]
          or [`date.strptime()`][pixeltable.functions.date.strptime].
        - String to Image: the string is a file path or URL.

        A Float does not cast to Int; use [`to_int()`][pixeltable.functions.math.to_int] instead.

        Args:
            new_type: The type to cast to.

        Examples:
            Given an existing column `t.json_col` of type `pxt.Json`, cast that column to type `pxt.String`:

            >>> t.json_col.astype(pxt.String)

            This will assume that all values in `t.json_col` are _actually_ strings, and it will result in an error
            at runtime if there are values in `t.json_col` that are not strings. It will _not_ convert those values to
            a string representation. (For that, use the [`dumps()`][pixeltable.functions.json.dumps] UDF instead, and
            [`loads()`][pixeltable.functions.json.loads] to parse a JSON string.)
        """
        from pixeltable.exprs import TypeCast

        # Interpret the type argument the same way we would if given in a schema
        col_type = ts.ColumnType.normalize_type(new_type, allow_builtin_types=False)
        if self.col_type.is_float_type() and col_type.is_int_type():
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'Cannot convert {self!s} from Float to Int with astype(). Use to_int() to truncate toward zero, '
                'or apply floor(), ceil() or round() first, as in t.x.floor().to_int().',
            )
        if not self.col_type.nullable:
            # This expression is non-nullable; we can prove that the output is non-nullable, regardless of
            # whether new_type is given as nullable.
            col_type = col_type.copy(nullable=False)
        return TypeCast(self, col_type)

    @deprecated(
        reason=f'apply() is deprecated and will be removed in a future version. {UDF_MODULE_HINT}\nSee: pxt guide udfs',
        version='0.5.17',
        category=excs.PixeltableDeprecationWarning,
    )
    def apply(self, fn: Callable, *, col_type: ts.ColumnType | type | None = None) -> 'exprs.FunctionCall':
        if col_type is not None:
            col_type = ts.ColumnType.normalize_type(col_type)
        function = self._make_applicator_function(fn, col_type)
        # Return a `FunctionCall` obtained by passing this `Expr` to the new `function`.
        return function(self)

    def __dir__(self) -> list[str]:
        from pixeltable import func

        attrs = ['isin', 'astype', 'apply']
        attrs += [f.name for f in func.FunctionRegistry.get().get_type_methods(self.col_type.type_enum)]
        return attrs

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f'Expression of type `{type(self)}` is not callable')

    def __getitem__(self, index: object) -> Expr:
        from .array_slice import ArraySlice
        from .json_path import JsonPath

        if self.col_type.is_json_type():
            return JsonPath(self)[index]
        if self.col_type.is_array_type():
            if not isinstance(index, tuple):
                index = (index,)
            if any(not _is_valid_array_index(i) for i in index):
                hint = (
                    'A slice step cannot be 0.'
                    if any(isinstance(i, slice) and isinstance(i.step, int) and i.step == 0 for i in index)
                    else 'An Array takes int indices and int slices, as in `t.vec[0]` or `t.vec[1:3]`; an index from '
                    'a column is not supported.'
                )
                raise AttributeError(f'Invalid array indices. {hint}')
            return ArraySlice(self, index)
        hint = (
            ' For a String, `slice()` returns a substring, as in `t.title.slice(0, 50)`.'
            if self.col_type.is_string_type()
            else ''
        )
        raise AttributeError(
            f'Type {self.col_type} is not subscriptable: only Json and Array expressions take an index or a '
            f'slice.{hint}'
        )

    def __getattr__(self, name: str) -> 'exprs.Expr':
        """
        ex.: <img col>.rotate(60)
        """
        from pixeltable.func import FunctionRegistry

        from .json_path import JsonPath
        from .method_ref import MethodRef

        # A json expr exposes its fields as attributes, but a registered method of the same name takes
        # precedence (a colliding field stays reachable via subscript, e.g. t.col['len']).
        if (
            self.col_type.is_json_type()
            and FunctionRegistry.get().lookup_type_method(self.col_type.type_enum, name) is None
        ):
            return JsonPath(self).__getattr__(name)
        else:
            method_ref = MethodRef(self, name)
            if method_ref.fn.is_property:
                # Marked as a property, so autoinvoke the method to obtain a `FunctionCall`
                assert method_ref.fn.arity == 1
                return method_ref.fn(method_ref.base_expr)
            else:
                # Return the `MethodRef` object itself; it requires arguments to become a `FunctionCall`
                return method_ref

    def __bool__(self) -> bool:
        raise TypeError(
            'Pixeltable expressions cannot be used in conjunction with Python boolean operators (and/or/not), '
            'chained comparisons such as `0 < t.x < 5`, or an `if` statement. Combine conditions with `&`, `|` and '
            f'`~`, with each comparison in parentheses, as in `(t.x > 0) & (t.x < 5)`.\n{self!r}'
        )

    def __format__(self, format_spec: str) -> NoReturn:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            'An f-string or str.format() on a Pixeltable expression produces one constant string, not a value per '
            "row. Build the string with + ('Hello ' + t.name) or pxtf.string.format() "
            f"(pxtf.string.format('Hello {{0}}', t.name)): {self!s}",
        )

    def __iter__(self) -> NoReturn:
        # without this, iteration falls back to __getitem__(0), __getitem__(1), ..., which never terminates for
        # json/array columns (every index yields another expression)
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            'Pixeltable expressions are not iterable. Iteration over data is expressed as a query '
            f'(e.g. t.select(...).collect()) or a view with an iterator: {self!s}',
        )

    def __len__(self) -> NoReturn:
        raise excs.RequestError(
            excs.ErrorCode.UNSUPPORTED_OPERATION,
            f'len() of a Pixeltable expression is undefined; string and json columns support .len(), '
            f'row counts are t.count(): {self!s}',
        )

    def __lt__(self, other: object) -> 'exprs.Comparison':
        return self._make_comparison(ComparisonOperator.LT, other)

    def __le__(self, other: object) -> 'exprs.Comparison':
        return self._make_comparison(ComparisonOperator.LE, other)

    def __eq__(self, other: object) -> 'exprs.Expr':  # type: ignore[override]
        if other is None:
            from .is_null import IsNull

            return IsNull(self)
        return self._make_comparison(ComparisonOperator.EQ, other)

    def __ne__(self, other: object) -> 'exprs.Expr':  # type: ignore[override]
        if other is None:
            from .compound_predicate import CompoundPredicate
            from .is_null import IsNull

            return CompoundPredicate(LogicalOperator.NOT, [IsNull(self)])
        return self._make_comparison(ComparisonOperator.NE, other)

    def __gt__(self, other: object) -> 'exprs.Comparison':
        return self._make_comparison(ComparisonOperator.GT, other)

    def __ge__(self, other: object) -> 'exprs.Comparison':
        return self._make_comparison(ComparisonOperator.GE, other)

    def _make_comparison(self, op: ComparisonOperator, other: object) -> 'exprs.Comparison':
        """
        other: Expr | LiteralPythonTypes
        """
        # TODO: check for compatibility
        from .comparison import Comparison
        from .literal import Literal

        if isinstance(other, Expr):
            return Comparison(op, self, other)
        if isinstance(other, str) and self.col_type.is_uuid_type():
            try:
                other = UUID(other)
            except ValueError:
                raise excs.RequestError(
                    excs.ErrorCode.TYPE_MISMATCH, f'Cannot compare UUID {self!s} with {other!r}: not a valid UUID'
                ) from None
        if isinstance(other, typing.get_args(LiteralPythonTypes)):
            return Comparison(op, self, Literal(other))
        raise self._unsupported_operand_error(op, other)

    def __neg__(self) -> 'exprs.ArithmeticExpr':
        return self._make_arithmetic_expr(ArithmeticOperator.MUL, -1)

    def __add__(self, other: object) -> exprs.ArithmeticExpr | exprs.StringOp | exprs.FunctionCall:
        if isinstance(other, datetime.timedelta):
            return self._add_timedelta(other)
        if self.col_type.is_string_type():
            return self._make_string_expr(StringOperator.CONCAT, other)
        return self._make_arithmetic_expr(ArithmeticOperator.ADD, other)

    def __sub__(self, other: object) -> exprs.ArithmeticExpr | exprs.FunctionCall:
        if isinstance(other, datetime.timedelta):
            return self._add_timedelta(-other)
        return self._make_arithmetic_expr(ArithmeticOperator.SUB, other)

    def __mul__(self, other: object) -> exprs.ArithmeticExpr | exprs.StringOp:
        if (
            self.col_type.is_string_type()
            or isinstance(other, str)
            or (isinstance(other, Expr) and other.col_type.is_string_type())
        ):
            return self._make_string_expr(StringOperator.REPEAT, other)
        return self._make_arithmetic_expr(ArithmeticOperator.MUL, other)

    def __truediv__(self, other: object) -> 'exprs.ArithmeticExpr':
        return self._make_arithmetic_expr(ArithmeticOperator.DIV, other)

    def __mod__(self, other: object) -> 'exprs.ArithmeticExpr':
        return self._make_arithmetic_expr(ArithmeticOperator.MOD, other)

    def __floordiv__(self, other: object) -> 'exprs.ArithmeticExpr':
        return self._make_arithmetic_expr(ArithmeticOperator.FLOORDIV, other)

    def __pow__(self, other: object) -> 'exprs.ArithmeticExpr':
        return self._make_arithmetic_expr(ArithmeticOperator.POW, other)

    def __abs__(self) -> 'exprs.FunctionCall':
        from pixeltable.functions.math import abs as abs_fn

        return abs_fn(self)

    def __round__(self, ndigits: object = None) -> 'exprs.FunctionCall':
        from pixeltable.functions.math import round as round_fn

        if ndigits is None:
            return round_fn(self)
        return round_fn(self, ndigits)

    def __radd__(self, other: object) -> exprs.ArithmeticExpr | exprs.StringOp | exprs.FunctionCall:
        if isinstance(other, datetime.timedelta):
            return self._add_timedelta(other)
        if self.col_type.is_string_type():
            return self._rmake_string_expr(StringOperator.CONCAT, other)
        return self._rmake_arithmetic_expr(ArithmeticOperator.ADD, other)

    def __rsub__(self, other: object) -> 'exprs.ArithmeticExpr':
        if isinstance(other, datetime.timedelta):
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH, f'timedelta - {self!s}: a timedelta has to be the right operand of -'
            )
        return self._rmake_arithmetic_expr(ArithmeticOperator.SUB, other)

    def __rmul__(self, other: object) -> exprs.ArithmeticExpr | exprs.StringOp:
        if self.col_type.is_string_type() or isinstance(other, str):
            return self._rmake_string_expr(StringOperator.REPEAT, other)
        return self._rmake_arithmetic_expr(ArithmeticOperator.MUL, other)

    def __rtruediv__(self, other: object) -> 'exprs.ArithmeticExpr':
        return self._rmake_arithmetic_expr(ArithmeticOperator.DIV, other)

    def __rmod__(self, other: object) -> 'exprs.ArithmeticExpr':
        return self._rmake_arithmetic_expr(ArithmeticOperator.MOD, other)

    def __rfloordiv__(self, other: object) -> 'exprs.ArithmeticExpr':
        return self._rmake_arithmetic_expr(ArithmeticOperator.FLOORDIV, other)

    def _add_timedelta(self, td: datetime.timedelta) -> exprs.FunctionCall:
        """Add td to a Timestamp or Date expression."""
        from pixeltable.functions import date as date_fns, timestamp as timestamp_fns

        if self.col_type.is_timestamp_type():
            return timestamp_fns.add_seconds(self, td.total_seconds())
        if self.col_type.is_date_type():
            if td.seconds != 0 or td.microseconds != 0:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_ARGUMENT,
                    f'{self!s}: a timedelta added to or subtracted from a Date needs to be a whole number of days',
                )
            return date_fns.add_days(self, td.days)
        hint = '; convert it with `astype(pxt.Timestamp)` first' if self.col_type.is_json_type() else ''
        raise excs.RequestError(
            excs.ErrorCode.TYPE_MISMATCH,
            f'{self!s}: a timedelta can only be added to or subtracted from a Timestamp or Date expression, '
            f'but this one has type `{self.col_type}`{hint}',
        )

    def _unsupported_operand_error(
        self, op: ComparisonOperator | StringOperator | ArithmeticOperator | LogicalOperator, other: object
    ) -> excs.RequestError:
        if isinstance(other, datetime.timedelta):
            if self.col_type.is_timestamp_type() or self.col_type.is_date_type():
                hint = 'a timedelta can only be added to or subtracted from a Timestamp or Date expression'
            else:
                hint = '`timedelta.total_seconds()` returns its length in seconds'
            return excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH, f'{self!s}: {op} is not defined for a timedelta; {hint}'
            )
        return excs.RequestError(
            excs.ErrorCode.TYPE_MISMATCH,
            f'{self!s}: the other operand of {op} needs to be an expression or a literal, '
            f'but it has type `{type(other).__name__}`',
        )

    def _make_string_expr(self, op: StringOperator, other: object) -> 'exprs.StringOp':
        """
        Make left-handed version of string expression.
        """
        from .literal import Literal
        from .string_op import StringOp

        if isinstance(other, Expr):
            return StringOp(op, self, other)
        if isinstance(other, typing.get_args(LiteralPythonTypes)):
            return StringOp(op, self, Literal(other))
        raise self._unsupported_operand_error(op, other)

    def _rmake_string_expr(self, op: StringOperator, other: object) -> 'exprs.StringOp':
        """
        Right-handed version of _make_string_expr. other must be a literal; if it were an Expr,
        the operation would have already been evaluated in its left-handed form.
        """
        from .literal import Literal
        from .string_op import StringOp

        assert not isinstance(other, Expr)  # Else the left-handed form would have evaluated first
        if isinstance(other, typing.get_args(LiteralPythonTypes)):
            return StringOp(op, Literal(other), self)
        raise self._unsupported_operand_error(op, other)

    def _make_arithmetic_expr(self, op: ArithmeticOperator, other: object) -> 'exprs.ArithmeticExpr':
        """
        other: Expr | LiteralPythonTypes
        """
        # TODO: check for compatibility
        from .arithmetic_expr import ArithmeticExpr
        from .literal import Literal

        if isinstance(other, Expr):
            return ArithmeticExpr(op, self, other)
        if isinstance(other, typing.get_args(LiteralPythonTypes)):
            return ArithmeticExpr(op, self, Literal(other))
        raise self._unsupported_operand_error(op, other)

    def _rmake_arithmetic_expr(self, op: ArithmeticOperator, other: object) -> 'exprs.ArithmeticExpr':
        """
        Right-handed version of _make_arithmetic_expr. other must be a literal; if it were an Expr,
        the operation would have already been evaluated in its left-handed form.
        """
        # TODO: check for compatibility
        from .arithmetic_expr import ArithmeticExpr
        from .literal import Literal

        assert not isinstance(other, Expr)  # Else the left-handed form would have evaluated first
        if isinstance(other, typing.get_args(LiteralPythonTypes)):
            return ArithmeticExpr(op, Literal(other), self)
        raise self._unsupported_operand_error(op, other)

    def _make_compound_predicate(self, op: LogicalOperator, other: object) -> Expr:
        """
        `self op other` where other is an Expr or a literal; both operands must be boolean. The reflected
        operators call this directly: `True & t.col` displays as `(col) & (True)`.
        """
        from .compound_predicate import CompoundPredicate

        precedence_hint = (
            '. `&` and `|` bind more tightly than comparisons, so put each comparison in parentheses, as in '
            "`(t.a == 'x') & (t.b > 5)`."
        )
        if not self.col_type.is_bool_type():
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'{self!s}: {op} requires Bool operands, but this expression has type `{self.col_type}`'
                f'{precedence_hint}',
            )
        other_expr = other if isinstance(other, Expr) else Expr.from_object(other)
        if other_expr is None:
            raise self._unsupported_operand_error(op, other)
        if not other_expr.col_type.is_bool_type():
            raise excs.RequestError(
                excs.ErrorCode.TYPE_MISMATCH,
                f'{self!s}: {op} requires Bool operands, but the other operand has type `{other_expr.col_type}`'
                f'{precedence_hint}',
            )
        return CompoundPredicate(op, [self, other_expr])

    def __and__(self, other: object) -> Expr:
        return self._make_compound_predicate(LogicalOperator.AND, other)

    def __rand__(self, other: object) -> Expr:
        # `and` is commutative for booleans
        return self._make_compound_predicate(LogicalOperator.AND, other)

    def __or__(self, other: object) -> Expr:
        return self._make_compound_predicate(LogicalOperator.OR, other)

    def __ror__(self, other: object) -> Expr:
        # `or` is commutative for booleans
        return self._make_compound_predicate(LogicalOperator.OR, other)

    def __invert__(self) -> Expr:
        from .compound_predicate import CompoundPredicate

        return CompoundPredicate(LogicalOperator.NOT, [self])

    def split_conjuncts(self, condition: Callable[[Expr], bool]) -> tuple[list[Expr], Expr | None]:
        """
        Returns clauses of a conjunction that meet condition in the first element.
        The second element contains remaining clauses, rolled into a conjunction.
        """
        assert self.col_type.is_bool_type()  # only valid for predicates
        if condition(self):
            return [self], None
        else:
            return [], self

    def _make_applicator_function(self, fn: Callable, col_type: ts.ColumnType | None) -> 'func.Function':
        """
        Creates a unary pixeltable `Function` that encapsulates a python `Callable`. The result type of
        the new `Function` is given by `col_type`, and its parameter type will be `self.col_type`.

        Args:
            fn: The `Callable` to encapsulate. Must have at least one parameter, and at most one required
                parameter.
            col_type: The pixeltable result type of the new `Function`.
        """
        from pixeltable import func

        if col_type is not None:
            # col_type is specified explicitly
            fn_type = col_type
        elif fn in _known_applicator_types:
            # For convenience, various built-ins and other Python functions that don't
            # have type hints are hardcoded
            fn_type = _known_applicator_types[fn]
        elif 'return' in typing.get_type_hints(fn):
            # Attempt to infer the column type from the return type of the callable;
            # this will set fn_type to None if it cannot be inferred
            return_type = typing.get_type_hints(fn)['return']
            fn_type = ts.ColumnType.from_python_type(return_type)
        else:
            # No type hint
            fn_type = None

        if fn_type is None:
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'Column type of `{fn.__name__}` cannot be inferred. `apply()` is deprecated. {UDF_MODULE_HINT} Give '
                'it a return type hint, such as `-> str`.',
                guide='udfs',
            )

        # TODO(aaron-siegel) Currently we assume that `fn` has exactly one required parameter
        # and all optional parameters take their default values. Should we provide a more
        # flexible API? For example, by defining
        # expr.apply(fn, my_kw=my_arg)
        # to mean: transform each x by calling
        # fn(x, my_kw=my_arg)
        # In the current implementation, a lambda is needed in order to specify this pattern:
        # expr.apply(lambda x: fn(x, my_kw=my_arg))

        try:
            # If `fn` is not a builtin, we can do some basic validation to ensure it's
            # compatible with `apply`.
            params = inspect.signature(fn, eval_str=True).parameters
            params_iter = iter(params.values())
            first_param = next(params_iter) if len(params) >= 1 else None
            second_param = next(params_iter) if len(params) >= 2 else None
            # Check that fn has at least one positional parameter
            if len(params) == 0 or first_param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.VAR_KEYWORD):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Function `{fn.__name__}` has no positional parameters.'
                )
            # Check that fn has at most one required parameter, i.e., its second parameter
            # has no default and is not a varargs
            if (
                len(params) >= 2
                and second_param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                and second_param.default is inspect.Parameter.empty
            ):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION, f'Function `{fn.__name__}` has multiple required parameters.'
                )
        except ValueError:
            # inspect.signature(fn) will raise a `ValueError` if `fn` is a builtin; I don't
            # know of any way to get the signature of a builtin, nor to check for this in
            # advance (without the try/except pattern). For now, builtins will not be
            # validated.
            pass

        # Since `fn` might have optional parameters, we wrap it in a lambda to get a unary
        # equivalent, so that its signature is understood by `make_function`. This also
        # ensures that `decorated_fn` is never a builtin.
        # We also set the display_name explicitly, so that the `FunctionCall` gets the
        # name of `decorated_fn`, not the lambda.
        return func.make_function(
            decorated_fn=lambda x: fn(x), return_type=fn_type, param_types=[self.col_type], function_name=fn.__name__
        )


def _is_valid_array_index(index: object) -> bool:
    if isinstance(index, slice):
        if not all(el is None or isinstance(el, int) for el in (index.start, index.stop, index.step)):
            return False
        # numpy and slice.indices() both reject a zero step; caught here so it does not reach either
        return index.step != 0
    return isinstance(index, int)


# A dictionary of result types of various stdlib functions that are
# commonly used in computed columns. stdlib does not have type hints, so these
# are used to infer their result types (as pixeltable types) to avoid having
# to specify them explicitly in Expr.apply().
# This is purely for convenience and does not impact the supported functionality
# (it's always possible to specify a result type explicitly for a function
# that does not have type hints and is not present in this dict).
_known_applicator_types: dict[Callable, ts.ColumnType] = {
    str: ts.StringType(),
    json.dumps: ts.StringType(),
    json.loads: ts.JsonType(),
}
