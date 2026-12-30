from __future__ import annotations

import copy
import inspect
import sys
from dataclasses import dataclass
from textwrap import dedent
from typing import TYPE_CHECKING, Any, Literal as TypingLiteral, Sequence

import sqlalchemy as sql

from pixeltable import catalog, exceptions as excs, func, type_system as ts

from .data_row import DataRow
from .expr import Expr, ValidationError
from .literal import Literal
from .row_builder import RowBuilder
from .rowid_ref import RowidRef
from .sql_element_cache import SqlElementCache

if TYPE_CHECKING:
    from .expr_dict import ExprDict


@dataclass
class FunctionValidationError(ValidationError):
    function_path: str
    error_msg: str

    def catalog_error_msg(self) -> str:
        return (
            dedent(
                f"""
                The UDF `{self.function_path}` cannot be located, because
                {{error_msg}}
                """
            )
            .strip()
            .format(error_msg=self.error_msg)
        )

    def protocol_error_msg(self) -> str:
        return (
            f'The request references the UDF `{self.function_path}`, '
            'but that UDF is not defined in the remote database.\n'
            f'Reported error: {self.error_msg}'
        )


@dataclass
class SignatureValidationError(ValidationError):
    signature_type: TypingLiteral['signature', 'return type']
    function_path: str
    is_polymorphic: bool
    expr_signature: str
    code_signature: str

    def catalog_error_msg(self) -> str:
        signature_note_str = (
            f'any of its {self.signature_type}s' if self.is_polymorphic else f'its {self.signature_type}'
        )
        return dedent(
            f"""
            The {self.signature_type} stored in the database for a UDF call to `{self.function_path}` no longer
            matches {signature_note_str} as currently defined in the code. This probably means that the
            code for `{self.function_path}` has changed in a backward-incompatible way.
            {self.signature_type.capitalize()} of UDF call in the database: {self.expr_signature}
            {self.signature_type.capitalize()} of UDF as currently defined in code: {self.code_signature}
            """
        ).strip()

    def protocol_error_msg(self) -> str:
        return dedent(
            f"""
            The request references the UDF `{self.function_path}`, but the {self.signature_type} of the UDF
            in the remote database does not match its local definition.
            {self.signature_type.capitalize()} of the local UDF: {self.expr_signature}
            {self.signature_type.capitalize()} of the remote UDF: {self.code_signature}
            """
        ).strip()


@dataclass
class ImportValidationError(ValidationError):
    function_path: str
    import_error_msg: str

    def catalog_error_msg(self) -> str:
        return dedent(
            f"""
            A UDF call to `{self.function_path}` could not be fully resolved, because a module required
            by the UDF could not be imported:
            {self.import_error_msg}
            """
        ).strip()

    def protocol_error_msg(self) -> str:
        return dedent(
            f"""
            A UDF call to `{self.function_path}` could not be resolved because there are missing
            dependencies in the remote database:
            {self.import_error_msg}
            """
        ).strip()


class FunctionCall(Expr):
    fn: func.Function
    is_method_call: bool
    agg_init_args: dict[str, Any]
    resource_pool: str | None

    # These collections hold the component indices corresponding to the args and kwargs
    # that were passed to the FunctionCall. They're 1:1 with the original call pattern.
    arg_idxs: list[int]
    kwarg_idxs: dict[str, int]

    # A "bound" version of the FunctionCall arguments, mapping each specified parameter name
    # to one of three types of bindings:
    # - a component index, if the parameter is a non-variadic parameter
    # - a list of component indices, if the parameter is a variadic positional parameter
    # - a dict mapping keyword names to component indices, if the parameter is a variadic keyword parameter
    bound_idxs: dict[str, int | list[int] | dict[str, int]]

    return_type: ts.ColumnType
    group_by_start_idx: int
    group_by_stop_idx: int
    fn_expr_idx: int
    order_by_start_idx: int
    aggregator: Any | None
    current_partition_vals: list[Any] | None

    _validation_error: ValidationError | None

    def __init__(
        self,
        fn: func.Function,
        args: list[Expr],
        kwargs: dict[str, Expr],
        return_type: ts.ColumnType,
        order_by_clause: list[Any] | None = None,
        group_by_clause: list[Any] | None = None,
        is_method_call: bool = False,
        validation_error: ValidationError | None = None,
    ):
        assert not fn.is_polymorphic
        assert all(isinstance(arg, Expr) for arg in args)
        assert all(isinstance(arg, Expr) for arg in kwargs.values())

        if order_by_clause is None:
            order_by_clause = []
        if group_by_clause is None:
            group_by_clause = []

        super().__init__(return_type)

        self.fn = fn
        self.return_type = return_type
        self.is_method_call = is_method_call

        # Build the components list from the specified args and kwargs, and note the component_idx of each argument.
        self.components.extend(arg.copy() for arg in args)
        self.arg_idxs = list(range(len(self.components)))
        self.components.extend(arg.copy() for arg in kwargs.values())
        self.kwarg_idxs = {name: i + len(args) for i, name in enumerate(kwargs.keys())}

        # window function state:
        # self.components[self.group_by_start_idx:self.group_by_stop_idx] contains group_by exprs
        self.group_by_start_idx, self.group_by_stop_idx = 0, 0
        if len(group_by_clause) > 0:
            if isinstance(group_by_clause[0], catalog.Table):
                assert len(group_by_clause) == 1
                group_by_exprs = self._create_rowid_refs(group_by_clause[0])
            else:
                assert all(isinstance(expr, Expr) for expr in group_by_clause)
                group_by_exprs = group_by_clause
            # record grouping exprs in self.components, we need to evaluate them to get partition vals
            self.group_by_start_idx = len(self.components)
            self.group_by_stop_idx = len(self.components) + len(group_by_exprs)
            self.components.extend(group_by_exprs)

        if isinstance(self.fn, func.ExprTemplateFunction):
            # we instantiate the template to create an Expr that can be evaluated and record that as a component
            fn_expr = self.fn.instantiate(args, kwargs)
            self.fn_expr_idx = len(self.components)
            self.components.append(fn_expr)
        else:
            self.fn_expr_idx = sys.maxsize

        # we want to make sure that order_by_clause get assigned slot_idxs, even though we won't need to evaluate them
        # (that's done in SQL)
        if len(order_by_clause) > 0 and not isinstance(order_by_clause[0], Expr):
            raise excs.RequestError(
                excs.ErrorCode.UNSUPPORTED_OPERATION,
                f'order_by argument needs to be a Pixeltable expression, but instead is a {type(order_by_clause[0])}',
            )
        self.order_by_start_idx = len(self.components)
        self.components.extend(order_by_clause)

        self._validation_error = validation_error

        if validation_error is not None:
            self.bound_idxs = {}
            self.resource_pool = None
            return

        # Now generate bound_idxs for the args and kwargs indices.
        # This is guaranteed to work, because at this point the call has already been validated.
        # These will be used later to dereference specific parameter values.
        bindings = fn.signature.py_signature.bind(*self.arg_idxs, **self.kwarg_idxs)
        self.bound_idxs = bindings.arguments

        # Separately generate bound_args for purposes of determining the resource pool.
        bindings = fn.signature.py_signature.bind(*args, **kwargs)
        bound_args = bindings.arguments
        self.resource_pool = fn.call_resource_pool(bound_args)

        self.agg_init_args = {}
        if self.is_agg_fn_call:
            # We separate out the init args for the aggregator. Unpack Literals in init args.
            assert isinstance(fn, func.AggregateFunction)
            for arg_name, arg in bound_args.items():
                if arg_name in fn.init_param_names[0]:
                    assert isinstance(arg, Literal)  # This was checked during validate_call
                    self.agg_init_args[arg_name] = arg.val

        # execution state for aggregate functions
        self.aggregator = None
        self.current_partition_vals = None

        self._expr_id = self._create_id()

    def _create_rowid_refs(self, tbl: catalog.Table) -> list[Expr]:
        path = tbl._tbl_path
        return [self._rowid_ref(path, i) for i in range(path.num_rowid_columns())]

    def _rowid_ref(self, path: catalog.TablePath, idx: int) -> RowidRef:
        base = path.rowid_normalized_base(idx)
        return RowidRef(
            tbl=None,
            idx=idx,
            tbl_id=path.tbl_id,
            effective_version=path.effective_version(),
            normalized_base_id=base.tbl_id,
            normalized_base_effective_version=base.effective_version(),
        )

    def tbl_keys(self) -> set[catalog.TableVersionKey]:
        keys = super().tbl_keys()
        if isinstance(self.fn, func.QueryTemplateFunction):
            assert self.fn.template_query is not None
            keys |= self.fn.template_query.referenced_tbl_keys()
        return keys

    def default_column_name(self) -> str | None:
        return self.fn.name

    def query_method_msg(self, name: str) -> str | None:
        """Return the message for calling the Query method name on a @pxt.query call; None for any other call."""
        if name not in ('collect', 'cursor', 'show', 'head', 'tail') or not isinstance(
            self.fn, func.QueryTemplateFunction
        ):
            return None
        fn_name = self.fn.name
        return (
            f'{fn_name}(...).{name}(): in an expression, a call to the `@pxt.query` function `{fn_name}()` returns the '
            f"query's result, not a query. Run the query with `pxt.eval_udf({fn_name}, ...)`, or select the call "
            'in a query on a table.'
        )

    def __getattr__(self, name: str) -> Expr:
        try:
            # a query result can have a field with the name of a Query method
            return super().__getattr__(name)
        except AttributeError as e:
            msg = self.query_method_msg(name)
            if msg is None:
                raise
            # hasattr() expects an AttributeError
            raise AttributeError(msg) from e

    def _equals(self, other: FunctionCall) -> bool:
        return (
            self.fn == other.fn
            and self.arg_idxs == other.arg_idxs
            and self.kwarg_idxs == other.kwarg_idxs
            and self.group_by_start_idx == other.group_by_start_idx
            and self.group_by_stop_idx == other.group_by_stop_idx
            and self.order_by_start_idx == other.order_by_start_idx
        )

    def _id_attrs(self) -> list[tuple[str, Any]]:
        return [
            *super()._id_attrs(),
            ('fn', id(self.fn)),  # use the function pointer, not the fqn, which isn't set for lambdas
            ('args', self.arg_idxs),
            ('kwargs', self.kwarg_idxs),
            ('group_by_start_idx', self.group_by_start_idx),
            ('group_by_stop_idx', self.group_by_stop_idx),
            ('fn_expr_idx', self.fn_expr_idx),
            ('order_by_start_idx', self.order_by_start_idx),
        ]

    def __repr__(self) -> str:
        return self.display_str()

    # def __repr__(self) -> str:
    #     return f'FunctionCall(fn={self.fn!r}, args={self.args!r}, kwargs={self.kwargs!r})'

    @property
    def validation_error(self) -> ValidationError | None:
        return self._validation_error or super().validation_error

    def display_str(self, inline: bool = True) -> str:
        if isinstance(self.fn, func.ExprTemplateFunction) and isinstance(self.fn.template.expr, FunctionCall):
            # If this FunctionCall uses an ExprTemplateFunction with a nested FunctionCall, then resolve the
            # indirection by substitution into the ExprTemplateFunction.
            subst = self.fn.instantiate(self.args, self.kwargs)
            return subst.display_str(inline)
        if self.is_method_call:
            return f'{self.components[0]!s}.{self.fn.display_name}({self._print_args(1, inline)})'
        else:
            fn_name = self.fn.display_name or 'anonymous_fn'
            return f'{fn_name}({self._print_args()})'

    def _print_args(self, start_idx: int = 0, inline: bool = True) -> str:
        arg_strs = [str(self.components[idx]) for idx in self.arg_idxs[start_idx:]]
        arg_strs.extend(f'{name}={self.components[idx]!s}' for name, idx in self.kwarg_idxs.items())
        if len(self.order_by) > 0:
            assert isinstance(self.fn, func.AggregateFunction)
            if self.fn.requires_order_by:
                arg_strs.insert(0, Expr.print_list(self.order_by))
            else:
                arg_strs.append(f'order_by={Expr.print_list(self.order_by)}')
        if len(self.group_by) > 0:
            arg_strs.append(f'group_by={Expr.print_list(self.group_by)}')
        # TODO: figure out the function name
        separator = ', ' if inline else ',\n    '
        return separator.join(arg_strs)

    def has_group_by(self) -> bool:
        return self.group_by_stop_idx != 0

    @property
    def is_async(self) -> bool:
        return self.fn.is_async

    @property
    def group_by(self) -> list[Expr]:
        return self.components[self.group_by_start_idx : self.group_by_stop_idx]

    @property
    def order_by(self) -> list[Expr]:
        return self.components[self.order_by_start_idx :]

    @property
    def is_window_fn_call(self) -> bool:
        return (
            isinstance(self.fn, func.AggregateFunction)
            and self.fn.allows_window
            and (
                not self.fn.allows_std_agg
                or self.has_group_by()
                or (len(self.order_by) > 0 and not self.fn.requires_order_by)
            )
        )

    @property
    def is_partition_window_fn_call(self) -> bool:
        """A window function call without order_by, whose value covers its entire partition."""
        return self.is_window_fn_call and len(self.order_by) == 0

    def get_window_sort_exprs(self) -> tuple[list[Expr], list[Expr]]:
        return self.group_by, self.order_by

    def get_window_ordering(self) -> list[tuple[Expr, bool]]:
        # ordering is implicitly ascending
        return [(e, None) for e in self.group_by] + [(e, True) for e in self.order_by]

    @property
    def is_agg_fn_call(self) -> bool:
        return isinstance(self.fn, func.AggregateFunction)

    @property
    def is_std_agg_fn_call(self) -> bool:
        return self.is_agg_fn_call and not self.is_window_fn_call

    def get_agg_order_by(self) -> list[Expr]:
        assert self.is_agg_fn_call
        return self.order_by

    def sql_expr(self, sql_elements: SqlElementCache) -> sql.ColumnElement | None:
        assert self.is_valid

        # we currently can't translate aggregate functions with ordering to SQL
        if len(self.order_by) > 0:
            return None
        # Postgres rejects nested window function calls, and a nested aggregate would require a grouped query
        if self.is_window_fn_call and any(
            c.contains_(cls=FunctionCall, filter=lambda e: bool(e.is_agg_fn_call)) for c in self.components
        ):
            return None
        # CachePrefetchNode downloads files only for media ColumnRefs; a media result from SQL would have no local file
        if self.col_type.is_media_type():
            return None

        # try to construct args and kwargs to call self.fn._to_sql()
        args: list[sql.ColumnElement] = []
        for component_idx in self.arg_idxs:
            arg_element = sql_elements.get(self.components[component_idx])
            if arg_element is None:
                return None
            args.append(arg_element)

        kwargs: dict[str, sql.ColumnElement] = {}
        for param_name, component_idx in self.kwarg_idxs.items():
            arg_element = sql_elements.get(self.components[component_idx])
            if arg_element is None:
                return None
            kwargs[param_name] = arg_element

        sql_expr = self.fn._to_sql(*args, **kwargs)
        if sql_expr is None or not self.is_window_fn_call:
            return sql_expr
        if not isinstance(sql_expr, sql.sql.functions.FunctionElement):
            return None
        partition_by: list[sql.ColumnElement] = []
        for e in self.group_by:
            group_by_element = sql_elements.get(e)
            if group_by_element is None:
                return None
            partition_by.append(group_by_element)
        return sql_expr.over(partition_by=partition_by)

    def reset_agg(self) -> None:
        """
        Init agg state
        """
        assert self.is_agg_fn_call
        self.aggregator = self._create_aggregator()

    def _create_aggregator(self) -> func.Aggregator:
        assert isinstance(self.fn, func.AggregateFunction)
        if self.fn.is_builtin:
            return self.fn.agg_class(**self.agg_init_args)
        # all aggregator instances share the Literal values in agg_init_args; non-builtins might modify them
        return self.fn.agg_class(**copy.deepcopy(self.agg_init_args))

    @property
    def bound_args(self) -> dict[str, Expr]:
        """
        Reconstructs bound arguments from the components of this FunctionCall.
        """
        bound_args: dict[str, Expr] = {}
        for name, idx in self.bound_idxs.items():
            if isinstance(idx, int):
                bound_args[name] = self.components[idx]
            elif isinstance(idx, Sequence):
                bound_args[name] = Expr.from_object([self.components[i] for i in idx])
            elif isinstance(idx, dict):
                bound_args[name] = Expr.from_object({k: self.components[i] for k, i in idx.items()})
            else:
                raise AssertionError(f'{name}: {idx} (of type `{type(idx)}`)')
        return bound_args

    def substitute(self, spec: ExprDict[Expr]) -> Expr:
        """
        Substitution of FunctionCall arguments could cause the return value to become more specific, in the case
        where a variable is replaced with a specific value.
        """
        res = super().substitute(spec)
        if isinstance(res, FunctionCall) and res.is_valid:
            # If this FunctionCall is valid, re-evaluate the call_return_type of the substituted expression. If the
            # FunctionCall is not valid, it isn't safe to do this. (Really we should be asserting that it *is* valid,
            # but we still need to be able to do substitutions on invalid FunctionCalls, because loading an
            # EmbeddingIndex from the db involves reconstructing the requisite (substituted) FunctionCalls. We could
            # fix this by separately persisting the FunctionCall instances held by EmbeddingIndex to the db. That's
            # probably a good idea, but it's also probably not urgent, since it only affects Functions that have a
            # conditional_return_type implemented.)
            res.return_type = res.fn.call_return_type(res.bound_args)
            res.col_type = res.return_type
        return res

    @property
    def args(self) -> list[Expr]:
        return [self.components[idx] for idx in self.arg_idxs]

    @property
    def kwargs(self) -> dict[str, Expr]:
        return {name: self.components[idx] for name, idx in self.kwarg_idxs.items()}

    @property
    def fn_expr(self) -> Expr | None:
        if self.fn_expr_idx != sys.maxsize:
            return self.components[self.fn_expr_idx]
        return None

    @property
    def is_deterministic(self) -> bool:
        return self.fn.is_deterministic and super().is_deterministic

    def update(self, data_row: DataRow) -> None:
        """
        Update agg state
        """
        assert self.is_agg_fn_call
        args_for_row = self.make_args(data_row)
        if args_for_row is None:
            # One or more of the required arguments for this aggregator func is None, skip this row
            return
        args, kwargs = args_for_row
        self.aggregator.update(*args, **kwargs)

    def make_args(self, data_row: DataRow) -> tuple[list[Any], dict[str, Any]] | None:
        """Return args and kwargs, constructed for data_row; returns None if any non-nullable arg is None."""
        args: list[Any] = []
        parameters_by_pos = self.fn.signature.parameters_by_pos
        for idx in self.arg_idxs:
            val = self._arg_val(data_row, idx)
            # a value past the declared parameters goes to *args, which accepts None
            if (
                val is None
                and idx < len(parameters_by_pos)
                and parameters_by_pos[idx].kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and not parameters_by_pos[idx].col_type.nullable
            ):
                return None
            args.append(val)

        kwargs: dict[str, Any] = {}
        parameters = self.fn.signature.parameters
        # Aggregator init parameters are passed to the constructor (via agg_init_args), not to update().
        init_param_names = self.fn.init_param_names[0] if isinstance(self.fn, func.AggregateFunction) else ()
        for param_name, idx in self.kwarg_idxs.items():
            if param_name in init_param_names:
                continue
            val = self._arg_val(data_row, idx)
            # a keyword argument without a declared parameter goes to **kwargs, which accepts None
            if (
                val is None
                and param_name in parameters
                and parameters[param_name].kind
                in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and not parameters[param_name].col_type.nullable
            ):
                return None
            kwargs[param_name] = val

        return args, kwargs

    def _arg_val(self, data_row: DataRow, component_idx: int) -> Any:
        component = self.components[component_idx]
        if isinstance(component, Literal) and component.has_mutable_val and not self.fn.is_builtin:
            # a non-builtin function might modify its argument, and all rows and calls share a Literal's val
            return component.defensive_copy()
        # the data row loads the image at an image Literal's file path
        return data_row[component.slot_idx]

    def get_param_values(self, param_names: Sequence[str], data_rows: list[DataRow]) -> list[dict[str, Any]]:
        """
        Returns a list of dicts mapping each param name to its value when this FunctionCall is evaluated against
        data_rows
        """
        assert self.is_valid
        assert all(name in self.fn.signature.parameters for name in param_names), f'{param_names}, {self.fn.signature}'
        result: list[dict[str, Any]] = []
        for row in data_rows:
            d: dict[str, Any] = {}
            for param_name in param_names:
                val = self.bound_idxs.get(param_name)
                if isinstance(val, int):
                    d[param_name] = row[self.components[val].slot_idx]
                elif isinstance(val, list):
                    # var_positional
                    d[param_name] = [row[self.components[idx].slot_idx] for idx in val]
                elif isinstance(val, dict):
                    # var_keyword
                    d[param_name] = {k: row[self.components[idx].slot_idx] for k, idx in val.items()}
                else:
                    assert val is None
                    default = self.fn.signature.parameters[param_name].default
                    assert default is not None
                    d[param_name] = default.val
            result.append(d)
        return result

    def eval(self, data_row: DataRow, row_builder: RowBuilder) -> None:
        assert self.is_valid

        if isinstance(self.fn, func.ExprTemplateFunction):
            # we need to evaluate the template
            # TODO: can we get rid of this extra copy?
            fn_expr = self.components[self.fn_expr_idx]
            data_row[self.slot_idx] = data_row[fn_expr.slot_idx]
            return
        elif self.is_std_agg_fn_call:
            if self.aggregator is None:
                pass
            data_row[self.slot_idx] = self.aggregator.value()
            return

        args_kwargs = self.make_args(data_row)
        if args_kwargs is None:
            # we can't evaluate this function
            data_row[self.slot_idx] = None
            return
        args, kwargs = args_kwargs

        if self.is_window_fn_call:
            assert isinstance(self.fn, func.AggregateFunction)
            if self.has_group_by():
                if self.current_partition_vals is None:
                    self.current_partition_vals = [None] * len(self.group_by)
                partition_vals = [data_row[e.slot_idx] for e in self.group_by]
                if partition_vals != self.current_partition_vals:
                    # new partition
                    self.aggregator = self._create_aggregator()
                    self.current_partition_vals = partition_vals
            elif self.aggregator is None:
                self.aggregator = self._create_aggregator()
            self.aggregator.update(*args, **kwargs)
            data_row[self.slot_idx] = self.aggregator.value()
        else:
            data_row[self.slot_idx] = self.fn.exec(args, kwargs)

    def _as_dict(self) -> dict:
        return {
            'fn': self.fn.as_dict(),
            'return_type': self.return_type.as_dict() if self.return_type is not None else None,
            'arg_idxs': self.arg_idxs,
            'kwarg_idxs': self.kwarg_idxs,
            'group_by_start_idx': self.group_by_start_idx,
            'group_by_stop_idx': self.group_by_stop_idx,
            'order_by_start_idx': self.order_by_start_idx,
            'is_method_call': self.is_method_call,
            **super()._as_dict(),
        }

    @classmethod
    def _from_dict(cls, d: dict, components: list[Expr], tbl_versions: Any = None) -> FunctionCall:
        fn = func.Function.from_dict(d['fn'])
        return_type = ts.ColumnType.from_dict(d['return_type']) if d.get('return_type') is not None else None
        arg_idxs: list[int] = d['arg_idxs']
        # postgres may reorder the keys of a dict if stored in JSONB, so we normalize the dictionary order here;
        # they are sorted by index order (the dictionary's integer values)
        kwarg_idxs: dict[str, int] = dict(sorted(d['kwarg_idxs'].items(), key=lambda item: item[1]))
        group_by_start_idx: int = d['group_by_start_idx']
        group_by_stop_idx: int = d['group_by_stop_idx']
        order_by_start_idx: int = d['order_by_start_idx']
        is_method_call: bool = d['is_method_call']

        args = [components[idx] for idx in arg_idxs]
        kwargs = {name: components[idx] for name, idx in kwarg_idxs.items()}
        group_by_exprs = components[group_by_start_idx:group_by_stop_idx]
        order_by_exprs = components[order_by_start_idx:]

        validation_error: ValidationError | None

        if isinstance(fn, func.InvalidFunction):
            validation_error = FunctionValidationError(fn.self_path, fn.error_msg)
            return cls(fn, args, kwargs, return_type, is_method_call=is_method_call, validation_error=validation_error)

        # Now re-bind args and kwargs using the version of `fn` that is currently represented in code. This ensures
        # that we get a valid binding even if the signatures of `fn` have changed since the FunctionCall was
        # serialized.

        resolved_fn: func.Function = fn
        validation_error: ValidationError | None = None

        try:
            # Bind args and kwargs to the function signature in the current codebase.
            resolved_fn, bound_args = fn._bind_to_matching_signature(args, kwargs)
        except (TypeError, excs.Error):
            args_str = [f'pxt.{arg.col_type}' for arg in args]
            args_str.extend(f'{name}: pxt.{arg.col_type}' for name, arg in kwargs.items())
            expr_signature = f'({", ".join(args_str)}) -> pxt.{return_type}'
            code_signature = f'{len(fn.signatures)} signatures' if fn.is_polymorphic else str(fn.signature)
            validation_error = SignatureValidationError(
                'signature', fn.self_path, fn.is_polymorphic, expr_signature, code_signature
            )
        else:
            # Evaluate the call_return_type as defined in the current codebase.
            call_return_type: ts.ColumnType | None = None

            if isinstance(resolved_fn, func.ExprTemplateFunction) and not resolved_fn.template.expr.is_valid:
                # The FunctionCall is based on an ExprTemplateFunction, but the template expression is not valid
                # (because it in turn contains an invalid FunctionCall). In this case, inherit the validation error
                # from the template expression.
                validation_error = resolved_fn.template.expr.validation_error
            else:
                try:
                    call_return_type = resolved_fn.call_return_type(bound_args)
                except (ImportError, excs.RequestError) as exc:
                    # a RequestError with missing_package set is from Env.require_package()
                    if isinstance(exc, excs.RequestError) and exc.missing_package is None:
                        raise
                    validation_error = ImportValidationError(fn.self_path, str(exc))

            assert (call_return_type is None) != (validation_error is None)

            if call_return_type is None and return_type is None:
                # Schema versions prior to 25 did not store the return_type in metadata, and there is no obvious
                # way to infer it during DB migration, so we might encounter a stored return_type of None. If the
                # resolution of call_return_type also fails, then we're out of luck; we have no choice but to
                # fail-fast.
                raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, validation_error.catalog_error_msg())

            if call_return_type is not None:
                # call_return_type resolution succeeded.
                if return_type is None:
                    # Schema versions prior to 25 did not store the return_type in metadata (as mentioned above), so
                    # fall back on the call_return_type.
                    return_type = call_return_type
                elif not return_type.is_supertype_of(call_return_type, ignore_nullable=True):
                    # There is a return_type stored in metadata (schema version >= 25),
                    # and the stored return_type of the UDF call doesn't match the column type of the FunctionCall.
                    validation_error = SignatureValidationError(
                        'return type', fn.self_path, fn.is_polymorphic, str(return_type), str(call_return_type)
                    )

        assert return_type is not None  # Guaranteed by the above logic.

        fn_call = cls(
            resolved_fn,
            args,
            kwargs,
            return_type,
            group_by_clause=group_by_exprs,
            order_by_clause=order_by_exprs,
            is_method_call=is_method_call,
            validation_error=validation_error,
        )

        return fn_call
