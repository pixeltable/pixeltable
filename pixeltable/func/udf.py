from __future__ import annotations

import inspect
import sys
from typing import TYPE_CHECKING, Any, Callable, Sequence, overload

from pixeltable import catalog, exceptions as excs, type_system as ts
from pixeltable.utils.system import is_interactive_env

from .callable_function import CallableFunction
from .expr_template_function import ExprTemplate, ExprTemplateFunction
from .function_registry import FunctionRegistry
from .signature import Parameter, Signature
from .symbols import validate_symbol_path

if TYPE_CHECKING:
    from pixeltable import exprs


# Decorator invoked without parentheses: @pxt.udf
@overload
def udf(decorated_fn: Callable) -> CallableFunction: ...


# Decorator schema invoked with parentheses: @pxt.udf(**kwargs)
@overload
def udf(
    *,
    batch_size: int | None = None,
    substitute_fn: Callable | None = None,
    is_method: bool = False,
    is_property: bool = False,
    is_deterministic: bool = True,
    resource_pool: str | None = None,
    run_in_thread: bool = False,
    type_substitutions: Sequence[dict] | None = None,
    display_name: str | None = None,
    _force_stored: bool = False,
) -> Callable[[Callable], CallableFunction]: ...


# pxt.udf() called explicitly on a Table:
@overload
def udf(
    table: catalog.Table, /, *, return_value: Any = None, description: str | None = None
) -> ExprTemplateFunction: ...


def udf(*args, **kwargs):  # type: ignore[no-untyped-def]
    """A decorator to create a Function from a function definition.

    With `run_in_thread=True`, a synchronous UDF runs on a shared thread pool, so that CPU-bound work in libraries
    that release the GIL (such as Pillow or NumPy), or work that waits for a subprocess, runs on several cores at
    once. `run_in_thread` cannot be combined with `batch_size` or `resource_pool`. Such a UDF must not modify
    its arguments, because other expressions may share them. It must also not read or write tables. The UDF runs in
    a transaction of its own, and it waits forever for a table that the calling operation has locked (for example,
    in `add_computed_column()`).

    Examples:
        >>> @pxt.udf
        ... def my_function(x: int) -> int:
        ...     return x + 1

        Run a CPU-bound UDF on the thread pool:

        >>> @pxt.udf(run_in_thread=True)
        ... def blur(img: PIL.Image.Image) -> PIL.Image.Image:
        ...     return img.filter(PIL.ImageFilter.BLUR)
    """
    if len(args) == 1 and len(kwargs) == 0 and callable(args[0]):
        # Decorator invoked without parentheses: @pxt.udf
        # Simply call make_function with defaults.
        return make_function(decorated_fn=args[0], from_decorator=True)

    elif len(args) == 1 and isinstance(args[0], catalog.Table):
        # pxt.udf() called explicitly on a Table
        return_value = kwargs.pop('return_value', None)
        description = kwargs.pop('description', None)
        if len(kwargs) > 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'Invalid udf kwargs: {", ".join(kwargs.keys())}. `pxt.udf()` on a table takes `return_value` and '
                '`description`.',
            )
        return from_table(args[0], return_value, description)

    else:
        # Decorator schema invoked with parentheses: @pxt.udf(**kwargs)
        # Create a decorator for the specified schema.
        batch_size = kwargs.pop('batch_size', None)
        substitute_fn = kwargs.pop('substitute_fn', None)
        is_method = kwargs.pop('is_method', None)
        is_property = kwargs.pop('is_property', None)
        is_deterministic = kwargs.pop('is_deterministic', True)
        resource_pool = kwargs.pop('resource_pool', None)
        run_in_thread = kwargs.pop('run_in_thread', False)
        type_substitutions = kwargs.pop('type_substitutions', None)
        display_name = kwargs.pop('display_name', None)
        force_stored = kwargs.pop('_force_stored', False)
        if len(kwargs) > 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'Invalid @udf decorator kwargs: {", ".join(kwargs.keys())}. The keyword arguments of `@pxt.udf` are '
                '`batch_size`, `substitute_fn`, `is_method`, `is_property`, `is_deterministic`, `resource_pool`, '
                '`run_in_thread`, `type_substitutions` and `display_name`.',
            )
        if len(args) > 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                'Unexpected @udf decorator arguments. `@pxt.udf` takes keyword arguments only, as in '
                '`@pxt.udf(batch_size=16)`.',
            )

        def decorator(decorated_fn: Callable) -> CallableFunction:
            return make_function(
                decorated_fn,
                batch_size=batch_size,
                substitute_fn=substitute_fn,
                is_method=is_method,
                is_property=is_property,
                is_deterministic=is_deterministic,
                resource_pool=resource_pool,
                run_in_thread=run_in_thread,
                type_substitutions=type_substitutions,
                display_name=display_name,
                force_stored=force_stored,
                from_decorator=True,
            )

        return decorator


def make_function(
    decorated_fn: Callable,
    return_type: ts.ColumnType | None = None,
    param_types: list[ts.ColumnType] | None = None,
    batch_size: int | None = None,
    substitute_fn: Callable | None = None,
    is_method: bool = False,
    is_property: bool = False,
    is_deterministic: bool = True,
    resource_pool: str | None = None,
    run_in_thread: bool = False,
    type_substitutions: Sequence[dict] | None = None,
    function_name: str | None = None,
    display_name: str | None = None,
    force_stored: bool = False,
    from_decorator: bool = False,
) -> CallableFunction:
    """
    Constructs a `CallableFunction` from the specified parameters.
    If `substitute_fn` is specified, then `decorated_fn`
    will be used only for its signature, with execution delegated to
    `substitute_fn`.
    """
    defined_in_script = False
    function_path: str | None
    # Obtain function_path from decorated_fn when appropriate
    if force_stored:
        # force storing the function in the db
        function_path = None
    elif decorated_fn.__module__ != '__main__' and decorated_fn.__name__.isidentifier():
        function_path = f'{decorated_fn.__module__}.{decorated_fn.__qualname__}'

    elif from_decorator and is_interactive_env() and decorated_fn.__name__.isidentifier():
        # Give a udf inlined in a notebook cell a __main__.<name> path to enable computed columns with inlined udfs;
        # resolves only within the session and degrades to InvalidFunction elsewhere
        # TODO: remove and rework the offending notebooks
        function_path = f'{decorated_fn.__module__}.{decorated_fn.__qualname__}'

    else:
        # Check that we came here through a decorator, and that we're not in an interactive environment
        # or notebook. The `from_decorator` check is necessary because of the apply() function.
        # TODO: When apply() goes away, remove the `from_decorator` check.
        if from_decorator and not hasattr(sys, 'ps1'):
            defined_in_script = True
        function_path = None

    # Derive function_name, if not specified explicitly
    if function_name is None:
        function_name = decorated_fn.__name__

    # Display name to use for error messages
    errmsg_name = function_name if function_path is None else function_path

    if defined_in_script:
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'Defining the UDF {errmsg_name!r} directly in the global namespace of a Python script\n'
            f'is not allowed. To fix this error, move the UDF {errmsg_name!r} into a named module\n'
            '(a .py file other than your script), then import that module into your script.',
        )

    signatures: list[Signature]
    if type_substitutions is None:
        sig = Signature.create(decorated_fn, param_types, return_type)

        # batched functions must have a batched return type
        # TODO: remove 'Python' from the error messages when we have full inference with Annotated types
        if batch_size is not None and not sig.is_batched:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): batch_size is specified; Python return type must be a `Batch`',
            )
        if batch_size is not None and len(sig.batched_parameters) == 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): batch_size is specified; at least one Python parameter must be `Batch`',
            )
        if batch_size is None and len(sig.batched_parameters) > 0:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): batched parameters in udf, but no `batch_size` given',
            )

        if is_method and is_property:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'Cannot specify both `is_method` and `is_property` (in function `{function_name}`)',
            )
        if is_property and len(sig.parameters) != 1:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                '`is_property=True` expects a UDF with exactly 1 parameter, but '
                f'`{function_name}` has {len(sig.parameters)}',
            )
        if (is_method or is_property) and function_path is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                'Stored functions cannot be declared using `is_method` or `is_property`',
            )

        signatures = [sig]
    else:
        if function_path is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): type substitutions can only be used with module UDFs (not locally defined UDFs)',
            )
        if batch_size is not None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): type substitutions cannot be used with batched functions',
            )
        if is_method is not None or is_property is not None:
            # TODO: Support this for `is_method`?
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): type substitutions cannot be used with `is_method` or `is_property`',
            )
        signatures = [
            Signature.create(decorated_fn, param_types, return_type, type_substitutions=subst)
            for subst in type_substitutions
        ]

    if substitute_fn is None:
        py_fn = decorated_fn
    else:
        if function_path is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): @udf decorator with a `substitute_fn` can only be used in a module',
            )
        py_fn = substitute_fn

    if run_in_thread:
        if batch_size is not None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{errmsg_name}(): run_in_thread cannot be combined with batch_size',
            )
        if inspect.iscoroutinefunction(py_fn):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION, f'{errmsg_name}(): run_in_thread requires a synchronous function'
            )

    result = CallableFunction(
        signatures=signatures,
        py_fns=[py_fn] * len(signatures),  # All signatures share the same Python function
        self_path=function_path,
        self_name=function_name,
        display_name=display_name,
        batch_size=batch_size,
        is_method=is_method,
        is_property=is_property,
        is_deterministic=is_deterministic,
        run_in_thread=run_in_thread,
    )
    if resource_pool is not None:
        result.resource_pool(lambda: resource_pool)

    # If this function is part of a module, register it
    if function_path is not None:
        # do the validation at the very end, so it's easier to write tests for other failure scenarios
        validate_symbol_path(function_path)
        # a __main__ path (a udf inlined in a notebook cell) is not importable across sessions and would collide
        # in the registry if the cell is re-run, so it carries a path for serialization but is not registered
        # TODO: remove this when removing support for inlined udfs in notebooks
        if decorated_fn.__module__ != '__main__':
            FunctionRegistry.get().register_function(function_path, result, decorated_fn.__module__)

    return result


@overload
def expr_udf(py_fn: Callable) -> ExprTemplateFunction: ...


@overload
def expr_udf(
    *, param_types: list[ts.ColumnType] | None = None, is_method: bool = False, is_property: bool = False
) -> Callable[[Callable], ExprTemplateFunction]: ...


def expr_udf(*args: Any, **kwargs: Any) -> Any:
    def make_expr_template(
        py_fn: Callable, param_types: list[ts.ColumnType] | None, is_method: bool, is_property: bool
    ) -> ExprTemplateFunction:
        from pixeltable import exprs

        if py_fn.__module__ != '__main__' and py_fn.__name__.isidentifier():
            # this is a named function in a module
            function_path = f'{py_fn.__module__}.{py_fn.__qualname__}'
        else:
            function_path = None

        function_name = py_fn.__name__
        if is_method and is_property:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'Cannot specify both `is_method` and `is_property` (in function `{function_name}`)',
            )
        if (is_method or is_property) and function_path is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'`{function_name}`: expr_udfs declared with `is_method` or `is_property` must live in a module',
            )

        # TODO: verify that the inferred return type matches that of the template
        # TODO: verify that the signature doesn't contain batched parameters

        # construct Signature from the function signature
        sig = Signature.create(py_fn=py_fn, param_types=param_types, return_type=ts.InvalidType())

        var_exprs = [exprs.Variable(param.name, param.col_type) for param in sig.parameters.values()]
        # call the function with the parameter expressions to construct an Expr with parameters
        expr = py_fn(*var_exprs)
        assert isinstance(expr, exprs.Expr)
        sig.return_type = expr.col_type
        if function_path is not None:
            validate_symbol_path(function_path)
        result = ExprTemplateFunction(
            [ExprTemplate(expr, sig)],
            self_path=function_path,
            name=function_name,
            is_method=is_method,
            is_property=is_property,
        )
        # method/property dispatch requires registration in the type-method registry
        if (is_method or is_property) and function_path is not None:
            FunctionRegistry.get().register_function(function_path, result, py_fn.__module__)
        return result

    if len(args) == 1:
        assert len(kwargs) == 0 and callable(args[0])
        return make_expr_template(args[0], None, False, False)
    else:
        assert len(args) == 0
        unknown = set(kwargs) - {'param_types', 'is_method', 'is_property'}
        if unknown:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'Invalid @expr_udf decorator kwargs: {", ".join(sorted(unknown))}. The keyword arguments of '
                '`@pxt.expr_udf` are `param_types`, `is_method` and `is_property`.',
            )
        param_types = kwargs.get('param_types')
        is_method = kwargs.get('is_method', False)
        is_property = kwargs.get('is_property', False)
        return lambda py_fn: make_expr_template(py_fn, param_types, is_method, is_property)


def from_table(tbl: catalog.Table, return_value: 'exprs.Expr' | None, description: str | None) -> ExprTemplateFunction:
    """
    Constructs an `ExprTemplateFunction` from a `Table`.

    The constructed function will have one parameter for each data column in the table, which is optional (with
    default None) if and only if its column type is nullable. The output of the function is a dict of the form
    {
        'data_col_1': Variable('data_col_1', col_type_1),
        'data_col_2': Variable('data_col_2', col_type_2),
        ...,
        'computed_col_1': computed_expr_1,
        'computed_col_2': computed_expr_2,
        ...
    }
    where the computed expressions correspond to fully substituted expressions for the computed columns of the
    table. In the substitution, ColumnRefs of data columns are replaced by Variable expressions, and ColumnRefs of
    computed columns are replaced by the (previously constructed) expressions for those columns.

    If an optional `return_value` is specified, then it is used as the return value of the function in place of
    the default dict. The same substitutions will be applied to the `return_value` expression.
    """
    from pixeltable import exprs

    ancestors = [tbl, *tbl._get_base_tables()]
    ancestors.reverse()  # We must traverse the ancestors in order from base to derived

    subst: exprs.ExprDict[exprs.Expr] = exprs.ExprDict()
    result_dict: dict[str, exprs.Expr] = {}
    params: list[Parameter] = []

    for t in ancestors:
        for name, col in t._tbl_version.get().cols_by_name.items():
            assert name not in result_dict, f'Column name is not unique: {name}'
            if col.is_computed:
                # Computed column. Apply any existing substitutions and add the new expression to the subst dict.
                new_expr = col.value_expr.substitute(subst)
                subst[t[name]] = new_expr  # Substitute new_expr for ColumnRefs to this column
                result_dict[name] = new_expr
            else:
                # Data column. Include it as a parameter and add a variable expression as the subst dict.
                var = exprs.Variable(name, col.col_type)
                subst[t[name]] = var  # Substitute var for ColumnRefs to this column
                result_dict[name] = var
                # Since this is a data column, it becomes a UDF parameter.
                # If the column is nullable, then the parameter will have a default value of None.
                default_value = exprs.Literal(None) if col.col_type.nullable else None
                param = Parameter(name, col.col_type, inspect._ParameterKind.POSITIONAL_OR_KEYWORD, default_value)
                params.append(param)

    if return_value is None:
        return_value = exprs.InlineDict(result_dict)
    else:
        return_value = exprs.Expr.from_object(return_value)
        return_value = return_value.substitute(subst)

    if description is None:
        # Default description is the table comment
        description = tbl._get_comment()
        if description is None or len(description) == 0:
            description = f"UDF for table '{tbl._name()}'"

    # TODO: Use column comments as parameter descriptions, when we have them
    argstring = '\n'.join(f'    {param.name}: of type `{param.col_type}`' for param in params)
    docstring = f'{description}\n\nArgs:\n{argstring}'

    template = ExprTemplate(return_value, Signature(return_value.col_type, params))
    fn = ExprTemplateFunction([template], name=tbl._name())
    fn.__doc__ = docstring
    return fn
