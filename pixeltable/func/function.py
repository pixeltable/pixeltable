from __future__ import annotations

import importlib
import inspect
import itertools
import typing
from abc import ABC, abstractmethod
from copy import copy
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Self, Sequence, cast

import sqlalchemy as sql

from pixeltable import exceptions as excs, type_system as ts
from pixeltable.config import Config
from pixeltable.types import FunctionKind, FunctionMetadata
from pixeltable.utils.misc import closest_name

from .signature import PathArgHint, Signature
from .symbols import import_error_msg, resolve_symbol

if TYPE_CHECKING:
    from pixeltable import exprs

    from .expr_template_function import ExprTemplate, ExprTemplateFunction


class Function(ABC):
    """Base class for Pixeltable's function interface.

    A function in Pixeltable is an object that has a signature and implements __call__().
    This base class provides a default serialization mechanism for Function instances provided by Python modules,
    via the member self_path.
    """

    kind: ClassVar[FunctionKind] = 'udf'
    signatures: list[Signature]
    self_path: str | None
    is_method: bool
    is_property: bool
    is_deterministic: bool
    _conditional_return_type: Callable[..., ts.ColumnType] | None

    # We cache the overload resolutions in self._resolutions. This ensures that each resolution is represented
    # globally by a single Python object. We do this dynamically rather than pre-constructing them in order to
    # avoid circular complexity in the `Function` initialization logic.
    __resolved_fns: list[Self]

    # Translates a call to this function with the given arguments to its SQLAlchemy equivalent.
    # Overridden for specific Function instances via the to_sql() decorator. The override must accept the same
    # parameter names as the original function. Each parameter is going to be of type sql.ColumnElement.
    _to_sql: Callable[..., sql.ColumnElement | None]

    # Returns the resource pool to use for calling this function with the given arguments.
    # Overridden for specific Function instances via the resource_pool() decorator. The override must accept a subset
    # of the parameters of the original function, with the same type.
    _resource_pool: Callable[..., str | None]

    # Returns estimated resources needed for a specific request as a dict (key: resource name, value: estimated cost).
    # Overridden for specific Function instances via the resource_estimator() decorator. The override must accept a
    # subset of the parameters of the original function.
    _resource_estimator: Callable[..., dict[str, int]]

    def __init__(
        self,
        signatures: list[Signature],
        self_path: str | None = None,
        is_method: bool = False,
        is_property: bool = False,
        is_deterministic: bool = True,
    ):
        # Check that stored functions cannot be declared using `is_method` or `is_property`:
        assert not ((is_method or is_property) and self_path is None)
        assert isinstance(signatures, list)
        self.signatures = signatures
        self.self_path = self_path  # fully-qualified path to self
        self.is_method = is_method
        self.is_property = is_property
        self.is_deterministic = is_deterministic
        self._conditional_return_type = None
        self.__resolved_fns = []
        self._to_sql = self.__default_to_sql
        self._resource_pool = self.__default_resource_pool
        self._resource_estimator = self.__default_resource_estimator

    @property
    def is_valid(self) -> bool:
        return len(self.signatures) > 0

    @property
    def name(self) -> str:
        assert self.self_path is not None
        return self.self_path.split('.')[-1]

    @property
    def display_name(self) -> str:
        if self.self_path is None:
            return '<anonymous>'
        ptf_prefix = 'pixeltable.functions.'
        if self.self_path.startswith(ptf_prefix):
            return self.self_path[len(ptf_prefix) :]
        return self.self_path

    @property
    def is_polymorphic(self) -> bool:
        return len(self.signatures) > 1

    @property
    def is_builtin(self) -> bool:
        return self.self_path is not None and self.self_path.startswith('pixeltable.')

    @property
    def is_storable(self) -> bool:
        """True if the serialized form of this function (as_dict()) can be stored in the db."""
        return True

    @property
    def signature(self) -> Signature:
        assert not self.is_polymorphic
        return self.signatures[0]

    @property
    def arity(self) -> int:
        assert not self.is_polymorphic
        return len(self.signature.parameters)

    @property
    @abstractmethod
    def is_async(self) -> bool: ...

    def comment(self) -> str | None:
        return None

    def help_str(self) -> str:
        docstring = self.comment()
        display = self.display_name + str(self.signatures[0])
        if docstring is None:
            return display
        return f'{display}\n\n{docstring}'

    def info(self, path: str) -> FunctionMetadata:
        """Describe this function, with path as its import path."""
        returns = self.signatures[0].return_str(pretty_print_json=True)
        if self._conditional_return_type is not None:
            returns += ' (depends on the arguments)'
        return function_metadata(
            path, self.name, self.kind, f'{self._call_str(path)} -> {returns}', self.signatures, self.comment()
        )

    def _call_str(self, path: str) -> str:
        """Format a call with the first signature, without its return type."""
        sig = self.signatures[0]
        if self.is_method or self.is_property:
            receiver_type = sig.parameters_by_pos[0].col_type
            assert receiver_type is not None
            # as Python's docs write str.upper()
            receiver = f'pxt.{receiver_type.type_name()}'
            if self.is_property:
                return f'{receiver}.{self.name}'
            return f'{receiver}.{self.name}({sig.params_str(with_defaults=True, as_method=True)})'
        return f'{path}({sig.params_str(with_defaults=True)})'

    @property
    def _resolved_fns(self) -> list[Self]:
        """
        Return the list of overload resolutions for this `Function`, constructing it first if necessary.
        Each resolution is a new `Function` instance that retains just the single signature at index `signature_idx`,
        and is otherwise identical to this `Function`.
        """
        if len(self.__resolved_fns) == 0:
            # The list of overload resolutions hasn't been constructed yet; do so now.
            if len(self.signatures) == 1:
                # Only one signature: no need to construct separate resolutions
                self.__resolved_fns.append(self)
            else:
                # Multiple signatures: construct a resolution for each signature
                for idx in range(len(self.signatures)):
                    resolution = cast(Self, copy(self))
                    resolution.signatures = [self.signatures[idx]]
                    resolution.__resolved_fns = [resolution]  # Resolves to itself
                    resolution._update_as_overload_resolution(idx)
                    self.__resolved_fns.append(resolution)

        return self.__resolved_fns

    @property
    def _has_resolved_fns(self) -> bool:
        """
        Returns true if the resolved_fns for this `Function` have been constructed (i.e., if self._resolved_fns
        has been accessed).
        """
        return len(self.__resolved_fns) > 0

    def _update_as_overload_resolution(self, signature_idx: int) -> None:
        """
        Subclasses must implement this in order to do any additional work when creating a resolution, beyond
        simply updating `self.signatures`.
        """
        raise NotImplementedError()

    def __call__(self, *args: Any, **kwargs: Any) -> 'exprs.FunctionCall':
        from pixeltable import exprs

        arg_exprs, kwarg_exprs = self._create_call_args(args, kwargs)
        resolved_fn, bound_args = self._bind_to_matching_signature(arg_exprs, kwarg_exprs)
        return_type = resolved_fn.call_return_type(bound_args)

        return exprs.FunctionCall(resolved_fn, arg_exprs, kwarg_exprs, return_type)

    def _create_call_args(
        self, args: Sequence[Any], kwargs: dict[str, Any]
    ) -> tuple[list[exprs.Expr], dict[str, exprs.Expr]]:
        from pixeltable import exprs

        arg_exprs: list[exprs.Expr] = []
        for i, arg in enumerate(args):
            expr = exprs.Expr.from_object(arg)
            if expr is None:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_EXPRESSION,
                    f'Argument {i + 1} in call to {self.self_path!r} is not a valid Pixeltable expression: '
                    f'{ts.unsupported_value_hint(arg)}',
                )
            arg_exprs.append(expr)
        kwarg_exprs: dict[str, exprs.Expr] = {}
        for param_name, arg in kwargs.items():
            expr = exprs.Expr.from_object(arg)
            if expr is None:
                raise excs.RequestError(
                    excs.ErrorCode.INVALID_EXPRESSION,
                    f'Argument {param_name!r} in call to {self.self_path!r} is not a valid Pixeltable expression: '
                    f'{ts.unsupported_value_hint(arg)}',
                )
            kwarg_exprs[param_name] = expr
        return arg_exprs, kwarg_exprs

    def _bind_to_matching_signature(self, args: Sequence[Any], kwargs: dict[str, Any]) -> tuple[Self, dict[str, Any]]:
        result: int = -1
        bound_args: dict[str, Any] | None = None
        assert len(self.signatures) > 0
        if len(self.signatures) == 1:
            # Only one signature: call _bind_to_signature() and surface any errors directly
            result = 0
            try:
                bound_args = self._bind_to_signature(0, args, kwargs)
            except TypeError as e:
                raise self._bind_error(args, kwargs, e) from e
        else:
            # Multiple signatures: try each signature in declaration order and trap any errors.
            bind_errors: list[str] = []
            for i in range(len(self.signatures)):
                try:
                    bound_args = self._bind_to_signature(i, args, kwargs)
                except TypeError as e:
                    bind_errors.append(str(e))
                    continue
                except excs.Error:
                    continue
                result = i
                break
            if result == -1:
                msg = f'Function {self.name!r} has no matching signature for arguments ({_arg_types_str(args, kwargs)})'
                if len(bind_errors) == len(self.signatures) and len(set(bind_errors)) == 1:
                    msg += f': {bind_errors[0]}'
                else:
                    msg += f'; expected one of:\n{self._signatures_str()}'
                raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, msg)
        assert result >= 0
        assert bound_args is not None
        return self._resolved_fns[result], bound_args

    def _signatures_str(self) -> str:
        return '\n'.join(f'  ({sig.params_str()})' for sig in self.signatures)

    def _bind_error(self, args: Sequence[Any], kwargs: dict[str, Any], cause: TypeError) -> excs.RequestError:
        """Return the error for cause, the TypeError from binding args and kwargs to the only signature."""
        params = self.signature.parameters
        msg = (
            f'{self.display_name}(): {cause}; expected ({self.signature.params_str()}), '
            f'got ({_arg_types_str(args, kwargs)})'
        )
        if self.is_method and self.name == 'count' and len(args) == 1 and len(kwargs) == 0:
            # t.col.count() calls the String or Json method count(), not the aggregate
            return excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'{msg}. To count values, use the aggregate `pxtf.count(t.col)`; to count rows, call `count()` on '
                'the table or query.',
                guide='queries',
            )

        unknown_kwargs = [name for name in kwargs if name not in params]
        keyword_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        unset_params = [
            p.name for p in list(params.values())[len(args) :] if p.kind in keyword_kinds and p.name not in kwargs
        ]
        misspelled: str | None = None
        suggestion: str | None = None
        for name in unknown_kwargs:
            suggestion = closest_name(name, unset_params)
            if suggestion is not None:
                misspelled = name
                break

        if len(unknown_kwargs) > 0 and 'model_kwargs' in params:
            if misspelled is not None:
                hint = (
                    f'Did you mean `{suggestion}` instead of `{misspelled}`? If `{misspelled}` is a model parameter, '
                    f"pass it in `model_kwargs`, as in `model_kwargs={{'{misspelled}': ...}}`."
                )
            else:
                name = unknown_kwargs[0]
                hint = f"Pass `{name}` in `model_kwargs`, as in `model_kwargs={{'{name}': ...}}`."
            return excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, f'{msg}. {hint}', guide='providers')

        positional_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        num_positional = sum(1 for p in params.values() if p.kind in positional_kinds)
        missing_kw_only = [
            p.name for p in params.values() if p.kind == inspect.Parameter.KEYWORD_ONLY and p.name not in kwargs
        ]
        if len(args) > num_positional and len(missing_kw_only) > 0:
            return excs.RequestError(
                excs.ErrorCode.INVALID_ARGUMENT,
                f'{msg}. The parameters after `*` are keyword-only; pass them by name, as in '
                f'`{missing_kw_only[0]}=...`.',
            )
        if misspelled is not None:
            msg += f'. Did you mean `{suggestion}` instead of `{misspelled}`?'
        return excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, msg)

    def _bind_to_signature(self, signature_idx: int, args: Sequence[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        from pixeltable import exprs

        signature = self.signatures[signature_idx]
        bound_args = signature.py_signature.bind(*args, **kwargs).arguments
        normalized_args = {k: exprs.Expr.from_object(v) for k, v in bound_args.items()}
        self._resolved_fns[signature_idx].validate_call(normalized_args)
        return normalized_args

    def validate_call(self, bound_args: dict[str, 'exprs.Expr' | None]) -> None:
        """Override this to do custom validation of the arguments"""
        assert not self.is_polymorphic
        self.signature.validate_args(
            bound_args,
            context=f'in function {self.name!r}',
            path_arg_hint=PathArgHint(
                'Call the function on a file path or URL with `pxt.eval_udf()`.', guide='expressions'
            ),
        )

    def call_resource_pool(self, bound_args: dict[str, 'exprs.Expr']) -> str:
        """Return the resource pool to use for calling this function with the given arguments"""
        rp_kwargs = self._assemble_callable_args(self._resource_pool, bound_args)
        if rp_kwargs is None:
            # TODO: What to do in this case? An example where this can happen is if model_id is not a constant
            #   in a call to one of the OpenAI endpoints.
            raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, 'Could not determine resource pool')
        return self._resource_pool(**rp_kwargs)

    def call_return_type(self, bound_args: dict[str, 'exprs.Expr']) -> ts.ColumnType:
        """Return the type of the value returned by calling this function with the given arguments"""
        if self._conditional_return_type is None:
            # No conditional return type specified; use the default return type
            return_type = self.signature.return_type
        else:
            crt_kwargs = self._assemble_callable_args(self._conditional_return_type, bound_args)
            if crt_kwargs is None:
                # A conditional return type is specified, but one of its arguments is not a constant.
                # Use the default return type
                return_type = self.signature.return_type
            else:
                # A conditional return type is specified and all its arguments are constants; use the specific
                # call return type
                return_type = self._conditional_return_type(**crt_kwargs)

        if return_type.nullable:
            return return_type

        # If `return_type` is non-nullable, but the function call has a nullable input to any of its non-nullable
        # parameters, then we need to make it nullable. This is because Pixeltable defaults a function output to
        # `None` when any of its non-nullable inputs are `None`.
        for arg_name, arg in bound_args.items():
            param = self.signature.parameters[arg_name]
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if arg.col_type.nullable and not param.col_type.nullable:
                return_type = return_type.copy(nullable=True)
                break

        return return_type

    def _assemble_callable_args(self, callable: Callable, bound_args: dict[str, 'exprs.Expr']) -> dict[str, Any] | None:
        """
        Return the kwargs to pass to callable, given bound_args passed to this function.

        This is used by `conditional_return_type` and `get_resource_pool` to determine call-specific characteristics
        of this function.

        In both cases, the specified `Callable` takes a subset of the parameters of this Function, which may
        be typed as either `Expr`s or Python values. Any parameters typed as Python values expect to see constants
        (Literals); if the corresponding entries in `bound_args` are not constants, then the return value is None.
        """
        from pixeltable import exprs

        assert not self.is_polymorphic

        callable_signature = inspect.signature(callable, eval_str=True)
        callable_type_hints = typing.get_type_hints(callable)
        callable_args: dict[str, Any] = {}

        for param in callable_signature.parameters.values():
            assert param.name in self.signature.parameters

            arg: exprs.Expr
            if param.name in bound_args:
                arg = bound_args[param.name]
            elif self.signature.parameters[param.name].has_default():
                arg = self.signature.parameters[param.name].default
            else:
                # This parameter is missing from bound_args and has no default value, so return None.
                return None
            assert isinstance(arg, exprs.Expr)

            expects_expr: type[exprs.Expr] | None = None
            type_hint = callable_type_hints.get(param.name)
            if typing.get_origin(type_hint) is not None:
                type_hint = typing.get_origin(type_hint)  # Remove type subscript if one exists
            if isinstance(type_hint, type) and issubclass(type_hint, exprs.Expr):
                # The callable expects an Expr for this parameter. We allow for the case where the
                # callable requests a specific subtype of Expr.
                expects_expr = type_hint

            if expects_expr is not None:
                # The callable is expecting `param.name` to be an Expr. Validate that it's of the appropriate type;
                # otherwise return None.
                if isinstance(arg, expects_expr):
                    callable_args[param.name] = arg
                else:
                    return None
            elif isinstance(arg, exprs.Literal):
                # The callable is expecting `param.name` to be a constant Python value. Unpack a Literal if we find
                # one; otherwise return None.
                callable_args[param.name] = arg.val
            else:
                return None

        return callable_args

    def conditional_return_type(self, fn: Callable[..., ts.ColumnType]) -> Callable[..., ts.ColumnType]:
        """Instance decorator for specifying a conditional return type for this function"""
        # verify that call_return_type only has parameters that are also present in the signature
        fn_sig = inspect.signature(fn, eval_str=True)
        for param in fn_sig.parameters.values():
            for self_sig in self.signatures:
                if param.name not in self_sig.parameters:
                    raise ValueError(
                        f'`conditional_return_type` has parameter `{param.name}` that is not in a signature'
                    )
        self._conditional_return_type = fn
        return fn

    def using(self, **kwargs: Any) -> 'ExprTemplateFunction':
        from .expr_template_function import ExprTemplateFunction

        assert len(self.signatures) > 0
        if len(self.signatures) == 1:
            # Only one signature: call _bind_and_create_template() and surface any errors directly
            template = self._bind_and_create_template(kwargs)
            return ExprTemplateFunction([template])
        else:
            # Multiple signatures: iterate over each signature and generate a template for each
            # successful binding.
            # (Note that the resulting ExprTemplateFunction may have strictly fewer signatures than
            # this Function, in the event that only some of the signatures are successfully bound.)
            templates: list['ExprTemplate'] = []
            for i in range(len(self.signatures)):
                try:
                    template = self._resolved_fns[i]._bind_and_create_template(kwargs)
                    templates.append(template)
                except (TypeError, excs.Error) as e:
                    # a package that the return type needs is missing for every signature, not a mismatch of this one
                    if isinstance(e, excs.RequestError) and e.missing_package is not None:
                        raise
                    continue
            if len(templates) == 0:
                arg_names = ', '.join(kwargs)
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Function {self.name!r} has no matching signature for arguments to using() ({arg_names}); '
                    f'expected one of:\n{self._signatures_str()}',
                )
            return ExprTemplateFunction(templates)

    def _bind_and_create_template(self, kwargs: dict[str, Any]) -> 'ExprTemplate':
        from pixeltable import exprs

        from .expr_template_function import ExprTemplate

        assert not self.is_polymorphic

        # Resolve each kwarg into a parameter binding
        bindings: dict[str, exprs.Expr] = {}
        for k, v in kwargs.items():
            if k not in self.signature.parameters:
                raise excs.RequestError(excs.ErrorCode.UNSUPPORTED_OPERATION, f'Unknown parameter: {k}')
            param = self.signature.parameters[k]
            expr = exprs.Expr.from_object(v)
            if not isinstance(expr, exprs.Literal):
                raise excs.RequestError(
                    excs.ErrorCode.UNSUPPORTED_OPERATION,
                    f'Expected a constant value for parameter {k!r} in call to .using()',
                )
            if not param.col_type.is_supertype_of(expr.col_type):
                raise excs.RequestError(
                    excs.ErrorCode.TYPE_MISMATCH,
                    f'Expected type `{param.col_type}` for parameter {k!r}; got `{expr.col_type}`',
                )
            bindings[k] = expr

        residual_params = [p for p in self.signature.parameters.values() if p.name not in bindings]

        # Bind each remaining parameter to a like-named variable.
        # Also construct the call arguments for the template function call. Variables become args when possible;
        # otherwise, they are passed as kwargs.
        template_args: list[exprs.Expr] = []
        template_kwargs: dict[str, exprs.Expr] = {}
        args_ok = True
        for name, param in self.signature.parameters.items():
            if name in bindings:
                template_kwargs[name] = bindings[name]
                args_ok = False
            else:
                var = exprs.Variable(name, param.col_type)
                bindings[name] = var
                if args_ok and param.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    template_args.append(var)
                else:
                    template_kwargs[name] = var
                    args_ok = False

        return_type = self.call_return_type(bindings)
        call = exprs.FunctionCall(self, template_args, template_kwargs, return_type)

        # Construct the (n-k)-ary signature of the new function. We use `call.col_type` for this, rather than
        # `self.signature.return_type`, because the return type of the new function may be specialized via a
        # conditional return type.
        new_signature = Signature(call.col_type, residual_params, self.signature.is_batched)

        return ExprTemplate(call, new_signature)

    def exec(self, args: Sequence[Any], kwargs: dict[str, Any]) -> Any:
        """Execute the function with the given arguments and return the result."""
        raise NotImplementedError()

    async def aexec(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the function with the given arguments and return the result."""
        raise NotImplementedError()

    def to_sql(self, fn: Callable[..., sql.ColumnElement | None]) -> Callable[..., sql.ColumnElement | None]:
        """Instance decorator for specifying the SQL translation of this function"""
        self._to_sql = fn
        return fn

    def __default_to_sql(self, *args: Any, **kwargs: Any) -> sql.ColumnElement | None:
        """The default implementation of SQL translation, which provides no translation"""
        return None

    def resource_pool(self, fn: Callable[..., str]) -> Callable[..., str]:
        """Instance decorator for specifying the resource pool of this function"""
        # TODO: check that fn's parameters are a subset of our parameters
        self._resource_pool = fn
        return fn

    def __default_resource_pool(self) -> str | None:
        return None

    def resource_estimator(self, fn: Callable[..., dict[str, int]]) -> Callable[..., dict[str, int]]:
        """Decorator for specifying the resource estimator of this function.

        The decorated function accepts a subset of this function's parameters and returns a dict mapping
        resource names to estimated costs for a single or set of requests.

        Parameters are validated at runtime, requiring the resource estimator contain a subset of the
        parameters of the resolved function type.

        If the estimator declares a parameter named '_param_types', it will receive a dict mapping
        parameter names to their Pixeltable ColumnTypes for the resolved overload. This allows a shared
        estimator on a polymorphic function to distinguish overloads that share the same Python types.
        """
        self._resource_estimator = fn
        return fn

    def __default_resource_estimator(self) -> dict[str, int]:
        return {}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, self.__class__):
            return False
        return self.self_path == other.self_path

    def __hash__(self) -> int:
        return hash(self.self_path)

    def as_dict(self) -> dict[str, Any]:
        """
        Return a serialized reference to the instance that can be passed to json.dumps() and converted back
        to an instance with from_dict().
        Subclasses can override _as_dict().
        """
        classpath = f'{self.__class__.__module__}.{self.__class__.__qualname__}'
        return {'_classpath': classpath, **self._as_dict()}

    def _as_dict(self) -> dict:
        """Default serialization: store the path to self (which includes the module path) and its signatures."""
        assert self.self_path is not None
        return {'path': self.self_path, 'signatures': [sig.as_dict() for sig in self.signatures]}

    @classmethod
    def from_dict(cls, d: dict) -> Function:
        """
        Turn dict that was produced by calling as_dict() into an instance of the correct Function subclass.
        """
        assert '_classpath' in d
        module_path, class_name = d['_classpath'].rsplit('.', 1)
        class_module = importlib.import_module(module_path)
        func_class = getattr(class_module, class_name)
        assert isinstance(func_class, type) and issubclass(func_class, Function)
        return func_class._from_dict(d)

    @classmethod
    def _from_dict(cls, d: dict) -> Function:
        """Default deserialization: load the symbol indicated by the stored symbol_path"""
        path = d.get('path')
        assert path is not None
        try:
            instance = resolve_symbol(path)
            if isinstance(instance, Function):
                return instance
            elif instance is None:
                # we couldn't resolve the path
                detail = (
                    '(There is no configured project root; did you forget to run `pxt init` in the '
                    "project's top-level directory?)"
                    if Config.get().project_root is None
                    # the message is also shown to remote callers, so it must not contain the absolute path
                    else 'A module outside the project root is only importable if it is installed.'
                )
                return InvalidFunction(path, d, f'{path!r} names no importable module. {detail}')
            else:
                return InvalidFunction(
                    path, d, f'the symbol `{path}` is no longer a UDF. (Was the `@pxt.udf` decorator removed?)'
                )
        except AttributeError:
            return InvalidFunction(path, d, f'the symbol `{path}` no longer exists. (Was the UDF moved or renamed?)')
        except ImportError as e:
            # the module is still there but cannot be imported; the error text identifies the missing dependency
            return InvalidFunction(
                path, d, f'a module required by `{path}` could not be imported: {import_error_msg(e)}'
            )

    def to_store(self) -> tuple[dict, bytes]:
        """
        Serialize the function to a format that can be stored in the Pixeltable store
        Returns:
            - a dict that can be passed to json.dumps()
            - additional binary data
        Only Function subclasses that can be stored need to override this.
        """
        raise NotImplementedError()

    @classmethod
    def from_store(cls, name: str | None, md: dict, binary_obj: bytes) -> Function:
        """
        Create a Function instance from the serialized representation returned by to_store()
        """
        raise NotImplementedError()


class InvalidFunction(Function):
    fn_dict: dict[str, Any]
    error_msg: str

    def __init__(self, self_path: str, fn_dict: dict[str, Any], error_msg: str):
        super().__init__([], self_path)
        self.fn_dict = fn_dict
        self.error_msg = error_msg

    @property
    def is_storable(self) -> bool:
        # we should never be storing invalid functions
        return False

    def _as_dict(self) -> dict:
        """
        Here we write out (verbatim) the original metadata that failed to load (and that resulted in the
        InvalidFunction). Note that the InvalidFunction itself is never serialized, so there is no corresponding
        from_dict() method.
        """
        return self.fn_dict

    @property
    def is_async(self) -> bool:
        return False


def function_metadata(
    path: str,
    name: str,
    kind: FunctionKind,
    call: str,
    signatures: Sequence[Signature],
    doc: str | None,
    outputs: dict[str, str] | None = None,
) -> FunctionMetadata:
    """Return the FunctionMetadata of a function or iterator, without the `pixeltable.functions.` prefix in call."""
    return FunctionMetadata(
        path=path,
        name=name,
        kind=kind,
        call=call.removeprefix('pixeltable.functions.'),
        signatures=[sig._to_str(pretty_print_json=True, with_defaults=True) for sig in signatures],
        summary=None if doc is None else ' '.join(doc.split('\n\n', 1)[0].split()),
        doc=doc,
        outputs=outputs,
    )


def _arg_types_str(args: Sequence[Any], kwargs: dict[str, Any]) -> str:
    """Return the types of the call arguments args and kwargs, which are Exprs, as in 'Int, x=String'."""
    from pixeltable.exprs import Expr, Literal

    def _arg_desc(v: Any) -> str:
        if isinstance(v, Literal) and v.val is None:
            return 'None'
        assert isinstance(v, Expr)
        return str(v.col_type)

    arg_descs = (_arg_desc(a) for a in args)
    kwarg_descs = (f'{k}={_arg_desc(v)}' for k, v in kwargs.items())
    return ', '.join(itertools.chain(arg_descs, kwarg_descs))
