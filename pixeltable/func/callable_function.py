from __future__ import annotations

import base64
import inspect
from typing import TYPE_CHECKING, Any, Callable, Sequence

import cloudpickle  # type: ignore[import-untyped]

import pixeltable.exceptions as excs
from pixeltable.runtime import get_runtime

from .function import Function, InvalidFunction
from .signature import Signature

if TYPE_CHECKING:
    from pixeltable import exprs


class CallableFunction(Function):
    """Pixeltable Function backed by a Python Callable.

    CallableFunctions come in two flavors:
    - references to lambdas and functions defined in notebooks, which are pickled and cannot be serialized to the store
    - functions that are defined in modules are serialized via the default mechanism
    """

    py_fns: list[Callable]
    self_name: str | None
    _display_name: str | None
    batch_size: int | None
    run_in_thread: bool

    def __init__(
        self,
        signatures: list[Signature],
        py_fns: list[Callable],
        self_path: str | None = None,
        self_name: str | None = None,
        display_name: str | None = None,
        batch_size: int | None = None,
        is_method: bool = False,
        is_property: bool = False,
        is_deterministic: bool = True,
        run_in_thread: bool = False,
    ):
        assert len(signatures) > 0
        assert len(signatures) == len(py_fns)
        if self_path is None and len(signatures) > 1:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                'Multiple signatures are only allowed for module UDFs (not locally defined UDFs)',
            )
        self.py_fns = py_fns
        self.self_name = self_name
        self._display_name = display_name
        self.batch_size = batch_size
        self.run_in_thread = run_in_thread
        self.__doc__ = self.py_fns[0].__doc__
        super().__init__(
            signatures,
            self_path=self_path,
            is_method=is_method,
            is_property=is_property,
            is_deterministic=is_deterministic,
        )

    def _update_as_overload_resolution(self, signature_idx: int) -> None:
        assert len(self.py_fns) > signature_idx
        self.py_fns = [self.py_fns[signature_idx]]

    @property
    def is_batched(self) -> bool:
        return self.batch_size is not None

    @property
    def is_async(self) -> bool:
        return inspect.iscoroutinefunction(self.py_fn)

    def resource_pool(self, fn: Callable[..., str]) -> Callable[..., str]:
        if self.run_in_thread:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{self.display_name}(): run_in_thread cannot be combined with resource_pool',
            )
        return super().resource_pool(fn)

    def comment(self) -> str | None:
        return inspect.getdoc(self.py_fns[0])

    @property
    def py_fn(self) -> Callable:
        assert not self.is_polymorphic
        return self.py_fns[0]

    async def aexec(self, *args: Any, **kwargs: Any) -> Any:
        assert not self.is_polymorphic
        assert self.is_async
        if self.is_batched:
            # Pack the batched parameters into singleton lists
            constant_param_names = [p.name for p in self.signature.constant_parameters]
            batched_args = [[arg] for arg in args]
            constant_kwargs = {k: v for k, v in kwargs.items() if k in constant_param_names}
            batched_kwargs = {k: [v] for k, v in kwargs.items() if k not in constant_param_names}
            result = await self.py_fn(*batched_args, **constant_kwargs, **batched_kwargs)
            assert len(result) == 1
            return result[0]
        else:
            return await self.py_fn(*args, **kwargs)

    def exec(self, args: Sequence[Any], kwargs: dict[str, Any]) -> Any:
        assert not self.is_polymorphic
        if self.is_batched:
            # Pack the batched parameters into singleton lists
            constant_param_names = [p.name for p in self.signature.constant_parameters]
            batched_args = [[arg] for arg in args]
            constant_kwargs = {k: v for k, v in kwargs.items() if k in constant_param_names}
            batched_kwargs = {k: [v] for k, v in kwargs.items() if k not in constant_param_names}
            result: list[Any]
            if inspect.iscoroutinefunction(self.py_fn):
                result = get_runtime().run_coro(self.py_fn(*batched_args, **constant_kwargs, **batched_kwargs))
            else:
                result = self.py_fn(*batched_args, **constant_kwargs, **batched_kwargs)
            assert len(result) == 1
            return result[0]
        elif inspect.iscoroutinefunction(self.py_fn):
            return get_runtime().run_coro(self.py_fn(*args, **kwargs))
        else:
            return self.py_fn(*args, **kwargs)

    async def aexec_batch(self, *args: Any, **kwargs: Any) -> list:
        """Execute the function with the given arguments and return the result.
        The arguments are expected to be batched: if the corresponding parameter has type T,
        then the argument should have type T if it's a constant parameter, or list[T] if it's
        a batched parameter.
        """
        assert self.is_batched
        assert self.is_async
        assert not self.is_polymorphic
        # Unpack the constant parameters
        constant_kwargs, batched_kwargs = self.create_batch_kwargs(kwargs)
        return await self.py_fn(*args, **constant_kwargs, **batched_kwargs)

    def exec_batch(self, args: list[Any], kwargs: dict[str, Any]) -> list:
        """Execute the function with the given arguments and return the result.
        The arguments are expected to be batched: if the corresponding parameter has type T,
        then the argument should have type T if it's a constant parameter, or list[T] if it's
        a batched parameter.
        """
        assert self.is_batched
        assert not self.is_polymorphic
        assert not self.is_async
        # Unpack the constant parameters
        constant_kwargs, batched_kwargs = self.create_batch_kwargs(kwargs)
        return self.py_fn(*args, **constant_kwargs, **batched_kwargs)

    def create_batch_kwargs(self, kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[Any]]]:
        """Converts kwargs containing lists into constant and batched kwargs in the format expected by a batched udf."""
        constant_param_names = [p.name for p in self.signature.constant_parameters]
        constant_kwargs = {k: v[0] for k, v in kwargs.items() if k in constant_param_names}
        batched_kwargs = {k: v for k, v in kwargs.items() if k not in constant_param_names}
        return constant_kwargs, batched_kwargs

    def get_batch_size(self, *args: Any, **kwargs: Any) -> int | None:
        return self.batch_size

    @property
    def display_name(self) -> str:
        if self._display_name is not None:
            return self._display_name
        if self.self_name is not None:
            return self.self_name
        return super().display_name

    @property
    def name(self) -> str:
        return self.self_name

    @property
    def is_storable(self) -> bool:
        # a CallableFunction without a fully-qualified path has no serialized form other than a pickled body, which
        # we don't want to store in the db; one with a path is serialized by reference and can be stored
        return self.self_path is not None

    def overload(self, fn: Callable) -> CallableFunction:
        if self.self_path is None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                '`overload` can only be used with module UDFs (not locally defined UDFs)',
            )
        if self.is_method or self.is_property:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION, '`overload` cannot be used with `is_method` or `is_property`'
            )
        if self.run_in_thread and inspect.iscoroutinefunction(fn):
            raise excs.RequestError(
                excs.ErrorCode.INVALID_CONFIGURATION,
                f'{self.display_name}(): run_in_thread requires a synchronous function',
            )
        if self._has_resolved_fns:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_STATE, 'New `overload` not allowed after the UDF has already been called'
            )
        if self._conditional_return_type is not None:
            raise excs.RequestError(
                excs.ErrorCode.INVALID_STATE,
                'New `overload` not allowed after a conditional return type has been specified',
            )
        sig = Signature.create(fn)
        self.signatures.append(sig)
        self.py_fns.append(fn)
        return self

    def _as_dict(self) -> dict:
        if self.self_path is None:
            # anonymous function (e.g. from Expr.apply() or a locally-defined @pxt.udf): serialize the pickled
            # body by value so the result is self-contained (no reference into a particular catalog)
            assert not self.is_method and not self.is_property
            store_md, binary = self.to_store()
            return {'name': self.name, 'store_md': store_md, 'binary': base64.b64encode(binary).decode('ascii')}
        return super()._as_dict()

    @classmethod
    def _from_dict(cls, d: dict) -> Function:
        if 'binary' in d:
            try:
                return cls.from_store(d['name'], d['store_md'], base64.b64decode(d['binary']))
            except Exception:
                error_msg = (
                    f'the locally defined UDF {d["name"]!r} could not be deserialized. This probably means the UDF\n'
                    'was defined in a notebook (or other interactive environment), and the environment has changed\n'
                    'since the UDF was defined.'
                )
                return InvalidFunction(d['name'], d, error_msg)
        if 'id' in d:
            # a legacy reference into the now-removed 'functions' table; the pickled body cannot be resolved from
            # this dict alone, so it loads as an InvalidFunction rather than a usable function
            name = d.get('name', str(d['id']))
            return InvalidFunction(
                name, d, f'the UDF {name!r} was stored in the legacy functions table, which is no longer supported'
            )
        return super()._from_dict(d)

    def to_store(self) -> tuple[dict, bytes]:
        assert not self.is_polymorphic  # multi-signature UDFs not allowed for stored fns
        md = {'signature': self.signature.as_dict(), 'batch_size': self.batch_size, 'run_in_thread': self.run_in_thread}
        return md, cloudpickle.dumps(self.py_fn)

    @classmethod
    def from_store(cls, name: str | None, md: dict, binary_obj: bytes) -> Function:
        py_fn = cloudpickle.loads(binary_obj)
        assert callable(py_fn)
        sig = Signature.from_dict(md['signature'])
        batch_size = md['batch_size']
        run_in_thread = md.get('run_in_thread', False)
        return CallableFunction([sig], [py_fn], self_name=name, batch_size=batch_size, run_in_thread=run_in_thread)

    def validate_call(self, bound_args: dict[str, 'exprs.Expr']) -> None:
        from pixeltable import exprs

        super().validate_call(bound_args)
        if self.is_batched:
            signature = self.signatures[0]
            for param in signature.constant_parameters:
                # Check that constant parameters map to constant arguments. It's ok for the argument to be a Variable,
                # since in that case the FunctionCall is part of an unresolved template; the check will be done again
                # when the template is fully resolved.
                if param.name in bound_args and not isinstance(bound_args[param.name], (exprs.Literal, exprs.Variable)):
                    hint = (
                        ''
                        if self.is_builtin
                        else f'; to pass a value that differs between rows, declare {param.name} as `Batch[...]`'
                    )
                    raise excs.RequestError(
                        excs.ErrorCode.INVALID_ARGUMENT,
                        f'{self.display_name}(): parameter {param.name} must be a constant value{hint}',
                    )

    def __repr__(self) -> str:
        return f'<Pixeltable UDF {self.name}>'
