import inspect
from types import ModuleType

import pixeltable.exceptions as excs


def resolve_symbol(symbol_path: str) -> object | None:
    # function_registry imports function, which imports this module
    from .function_registry import FunctionRegistry

    path_elems = symbol_path.split('.')
    module: ModuleType | None = None
    i = len(path_elems) - 1
    while i > 0 and module is None:
        module_path = '.'.join(path_elems[:i])
        try:
            module = FunctionRegistry.get().import_module(module_path)
        except ModuleNotFoundError as e:
            if e.name != module_path and not module_path.startswith(f'{e.name}.'):
                raise
            i -= 1
    if i == 0:
        return None  # Not resolvable
    obj = module
    for el in path_elems[i:]:
        obj = getattr(obj, el)
    return obj


def import_error_msg(e: ImportError) -> str:
    """
    str(e) minus the module's file path, which CPython appends to "cannot import name" errors; the result is
    safe to show to remote callers.
    """
    msg = str(e)
    if e.path is not None:
        msg = msg.replace(f'({e.path})', '').replace(e.path, '').strip()
    return msg


def load_error(source: str, e: Exception) -> excs.RequestError:
    """Return the error for e, raised while importing source.

    The message for an exception other than Error includes its type, such as 'SyntaxError: invalid syntax'.
    """
    if isinstance(e, excs.Error):
        return excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, f'error loading {source}: {e.message}', guide=e.guide)
    reason = str(e)
    reason = type(e).__name__ if reason == '' else f'{type(e).__name__}: {reason}'
    return excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, f'error loading {source}: {reason}')


def validate_symbol_path(fn_path: str) -> None:
    path_elems = fn_path.split('.')
    fn_name = path_elems[-1]
    if any(el == '<locals>' for el in path_elems):
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'{fn_name}(): nested functions are not supported. Move the function to the module level or into a class.',
        )
    if any(not el.isidentifier() for el in path_elems):
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'{fn_name}(): cannot resolve symbol path {fn_path}. '
            f'Move the function to the module level or into a class.',
        )


def get_caller_module_path() -> str:
    """Return the module path of our caller's caller"""
    stack = inspect.stack()
    try:
        caller_frame = stack[2].frame
        module_path = caller_frame.f_globals['__name__']
    finally:
        # remove references to stack frames to avoid reference cycles
        del stack
    return module_path
