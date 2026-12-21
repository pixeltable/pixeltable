import contextlib
import contextvars
import logging
from typing import Any, Iterator, TextIO

from pixeltable import exceptions as excs


def map_level(verbosity: int) -> int:
    """
        Map verbosity level to logging level.
        0 - minimum logging - warn and above
        1 - default logging - info and above
        2 - more logging - debug and above
    Args:

    Returns:
        Logging level as integer
    """
    if verbosity == 0:
        return logging.WARN
    if verbosity == 1:
        return logging.INFO
    if verbosity == 2:
        return logging.DEBUG

    raise excs.RequestError(excs.ErrorCode.INVALID_ARGUMENT, f'Invalid verbosity level: {verbosity}')


class ConsoleOutputHandler(logging.StreamHandler):
    def __init__(self, stream: TextIO):
        super().__init__(stream)

    def emit(self, record: logging.LogRecord) -> None:
        if record.msg.endswith('\n'):
            self.stream.write(record.msg)
        else:
            self.stream.write(record.msg + '\n')


class ConsoleMessageFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, 'user_visible', False)


class ConsoleLogger(logging.LoggerAdapter):
    """Logger for user-visible messages. Also appends each message to the current collection (see collect_console())."""

    def __init__(self, logger: logging.Logger):
        super().__init__(logger, extra={'user_visible': True})

    def log(self, level: int, msg: object, *args: Any, **kwargs: Any) -> None:
        messages = get_console_messages()
        if messages is not None:
            messages.append((str(msg), level))
        # report the caller's location rather than this method's
        kwargs['stacklevel'] = kwargs.get('stacklevel', 1) + 1
        super().log(level, msg, *args, **kwargs)


_messages: contextvars.ContextVar[list[tuple[str, int]] | None] = contextvars.ContextVar(
    'console_messages', default=None
)


def get_console_messages() -> list[tuple[str, int]] | None:
    """The (message, level) pairs collected in the current context, or None if no collection is active."""
    return _messages.get()


@contextlib.contextmanager
def collect_console() -> Iterator[list[tuple[str, int]]]:
    """Collect the console messages logged in the current context as (message, level) pairs, and yield the list.

    A thread does not inherit the context, so messages logged on a worker thread are not collected.
    """
    messages: list[tuple[str, int]] = []
    token = _messages.set(messages)
    try:
        yield messages
    finally:
        _messages.reset(token)
