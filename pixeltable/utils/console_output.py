import logging
from typing import Any, TextIO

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
    """Logger for user-visible messages. Also appends each message to the thread's Runtime.console_messages, if set."""

    def __init__(self, logger: logging.Logger):
        super().__init__(logger, extra={'user_visible': True})

    def log(self, level: int, msg: object, *args: Any, **kwargs: Any) -> None:
        from pixeltable.runtime import get_runtime_if_exists

        runtime = get_runtime_if_exists()
        if runtime is not None and runtime.console_messages is not None:
            runtime.console_messages.append((level, str(msg)))
        # report the caller's location rather than this method's
        kwargs['stacklevel'] = kwargs.get('stacklevel', 1) + 1
        super().log(level, msg, *args, **kwargs)
