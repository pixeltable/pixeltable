"""Record test lifetimes per worker for the temporary Ubuntu diagnostic workflow."""

import json
import os
import time
from collections.abc import Generator

import pytest


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, None, None]:
    path = os.environ['PXT_RUNNER_TEST_EVENTS']
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    # A single append write keeps events from different workers from interleaving.
    with open(path, 'ab', buffering=0) as events:
        events.write(_event(worker, item.nodeid, 'start'))
        try:
            yield
        finally:
            events.write(_event(worker, item.nodeid, 'finish'))


def _event(worker: str, nodeid: str, phase: str) -> bytes:
    event = {'worker': worker, 'pid': os.getpid(), 'nodeid': nodeid, 'phase': phase, 'monotonic_s': time.monotonic()}
    return (json.dumps(event) + '\n').encode()
