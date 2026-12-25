import asyncio
import datetime
import gc
import glob
import hashlib
import io
import itertools
import json
import logging
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import sysconfig
import threading
import time
import types
import typing
import urllib.parse
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, TypedDict
from unittest import TestCase
from uuid import uuid4

import aiohttp
import av
import httpx
import more_itertools
import numpy as np
import pandas as pd
import PIL.Image
import pydantic
import pytest
import sqlalchemy as sql
from typing_extensions import TypeForm

import pixeltable as pxt
import pixeltable.type_system as ts
from pixeltable import exceptions as excs, telemetry
from pixeltable._query import ResultSet
from pixeltable.catalog import Path as PxtPath, RowCountStats, retry_md_read_loop
from pixeltable.config import Config
from pixeltable.env import Env
from pixeltable.runtime import get_runtime, reset_runtime
from pixeltable.service import management_client, proxy_daemon
from pixeltable.telemetry import SubscriberRegistry
from pixeltable.types import ColumnSpec
from pixeltable.utils import av as av_utils, sha256sum
from pixeltable.utils.console_output import ConsoleMessageFilter, ConsoleOutputHandler
from pixeltable.utils.filecache import FileCache
from pixeltable.utils.local_store import LocalStore, TempStore
from pixeltable.utils.object_stores import ObjectOps

if TYPE_CHECKING:
    from botocore.exceptions import ClientError
    from pyiceberg.catalog.sql import SqlCatalog

TESTS_DIR = Path(os.path.dirname(__file__))


DbRootId = Literal['local', 'proxy', 'cloud', 'cloud-cli', 'cloud-serving']

# The 'cloud' database serves this repository; the 'cloud-cli' database serves the CLI app corpus.
# 'cloud-serving' is missing because test_service.py publishes to its database, so cloud_service_db
# creates one per session.
CLOUD_DB_ROOT_URIS = {'cloud': 'pxt://pixeltable:pxttest', 'cloud-cli': 'pxt://pixeltable:pxttest-cli'}


def new_db_uri() -> str:
    return f'pxt://pixeltable:pxttest-{uuid.uuid4().hex[:12]}'


_CLOUD_ENV_VARS = ('PIXELTABLE_API_KEY', 'PIXELTABLE_API_URL', 'PIXELTABLE_CLOUD_HOST')


def cloud_env_configured() -> bool:
    return all(os.environ.get(var) for var in _CLOUD_ENV_VARS)


@dataclass
class DatabaseRoot:
    id: DbRootId
    base_uri: str
    prefix: str

    @property
    def is_cloud(self) -> bool:
        return self.id.startswith('cloud')

    def make_catalog_path(self, path: str) -> str:
        """Return a catalog path for the given relative path, using this database root."""
        return f'{self.prefix}/{path}'.strip('/')


@contextmanager
def pxt_raises(
    code: pxt.ErrorCode, *, match: str | None = None, guide: excs.GuideTopic | None = None
) -> Iterator[pytest.ExceptionInfo[pxt.Error]]:
    """Use this in place of pytest.raises() if the expected exception is a pxt.Error.

    guide: the error's own guide, whose 'See: pxt guide GUIDE' line follows the message
    """
    cls = excs._error_class(code)
    with pytest.raises(cls, match=match) as info:
        yield info
    assert info.value.error_code is code, f'expected {code.name!r}, got {info.value.error_code.name!r}'
    if guide is not None:
        assert info.value.guide == guide, f'expected guide {guide!r}, got {info.value.guide!r}'
        assert str(info.value).startswith(f'{info.value.message}\nSee: pxt guide {guide}'), str(info.value)


def runs_linux_with_gpu() -> bool:
    try:
        import torch

        return sysconfig.get_platform() == 'linux-x86_64' and torch.cuda.is_available()
    except ImportError:
        return False


# Below the default ephemeral range of every platform (Linux 32768-60999, macOS and Windows 49152-65535), which
# bind() to port 0 and connect() draw on, and above the pxt daemon's default port (22089)
_PORTS = range(23000, 32768)
_port_cursor: int | None = None


def free_port() -> int:
    """Return a free loopback port for a process that binds it later.

    The OS can hand a port from its ephemeral range to any other socket between this check and that bind. This one is
    outside that range, in a slice of its own for each xdist worker, and is not returned again until the worker has
    gone around its slice.
    """
    global _port_cursor  # noqa: PLW0603
    slice_len = len(_PORTS) // int(os.environ.get('PYTEST_XDIST_WORKER_COUNT', '1'))
    worker = int(os.environ.get('PYTEST_XDIST_WORKER', 'gw0').removeprefix('gw'))
    first = _PORTS.start + worker * slice_len
    if _port_cursor is None:
        # test sessions running side by side on one machine start at different places in the slice
        _port_cursor = os.getpid() % slice_len
    for _ in range(slice_len):
        port = first + _port_cursor
        _port_cursor = (_port_cursor + 1) % slice_len
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
            except OSError:
                continue
        return port
    raise RuntimeError(f'No free port in {first}-{first + slice_len - 1}')


@contextmanager
def bystander_process() -> Iterator[subprocess.Popen[bytes]]:
    """A process unrelated to Pixeltable, alive until the block exits."""
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], stdin=subprocess.DEVNULL)
    try:
        yield proc
    finally:
        proc.kill()
        proc.wait()


LocalDbKind = Literal['embedded', 'external']


def no_local_db_env(kind: LocalDbKind, tmp_path: Path) -> dict[str, str | None]:
    """Environment overrides under which a new process cannot start or reach its own database of the given kind."""
    if kind == 'embedded':
        pgdata = tmp_path / 'pgdata'
        pgdata.write_text('', encoding='utf-8')  # initdb refuses a data directory that is a regular file
        return {'PIXELTABLE_PGDATA': str(pgdata), 'PIXELTABLE_DB_CONNECT_STR': None}
    return {'PIXELTABLE_DB_CONNECT_STR': 'postgresql://pixeltable@127.0.0.1:1/pixeltable'}  # nothing listens on 1


def run_in_new_process(code: str, env_overrides: dict[str, str | None], cwd: Path | None = None) -> Any:
    """Run code in a new Python process and return the JSON value of the last line it prints.

    The code runs with json and pixeltable (as pxt) imported.
    """
    env = {**os.environ}
    for name, value in env_overrides.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    r = subprocess.run(
        [sys.executable, '-c', 'import json\n\nimport pixeltable as pxt\n' + dedent(code)],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


@pxt.udf
def sleep(n: float) -> float:
    """Sleep for n seconds, return n. Used in tests to deliberately delay inserts."""
    time.sleep(n)
    return n


@pxt.udf
def error(error: bool) -> bool:
    """Raise AssertionError if error == True"""
    if error:
        raise AssertionError()
    return False


@pxt.udf
async def sigint_at_pos(pos: int, interrupt_pos: int) -> int:
    if pos == interrupt_pos:
        main_thread_id = threading.main_thread().ident
        assert main_thread_id is not None
        # unlike _thread.interrupt_main(), a signal also interrupts the main thread's blocking waits
        signal.pthread_kill(main_thread_id, signal.SIGINT)
        await asyncio.sleep(60)
    return pos


def make_default_type(t: ts.ColumnType.Type) -> ts.ColumnType:
    if t == ts.ColumnType.Type.STRING:
        return ts.StringType()
    if t == ts.ColumnType.Type.INT:
        return ts.IntType()
    if t == ts.ColumnType.Type.FLOAT:
        return ts.FloatType()
    if t == ts.ColumnType.Type.BOOL:
        return ts.BoolType()
    if t == ts.ColumnType.Type.TIMESTAMP:
        return ts.TimestampType()
    if t == ts.ColumnType.Type.DATE:
        return ts.DateType()
    if t == ts.ColumnType.Type.UUID:
        return ts.UUIDType()
    if t == ts.ColumnType.Type.BINARY:
        return ts.BinaryType()
    raise AssertionError()


def make_tbl(name: str = 'test', col_names: list[str] | None = None, is_data_versioned: bool = True) -> pxt.Table:
    if col_names is None:
        col_names = ['c1']
    schema: dict[str, ts.ColumnType] = {}
    for i, col_name in enumerate(col_names):
        schema[f'{col_name}'] = make_default_type(ts.ColumnType.Type(i % 5))
    return pxt.create_table(name, schema, _is_data_versioned=is_data_versioned)  # type: ignore[arg-type]


def create_table_data(
    t: pxt.Table,
    col_names: list[str] | None = None,
    num_rows: int = 10,
    non_serializable_json: bool = False,
    arrow_compatible_json: bool = False,
) -> list[dict[str, Any]]:
    if col_names is None:
        col_names = []
    data: dict[str, Any] = {}

    # JSON-serializable samples: pure dicts/lists of strings, ints, floats, bools, None.
    serializable_json_values: list[Any] = [
        {
            'detections': [
                {
                    'id': '637e8e073b28441a453564cf',
                    'tags': ['a', 'b'],
                    'label': 'potted plant',
                    'bounding_box': [0.370, 0.335, 0.039, 0.163],
                    'mask': 'rle:0,1,0,1',
                    'confidence': 0.95,
                    'iscrowd': 0,
                    'verified': True,
                }
            ]
        },
        {'level1': {'level2': {'level3': [1, 2, 3, 4]}}},
        {'s': 'hello', 'i': 42, 'f': 2.718, 'b': False},
    ]
    if not arrow_compatible_json:
        # Samples pyarrow cannot type-infer: mixed-type lists, top-level non-dicts, all-None fields.
        serializable_json_values.extend(
            [
                {'level1': {'level2': {'level3': [1, 2.0, 'three', False, None]}}},
                [{'key': 'val1', 'n': 1}, {'key': 'val2', 'n': 2}],
                {'s': 'hello', 'i': 42, 'f': 2.718, 'b': False, 'n': None},
            ]
        )

    # Non-serializable samples: contain PIL images, numpy arrays, or bytes.
    non_serializable_json_values: list[Any] = [
        {'label': 'synthetic', 'thumbnail': PIL.Image.new('RGB', (4, 4), color=(255, 0, 0))},
        {'label': 'embedding', 'vector': np.zeros(8, dtype=np.float64)},
        {'label': 'binary_payload', 'raw': b'\xde\xad\xbe\xef'},
        {
            'label': 'mixed_list',
            'items': [
                'text_item',
                42,
                3.14,
                True,
                None,
                PIL.Image.new('L', (2, 2)),
                np.ones(3, dtype=np.float32),
                b'\x00\x01',
            ],
        },
    ]

    sample_json_values = (
        serializable_json_values + non_serializable_json_values if non_serializable_json else serializable_json_values
    )

    md_columns = t.get_metadata()['columns']
    if len(col_names) == 0:
        col_names = [name for name, c in md_columns.items() if not c['is_computed']]

    col_types = {name: t[name].col_type for name in col_names}
    for col_name in col_names:
        col_type = col_types[col_name]
        col_data: Any = None
        if col_type.is_string_type():
            col_data = ['test string'] * num_rows
        if col_type.is_int_type():
            col_data = np.random.randint(0, 100, size=num_rows).tolist()
        if col_type.is_float_type():
            col_data = (np.random.random(size=num_rows) * 100).tolist()
        if col_type.is_bool_type():
            col_data = np.random.randint(0, 2, size=num_rows)
            col_data = [False if i == 0 else True for i in col_data]  # noqa: SIM211
        if col_type.is_timestamp_type():
            col_data = [datetime.datetime.now()] * num_rows
        if col_type.is_date_type():
            col_data = [datetime.date.today()] * num_rows
        if col_type.is_uuid_type():
            col_data = [uuid.uuid4() for _ in range(num_rows)]
        if col_type.is_binary_type():
            col_data = [b'1$\x03\xfe'] * num_rows
        if col_type.is_json_type():
            col_data = [sample_json_values[i % len(sample_json_values)] for i in range(num_rows)]
        if col_type.is_array_type():
            assert isinstance(col_type, ts.ArrayType)
            col_data = [np.ones(col_type.shape, dtype=col_type.dtype)] * num_rows
        if col_type.is_image_type():
            image_path = get_image_files()[0]
            col_data = [image_path] * num_rows
        if col_type.is_video_type():
            video_path = get_video_files()[0]
            col_data = [video_path] * num_rows
        if col_type.is_audio_type():
            audio_path = get_audio_files()[0]
            col_data = [audio_path] * num_rows
        if col_type.is_document_type():
            docs = get_documents()
            if not Env.get().is_installed_package('mistune') or not Env.get().is_installed_package('markitdown'):
                skip_exts = {'.md', '.pptx', '.docx', '.xlsx'}
                docs = [d for d in docs if Path(d).suffix.lower() not in skip_exts]
            col_data = [docs[i % len(docs)] for i in range(num_rows)]

        data[col_name] = col_data
    rows = [{col_name: data[col_name][i] for col_name in col_names} for i in range(num_rows)]
    return rows


def create_test_tbl(name: str = 'test_tbl', is_data_versioned: bool = True) -> pxt.Table:
    schema: dict[str, type | ColumnSpec] = {
        'c1': {'type': pxt.String, 'comment': 'String column with no nulls'},
        'c1n': {'type': pxt.String | None, 'custom_metadata': {'nullable': True}},
        'c2': pxt.Int,
        'c3': pxt.Float,
        'c4': pxt.Bool,
        'c5': pxt.Timestamp,
        'c6': pxt.Json,
        'c7': pxt.Json,
    }
    t = pxt.create_table(name, schema, primary_key='c2', _is_data_versioned=is_data_versioned)
    t.add_computed_column(c8=pxt.array([[1, 2, 3], [4, 5, 6]]))

    num_rows = 100
    d1 = {
        'f1': 'test string 1',
        'f2': 1,
        'f3': 1.0,
        'f4': True,
        'f5': [1.0, 2.0, 3.0, 4.0],
        'f6': {'f7': 'test string 2', 'f8': [1.0, 2.0, 3.0, 4.0]},
    }
    d2 = [d1, d1]

    c1_data = [f'test string {i}' for i in range(num_rows)]
    c2_data = list(range(num_rows))
    c3_data = [float(i) for i in range(num_rows)]
    c4_data = [bool(i % 2) for i in range(num_rows)]
    c5_data = [datetime.datetime(2024, 7, 1) + datetime.timedelta(hours=i) for i in range(num_rows)]
    c6_data = []
    for i in range(num_rows):
        d = {
            'f1': f'test string {i}',
            'f2': i,
            'f3': float(i),
            'f4': bool(i % 2),
            'f5': list(range(5 + i // 10)),
            # 'f5': [1.0, 2.0, 3.0, 4.0],
            'f6': {'f7': 'test string 2', 'f8': [1.0, 2.0, 3.0, 4.0]},
        }
        c6_data.append(d)

    c7_data = [d2] * num_rows
    rows = [
        {
            'c1': c1_data[i],
            'c1n': c1_data[i] if i % 10 != 0 else None,
            'c2': c2_data[i],
            'c3': c3_data[i],
            'c4': c4_data[i],
            'c5': c5_data[i],
            'c6': c6_data[i],
            'c7': c7_data[i],
        }
        for i in range(num_rows)
    ]
    t.insert(rows)
    return t


def create_img_tbl(name: str = 'test_img_tbl', num_rows: int = 0, is_data_versioned: bool = True) -> pxt.Table:
    schema = {'img': pxt.Image, 'category': pxt.String, 'split': pxt.String}
    tbl = pxt.create_table(name, schema, _is_data_versioned=is_data_versioned)
    rows = read_data_file('imagenette2-160', 'manifest.csv', ['img'])
    if num_rows > 0:
        # select output_rows randomly in the hope of getting a good sample of the available categories
        rng = np.random.default_rng(17)
        idxs = rng.choice(np.arange(len(rows)), size=num_rows, replace=False)
        rows = [rows[i] for i in idxs]
    tbl.insert(rows)
    return tbl


def assert_schema_eq(actual: pxt.Table, expected: pxt.Table) -> None:
    """Assert two tables have the same column schema (names and types), via the public get_metadata()."""

    def col_types(tbl: pxt.Table) -> dict[str, str]:
        return {name: col['type_'] for name, col in tbl.get_metadata()['columns'].items()}

    a, e = col_types(actual), col_types(expected)
    assert a == e, f'schema mismatch:\n  actual:   {a}\n  expected: {e}'


# Schema (column name -> type) used by create_all_datatypes_tbl(); exposed so tests can build schema_overrides
# from public Pixeltable types without reaching into a column's internal ColumnType.
ALL_DATATYPES_SCHEMA: dict[str, Any] = {
    'row_id': pxt.Int,
    'c_array': pxt.Array[(10,), pxt.Float] | None,
    'c_audio': pxt.Audio | None,
    'c_bool': pxt.Bool | None,
    'c_date': pxt.Date | None,
    'c_float': pxt.Float | None,
    'c_image': pxt.Image | None,
    'c_int': pxt.Int | None,
    'c_json': pxt.Json | None,
    'c_string': pxt.String | None,
    'c_timestamp': pxt.Timestamp | None,
    'c_uuid': pxt.UUID | None,
    'c_binary': pxt.Binary | None,
    'c_video': pxt.Video | None,
    'c_document': pxt.Document | None,
}


def create_all_datatypes_tbl(
    name: str = 'all_datatype_tbl',
    non_serializable_json: bool = False,
    arrow_compatible_json: bool = False,
    is_data_versioned: bool = True,
) -> pxt.Table:
    """Creates a table with all supported datatypes."""
    tbl = pxt.create_table(name, ALL_DATATYPES_SCHEMA, _is_data_versioned=is_data_versioned)
    example_rows = create_table_data(
        tbl, num_rows=11, non_serializable_json=non_serializable_json, arrow_compatible_json=arrow_compatible_json
    )

    for i, r in enumerate(example_rows):
        r['row_id'] = i  # row_id

    tbl.insert(example_rows)
    return tbl


def create_scalars_tbl(
    num_rows: int, seed: int = 0, percent_nulls: int = 10, path: str = 'scalars_tbl', is_data_versioned: bool = True
) -> pxt.Table:
    """
    Creates a table with scalar columns, each of which contains randomly generated data.
    """
    assert percent_nulls >= 0 and percent_nulls <= 100
    rng = np.random.default_rng(seed)
    schema = {
        'row_id': ts.IntType(nullable=False),  # used for row selection
        'c_bool': ts.BoolType(nullable=True),
        'c_float': ts.FloatType(nullable=True),
        'c_int': ts.IntType(nullable=True),
        'c_string': ts.StringType(nullable=True),
        'c_timestamp': ts.TimestampType(nullable=True),
    }
    tbl = pxt.create_table(path, schema, _is_data_versioned=is_data_versioned)  # type: ignore[arg-type]

    example_rows: list[dict[str, Any]] = []
    str_chars = 'abcdefghijklmnopqrstuvwxyzab'
    start_date = datetime.datetime(2010, 1, 1)
    end_date = datetime.datetime(2019, 12, 31)
    delta_days = (end_date - start_date).days
    for i in range(num_rows):
        str_idx = int(rng.integers(0, 26))
        days = int(rng.integers(0, delta_days))
        seconds = int(rng.integers(0, 60 * 60 * 24))
        example_rows.append(
            {
                'row_id': i,
                'c_bool': None if rng.integers(0, 100) < percent_nulls else bool(rng.choice([True, False])),
                'c_float': None if rng.integers(0, 100) < percent_nulls else float(rng.uniform(0, 1)),
                'c_int': None if rng.integers(0, 100) < percent_nulls else int(rng.integers(0, 10)),
                'c_string': None if rng.integers(0, 100) < percent_nulls else str_chars[str_idx : str_idx + 3],
                'c_timestamp': None
                if rng.integers(0, 100) < percent_nulls
                else start_date + datetime.timedelta(days=days, seconds=seconds),
            }
        )
    tbl.insert(example_rows)
    return tbl


def inf_array_iterator(
    shapes: list[tuple[int, ...]], dtypes: list[type[np.integer | np.floating | np.bool_]]
) -> Iterator[np.ndarray]:
    """Generate random arrays of different sizes and dtypes."""
    size_iter = itertools.cycle(shapes)
    dtype_iter = itertools.cycle(dtypes)
    rng = np.random.default_rng(0)
    while True:
        size = next(size_iter)
        dtype = next(dtype_iter)
        if dtype is np.bool_:
            yield rng.integers(0, 2, size=size, dtype=bool)
        elif np.issubdtype(dtype, np.integer):
            yield rng.integers(0, 100, size=size, dtype=dtype)
        else:
            yield rng.random(size=size, dtype=dtype)  # type: ignore[arg-type]


def read_data_file(dir_name: str, file_name: str, path_col_names: list[str] | None = None) -> list[dict[str, Any]]:
    """
    Locate dir_name, create df out of file_name.
    path_col_names: col names in csv file that contain file names; those will be converted to absolute paths
    by adding the path to 'file_name' as a prefix.
    Returns:
        tuple of (list of rows, list of column names)
    """
    if path_col_names is None:
        path_col_names = []
    glob_result = glob.glob(f'{TESTS_DIR}/**/{dir_name}', recursive=True)
    assert len(glob_result) == 1, f'Could not find {dir_name}'
    abs_path = Path(glob_result[0])
    data_file_path = abs_path / file_name
    assert data_file_path.is_file(), f'Not a file: {data_file_path}'
    df = pd.read_csv(str(data_file_path))
    for col_name in path_col_names:
        assert col_name in df.columns
        df[col_name] = df.apply(lambda r: str(abs_path / r[col_name]), axis=1)
    return df.to_dict(orient='records')  # type: ignore[return-value]


def get_video_files(
    include_bad_video: bool = False, include_vfr: bool = True, include_mpgs: bool = True, extension: str | None = None
) -> list[str]:
    glob_result = glob.glob(f'{TESTS_DIR}/**/videos/*', recursive=True)
    if not include_bad_video:
        glob_result = [f for f in glob_result if 'bad_video' not in f]
    if not include_vfr:
        glob_result = [f for f in glob_result if 'vfr' not in f]
    if not include_mpgs:
        glob_result = [f for f in glob_result if not f.endswith('.mpg')]
    if extension is not None:
        glob_result = [f for f in glob_result if f.endswith(extension)]
    glob_result.sort()
    return glob_result


def get_test_video_files() -> list[str]:
    glob_result = glob.glob(f'{TESTS_DIR}/**/test_videos/*', recursive=True)
    return glob_result


def generate_test_video(
    tmp_path: Path,
    duration: float = 1.0,
    size: str = '640x360',
    fps: int = 25,
    has_audio: bool = True,
    pix_fmt: str = 'yuv420p',
) -> str:
    """Create test video with specific properties using ffmpeg and return its path"""
    cmd = ['-f', 'lavfi', '-i', f'testsrc=duration={duration}:size={size}:rate={fps}']
    if has_audio:
        cmd.extend(['-f', 'lavfi', '-i', f'sine=frequency=440:duration={duration}'])
    if Env.get().default_video_encoder is not None:
        cmd.extend(['-c:v', Env.get().default_video_encoder])
    cmd.extend(['-pix_fmt', pix_fmt])
    if has_audio:
        cmd.extend(['-c:a', 'aac'])
    output_path = tmp_path / f'{uuid4()}.mp4'
    cmd.extend(['-y', str(output_path)])
    av_utils.run_ffmpeg(cmd)
    return str(output_path)


def generate_color_video(
    tmp_path: Path, segments: list[tuple[str, int]], extension: str = 'mp4', start_time: float = 0.0
) -> str:
    """
    Create an h264 video from 1-second segments of solid color and return its path.

    Each segment is a (color, fps) pair; segments with different fps produce a variable frame rate video. The first
    frame is at start_time.
    """
    cmd: list[str] = []
    for color, fps in segments:
        cmd.extend(['-f', 'lavfi', '-i', f'color=c={color}:s=64x64:r={fps}:d=1'])
    inputs = ''.join(f'[{i}]' for i in range(len(segments)))
    cmd.extend(['-filter_complex', f'{inputs}concat=n={len(segments)}:v=1', '-fps_mode', 'passthrough'])
    cmd.extend(['-output_ts_offset', str(start_time), '-c:v', 'libx264', '-pix_fmt', 'yuv420p'])
    output_path = tmp_path / f'{uuid4()}.{extension}'
    cmd.extend(['-y', str(output_path)])
    av_utils.run_ffmpeg(cmd)
    return str(output_path)


def generate_tone_audio(tmp_path: Path, extension: str, start_time: float = 0.0) -> str:
    """Create a 2-second 440 Hz tone whose first sample is at start_time and return its path."""
    codec = 'libopus' if extension == 'webm' else 'flac'
    output_path = tmp_path / f'{uuid4()}.{extension}'
    cmd = ['-f', 'lavfi', '-i', 'sine=frequency=440:duration=2']
    cmd.extend(['-output_ts_offset', str(start_time), '-c:a', codec, '-y', str(output_path)])
    av_utils.run_ffmpeg(cmd)
    return str(output_path)


__IMAGE_FILES: list[str] = []
__IMAGE_FILES_WITH_BAD_IMAGE: list[str] = []


# Gets all image files in the test folder.
# The images will be returned in an order that: (1) is deterministic; (2) ensures that images
# of different modes appear early in the list; and (3) is appropriately randomized subject to
# these constraints.
def get_image_files(include_bad_image: bool = False) -> list[str]:
    global __IMAGE_FILES, __IMAGE_FILES_WITH_BAD_IMAGE  # noqa: PLW0603
    if not __IMAGE_FILES:
        img_files_path = TESTS_DIR / 'data' / 'imagenette2-160'
        glob_result = glob.glob(f'{img_files_path}/*.JPEG')
        glob_result.sort()
        assert len(glob_result) > 1000
        bad_image = next(f for f in glob_result if 'bad_image' in f)
        good_images = [(__image_mode(f), f) for f in glob_result if 'bad_image' not in f]
        # Group images by mode
        modes = sorted({mode for mode, _ in good_images})  # Ensure modes are in a deterministic order
        groups = [[f for mode, f in good_images if mode == mode_group] for mode_group in modes]
        # Sort and randomize the images in each group to ensure that the ordering is both
        # deterministic and not dependent on extrinsic characteristics such as filename
        for group in groups:
            group.sort()
            random.Random(4171780).shuffle(group)
        # Combine the groups in round-robin fashion to ensure that small initial segments
        # contain representatives from each group
        __IMAGE_FILES = list(more_itertools.roundrobin(*groups))
        __IMAGE_FILES_WITH_BAD_IMAGE = [bad_image, *__IMAGE_FILES]
    return __IMAGE_FILES_WITH_BAD_IMAGE if include_bad_image else __IMAGE_FILES


def inf_image_iterator(include_bad_image: bool = False) -> Iterator[PIL.Image.Image]:
    for f in itertools.cycle(get_image_files(include_bad_image)):
        yield PIL.Image.open(f)


def __image_mode(path: str) -> str:
    image = PIL.Image.open(path)
    try:
        return image.mode
    finally:
        image.close()


def get_multimedia_commons_video_uris(n: int = 10) -> list[str]:
    uri = 's3://multimedia-commons/data/videos/mp4/'
    return ObjectOps.list_uris(uri, n_max=n)


def get_audio_files(include_bad_audio: bool = False, extension: str | None = None) -> list[str]:
    audio_dir = TESTS_DIR / 'data' / 'audio'
    glob_result = glob.glob(f'{audio_dir}/*', recursive=True)
    if not include_bad_audio:
        glob_result = [f for f in glob_result if 'bad_audio' not in f]
    if extension is not None:
        glob_result = [f for f in glob_result if f.endswith(extension)]
    glob_result.sort()
    return glob_result


def get_audio_file(name: str) -> str | None:
    audio_dir = TESTS_DIR / 'data' / 'audio'
    file_path = audio_dir / name
    glob_result = glob.glob(f'{file_path}', recursive=True)
    glob_result.sort()
    return glob_result.pop(0) if len(glob_result) > 0 else None


def get_documents() -> list[str]:
    docs_dir = TESTS_DIR / 'data' / 'documents'
    glob_result = glob.glob(f'{docs_dir}/*', recursive=True)
    glob_result.sort()
    return glob_result


def get_csv_files() -> list[str]:
    csv_dir = TESTS_DIR / 'data' / 'csv'
    glob_result = glob.glob(f'{csv_dir}/*', recursive=True)
    glob_result.sort()
    return glob_result


def get_csv_file(name: str) -> str | None:
    csv_dir = TESTS_DIR / 'data' / 'csv'
    file_path = csv_dir / name
    glob_result = glob.glob(f'{file_path}', recursive=True)
    glob_result.sort()
    return glob_result.pop(0) if len(glob_result) > 0 else None


def get_json_files() -> list[str]:
    json_dir = TESTS_DIR / 'data' / 'json'
    glob_result = glob.glob(f'{json_dir}/*', recursive=True)
    glob_result.sort()
    return glob_result


def get_json_file(name: str) -> str | None:
    json_dir = TESTS_DIR / 'data' / 'json'
    file_path = json_dir / name
    glob_result = glob.glob(f'{file_path}', recursive=True)
    return glob_result.pop(0) if len(glob_result) > 0 else None


def get_sentences(n: int = 100) -> list[str]:
    path = glob.glob(f'{TESTS_DIR}/**/jeopardy.json', recursive=True)[0]
    with open(path, 'r', encoding='utf8') as f:
        questions_list = json.load(f)
    # this dataset contains \' around the questions
    return [q['question'].replace("'", '') for q in questions_list[:n]]


def assert_type_eq(col_type: ts.ColumnType, pxt_type: TypeForm) -> None:
    assert col_type == ts.ColumnType.normalize_type(pxt_type)


def typed_dict_fields(t: type) -> tuple[dict[str, ts.ColumnType], frozenset[str]]:
    """Resolve a TypedDict to (field_types, optional_keys). Optional keys are meaningful at the top level."""
    jt = ts.JsonType.from_python_type(t)
    assert isinstance(jt, ts.JsonType), t
    assert jt.type_schema is not None and isinstance(jt.type_schema.type_spec, dict), t
    return jt.type_schema.type_spec, jt.type_schema.optional_keys


def pydantic_model_fields(model: type) -> dict[str, ts.ColumnType]:
    """Per-field JsonType conversion of a Pydantic model, keyed by JSON key. Fields whose annotation can't be
    converted to a Pixeltable type are omitted (callers must declare them in overrides)."""
    assert issubclass(model, pydantic.BaseModel)
    out: dict[str, ts.ColumnType] = {}
    for name, info in model.model_fields.items():
        try:
            ct = ts.ColumnType.normalize_type(info.annotation)
        except Exception:
            continue
        out[info.alias or name] = ct
    return out


def sdk_type_conflicts(
    ours: ts.ColumnType,
    sdk: Any,
    path: str,
    optional: bool = False,
    synth: frozenset[str] = frozenset(),
    model: str = '',
) -> list[tuple[str, str]]:
    """The places where `ours` doesn't accept a value of the SDK annotation `sdk`, each as (conflict, the name of
    the SDK model that declares it).

    A union conflicts where any member does. A dict schema checks only the keys it declares, since undeclared keys
    are allowed, and requires each of its required keys, other than synth, in every SDK model. An optional key
    ignores null, since a path to it is nullable either way.
    """
    origin, args = typing.get_origin(sdk), typing.get_args(sdk)
    if origin is typing.Annotated:
        return sdk_type_conflicts(ours, args[0], path, optional, model=model)
    if origin in (typing.Union, types.UnionType):
        return [c for arg in args for c in sdk_type_conflicts(ours, arg, path, optional, model=model)]
    if sdk is type(None):
        return [] if optional or ours.nullable else [(f'{path}: ours={ours} is not nullable', model)]
    if isinstance(ours, ts.JsonType) and ours.type_schema is None:
        return []
    if origin is Literal:
        val_types = dict.fromkeys(type(val) for val in args)
        return [c for val_type in val_types for c in sdk_type_conflicts(ours, val_type, path, optional, model=model)]
    schema = ours.type_schema if isinstance(ours, ts.JsonType) else None
    if isinstance(sdk, type) and issubclass(sdk, pydantic.BaseModel):
        if schema is None or not isinstance(schema.type_spec, dict):
            return [(f'{path}: ours={ours} sdk={sdk.__name__}', model)]
        sdk_fields = {info.alias or name: info.annotation for name, info in sdk.model_fields.items()}
        conflicts = [
            (f'{path}.{key}: required by ours, absent from the SDK', sdk.__name__)
            for key in schema.type_spec
            if key not in schema.optional_keys and key not in synth and key not in sdk_fields
        ]
        for key, ours_type in schema.type_spec.items():
            if key in sdk_fields:
                conflicts.extend(
                    sdk_type_conflicts(
                        ours_type, sdk_fields[key], f'{path}.{key}', key in schema.optional_keys, model=sdk.__name__
                    )
                )
        return conflicts
    if origin is list:
        if schema is None or not isinstance(schema.type_spec, list):
            return [(f'{path}: ours={ours} sdk={sdk}', model)]
        item_types = [*schema.type_spec, *([schema.variadic_type] if schema.variadic_type is not None else [])]
        return [c for item_type in item_types for c in sdk_type_conflicts(item_type, args[0], f'{path}[]', model=model)]
    try:
        sdk_type = ts.ColumnType.normalize_type(sdk)
    except excs.Error:
        return [(f'{path}: ours={ours} sdk={sdk}', model)]
    if ours.is_supertype_of(sdk_type, ignore_nullable=True):
        return []
    return [(f'{path}: ours={ours} sdk={sdk_type}', model)]


def assert_sdk_mirrors(
    pairs: list[tuple[type, list[type[pydantic.BaseModel]]]], synth: frozenset[str] = frozenset()
) -> None:
    """Each TypedDict accepts every value of each of its SDK models, so its declared keys never lie about a
    response. Keys the SDK adds are not required: a path to an undeclared key is still `Json | None`.

    A declared type can't widen later without invalidating existing computed columns (a UDF's stored return type
    must stay a supertype of its current one), so a conflict means fixing the declaration and breaking them.
    """
    for ours, sdk_models in pairs:
        ours_type = ts.JsonType.from_python_type(ours)
        models_by_conflict: dict[str, dict[str, None]] = {}
        for sdk_model in sdk_models:
            for conflict, model in sdk_type_conflicts(ours_type, sdk_model, ours.__name__, synth=synth):
                models_by_conflict.setdefault(conflict, {})[model] = None
        conflicts = [f'{conflict} (in {", ".join(models)})' for conflict, models in models_by_conflict.items()]
        assert not conflicts, f'{ours.__name__} drifted from the SDK: ' + ', '.join(conflicts)


def assert_resultset_eq(
    r1: ResultSet, r2: ResultSet, compare_col_names: bool = False, compare_col_types: bool = True
) -> None:
    assert len(r1) == len(r2)
    assert len(r1.schema) == len(r2.schema)
    if compare_col_types:
        assert all(type1.matches(type2) for type1, type2 in zip(r1._schema.values(), r2._schema.values()))
    if compare_col_names:
        assert r1.schema.keys() == r2.schema.keys()
    for r1_col, r2_col in zip(r1.schema, r2.schema):
        assert_columns_eq(r1_col, r1._schema[r1_col], r1[r1_col], r2[r2_col])


def assert_columns_eq(col_name: str, col_type: ts.ColumnType, c1: list[Any], c2: list[Any]) -> None:
    mismatches = __find_column_mismatches(col_type, c1, c2)
    assert len(mismatches) == 0, __mismatch_err_string(col_name, c1, c2, mismatches)


def __find_column_mismatches(col_type: ts.ColumnType, s1: list[Any], s2: list[Any]) -> list[int]:
    """
    Find the first `limit` mismatches between two lists of values.
    """
    comparer = __COMPARERS.get(col_type._type, __equality_comparer)
    mismatches = []
    for i, (v1, v2) in enumerate(zip(s1, s2)):
        if (v1 is None) != (v2 is None) or (v1 is not None and not comparer(v1, v2)):
            mismatches.append(i)
    return mismatches


def __float_comparer(x: float, y: float) -> bool:
    return bool(np.isclose(x, y, equal_nan=True))


def __array_comparer(x: np.ndarray, y: np.ndarray) -> bool:
    return np.array_equal(x, y)


def __file_comparer(x: str, y: str) -> bool:
    return sha256sum(x) == sha256sum(y)


def __equality_comparer(x: Any, y: Any) -> bool:
    return x == y


# Hamming distance threshold (out of 64 bits) below which two perceptual hashes are considered the same image.
# A round-trip through lossy JPEG re-encoding usually leaves the pHash unchanged; a few bits of drift covers
# multi-generation re-encoding without admitting genuinely different images.
__IMAGE_PHASH_TOLERANCE = 4


def __image_comparer(x: PIL.Image.Image, y: PIL.Image.Image) -> bool:
    """Perceptual-hash comparison: tolerates lossy re-encoding (e.g. PIL images that have been round-tripped
    through JPEG inlining and back) while still rejecting visually distinct images."""
    import imagehash

    if x.size != y.size or x.mode != y.mode:
        return False
    return (imagehash.phash(x) - imagehash.phash(y)) <= __IMAGE_PHASH_TOLERANCE


def __json_comparer(x: Any, y: Any) -> bool:
    # compare any two images by perceptual hash regardless of PIL subclass: the same stored image comes back as
    # a different subclass depending on how it was materialized (a standalone column vs embedded in JSON)
    if isinstance(x, PIL.Image.Image) and isinstance(y, PIL.Image.Image):
        return __image_comparer(x, y)
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return set(x.keys()) == set(y.keys()) and all(__json_comparer(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(__json_comparer(a, b) for a, b in zip(x, y))
    if isinstance(x, float):
        return __float_comparer(x, y)
    if isinstance(x, np.ndarray):
        return __array_comparer(x, y)
    return x == y


__COMPARERS: dict[ts.ColumnType.Type, Callable[[Any, Any], bool]] = {
    ts.ColumnType.Type.FLOAT: __float_comparer,
    ts.ColumnType.Type.ARRAY: __array_comparer,
    ts.ColumnType.Type.JSON: __json_comparer,
    ts.ColumnType.Type.IMAGE: __image_comparer,
    ts.ColumnType.Type.VIDEO: __file_comparer,
    ts.ColumnType.Type.AUDIO: __file_comparer,
    ts.ColumnType.Type.DOCUMENT: __file_comparer,
}


def assert_dicts_eq(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Assert two dicts are equal, comparing arrays elementwise and floats with `np.isclose`."""
    assert __json_comparer(actual, expected), f'{actual!r} != {expected!r}'


def __mismatch_err_string(col_name: str, s1: list[Any], s2: list[Any], mismatches: list[int]) -> str:
    lines = [f'Column {col_name!r} does not match.']
    for i in mismatches[:5]:
        lines.append(f'Row {i}: {s1[i]} != {s2[i]}')
    if len(mismatches) > 5:
        lines.append(f'(... {len(mismatches) - 5} more mismatches)')
    return '\n'.join(lines)


def assert_table_metadata_eq(expected: dict[str, Any], actual: pxt.TableMetadata) -> None:
    """
    Assert that table metadata (user-facing metadata as returned by `tbl.get_metadata()`) matches the expected dict.
    `version_created` will be checked to be less than 1 minute ago; `id` is asserted to be a UUID but its value
    is not compared; the other fields will be checked for exact equality.
    """
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    actual_created_at: datetime.datetime = actual['version_created']
    assert (now - actual_created_at).total_seconds() <= 60
    assert isinstance(actual['id'], uuid.UUID)

    trimmed_actual = {k: v for k, v in actual.items() if k not in {'version_created', 'id'}}
    tc = TestCase()
    tc.maxDiff = 25_000
    tc.assertDictEqual(expected, trimmed_actual)


def assert_version_metadata_eq(expected: dict[str, Any], actual: pxt.VersionMetadata) -> None:
    """
    Assert that version metadata (user-facing metadata as returned by `tbl.get_versions()`) matches the expected dict.
    `created_at` will be checked to be less than 1 minute ago; the other fields will be checked for exact
    equality.
    """
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    actual_created_at: datetime.datetime = actual['created_at']
    assert (now - actual_created_at).total_seconds() <= 60

    trimmed_actual = {k: v for k, v in actual.items() if k != 'created_at'}
    tc = TestCase()
    tc.maxDiff = 25_000
    tc.assertDictEqual(expected, trimmed_actual)


def strip_lines(s: str) -> str:
    lines = s.split('\n')
    return '\n'.join(line.strip() for line in lines)


def skip_test_if_not_installed(*packages: str) -> None:
    for package in packages:
        if not Env.get().is_installed_package(package):
            pytest.skip(f'Package `{package}` is not installed.')


def skip_test_if_no_config(key: str, section: str = 'pixeltable') -> None:
    if not Config.get().get_string_value(key, section):
        pytest.skip(f'Configuration `{section}.{key}` is not set.')


def skip_test_if_not_in_path(*binaries: str) -> None:
    for binary in binaries:
        if shutil.which(binary) is None:
            pytest.skip(f'Binary `{binary}` is not in PATH.')


def skip_test_if_not_local(reason: str = 'Requires a local (file-backed) Pixeltable database.') -> None:
    if not Env.get().is_local:
        pytest.skip(reason)


def aux_db_name(suffix: str) -> str:
    """Return a db name unique to this test worker."""
    return f'{os.environ["PIXELTABLE_DB"]}_{suffix}'


def skip_test_if_no_client(client_name: str) -> None:
    try:
        _ = get_runtime().get_client(client_name)
    except pxt.Error as exc:
        pytest.skip(str(exc).splitlines()[0])


def skip_test_if_no_pxt_credentials() -> None:
    if management_client.configured_credential() is None:
        pytest.skip('No Pixeltable API key or sign-in is configured.')


def skip_test_if_no_aws_credentials() -> None:
    import boto3
    from botocore.exceptions import NoCredentialsError

    try:
        cl = boto3.client('s3')
        cl.list_buckets()
    except NoCredentialsError as exc:
        pytest.skip(str(exc).splitlines()[0])


def aws_client_error(code: str, status: int, message: str, headers: dict[str, str] | None = None) -> 'ClientError':
    """A botocore ClientError with the given AWS error code, HTTP status, message and response headers."""
    from botocore.exceptions import ClientError

    return ClientError(
        {
            'Error': {'Code': code, 'Message': message},
            'ResponseMetadata': {
                'RequestId': 'request-id',
                'HostId': 'host-id',
                'HTTPStatusCode': status,
                'HTTPHeaders': headers or {},
                'RetryAttempts': 0,
            },
        },
        'InvokeModel',
    )


_S3_PYTEST_RESOURCES = 's3://pxt-test/pytest-resources'


def ensure_s3_pytest_resources_access() -> None:
    """Skip if s3://pxt-test/pytest-resources is not reachable (no creds or no access)."""
    try:
        ObjectOps.validate_destination(_S3_PYTEST_RESOURCES)
    except Exception as exc:
        pytest.skip(f'S3 bucket not reachable or not configured: {exc}')


def validate_update_status(
    status: pxt.UpdateStatus,
    expected_rows: int | None = None,
    *,
    expected_row_counts: RowCountStats | None = None,
    expected_cascade_row_counts: RowCountStats | None = None,
) -> None:
    assert status.num_excs == 0
    if expected_rows is not None:
        assert status.num_rows == expected_rows, status
    if expected_row_counts is not None:
        assert status.row_count_stats == expected_row_counts, status
    if expected_cascade_row_counts is not None:
        assert status.cascade_row_count_stats == expected_cascade_row_counts, status


def run_workers(target: Callable[[int], None], n_threads: int) -> list[tuple[int, BaseException]]:
    """Run target(tid) on n_threads workers; return any exceptions raised."""
    errors: list[tuple[int, BaseException]] = []
    lock = threading.Lock()

    def runner(tid: int) -> None:
        try:
            target(tid)
        except BaseException as e:
            with lock:
                errors.append((tid, e))

    threads = [threading.Thread(target=runner, args=(i,)) for i in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return errors


def iceberg_catalog(warehouse_path: str | Path, name: str = 'pixeltable') -> 'SqlCatalog':
    """
    Instantiate a sqlite Iceberg catalog at the specified path. If no catalog exists, one will be created.
    """
    Env.get().require_package('pyiceberg')

    from pyiceberg.catalog.sql import SqlCatalog

    if isinstance(warehouse_path, str):
        warehouse_path = Path(warehouse_path)
    warehouse_path.mkdir(parents=True, exist_ok=True)
    return SqlCatalog(name, uri=f'sqlite:///{warehouse_path}/catalog.db', warehouse=f'file://{warehouse_path}')


def make_test_arrow_table(output_path: Path) -> str:
    import pyarrow as pa
    from pyarrow import parquet

    float_array = [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0], [1000.0, 2000.0], [10000.0, 20000.0]]
    value_dict: dict[str, list] = {
        'c_id': [1, 2, 3, 4, 5],
        'c_int64': [-10, -20, -30, -40, None],
        'c_int32': [-1, -2, -3, -4, None],
        'c_float32': [1.1, 2.2, 3.3, 4.4, None],
        'c_string': ['aaa', 'bbb', 'ccc', 'ddd', None],
        'c_boolean': [True, False, True, False, None],
        'c_timestamp': [
            datetime.datetime(2012, 1, 1, 12, 0, 0, 25),
            datetime.datetime(2012, 1, 2, 12, 0, 0, 25),
            datetime.datetime(2012, 1, 3, 12, 0, 0, 25),
            datetime.datetime(2012, 1, 4, 12, 0, 0, 25),
            None,
        ],
        'c_uuid': [uuid.uuid4().bytes, uuid.uuid4().bytes, uuid.uuid4().bytes, uuid.uuid4().bytes, None],
        'c_binary': [b'abc', b'\x03\x05\xfe', b'ghi', b'jkl', None],
        # The pyarrow fixed_shape_tensor type does not support NULLs (currently can write them but not read them)
        # So, no nulls in this column
        'c_array_float32': float_array,
    }

    arr_size = len(float_array[0])
    tensor_type = pa.fixed_shape_tensor(pa.float32(), (arr_size,))

    fields = [
        ('c_id', pa.int32()),
        ('c_int64', pa.int64()),
        ('c_int32', pa.int32()),
        ('c_float32', pa.float32()),
        ('c_string', pa.string()),
        ('c_boolean', pa.bool_()),
        ('c_timestamp', pa.timestamp('us')),
        ('c_uuid', pa.uuid()),
        ('c_binary', pa.binary()),
        ('c_array_float32', tensor_type),
    ]
    schema = pa.schema(fields)  # type: ignore[arg-type]

    test_table = pa.Table.from_pydict(value_dict, schema=schema)
    table_path = str(output_path / 'test.parquet')
    parquet.write_table(test_table, table_path)
    # read it back and verify the tables match
    read_table = parquet.read_table(table_path)
    assert read_table.num_rows == test_table.num_rows
    assert set(read_table.column_names) == set(test_table.column_names)
    assert read_table.schema.equals(test_table.schema)
    assert read_table.equals(test_table)
    return table_path


def reload_catalog(reload: bool = True) -> None:
    if not reload:
        return
    reset_runtime()
    pxt.init()


def reload_env() -> None:
    """Re-read the config file and rebuild the Env from it, keeping the configured database."""
    reset_runtime()
    Config.init(reinit=True, project_root=Config.get().project_root)
    Env._init_env()
    FileCache.init()


@contextmanager
def capture_console_output(match: str | None = None) -> Iterator[StringIO]:
    pxt_logger = logging.getLogger('pixeltable')
    try:
        sio = StringIO()
        handler = ConsoleOutputHandler(stream=sio)
        handler.setLevel(10)
        handler.addFilter(ConsoleMessageFilter())
        pxt_logger.addHandler(handler)
        yield sio
        if match is not None:
            contents = sio.getvalue()
            assert re.search(match, contents) is not None, (
                f'Console output did not match.\nRegex: {match!r}\nActual: {contents}'
            )
    finally:
        pxt_logger.removeHandler(handler)
        sio.flush()


# Mock UDF for testing LLM tool invocations
@pxt.udf
def stock_price(ticker: str) -> float:
    """
    Get today's stock price for a given ticker symbol.

    Args:
        ticker - The ticker symbol of the stock to look up.
    """
    if ticker == 'NVDA':
        return 131.17
    elif ticker == 'UAL':
        return 82.88
    else:
        # Return 0.0 instead of None, to distinguish between these two cases: the tool not being called, and the tool
        # being called on a symbol other than NVDA/UAL
        return 0.0


# Local path to a sample image to use in tests. Use it whenever possible instead of fetching files over the network.
SAMPLE_IMAGE_FILE_PATH = str(TESTS_DIR.parent / 'docs' / 'resources' / 'images' / '000000000009.jpg')
SAMPLE_IMAGE_URL = 'https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/resources/images/000000000009.jpg'


class ReloadTester:
    """Utility to verify that queries return identical results after a catalog reload"""

    query_info: list[tuple[dict[str, Any], ResultSet]]  # list of (query.as_dict(), query.collect())
    _has_proxy_query: bool  # set when a captured query runs against a delegated (proxied) catalog

    def __init__(self) -> None:
        self.query_info = []
        self._has_proxy_query = False

    def clear(self) -> None:
        self.query_info = []
        self._has_proxy_query = False

    def run_query(self, query: pxt.Query) -> ResultSet:
        query_dict = query.as_dict()
        result_set = query.collect()
        self.query_info.append((query_dict, result_set))
        if not query._from_clause.is_local:
            self._has_proxy_query = True
        return result_set

    def run_reload_test(self, clear: bool = True) -> None:
        if self._has_proxy_query:
            # reload semantics for delegated (proxied) tables are not implemented yet; skip for now
            if clear:
                self.clear()
            return
        reload_catalog()
        assert len(self.query_info) > 0, 'No queries in ReloadTester!'
        # enumerate(): the list index is useful for debugging
        for idx, (query_dict, result_set) in enumerate(self.query_info):

            @retry_md_read_loop()
            def query_from_dict() -> pxt.Query:
                return pxt.Query.from_dict(query_dict)

            query = query_from_dict()

            new_result_set = query.collect()
            try:
                assert_resultset_eq(result_set, new_result_set, compare_col_names=True)
            except Exception as e:
                s = f'Reload test failed for query:\nIndex: {idx}\n{query}\n{e}'
                raise RuntimeError(s) from e
        if clear:
            self.clear()


def rerun(**kwargs: Any) -> Callable:
    from .conftest import DO_RERUN

    if 'condition' in kwargs:
        kwargs['condition'] = DO_RERUN and kwargs['condition']
    else:
        kwargs['condition'] = DO_RERUN
    if 'only_rerun' not in kwargs:
        # Set this to an explicit empty list to override the global default in cases where the @rerun decorator is used
        kwargs['only_rerun'] = []
    return pytest.mark.flaky(**kwargs)


# Error patterns that indicate a transient network/service problem rather than a genuine test failure. Tests that hit
# external services (remote APIs, model/dataset downloads, cloud object stores) should be retried when they fail with
# one of these. Matched as substrings against the failure message.
NETWORK_ERROR_PATTERNS = [
    '429',
    '503',
    'Too Many Requests',
    'Connection reset',
    'Connection aborted',
    'Service unavailable',
    'timed out',
    'Timeout',
    'ExternalServiceError',
    'URLError',
    'Remote end closed connection',
]


def rerun_on_network_error(reruns: int = 3, reruns_delay: int = 15, **kwargs: Any) -> Callable:
    """Rerun a test that fails due to a transient network/service error."""
    return rerun(reruns=reruns, reruns_delay=reruns_delay, only_rerun=NETWORK_ERROR_PATTERNS, **kwargs)


# This will be set to True if the tests are running in a CI environment.
IN_CI = bool(os.environ.get('PXTTEST_IN_CI'))

# The OS id (e.g., 'unbuntu-latest') on which the tests are running in CI, or None if not in CI.
CI_OS = os.environ.get('PXTTEST_CI_OS')


class DummyIteratorOut(TypedDict):
    out1: str
    out2: int


@pxt.iterator
class DummyIterator(pxt.PxtIterator[DummyIteratorOut]):
    count: int
    limit: int

    def __init__(self, limit: int) -> None:
        self.count = 0
        self.limit = limit

    def __next__(self) -> DummyIteratorOut:
        if self.count >= self.limit:
            raise StopIteration
        result = DummyIteratorOut(out1=f'str{self.count}', out2=self.count)
        self.count += 1
        return result


class DummyIterator2Out(TypedDict):
    out1: str
    out3: int


@pxt.iterator
class DummyIterator2(pxt.PxtIterator[DummyIterator2Out]):
    count: int
    limit: int

    def __init__(self, limit: int) -> None:
        self.count = 0
        self.limit = limit

    def __next__(self) -> DummyIterator2Out:
        if self.count >= self.limit:
            raise StopIteration
        result = DummyIterator2Out(out1=f'str{self.count}', out3=self.count)
        self.count += 1
        return result


def _process_lifetime_loop_ids() -> set[int]:
    """The ids of the event loops that a third-party library keeps open for as long as the process runs.

    lancedb.background_loop starts a loop when the module is imported and offers no way to close it, so a
    worker that imported lancedb has one open loop that no teardown can account for.
    """
    module = sys.modules.get('lancedb.background_loop')
    if module is None:
        return set()
    loop = getattr(module.LOOP, 'loop', None)
    return set() if loop is None else {id(loop)}


def open_async_resources() -> list[str]:
    """Describes every event loop and HTTP client session that is still open, one string each.

    An async client or an event loop that is dropped rather than closed holds on to its sockets until GC
    gets to it, at which point closing them raises 'Event loop is closed' from a destructor. Anything
    reported here after a teardown is such a leak.
    """
    gc.collect()
    ignored_loop_ids = _process_lifetime_loop_ids()
    resources: list[str] = []
    httpx2 = sys.modules.get('httpx2')  # optional dependency
    for obj in gc.get_objects():
        if isinstance(obj, asyncio.AbstractEventLoop) and not obj.is_closed() and id(obj) not in ignored_loop_ids:
            resources.append(f'event loop {type(obj).__name__} at {id(obj):#x}')
        elif isinstance(obj, aiohttp.ClientSession) and not obj.closed:
            resources.append(f'aiohttp session at {id(obj):#x}')
        elif isinstance(obj, httpx.AsyncClient) and not obj.is_closed:
            resources.append(f'httpx client at {id(obj):#x}')
        elif httpx2 is not None and isinstance(obj, httpx2.AsyncClient) and not obj.is_closed:
            resources.append(f'httpx2 client at {id(obj):#x}')
    return resources


def validate_async_teardown() -> None:
    """Retires this thread's runtime and asserts that it left no event loop or HTTP client session open."""
    reset_runtime()
    resources = open_async_resources()
    assert len(resources) == 0, 'async resources left open:\n  ' + '\n  '.join(resources)


def list_store_indexes(t: pxt.Table) -> list[str]:
    """Return all index names in the store for the given table."""
    sa_tbl_name = t._tbl_version.get().store_tbl._storage_name()
    with get_runtime().begin_xact() as conn:
        result = conn.execute(
            sql.text(f"SELECT indexname FROM pg_indexes WHERE tablename = '{sa_tbl_name}'")
        ).fetchall()
    return [row[0] for row in result]


def check_media_store_count(
    tbl: pxt.Table,
    expected_count: int,
    db_root: DatabaseRoot,
    *,
    tbl_version: int | None = None,
    default_input_dest: bool = False,
    default_output_dest: bool = False,
) -> None:
    """Assert the number of media objects stored for tbl, where that store can be read.

    A cloud database's media store lives in its own container, unreachable from the test process, so the check
    is skipped in that mode.
    """
    if db_root.is_cloud:
        # TODO: We should find a way to assert this [PXT-1313].
        return  # media store not reachable; don't assert anything

    actual: int
    catalog_uri = tbl._tbl_path.catalog_uri
    if catalog_uri.db is None:
        # in-process catalog: count in this process's media store
        actual = ObjectOps.count(
            tbl._id, tbl_version, default_input_dest=default_input_dest, default_output_dest=default_output_dest
        )
    else:
        # hosted catalog: the objects live in the daemon's media store. The tests use the default media config,
        # where both the input and output dest are the daemon's home media dir, so count there directly.
        actual = ObjectOps.count(
            tbl._id, tbl_version, dest=str(proxy_daemon.proxy_home(tbl._tbl_path.catalog_uri.db) / 'media')
        )

    assert actual == expected_count, f'expected {expected_count} media objects, found {actual}'


def home_bucket_uri(catalog_path: str) -> str:
    """The home bucket of the hosted database holding catalog_path, as stored media urls spell it."""
    catalog = PxtPath.parse(catalog_path, allow_empty_path=True)
    assert catalog.org is not None and catalog.db is not None, catalog_path
    return f'pxt://{catalog.org}:{catalog.db}/buckets/home'


def assert_image_bytes(data: bytes, *, size: tuple[int, int] | None = None) -> None:
    """Decode data as an image; optionally assert dimensions."""
    PIL.Image.open(io.BytesIO(data)).verify()  # raises on truncated/corrupt
    if size is not None:
        assert PIL.Image.open(io.BytesIO(data)).size == size


def assert_video_bytes(data: bytes, *, width: int | None = None, height: int | None = None) -> None:
    """Decode data as video; optionally assert frame dimensions."""
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        if width is not None:
            assert stream.codec_context.width == width, (stream.codec_context.width, width)
        if height is not None:
            assert stream.codec_context.height == height, (stream.codec_context.height, height)


def assert_audio_bytes(data: bytes, *, duration_s: float | None = None, tol: float = 0.1) -> None:
    """Decode data as audio; optionally assert duration in seconds within tol."""
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.audio[0]
        if duration_s is not None:
            actual = float(stream.duration * stream.time_base)
            assert abs(actual - duration_s) <= tol, (actual, duration_s)


def fetch_presigned(url: str, expires_s: int, host_suffix: str) -> bytes:
    """Fetch a presigned URL of an object and return its bytes.

    Asserts that the URL points at a host under host_suffix, was signed for expires_s seconds, is fetchable without
    credentials, and is refused once its signature is stripped.
    """
    parsed = urllib.parse.urlparse(url)
    assert parsed.scheme == 'https', url
    assert parsed.hostname is not None and parsed.hostname.endswith(host_suffix), url
    query = urllib.parse.parse_qs(parsed.query)
    if 't' in query:
        # a storage edge token, t=<expiry>.<hmac>, has an absolute expiry: allow for the time since signing
        expiry = int(query['t'][0].split('.')[0])
        assert abs(expiry - (time.time() + expires_s)) <= 300, url
    else:
        assert query.get('X-Amz-Expires') == [str(expires_s)], url
    resp = httpx.get(url, timeout=30)
    assert resp.status_code == 200, resp.text
    unsigned = httpx.get(parsed._replace(query='').geturl(), timeout=30)
    # R2 answers a request that carries no signature with 400 InvalidArgument (Authorization); S3 and the storage
    # edge with 403
    assert unsigned.status_code in (400, 401, 403), (unsigned.status_code, unsigned.text)
    return resp.content


def _proxy_temp_store_count(db: str) -> int:
    """Count the objects in the proxy daemon's temp store, which is a per-process directory under its tmp dir."""
    tmp_dir = proxy_daemon.proxy_home(db) / 'tmp'
    if not tmp_dir.is_dir():
        return 0
    return sum(LocalStore(path).count(None) for path in tmp_dir.iterdir() if path.is_dir())


def get_temp_store_count(tbl: pxt.Table, db_root: DatabaseRoot) -> int:
    """Count the objects in the temp store of the catalog tbl lives in."""
    if db_root.is_cloud:
        return 0  # temp store not reachable

    catalog_uri = tbl._tbl_path.catalog_uri
    if catalog_uri.db is None:
        return TempStore.count()
    else:
        return _proxy_temp_store_count(catalog_uri.db)


def check_temp_store_count(tbl: pxt.Table, expected_count: int, db_root: DatabaseRoot) -> None:
    """Count the objects in the temp store of the catalog tbl lives in."""
    if db_root.is_cloud:
        # TODO: We should find a way to assert this [PXT-1313].
        return  # temp store not reachable; don't assert anything

    actual: int
    catalog_uri = tbl._tbl_path.catalog_uri
    if catalog_uri.db is None:
        actual = TempStore.count()
    else:
        actual = _proxy_temp_store_count(catalog_uri.db)

    assert actual == expected_count, f'expected {expected_count} temp objects, found {actual}'


def validate_repr(t: Any, expected: str) -> None:
    def cleanup(r: str) -> str:
        r = re.sub(r'-{3,}', '---', r)  # normalize separator lines
        r = re.sub(r'\.{3,}', '...', r)
        return re.sub(r'\s+', ' ', r).strip()  # normalize whitespace

    assert cleanup(repr(t)) == cleanup(expected), f'Expected repr: {expected}, actual: {t!r}'
    t._repr_html_()  # TODO: Is there a good way to test this output?


@pxt.udf
def dummy_embedding(text: str, n: int) -> pxt.Array[(None,), np.float32]:
    if 'zero' in text:
        arr = np.zeros((n,), dtype=np.float32)
        arr[n // 2 :] = 1
        return arr
    if 'one' in text:
        arr = np.zeros((n,), dtype=np.float32)
        arr[: n // 2] = 1
        return arr
    return np.random.rand(n).astype(np.float32)


@dummy_embedding.overload
def _(img: PIL.Image.Image, n: int) -> pxt.Array[(None,), np.float32]:
    return np.random.rand(n).astype(np.float32)


@dummy_embedding.conditional_return_type
def _(n: int) -> ts.ArrayType:
    return ts.ArrayType((n,), dtype=np.dtype('float32'), nullable=False)


# A deterministic, download-free embedding used in place of HuggingFace models (clip, sentence_transformer) in tests
# that exercise embedding-index machinery rather than real-model semantics. It is multimodal -- text is mapped via
# character n-gram hashing and images via grayscale downsampling, both into the same fixed-dimensional space -- so it
# is a drop-in for clip (used as both image_embed and string_embed) as well as for string-only embeddings. Identical
# inputs produce identical vectors, so retrieving an item by querying with itself is exact. It does NOT model
# cross-modal or lexically-independent semantics; tests that assert those use the real models, marked
# skip_merge_queue.

LOCAL_EMBED_DIM = 512  # matches openai/clip-vit-base-patch32; bind via local_embedding.using(dim=...)


def _local_text_vec(text: str, dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    t = (text or '').lower()
    tokens = list(t) + [t[i : i + 3] for i in range(len(t) - 2)]  # unigrams + character trigrams
    for tok in tokens:
        v[int.from_bytes(hashlib.sha1(tok.encode('utf-8')).digest()[:4], 'big') % dim] += 1.0
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


def _local_image_vec(image: PIL.Image.Image, dim: int) -> np.ndarray:
    side = math.isqrt(dim)
    grid = image.convert('L').resize((-(-dim // side), side))  # downsample to a grid of >= dim pixels
    v = np.asarray(grid, dtype=np.float32).reshape(-1)[:dim]
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


@pxt.udf
def local_embedding(text: str, *, dim: int = LOCAL_EMBED_DIM) -> pxt.Array[(None,), np.float32]:
    return _local_text_vec(text, dim)


@local_embedding.overload
def _(image: PIL.Image.Image, *, dim: int = LOCAL_EMBED_DIM) -> pxt.Array[(None,), np.float32]:
    return _local_image_vec(image, dim)


@local_embedding.conditional_return_type
def _(dim: int) -> ts.ArrayType:
    return ts.ArrayType((dim,), dtype=np.dtype('float32'), nullable=False)


def btree_idxs(t: pxt.Table) -> dict[str, str]:
    """The names of `t`'s B-tree indexes, mapped to the column each one indexes."""
    btree_md = [info for info in t.get_metadata()['indexes'].values() if info['index_type'] == 'btree']
    assert all(len(info['columns']) == 1 for info in btree_md)
    return {info['name']: info['columns'][0] for info in btree_md}


def schema_from_tbl_md(metadata: pxt.TableMetadata) -> dict[str, str]:
    # Return a dict of schema information about that table that is invariant of table path and version history.
    return {
        'kind': metadata['kind'],
        'comment': metadata['comment'],
        'custom_metadata': metadata['custom_metadata'],
        'media_validation': metadata['media_validation'],
        'primary_key': metadata['primary_key'],
        'iterator_call': metadata['iterator_call'],
        'columns': {
            name: {
                'type_': info['type_'],
                'is_stored': info['is_stored'],
                'is_primary_key': info['is_primary_key'],
                'media_validation': info['media_validation'],
                'is_computed': info['is_computed'],
                'computed_with': info['computed_with'],
                'is_builtin': info['is_builtin'],
                'comment': info['comment'],
                'custom_metadata': info['custom_metadata'],
                'is_iterator_col': info['is_iterator_col'],
                'destination': info['destination'],
            }
            for name, info in metadata['columns'].items()
        },
        'indexes': metadata['indexes'],
    }


class RecordingSubscriber(telemetry.Subscriber):
    """Records every hook invocation; span tokens are dict records linked by id."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self.events: list[tuple[Any, str, dict[str, Any]]] = []
        self.counter_adds: list[tuple[telemetry.Counter, int | float, dict[str, Any]]] = []
        self.histogram_records: list[tuple[telemetry.Histogram, int | float, dict[str, Any]]] = []
        self.ctx_restores: list[Any] = []
        self.ctx_exits: list[Any] = []

    def on_span_start(self, name: str, parent_token: Any, attrs: dict[str, Any] | None, set_current: bool) -> Any:
        record: dict[str, Any] = {
            'id': len(self.spans),
            'name': name,
            'parent_id': parent_token['id'] if parent_token is not None else None,
            'attrs': attrs,
            'set_current': set_current,
            'ended': False,
            'exc': None,
            'end_attrs': None,
        }
        self.spans.append(record)
        return record

    def on_span_end(self, token: Any, exc: BaseException | None, attrs: dict[str, Any] | None) -> None:
        token['ended'] = True
        token['exc'] = exc
        token['end_attrs'] = attrs

    def on_event(self, token: Any, name: str, attrs: dict[str, Any]) -> None:
        self.events.append((token, name, attrs))

    def on_counter_add(self, counter: telemetry.Counter, value: int | float, attrs: dict[str, Any]) -> None:
        self.counter_adds.append((counter, value, attrs))

    def on_histogram_record(self, histogram: telemetry.Histogram, value: int | float, attrs: dict[str, Any]) -> None:
        self.histogram_records.append((histogram, value, attrs))

    def capture_context(self) -> Any:
        return 'ctx'

    def restore_context(self, ctx: Any) -> Any:
        self.ctx_restores.append(ctx)
        return 'token'

    def exit_context(self, token: Any) -> None:
        self.ctx_exits.append(token)

    def find(self, name: str) -> dict[str, Any]:
        matches = [s for s in self.spans if s['name'] == name]
        assert len(matches) == 1, f'expected exactly one span named {name!r}, got {len(matches)}'
        return matches[0]

    def counter_total(self, counter: telemetry.Counter) -> int | float:
        """The sum of all values added to `counter` since this subscriber was subscribed."""
        return sum(value for c, value, _ in self.counter_adds if c is counter)


@contextmanager
def record_telemetry(span_level: int = telemetry.INFO) -> Iterator[RecordingSubscriber]:
    """Record the telemetry emitted inside the block, with spans at `span_level` and above."""
    recorder = RecordingSubscriber()
    SubscriberRegistry.get().subscribe(recorder)
    telemetry.set_span_level(span_level)
    try:
        yield recorder
    finally:
        SubscriberRegistry.get().unsubscribe(recorder)
        telemetry.set_span_level(telemetry.INFO)
        # a block failing between span_start(set_current=True) and span_end would leak the ambient span into
        # subsequent tests
        telemetry._current_span.set(None)
