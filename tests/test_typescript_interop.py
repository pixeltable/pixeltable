"""The Python SDK and the TypeScript SDK on one database: each reads what the other writes, through a local proxy.

Node runs the TypeScript from a copy of the SDK's sources, with wrappers generated for this checkout's functions.
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import uuid
from typing import Any

import pytest

import pixeltable as pxt

from .utils import DatabaseRoot

REPO = pathlib.Path(__file__).parent.parent
SDK = REPO / 'packages' / 'typescript-sdk'
# the TypeScript SDK's floor, as in pixeltable/catalog/model/typescript.py
NODE_MIN_VERSION = (22, 19)

pytestmark = pytest.mark.db_roots('proxy', reason='the TypeScript SDK reaches a database through a proxy')


def _node() -> str | None:
    node = shutil.which('node')
    if node is None:
        return None
    version = subprocess.run([node, '--version'], capture_output=True, text=True, check=False).stdout.strip()
    m = re.match(r'v(\d+)\.(\d+)', version)
    return node if m is not None and (int(m[1]), int(m[2])) >= NODE_MIN_VERSION else None


@pytest.fixture(scope='session')
def ts_sdk(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A copy of the SDK's sources with the generated wrappers, which Node runs as they are."""
    if _node() is None:
        pytest.skip(f'needs Node.js {".".join(map(str, NODE_MIN_VERSION))} or later on PATH')
    dest = tmp_path_factory.mktemp('typescript-sdk')
    shutil.copytree(SDK / 'src', dest / 'src', ignore=shutil.ignore_patterns('generated'))
    shutil.copy(SDK / 'package.json', dest / 'package.json')
    # in a process of its own, whose registry holds the built-in functions and nothing that a test registered
    generate = (
        'import pathlib, sys\n'
        'from tool.generate_ts_functions import SDK_SRC, generate\n'
        'for path, content in generate().items():\n'
        '    out = pathlib.Path(sys.argv[1]) / path.relative_to(SDK_SRC)\n'
        '    out.parent.mkdir(parents=True, exist_ok=True)\n'
        "    out.write_text(content, encoding='utf-8')\n"
    )
    subprocess.run([sys.executable, '-c', generate, str(dest / 'src')], cwd=REPO, check=True)
    return dest


def run_ts(sdk: pathlib.Path, body: str, target: str) -> Any:
    """Runs body as a TypeScript module, with `pxt` as the SDK and `target` as the database, and returns the JSON of
    its last line of output."""
    script = sdk / f'script_{uuid.uuid4().hex}.ts'
    script.write_text(
        f"import * as pxt from './src/index.ts';\nconst target = {json.dumps(target)};\n{body}\n", encoding='utf-8'
    )
    node = _node()
    assert node is not None
    proc = subprocess.run(
        [node, '--disable-warning=ExperimentalWarning', str(script)],
        capture_output=True,
        text=True,
        env=os.environ,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


class TestTypescriptInterop:
    def test_rows_both_ways(self, db_root: DatabaseRoot, ts_sdk: pathlib.Path) -> None:
        """TypeScript reads the rows Python wrote, then writes rows that Python reads, computed columns included."""
        t = pxt.create_table(db_root.make_catalog_path('films'), {'title': pxt.String, 'year': pxt.Int})
        t.add_computed_column(upper=t.title.upper())
        t.insert([{'title': 'Heat', 'year': 1995}, {'title': 'Arrival', 'year': 2016}])

        seen = run_ts(
            ts_sdk,
            """
            const t = await pxt.getTable(`${target}/films`);
            const before = await t.select({ title: t.title, upper: t.upper }).orderBy(t.year).collect();
            await t.insert([{ title: 'Primer', year: 2004 }]);
            await t.update({ year: t.year.add(1) }, t.title.eq('Heat'));
            await t.delete(t.title.eq('Arrival'));
            console.log(JSON.stringify(before));
            """,
            db_root.base_uri,
        )
        assert seen == [{'title': 'Heat', 'upper': 'HEAT'}, {'title': 'Arrival', 'upper': 'ARRIVAL'}]
        rows = list(t.select(t.title, t.year, t.upper).order_by(t.year).collect())
        assert rows == [
            {'title': 'Heat', 'year': 1996, 'upper': 'HEAT'},
            {'title': 'Primer', 'year': 2004, 'upper': 'PRIMER'},
        ]

    def test_snapshots(self, db_root: DatabaseRoot, ts_sdk: pathlib.Path) -> None:
        """A snapshot reads the rows of its version, whether or not it has columns of its own."""
        live = pxt.create_table(db_root.make_catalog_path('live'), {'x': pxt.Int})
        live.insert(x=1)
        pxt.create_snapshot(db_root.make_catalog_path('pure'), live)
        pxt.create_snapshot(db_root.make_catalog_path('extended'), live, additional_columns={'y': live.x * 10})
        live.insert(x=2)

        seen = run_ts(
            ts_sdk,
            """
            const rows = async (name: string) => (await pxt.getTable(`${target}/${name}`)).collect();
            const seen = { live: await rows('live'), pure: await rows('pure'), extended: await rows('extended') };
            console.log(JSON.stringify(seen));
            """,
            db_root.base_uri,
        )
        assert sorted(seen['live'], key=lambda r: r['x']) == [{'x': 1}, {'x': 2}]
        assert seen['pure'] == [{'x': 1}]
        assert seen['extended'] == [{'x': 1, 'y': 10}]
