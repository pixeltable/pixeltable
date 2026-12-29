"""Models from a TypeScript schema file, replayed through the Python DSL.

The tests feed in the data that the TypeScript SDK's exportModels() prints; Node evaluates a schema file only when the
CLI reads one.
"""

import datetime
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

import numpy as np
import PIL.Image
import pytest

import pixeltable as pxt
from pixeltable.catalog.model import typescript
from pixeltable.service import proxy_protocol

from .utils import DatabaseRoot, get_image_files, pxt_raises

_FILMS_COLUMNS: list[list[Any]] = [
    ['title', {'type': {'type': 'string', 'nullable': False}}],
    ['year', {'type': {'type': 'int', 'nullable': False}}],
    ['budget', {'type': {'type': 'float', 'nullable': True}}],
    ['revenue', {'type': {'type': 'float', 'nullable': True}, 'comment': 'worldwide gross'}],
    ['title_upper', {'value': {'method': 'upper', 'on': {'col': 'title'}, 'args': [], 'kwargs': {}}}],
    ['title_len', {'value': {'method': 'len', 'on': {'col': 'title_upper'}, 'args': [], 'kwargs': {}}}],
    ['profit', {'value': {'op': 'sub', 'args': [{'col': 'revenue'}, {'col': 'budget'}]}}],
    ['margin', {'value': {'op': 'div', 'args': [{'col': 'profit'}, {'col': 'budget'}]}}],
    ['is_hit', {'value': {'op': 'gt', 'args': [{'col': 'margin'}, 1]}}],
    ['decade', {'value': {'op': 'mul', 'args': [{'op': 'floorDiv', 'args': [{'col': 'year'}, 10]}, 10]}}],
    [
        'label',
        {
            'value': {
                'call': 'pixeltable.functions.string.format',
                'args': ['{0} ({1})', {'col': 'title'}, {'col': 'year'}],
                'kwargs': {},
            }
        },
    ],
]


def _export(columns: list[list[Any]]) -> dict[str, Any]:
    return {'v': 1, 'models': [{'cls': 'Films', 'name': 'films', 'options': {}, 'columns': columns, 'indexes': []}]}


class TestTypescriptModels:
    def test_computed_columns(self, db_root: DatabaseRoot) -> None:
        root = db_root.make_catalog_path('')
        diffs = typescript.models_from_export(_export(_FILMS_COLUMNS), module='app').update_all(root)
        assert diffs['films'].resolution == 'create'

        t = pxt.get_table(db_root.make_catalog_path('films'))
        assert t.get_metadata()['columns']['revenue']['comment'] == 'worldwide gross'
        t.insert(
            [
                {'title': 'Arrival', 'year': 2016, 'budget': 50.0, 'revenue': 200.0},
                {'title': 'Primer', 'year': 2004, 'budget': 0.5, 'revenue': 1.0},
            ]
        )
        rows = list(
            t.select(t.title_upper, t.title_len, t.profit, t.margin, t.is_hit, t.decade, t.label)
            .order_by(t.year)
            .collect()
        )
        assert rows == [
            {
                'title_upper': 'PRIMER',
                'title_len': 6,
                'profit': 0.5,
                'margin': 1.0,
                'is_hit': False,
                'decade': 2000,
                'label': 'Primer (2004)',
            },
            {
                'title_upper': 'ARRIVAL',
                'title_len': 7,
                'profit': 150.0,
                'margin': 3.0,
                'is_hit': True,
                'decade': 2010,
                'label': 'Arrival (2016)',
            },
        ]

        # the same export again leaves the table up to date
        again = typescript.models_from_export(_export(_FILMS_COLUMNS), module='app')
        assert again.get_model_diff(root)['films'].resolution == 'up_to_date'

    def test_function_calls(self, db_root: DatabaseRoot) -> None:
        """The calls that the SDK's generated wrappers make: options as keyword arguments, functions by their paths."""
        columns = [
            ['title', {'type': {'type': 'string', 'nullable': False}}],
            ['year', {'type': {'type': 'int', 'nullable': False}}],
            ['budget', {'type': {'type': 'float', 'nullable': True}}],
            ['rounded', {'value': {'method': 'round', 'on': {'col': 'budget'}, 'args': [], 'kwargs': {'digits': 1}}}],
            # a Float method applies to an Int, as in Python
            ['year_sqrt', {'value': {'method': 'sqrt', 'on': {'col': 'year'}, 'args': [], 'kwargs': {}}}],
            [
                'has_a',
                {'value': {'method': 'contains', 'on': {'col': 'title'}, 'args': ['A'], 'kwargs': {'case': False}}},
            ],
            ['words', {'value': {'method': 'split', 'on': {'col': 'title'}, 'args': [], 'kwargs': {'sep': ' '}}}],
            # a dict that holds an expression, which the SDK sends for an object that holds one
            [
                'payload',
                {
                    'value': {
                        'call': 'pixeltable.functions.json.dumps',
                        'args': [{'dict': {'title': {'col': 'title'}, 'tags': {'lit': ['a'], 'type': 'json'}}}],
                        'kwargs': {},
                    }
                },
            ],
            [
                'budget_or_zero',
                {
                    'value': {
                        'call': 'pixeltable.functions.globals.coalesce',
                        'args': [{'col': 'budget'}, 0.0],
                        'kwargs': {},
                    }
                },
            ],
        ]
        root = db_root.make_catalog_path('')
        typescript.models_from_export(_export(columns), module='app').update_all(root)

        t = pxt.get_table(db_root.make_catalog_path('films'))
        schema = t.get_metadata()['columns']
        assert schema['rounded']['type_'] == 'Float | None'
        assert schema['budget_or_zero']['type_'] == 'Float'
        t.insert(
            [{'title': 'Blade Runner', 'year': 1982, 'budget': 28.04}, {'title': 'Up', 'year': 2009, 'budget': None}]
        )
        rows = list(
            t.select(t.rounded, t.year_sqrt, t.has_a, t.words, t.payload, t.budget_or_zero).order_by(t.year).collect()
        )
        assert [(r['rounded'], r['has_a'], r['words'], r['budget_or_zero']) for r in rows] == [
            (28.0, True, ['Blade', 'Runner'], 28.04),
            (None, False, ['Up'], 0.0),
        ]
        assert json.loads(rows[0]['payload']) == {'title': 'Blade Runner', 'tags': ['a']}
        assert rows[0]['year_sqrt'] == pytest.approx(1982**0.5)

    def test_column_types(self, db_root: DatabaseRoot) -> None:
        """Arrays of a dtype and shape, binary values, images of a size and mode, and Json values with a schema."""
        string = {'type': 'string', 'nullable': False}
        columns = [
            ['emb', {'type': {'type': 'array', 'nullable': True, 'dtype': 'float32', 'shape': [None, 3]}}],
            ['words', {'type': {'type': 'array', 'nullable': True, 'dtype': 'str'}}],
            ['blob', {'type': {'type': 'binary', 'nullable': True}}],
            ['thumb', {'type': {'type': 'image', 'nullable': True, 'size': [32, None], 'mode': 'RGB'}}],
            [
                'tags',
                {
                    'type': {
                        'type': 'json',
                        'nullable': False,
                        'schema': {'fields': {'name': string, 'labels': {'items': string}}},
                    }
                },
            ],
        ]
        root = db_root.make_catalog_path('')
        typescript.models_from_export(_export(columns), module='app').update_all(root)

        t = pxt.get_table(db_root.make_catalog_path('films'))
        types = {name: md['type_'] for name, md in t.get_metadata()['columns'].items()}
        assert types == {
            'emb': 'Array[(None, 3), float32] | None',
            'words': 'Array[str] | None',
            'blob': 'Binary | None',
            'thumb': "Image[(32, None), 'RGB'] | None",
            'tags': "Json[{'name': String, 'labels': Json[(String, ...)]}]",
        }
        t.insert([{'emb': np.ones((2, 3), dtype=np.float32), 'blob': b'ab', 'tags': {'name': 'a', 'labels': ['x']}}])
        assert t.select(t.blob).collect()[0]['blob'] == b'ab'

    def test_literals(self, init_env: None) -> None:
        """The literals that JSON cannot carry bare: bytes, arrays of a dtype, and integers past 2^53."""
        unresolved = lambda _: None  # noqa: E731
        blob = typescript.resolve({'lit': {'$pxt': 'bytes', 'v': 'YWI='}, 'type': 'binary'}, unresolved)
        assert (blob.val, str(blob.col_type)) == (b'ab', 'Binary')
        arr = typescript.resolve(
            {
                'lit': [[1, 2], [3, 4]],
                'type': {'type': 'array', 'nullable': False, 'dtype': 'float32', 'shape': [2, 2]},
            },
            unresolved,
        )
        assert (arr.val.dtype, arr.val.tolist()) == (np.float32, [[1.0, 2.0], [3.0, 4.0]])
        big = typescript.resolve({'lit': {'$pxt': 'int', 'v': str(2**60 + 1)}, 'type': 'int'}, unresolved)
        assert big.val == 2**60 + 1
        # a Json literal is data, even with a key that reads as a value tag
        event = typescript.resolve({'lit': {'$pxt': 'bytes', 'v': 1}, 'type': 'json'}, unresolved)
        assert event.val == {'$pxt': 'bytes', 'v': 1}

    def test_membership_literals(self, db_root: DatabaseRoot) -> None:
        """isIn() with a timestamp or a date, which the export carries as typed literals, gets their values."""
        t = pxt.create_table(db_root.make_catalog_path('films'), {'released': pxt.Timestamp, 'premiere': pxt.Date})
        noon = {'lit': {'$pxt': 'timestamp', 'v': '2026-11-19T12:00:00.000Z'}, 'type': 'timestamp'}
        at_noon = typescript.resolve({'isIn': [noon], 'on': {'col': 'released'}}, lambda name: getattr(t, name))
        on_day = typescript.resolve(
            {'isIn': [{'lit': '2026-11-19', 'type': 'date'}], 'on': {'col': 'premiere'}}, lambda name: getattr(t, name)
        )
        utc = datetime.timezone.utc
        assert at_noon.value_list == [datetime.datetime(2026, 11, 19, 12, tzinfo=utc)]
        assert on_day.value_list == [datetime.date(2026, 11, 19)]

    def test_sdk_wrappers_generate(self) -> None:
        """Every built-in function has a TypeScript wrapper, which the SDK's build generates."""
        # in a process of its own, whose registry holds the built-in functions and nothing that a test registered
        result = subprocess.run(
            [sys.executable, '-m', 'tool.generate_ts_functions', '--dry-run'],
            cwd=pathlib.Path(__file__).parent.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    def test_sdk_protocol_version(self) -> None:
        """The TypeScript SDK speaks this Pixeltable's /rpc protocol version, which a daemon requires exactly."""
        rpc = pathlib.Path(__file__).parent.parent / 'packages' / 'typescript-sdk' / 'src' / 'rpc.ts'
        m = re.search(r'^export const PROTOCOL_VERSION = (\d+);$', rpc.read_text(encoding='utf-8'), re.MULTILINE)
        assert m is not None, f'{rpc} declares no PROTOCOL_VERSION'
        assert int(m[1]) == proxy_protocol.PROTOCOL_VERSION, (
            f'{rpc} speaks protocol {m[1]}, and Pixeltable {proxy_protocol.PROTOCOL_VERSION}; update the SDK to match'
        )

    def test_media_columns(self, db_root: DatabaseRoot) -> None:
        columns = [
            ['poster', {'type': {'type': 'image', 'nullable': True}, 'mediaValidation': 'on_read'}],
            ['poster_width', {'value': {'prop': 'width', 'on': {'col': 'poster'}}}],
            ['thumbnail', {'value': {'method': 'resize', 'on': {'col': 'poster'}, 'args': [[64, 64]], 'kwargs': {}}}],
        ]
        root = db_root.make_catalog_path('')
        typescript.models_from_export(_export(columns), module='app').update_all(root)

        t = pxt.get_table(db_root.make_catalog_path('films'))
        assert t.get_metadata()['columns']['poster']['media_validation'] == 'on_read'
        image = get_image_files()[0]
        t.insert([{'poster': image}, {'poster': None}])
        rows = list(t.select(t.poster_width, t.thumbnail).collect())
        with PIL.Image.open(image) as img:
            assert [r['poster_width'] for r in rows if r['poster_width'] is not None] == [img.width]
        assert [r['thumbnail'].size for r in rows if r['thumbnail'] is not None] == [(64, 64)]

    def test_views(self, db_root: DatabaseRoot) -> None:
        films = {
            'cls': 'Films',
            'name': 'films',
            'columns': [
                ['title', {'type': {'type': 'string', 'nullable': False}}],
                ['year', {'type': {'type': 'int', 'nullable': False}}],
                ['poster', {'type': {'type': 'image', 'nullable': True}}],
            ],
        }
        recent = {
            'cls': 'Recent',
            'name': 'recent',
            'base': {'from': 'films', 'where': {'op': 'gte', 'args': [{'col': 'year'}, 1990]}},
            'columns': [['label', {'value': {'method': 'upper', 'on': {'col': 'title'}, 'args': [], 'kwargs': {}}}]],
        }
        tiles = {
            'cls': 'Tiles',
            'name': 'tiles',
            'base': {'from': 'films', 'where': None},
            'iterator': {
                'call': 'pixeltable.functions.image.tile_iterator',
                'args': [{'col': 'poster'}, [80, 80]],
                'kwargs': {},
            },
            'columns': [['tile_width', {'value': {'prop': 'width', 'on': {'col': 'tile'}}}]],
        }
        root = db_root.make_catalog_path('')
        # a view may come before its base in the file
        base = typescript.models_from_export({'v': 1, 'models': [tiles, recent, films]}, module='app')
        assert {name: d.resolution for name, d in base.update_all(root).items()} == {
            'films': 'create',
            'recent': 'create',
            'tiles': 'create',
        }

        t = pxt.get_table(db_root.make_catalog_path('films'))
        image = get_image_files()[0]
        t.insert([{'title': 'Brazil', 'year': 1985, 'poster': image}, {'title': 'Cube', 'year': 1997, 'poster': None}])
        v = pxt.get_table(db_root.make_catalog_path('recent'))
        assert list(v.select(v.title, v.label).collect()) == [{'title': 'Cube', 'label': 'CUBE'}]
        tv = pxt.get_table(db_root.make_catalog_path('tiles'))
        with PIL.Image.open(image) as img:
            expected_tiles = -(-img.width // 80) * -(-img.height // 80)
        assert tv.count() == expected_tiles
        assert {r['title'] for r in tv.select(tv.title).collect()} == {'Brazil'}

    def test_indexes(self, db_root: DatabaseRoot) -> None:
        spec = {
            'cls': 'Films',
            'name': 'films',
            'columns': [
                ['title', {'type': {'type': 'string', 'nullable': False}}],
                ['year', {'type': {'type': 'int', 'nullable': False}}],
            ],
            'indexes': [
                {'kind': 'btree', 'column': 'year'},
                {
                    'kind': 'embedding',
                    'column': 'title',
                    'embedding': {'fn': 'tests.utils.local_embedding', 'kwargs': {'dim': 16}},
                    'metric': 'cosine',
                    'name': 'title_idx',
                },
            ],
        }
        root = db_root.make_catalog_path('')
        typescript.models_from_export({'v': 1, 'models': [spec]}, module='app').update_all(root)
        again = typescript.models_from_export({'v': 1, 'models': [spec]}, module='app')
        assert again.get_model_diff(root)['films'].resolution == 'up_to_date'

        t = pxt.get_table(db_root.make_catalog_path('films'))
        assert {idx['name'] for idx in t.get_metadata()['indexes'].values()} >= {'title_idx'}
        assert any(
            idx['index_type'] == 'btree' and idx['columns'] == ['year'] for idx in t.get_metadata()['indexes'].values()
        )
        t.insert([{'title': 'Brazil', 'year': 1985}, {'title': 'Alien', 'year': 1979}])
        sim = t.title.similarity(string='brazilian')
        assert t.select(t.title).order_by(sim, asc=False).limit(1).collect()[0]['title'] == 'Brazil'

    def test_embedding_functions_by_type(self, init_env: None) -> None:
        """An embedding index takes a function per media type, as in Python's EmbeddingIndex."""
        embed = {'fn': 'tests.utils.local_embedding', 'kwargs': {}}
        spec = {
            'cls': 'Clips',
            'name': 'clips',
            'columns': [['clip', {'type': {'type': 'video', 'nullable': False}}]],
            'indexes': [
                {
                    'kind': 'embedding',
                    'column': 'clip',
                    'audioEmbed': embed,
                    'videoEmbed': embed,
                    'documentEmbed': embed,
                }
            ],
        }
        base = typescript.models_from_export({'v': 1, 'models': [spec]}, module='app')
        (idx,) = base.__registered_models__['clips'].__indexes__
        assert idx.embedding is None and idx.string_embed is None and idx.image_embed is None
        assert all(fn is not None for fn in (idx.audio_embed, idx.video_embed, idx.document_embed))

    @pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in for node is a shell script')
    def test_old_node_refused(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A Node.js too old to run TypeScript is refused before the export, with its version in the message."""
        node = tmp_path / 'node'
        node.write_text('#!/bin/sh\necho v20.19.0\n')
        node.chmod(0o755)
        monkeypatch.setenv('PATH', str(tmp_path))
        with pxt_raises(
            pxt.ErrorCode.INVALID_CONFIGURATION,
            match=r'needs Node.js 22.19 or later on PATH, and found Node.js v20.19.0',
        ):
            typescript._export_models(tmp_path / 'app.ts', tmp_path)

    @pytest.mark.skipif(sys.platform == 'win32', reason='the stand-in for node is a shell script')
    def test_missing_sdk_reported(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A project without the TypeScript SDK gets the npm command for it, rather than Node's message, which names a
        package `pixeltable` as if the Python one were missing."""
        node = tmp_path / 'node'
        error = "Error [ERR_MODULE_NOT_FOUND]: Cannot find package 'pixeltable' imported from /project/[eval1]"
        node.write_text(f'#!/bin/sh\n[ "$1" = --version ] && echo v24.0.0 && exit\necho "{error}" >&2\nexit 1\n')
        node.chmod(0o755)
        monkeypatch.setenv('PATH', str(tmp_path))
        with pxt_raises(
            pxt.ErrorCode.INVALID_SCHEMA,
            match=r'app.ts: the Pixeltable TypeScript SDK is not installed .* run: `npm install pixeltable`',
        ):
            typescript._export_models(tmp_path / 'app.ts', tmp_path)

    @pytest.mark.parametrize(
        ('spec', 'match'),
        [
            ({'base': {'from': 'missing', 'where': None}}, r"not a model the file exports: 'missing'"),
            (
                {'iterator': {'call': 'pixeltable.functions.image.tile_iterator', 'args': []}},
                r'an iterator needs a base',
            ),
            (
                {'base': {'from': 'films', 'where': None}, 'iterator': {'call': 'pixeltable.functions.string.upper'}},
                r"'pixeltable.functions.string.upper' is not a Pixeltable iterator",
            ),
        ],
    )
    def test_refused_views(self, init_env: None, spec: dict[str, Any], match: str) -> None:
        films = {'cls': 'Films', 'name': 'films', 'columns': [['title', {'type': {'type': 'string'}}]]}
        view = {'cls': 'View', 'name': 'view', 'columns': [], **spec}
        with pxt_raises(pxt.ErrorCode.INVALID_SCHEMA, match=match):
            typescript.models_from_export({'v': 1, 'models': [films, view]}, module='app')

    def test_positional_and_keyword_arguments(self, db_root: DatabaseRoot) -> None:
        """An argument passed by position and the same argument passed by name diff as equal: the TypeScript wrappers
        pass every optional parameter by name, so `round({ digits: 1 })` and Python's `round(1)` define one column."""
        root = db_root.make_catalog_path('')

        def python_model(by_name: bool) -> Any:
            TableModel = pxt.model_base()  # noqa: N806

            class Films(TableModel, name='films'):
                margin: pxt.Float | None
                # the method form, as the TypeScript replay makes it
                roi_pct = (margin * 100).round(digits=1) if by_name else (margin * 100).round(1)  # type: ignore[attr-defined]  # noqa: F821

            return TableModel

        mul = {'op': 'mul', 'args': [{'col': 'margin'}, 100]}
        ts_model = typescript.models_from_export(
            _export(
                [
                    ['margin', {'type': {'type': 'float', 'nullable': True}}],
                    ['roi_pct', {'value': {'method': 'round', 'on': mul, 'args': [], 'kwargs': {'digits': 1}}}],
                ]
            ),
            module='app',
        )
        python_model(by_name=False).update_all(root)
        assert ts_model.get_model_diff(root)['films'].resolution == 'up_to_date'
        assert python_model(by_name=True).get_model_diff(root)['films'].resolution == 'up_to_date'

        pxt.drop_table(db_root.make_catalog_path('films'))
        ts_model.update_all(root)
        assert python_model(by_name=False).get_model_diff(root)['films'].resolution == 'up_to_date'

    def test_schema_changes(self, db_root: DatabaseRoot) -> None:
        root = db_root.make_catalog_path('')
        typescript.models_from_export(_export(_FILMS_COLUMNS), module='app').update_all(root)

        added = [*_FILMS_COLUMNS, ['is_long', {'value': {'op': 'gte', 'args': [{'col': 'title_len'}, 7]}}]]
        base = typescript.models_from_export(_export(added), module='app')
        assert base.get_model_diff(root)['films'].resolution == 'update_additive'
        base.update_all(root)
        assert 'is_long' in pxt.get_table(db_root.make_catalog_path('films')).columns()

        dropped = typescript.models_from_export(_export(_FILMS_COLUMNS), module='app')
        with pxt_raises(pxt.ErrorCode.DESTRUCTIVE_SCHEMA_CHANGE):
            dropped.update_all(root)
        dropped.update_all(root, allow_destructive=True)
        assert 'is_long' not in pxt.get_table(db_root.make_catalog_path('films')).columns()

    @pytest.mark.parametrize(
        ('value', 'code', 'match'),
        [
            # an expression's internals are not methods
            ({'method': 'as_dict', 'on': {'col': 'title'}}, 'INVALID_SCHEMA', r"has no method or property 'as_dict'"),
            ({'prop': 'upper', 'on': {'col': 'title'}}, 'INVALID_SCHEMA', r"'upper' is a method of String"),
            ({'col': 'missing'}, 'INVALID_SCHEMA', r"unknown column 'missing'"),
            ({'call': 'os.system', 'args': ['true']}, 'INVALID_SCHEMA', r"'os.system' is not a Pixeltable function"),
            ({'call': 'pixeltable.functions.string.__builtins__'}, 'INVALID_SCHEMA', r'invalid function path'),
            ({'op': 'xor', 'args': [True, False]}, 'INVALID_SCHEMA', r"unknown operator 'xor'"),
            (
                {'lit': [1], 'type': {'type': 'array', 'nullable': False, 'dtype': 'complex64'}},
                'INVALID_SCHEMA',
                r"unsupported array dtype 'complex64'",
            ),
            # the DSL's own error, prefixed with the schema file's model and column
            (
                {'op': 'sub', 'args': [{'col': 'title'}, 1]},
                'TYPE_MISMATCH',
                r"model `Films`, column 'x': title - 1: - requires numeric types",
            ),
        ],
    )
    def test_refused_nodes(self, init_env: None, value: dict[str, Any], code: str, match: str) -> None:
        columns = [['title', {'type': {'type': 'string', 'nullable': False}}], ['x', {'value': value}]]
        with pxt_raises(pxt.ErrorCode[code], match=match):
            typescript.models_from_export(_export(columns), module='app')
