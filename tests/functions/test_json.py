# mypy: disable-error-code="misc"


import re
import warnings
from typing import TypedDict

import pytest

import pixeltable as pxt
import pixeltable.functions as pxtf

from ..conftest import SampleFileServer
from ..utils import (
    pxt_raises,
    reload_catalog,
    rerun_on_network_error,
    skip_test_if_no_config,
    skip_test_if_not_installed,
    validate_update_status,
)

pytestmark = pytest.mark.db_roots('local', reason='UDF/integration test')


class TestJson:
    def test_loads(self, uses_db: None) -> None:
        t = pxt.create_table('test_tbl', {'n': pxt.Int, 's': pxt.String | None})
        rows = [
            {'n': 0, 's': '{"a": [1, 2], "b": null}'},
            {'n': 1, 's': 'null'},
            {'n': 2, 's': '{'},
            {'n': 3, 's': None},
        ]
        t.insert(rows)
        status = t.add_computed_column(parsed=pxtf.json.loads(t.s), on_error='ignore')
        assert status.num_excs == 1
        res = t.select(t.parsed, err=t.parsed.errormsg).order_by(t.n).collect()
        assert res['parsed'] == [{'a': [1, 2], 'b': None}, None, None, None]
        assert 'Expecting property name' in res['err'][2]
        assert t.select(a=t.parsed.a[1]).order_by(t.n).collect()['a'] == [2, None, None, None]

    def test_list_iterator(self, uses_db: None) -> None:
        schema = {
            'id': pxt.Int | None,
            'col_1': pxt.Json[[{'a': pxt.Int, 'b': pxt.String, 'c': pxt.Json[[int]]}]] | None,
            'col_2': pxt.Json[[int]] | None,
            'col_3': pxt.Json[[str]] | None,
            'col_4': pxt.Json[[int]] | None,
        }
        t = pxt.create_table('test_table', schema)
        t.insert(
            {
                'id': i,
                'col_1': [{'a': j, 'b': f'string_{j}', 'c': list(range(j))} for j in range(i)],
                'col_2': list(range(i)),
                'col_3': [f'string_{j}' for j in range(i)],
                'col_4': list(range(i + 1)),  # Longer list
            }
            for i in range(50)
        )

        # Type 1: Iterate over a list of dicts

        v1 = pxt.create_view('test_view_1', t, iterator=pxtf.json.list_iterator(t.col_1))
        schema = {col: col_md['type_'] for col, col_md in v1.get_metadata()['columns'].items()}
        assert schema == {
            'pos': 'Int',
            'a': 'Int',
            'b': 'String',
            'c': 'Json[(Int, ...)]',
            'id': 'Int | None',
            'col_1': "Json[(Json[{'a': Int, 'b': String, 'c': Json[(Int, ...)]}], ...)] | None",
            'col_2': 'Json[(Int, ...)] | None',
            'col_3': 'Json[(String, ...)] | None',
            'col_4': 'Json[(Int, ...)] | None',
        }
        res = v1.order_by(v1.id, v1.pos).collect()
        assert res['a'] == [j for i in range(50) for j in range(i)]
        assert res['b'] == [f'string_{j}' for i in range(50) for j in range(i)]
        assert res['c'] == [list(range(j)) for i in range(50) for j in range(i)]

        # Type 2: Iterate over keyword arguments of lists

        v2 = pxt.create_view('test_view_2', t, iterator=pxtf.json.list_iterator(my_int=t.col_2, my_str=t.col_3))
        schema = {col: col_md['type_'] for col, col_md in v2.get_metadata()['columns'].items()}
        assert schema == {
            'pos': 'Int',
            'my_int': 'Int',
            'my_str': 'String',
            'id': 'Int | None',
            'col_1': "Json[(Json[{'a': Int, 'b': String, 'c': Json[(Int, ...)]}], ...)] | None",
            'col_2': 'Json[(Int, ...)] | None',
            'col_3': 'Json[(String, ...)] | None',
            'col_4': 'Json[(Int, ...)] | None',
        }

        # Unequal length lists with mode='strict'
        with pxt_raises(pxt.ErrorCode.INTERNAL_ERROR, match=r'zip\(\) argument 2 is shorter than argument 1'):
            _ = pxt.create_view('test_view_3', t, iterator=pxtf.json.list_iterator(my_int=t.col_4, my_str=t.col_3))

        # Unequal length lists with mode='truncated'
        v4 = pxt.create_view(
            'test_view_4', t, iterator=pxtf.json.list_iterator(my_int=t.col_4, my_str=t.col_3, mode='truncated')
        )
        res = v4.order_by(v4.id, v4.pos).collect()
        assert res['my_int'] == [j for i in range(50) for j in range(i)]
        assert res['my_str'] == [f'string_{j}' for i in range(50) for j in range(i)]

        # Unequal length lists with mode='padded'
        v5 = pxt.create_view(
            'test_view_5', t, iterator=pxtf.json.list_iterator(my_int=t.col_4, my_str=t.col_3, mode='padded')
        )
        res = v5.order_by(v5.id, v5.pos).collect()
        assert res['my_int'] == [j for i in range(50) for j in range(i + 1)]
        assert res['my_str'] == [f'string_{j}' if j < i else None for i in range(50) for j in range(i + 1)]

    def test_list_iterator_null(self, uses_db: None) -> None:
        schema = {'id': pxt.Int, 'col_1': pxt.Json[[{'a': pxt.Int}]] | None, 'col_2': pxt.Json[[int]] | None}
        t = pxt.create_table('test_table', schema)
        t.insert([{'id': 0, 'col_1': [{'a': 0}, {'a': 1}], 'col_2': [0, 1]}, {'id': 1, 'col_1': None, 'col_2': None}])
        v1 = pxt.create_view('test_view_1', t, iterator=pxtf.json.list_iterator(t.col_1))
        v2 = pxt.create_view('test_view_2', t, iterator=pxtf.json.list_iterator(x=t.col_2, mode='padded'))
        validate_update_status(
            t.insert([{'id': 2, 'col_1': None, 'col_2': None}, {'id': 3, 'col_1': [{'a': 3}], 'col_2': [3]}]),
            expected_rows=4,
        )
        res = v1.order_by(v1.id, v1.pos).select(v1.id, v1.a).collect()
        assert res['id'] == [0, 0, 3]
        assert res['a'] == [0, 1, 3]
        res = v2.order_by(v2.id, v2.pos).select(v2.id, v2.x).collect()
        assert res['id'] == [0, 0, 3]
        assert res['x'] == [0, 1, 3]

    def test_list_iterator_type_cast(self, uses_db: None) -> None:
        """Iterator args that cast paths into untyped json with astype()."""

        def transcription(n: int) -> dict:
            return {'segments': [{'start': float(j), 'end': j + 0.5, 'text': f'segment {j}'} for j in range(n)]}

        t = pxt.create_table('test_table', {'id': pxt.Int, 'transcription': pxt.Json})
        t.insert({'id': i, 'transcription': transcription(i)} for i in range(3))
        segments = t.transcription.segments['*']
        v = pxt.create_view(
            'test_view',
            t,
            iterator=pxtf.json.list_iterator(
                start=segments.start.astype(pxt.Json[[float]]),
                end=segments.end.astype(pxt.Json[[float]]),
                text=segments.text.astype(pxt.Json[[str]]),
            ),
        )
        # a base row inserted after the view exists propagates to it
        t.insert([{'id': 3, 'transcription': transcription(3)}])

        res = v.order_by(v.id, v.pos).collect()
        assert res['start'] == [float(j) for i in range(4) for j in range(i)]
        assert res['end'] == [j + 0.5 for i in range(4) for j in range(i)]
        assert res['text'] == [f'segment {j}' for i in range(4) for j in range(i)]

    def test_len_and_is_empty(self, uses_db: None) -> None:
        t = pxt.create_table('json_len', {'id': pxt.Int | None, 'j': pxt.Json | None})
        t.insert(
            [
                {'id': 1, 'j': [1, 2, 3]},
                {'id': 2, 'j': []},
                {'id': 3, 'j': {'a': 1, 'b': 2}},
                {'id': 4, 'j': {}},
                {'id': 5, 'j': 'hello'},
                {'id': 6, 'j': ''},
                {'id': 7, 'j': None},
            ]
        )

        # len: array elements, object keys, string characters; null -> null
        rs = t.select(t.id, t.j, n=t.j.len()).collect()
        assert rs.schema['n'] == 'Int | None'
        assert {r['id']: r['n'] for r in rs} == {1: 3, 2: 0, 3: 2, 4: 0, 5: 5, 6: 0, 7: None}
        # SQL pushdown in a filter exercises the array, object and string cases of the to_sql translation
        assert sorted(r['id'] for r in t.where(t.j.len() > 0).select(t.id).collect()) == [1, 3, 5]

        # is_empty: null and empty arrays/objects/strings are empty; numbers/booleans are not
        rs = t.select(t.id, t.j, e=t.j.is_empty()).collect()
        assert rs.schema['e'] == 'Bool'
        assert {r['id']: r['e'] for r in rs} == {1: False, 2: True, 3: False, 4: True, 5: False, 6: True, 7: True}
        assert sorted(r['id'] for r in t.where(t.j.is_empty()).select(t.id).collect()) == [2, 4, 6, 7]

        # map() evaluates the function per element in Python (no SQL pushdown in a nested scope)
        tm = pxt.create_table('json_len_map', {'sized': pxt.Json | None, 'mixed': pxt.Json | None})
        tm.insert([{'sized': [[1, 2, 3], 'ab', {'a': 1}, [], {}, ''], 'mixed': [[1], [], 'x', '', 0, None]}])
        rs = tm.select(o=pxtf.map(tm.sized, lambda x: x.len())).collect()
        assert rs.schema['o'] == 'Json[(Int | None, ...)] | None'
        assert [r['o'] for r in rs] == [[3, 2, 1, 0, 0, 0]]
        rs = tm.select(o=pxtf.map(tm.mixed, lambda x: x.is_empty())).collect()
        assert rs.schema['o'] == 'Json[(Bool, ...)] | None'
        assert [r['o'] for r in rs] == [[False, True, False, True, False, True]]

        # len() of a number is undefined; it raises cleanly in Python and as a raw DB error when pushed down
        tnum = pxt.create_table('json_len_num', {'scalar': pxt.Json | None, 'lst': pxt.Json | None})
        tnum.insert([{'scalar': 5, 'lst': [5]}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='not defined for a JSON'):
            tnum.select(o=pxtf.map(tnum.lst, lambda x: x.len())).collect()
        # TODO: the pushed-down scalar error surfaces as a raw DB error, not a clean pxt.Error; wrap it.
        with pytest.raises(Exception, match='scalar'):
            tnum.select(tnum.scalar, n=tnum.scalar.len()).collect()

        assert [r['n'] for r in t.order_by(t.id).select(n=t.j.len()).collect()] == [3, 0, 2, 0, 5, 0, None]

    def test_sql_fn_without_source_col(self, uses_db: None) -> None:
        """A json function computed in SQL works without the source column in the select list."""
        t = pxt.create_table('json_sql_fn', {'id': pxt.Int, 'j': pxt.Json | None})
        t.insert([{'id': 1, 'j': [1, 2]}, {'id': 2, 'j': [3.5]}, {'id': 3, 'j': None}])

        def col(expr: pxt.exprs.Expr) -> list:
            return [r['o'] for r in t.order_by(t.id).select(o=expr).collect()]

        assert col(t.j.len()) == [2, 1, None]
        assert col(t.j.is_empty()) == [False, False, True]
        assert col(t.j.sum()) == [3.0, 3.5, None]
        assert col(t.j.min()) == [1.0, 3.5, None]
        assert col(t.j.max()) == [2.0, 3.5, None]
        assert col(t.j.mean()) == [1.5, 3.5, None]
        assert col(pxtf.json.dumps(t.j)) == ['[1, 2]', '[3.5]', None]
        rs = t.order_by(t.id).select(t.j, n=t.j.len()).collect()
        assert [(r['j'], r['n']) for r in rs] == [([1, 2], 2), ([3.5], 1), (None, None)]
        assert [r['id'] for r in t.order_by(t.j.len(), t.id).select(t.id).collect()] == [2, 1, 3]
        u = pxt.create_table('json_sql_fn_join', {'n': pxt.Int})
        u.insert([{'n': 1}, {'n': 2}])
        rs = t.join(u, on=t.j.len() == u.n).order_by(t.id).select(t.id).collect()
        assert [r['id'] for r in rs] == [1, 2]

        # add_computed_column() fills the existing rows
        validate_update_status(t.add_computed_column(n=t.j.len()), expected_rows=3)
        t.add_computed_column(s=pxtf.json.dumps(t.j))
        assert col(t.n) == [2, 1, None]
        assert col(t.s) == ['[1, 2]', '[3.5]', None]

        t.update({'j': [4, 5, 6]}, where=t.id == 1, cascade=False)
        validate_update_status(t.recompute_columns('s', 'n'), expected_rows=3)
        assert col(t.n) == [3, 1, None]
        assert col(t.s) == ['[4, 5, 6]', '[3.5]', None]

    def test_contains(self, uses_db: None) -> None:
        t = pxt.create_table('json_contains', {'id': pxt.Int | None, 'j': pxt.Json | None})
        t.insert(
            [
                {'id': 1, 'j': ['person', 'car']},
                {'id': 2, 'j': ['dog']},
                {'id': 3, 'j': {'person': 1}},  # object: key membership
                {'id': 4, 'j': 'person'},  # string: no containment notion here
                {'id': 5, 'j': None},
            ]
        )
        rs = t.select(t.id, t.j, c=t.j.contains('person')).collect()
        assert rs.schema['c'] == 'Bool | None'
        assert {r['id']: r['c'] for r in rs} == {1: True, 2: False, 3: True, 4: False, 5: None}
        assert sorted(r['id'] for r in t.where(t.j.contains('person')).select(t.id).collect()) == [1, 3]

    def test_get(self, uses_db: None) -> None:
        t = pxt.create_table('json_get', {'id': pxt.Int | None, 'j': pxt.Json | None})
        t.insert(
            [
                {'id': 1, 'j': {'author': 'alice'}},
                {'id': 2, 'j': {'x': 1}},  # missing key -> default
                {'id': 3, 'j': [1, 2]},  # non-object -> default
                {'id': 4, 'j': None},  # null -> default
            ]
        )
        rs = t.select(t.id, t.j, a=t.j.get('author', default='unknown')).collect()
        assert rs.schema['a'] == 'Json | None'  # untyped input
        assert {r['id']: r['a'] for r in rs} == {1: 'alice', 2: 'unknown', 3: 'unknown', 4: 'unknown'}
        # default is None when unspecified
        rs = t.select(t.id, t.j, a=t.j.get('author')).collect()
        assert rs.schema['a'] == 'Json | None'
        assert {r['id']: r['a'] for r in rs} == {1: 'alice', 2: None, 3: None, 4: None}

        # return type: a literal key resolves against a typed object schema; a missing key, a non-object schema
        # and an untyped input all fall back to Json
        td = pxt.create_table(
            'json_get_typed',
            {
                'd': pxt.Json[{'scores': pxt.Json[[float]]}] | None,
                'lst': pxt.Json[[int]] | None,
                'raw': pxt.Json | None,
            },
        )
        td.insert([{'d': {'scores': [0.1, 0.9]}, 'lst': [10, 20], 'raw': {'x': 7}}])
        rs = td.select(
            hit=td.d.get('scores'), miss=td.d.get('nope'), non_dict=td.lst.get('x'), untyped=td.raw.get('x')
        ).collect()
        assert rs.schema == {
            'hit': 'Json[(Float, ...)] | None',
            'miss': 'Json | None',
            'non_dict': 'Json | None',
            'untyped': 'Json | None',
        }
        assert {k: rs[0][k] for k in ('hit', 'miss', 'non_dict', 'untyped')} == {
            'hit': [0.1, 0.9],
            'miss': None,
            'non_dict': None,
            'untyped': 7,
        }
        # the resolved element type chains into a downstream numeric reduction
        rs = td.select(m=td.d.get('scores').mean()).collect()
        assert rs.schema['m'] == 'Float | None'
        assert rs[0]['m'] == 0.5

    def test_numeric_agg(self, uses_db: None) -> None:
        t = pxt.create_table('json_reduce', {'id': pxt.Int | None, 'j': pxt.Json | None})
        t.insert(
            [
                {'id': 1, 'j': [3, 1, 2]},
                {'id': 2, 'j': [1.5, 2.5]},
                {'id': 3, 'j': []},  # empty: sum 0, others null
                {'id': 4, 'j': None},  # null -> null
            ]
        )
        rs = t.select(t.id, t.j, o=t.j.sum()).collect()
        assert rs.schema['o'] == 'Float | None'
        assert {r['id']: r['o'] for r in rs} == {1: 6.0, 2: 4.0, 3: 0.0, 4: None}
        rs = t.select(t.id, t.j, o=t.j.min()).collect()
        assert rs.schema['o'] == 'Float | None'
        assert {r['id']: r['o'] for r in rs} == {1: 1.0, 2: 1.5, 3: None, 4: None}
        rs = t.select(t.id, t.j, o=t.j.max()).collect()
        assert rs.schema['o'] == 'Float | None'
        assert {r['id']: r['o'] for r in rs} == {1: 3.0, 2: 2.5, 3: None, 4: None}
        rs = t.select(t.id, t.j, o=t.j.mean()).collect()
        assert rs.schema['o'] == 'Float | None'
        assert {r['id']: r['o'] for r in rs} == {1: 2.0, 2: 2.0, 3: None, 4: None}

        # even for a non-nullable input, min/max/mean are nullable (an empty array yields null); sum is not
        tv = pxt.create_table('json_reduce_typed', {'v': pxt.Json})
        tv.insert([{'v': [1.0, 2.0]}])
        res = tv.select(tv.v, s=tv.v.sum(), mn=tv.v.min(), mx=tv.v.max(), me=tv.v.mean()).collect()
        assert {k: res.schema[k] for k in ('s', 'mn', 'mx', 'me')} == {
            's': 'Float',
            'mn': 'Float | None',
            'mx': 'Float | None',
            'me': 'Float | None',
        }

        # SQL pushdown in a filter exercises each aggregate's to_sql translation
        assert sorted(r['id'] for r in t.where(t.j.sum() > 4).select(t.id).collect()) == [1]
        assert sorted(r['id'] for r in t.where(t.j.min() < 1.5).select(t.id).collect()) == [1]
        assert sorted(r['id'] for r in t.where(t.j.max() > 2.5).select(t.id).collect()) == [1]
        assert sorted(r['id'] for r in t.where(t.j.mean() >= 2.0).select(t.id).collect()) == [1, 2]

        # map() evaluates the aggregates per element in Python, including the empty-array cases
        tm = pxt.create_table('json_reduce_map', {'rows': pxt.Json | None})
        tm.insert([{'rows': [[3, 1, 2], [1.5, 2.5], []]}])
        for agg, expected in (
            (lambda x: x.sum(), [6.0, 4.0, 0.0]),
            (lambda x: x.min(), [1.0, 1.5, None]),
            (lambda x: x.max(), [3.0, 2.5, None]),
            (lambda x: x.mean(), [2.0, 2.0, None]),
        ):
            rs = tm.select(o=pxtf.map(tm.rows, agg)).collect()
            assert rs.schema['o'] == 'Json[(Float | None, ...)] | None'
            assert [r['o'] for r in rs] == [expected]

        # not defined for a non-numeric array: the Python body raises a clean error, while the pushed-down form
        # surfaces a raw DB cast error (TODO'd in json.py)
        ts = pxt.create_table('json_reduce_err', {'rows': pxt.Json | None, 'j': pxt.Json | None})
        ts.insert([{'rows': [['a', 'b']], 'j': ['a', 'b']}])
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT, match='array of numbers, and this array contains a `str`.'
        ) as exc_info:
            ts.select(o=pxtf.map(ts.rows, lambda x: x.mean())).collect()
        assert 'See: pxt guide' not in str(exc_info.value)
        td = pxt.create_table('json_reduce_dict', {'rows': pxt.Json | None})
        td.insert([{'rows': [{'a': 1}]}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='array of numbers, and this value is a `dict`.'):
            td.select(o=pxtf.map(td.rows, lambda x: x.max())).collect()
        with pytest.raises(Exception, match='numeric'):
            ts.select(ts.j, o=ts.j.mean()).collect()

        # a null element, as from a missing key: the error says that the array contains a null
        tn = pxt.create_table('json_reduce_null', {'rows': pxt.Json | None})
        tn.insert([{'rows': [[1.0, None]]}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='this array contains a null', guide='json'):
            tn.select(o=pxtf.map(tn.rows, lambda x: x.max())).collect()

    def test_count(self, uses_db: None) -> None:
        t = pxt.create_table('json_count', {'id': pxt.Int | None, 'j': pxt.Json | None})
        t.insert([{'id': 1, 'j': ['a', 'b', 'a', 'a']}, {'id': 2, 'j': []}, {'id': 3, 'j': None}])
        rs = t.select(t.id, t.j, o=t.j.count('a')).collect()
        assert rs.schema['o'] == 'Int | None'
        assert {r['id']: r['o'] for r in rs} == {1: 3, 2: 0, 3: None}
        # count() is only defined for an array
        te = pxt.create_table('json_count_err', {'j': pxt.Json | None})
        te.insert([{'j': {'a': 1}}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='JSON array'):
            te.select(te.j, o=te.j.count('a')).collect()

    def test_object_accessors(self, uses_db: None) -> None:
        t = pxt.create_table('json_obj', {'id': pxt.Int | None, 'j': pxt.Json | None})
        t.insert([{'id': 1, 'j': {'a': 1, 'b': 2}}, {'id': 2, 'j': {}}, {'id': 3, 'j': None}])
        rs = t.select(t.id, t.j, o=t.j.keys()).collect()
        assert rs.schema['o'] == 'Json[(String, ...)] | None'  # keys are always strings
        assert {r['id']: r['o'] for r in rs} == {1: ['a', 'b'], 2: [], 3: None}
        rs = t.select(t.id, t.j, o=t.j.values()).collect()
        assert rs.schema['o'] == 'Json | None'  # untyped input: value types are unknown
        assert {r['id']: r['o'] for r in rs} == {1: [1, 2], 2: [], 3: None}
        rs = t.select(t.id, t.j, o=t.j.items()).collect()
        assert rs.schema['o'] == 'Json | None'  # items() never carries key/value type information
        assert {r['id']: r['o'] for r in rs} == {1: [['a', 1], ['b', 2]], 2: [], 3: None}

        # values() over a typed object schema: the result isn't typed by the declared value types, since a value of an
        # open schema may also have keys that the schema doesn't declare. An insert rejects them, but a cast doesn't.
        tv = pxt.create_table(
            'json_values_typed',
            {
                'homog': pxt.Json[{'a': pxt.Int, 'b': pxt.Int}] | None,
                'hetero': pxt.Json[{'a': pxt.Int, 'b': pxt.String}] | None,
                'raw': pxt.Json | None,
            },
        )
        tv.insert([{'homog': {'a': 1, 'b': 2}, 'hetero': {'a': 1, 'b': 'x'}, 'raw': {'a': 1, 'b': 2, 'c': 'z'}}])
        as_homog = tv.raw.astype(pxt.Json[{'a': pxt.Int, 'b': pxt.Int}] | None)
        rs = tv.select(homog=tv.homog.values(), hetero=tv.hetero.values(), cast=as_homog.values()).collect()
        assert rs.schema == {'homog': 'Json | None', 'hetero': 'Json | None', 'cast': 'Json | None'}
        assert rs[0] == {'homog': [1, 2], 'hetero': [1, 'x'], 'cast': [1, 2, 'z']}

        # keys(), values() and items() are only defined for an object
        te = pxt.create_table('json_obj_err', {'j': pxt.Json | None})
        te.insert([{'j': [1, 2]}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='JSON object'):
            te.select(te.j, o=te.j.keys()).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='JSON object'):
            te.select(te.j, o=te.j.values()).collect()
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='JSON object'):
            te.select(te.j, o=te.j.items()).collect()

    def test_flatten(self, uses_db: None) -> None:
        t = pxt.create_table('json_flatten', {'id': pxt.Int | None, 'j': pxt.Json | None})
        t.insert(
            [
                {'id': 1, 'j': [[1, 2], [3], [4, 5]]},
                {'id': 2, 'j': [[1], 2, [3]]},  # non-array elements pass through as-is
                {'id': 3, 'j': None},
            ]
        )
        rs = t.select(t.id, t.j, o=t.j.flatten()).collect()
        assert rs.schema['o'] == 'Json | None'  # untyped input
        assert {r['id']: r['o'] for r in rs} == {1: [1, 2, 3, 4, 5], 2: [1, 2, 3], 3: None}

        # return type: Json[[[T]]] flattens one level to Json[[T]]; a single-level list or an untyped input
        # flattens to Json
        tt = pxt.create_table(
            'json_flatten_typed', {'nested': pxt.Json[[[int]]] | None, 'flat': pxt.Json[[int]] | None}
        )
        tt.insert([{'nested': [[1, 2], [3]], 'flat': [4, 5]}])
        rs = tt.select(nested=tt.nested.flatten(), flat=tt.flat.flatten()).collect()
        assert rs.schema == {'nested': 'Json[(Int, ...)] | None', 'flat': 'Json | None'}
        assert rs[0]['nested'] == [1, 2, 3]
        assert rs[0]['flat'] == [4, 5]

        # flatten() is only defined for an array
        te = pxt.create_table('json_flatten_err', {'j': pxt.Json | None})
        te.insert([{'j': {'a': 1}}])
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match='JSON array'):
            te.select(te.j, o=te.j.flatten()).collect()

    def test_map_filter_edge_cases(self, uses_db: None) -> None:
        t = pxt.create_table('json_map_filter', {'id': pxt.Int | None, 'j': pxt.Json | None})
        # empty-list and null sources
        t.insert([{'id': 1, 'j': [1, -2, 3, -4]}, {'id': 2, 'j': []}, {'id': 3, 'j': None}])
        # an empty source list yields an empty result; a null source yields null
        assert {r['id']: r['o'] for r in t.select(t.id, o=t.j.map(lambda x: x * 2)).collect()} == {
            1: [2, -4, 6, -8],
            2: [],
            3: None,
        }
        assert {r['id']: r['o'] for r in t.select(t.id, o=t.j.filter(lambda x: x > 0)).collect()} == {
            1: [1, 3],
            2: [],
            3: None,
        }

        # method/field name collision
        # a field colliding with a method name stays reachable via subscript, while `.map` is the method
        tc = pxt.create_table('json_map_filter_collide', {'j': pxt.Json | None})
        tc.insert([{'j': {'map': 5, 'nums': [1, 2, 3]}}])
        assert tc.select(o=tc.j['map']).collect()['o'] == [5]
        assert tc.select(o=tc.j.nums.map(lambda x: x + 1)).collect()['o'] == [[2, 3, 4]]

    def test_sort(self, uses_db: None) -> None:
        t = pxt.create_table(
            'json_sort', {'id': pxt.Int | None, 'nums': pxt.Json[[int]] | None, 'objs': pxt.Json | None}
        )
        t.insert(
            [
                {
                    'id': 1,
                    'nums': [3, 1, 2],
                    'objs': [{'s': 0.5, 'l': 'b'}, {'s': 0.9, 'l': 'a'}, {'s': 0.1, 'l': 'c'}],
                },
                {'id': 2, 'nums': [], 'objs': []},  # empty list sorts to empty
                {'id': 3, 'nums': None, 'objs': None},  # null source sorts to null
            ]
        )

        # keyless sort preserves the element type of a typed list
        res = t.select(t.id, a=t.nums.sort(), d=t.nums.sort(asc=False)).order_by(t.id).collect()
        assert res.schema['a'] == 'Json[(Int, ...)] | None'
        assert res['a'] == [[1, 2, 3], [], None]
        assert res['d'] == [[3, 2, 1], [], None]
        # the function form is interchangeable with the method form
        assert t.select(a=pxtf.sort(t.nums)).order_by(t.id).collect()['a'] == res['a']

        # keyed sort orders dicts by a per-element key and reproduces the dicts themselves
        res2 = t.select(t.id, by_score=t.objs.sort(key=lambda x: x.s, asc=False)).order_by(t.id).collect()
        assert [[o['l'] for o in v] if v is not None else v for v in res2['by_score']] == [['a', 'b', 'c'], [], None]

        # a keyless sort of non-orderable elements raises
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'sort\(\): the array elements are not orderable'):
            t.select(o=t.objs.sort()).collect()

        # a keyed sort with non-orderable keys raises: a null key, keys of two types, or keys that are dicts
        tn = pxt.create_table('json_sort_null_key', {'j': pxt.Json | None})
        tn.insert([{'j': [{'v': 1}, {'v': None}, {'v': 3}]}])
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=re.escape(
                'sort(): the sort keys are not orderable: one of them is null. Drop the elements with a null key '
                'first, as in `x.filter(lambda e: e.k != None).sort(lambda e: e.k)`.'
            ),
        ):
            tn.select(o=tn.j.sort(key=lambda x: x.v)).collect()
        res3 = tn.select(o=tn.j.filter(lambda x: x.v != None).sort(key=lambda x: x.v)).collect()
        assert res3['o'] == [[{'v': 1}, {'v': 3}]]
        tm = pxt.create_table('json_sort_bad_keys', {'j': pxt.Json | None})
        tm.insert([{'j': [{'v': 1}, {'v': 'a'}]}, {'j': [{'v': {'w': 1}}, {'v': {'w': 2}}]}])
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=re.escape('sort(): the sort keys are not orderable: they mix the types `int`, `str`.'),
        ):
            tm.where(tm.j[0].v == 1).select(o=tm.j.sort(key=lambda x: x.v)).collect()
        with pxt_raises(
            pxt.ErrorCode.INVALID_ARGUMENT,
            match=re.escape(
                'sort(): the sort keys are not orderable: values of type `dict` cannot be compared. Return a number or '
                'a string from the key function'
            ),
        ):
            tm.where(tm.j[0].v != 1).select(o=tm.j.sort(key=lambda x: x.v)).collect()
        res4 = tm.where(tm.j[0].v != 1).select(o=tm.j.sort(key=lambda x: x.v.w, asc=False)).collect()
        assert res4['o'] == [[{'v': {'w': 2}}, {'v': {'w': 1}}]]

    def test_concat(self, uses_db: None) -> None:
        t = pxt.create_table(
            'json_concat',
            {
                'la': pxt.Json[[int]] | None,
                'lb': pxt.Json[[int]] | None,
                'ta': pxt.Json[int, str] | None,
                'tb': pxt.Json[bool,] | None,
                'u': pxt.Json | None,
            },
        )
        t.insert([{'la': [1, 2], 'lb': [3], 'ta': [1, 's'], 'tb': [True], 'u': None}])

        # two variadic lists yield a variadic list of the common element type; two fixed tuples concatenate their
        # schemas; an untyped operand yields an untyped result
        res = t.select(cv=t.la.concat(t.lb), ct=t.ta.concat(t.tb), cu=t.la.concat(t.u)).collect()
        assert res.schema['cv'] == 'Json[(Int, ...)] | None'
        assert res.schema['ct'] == 'Json[(Int, String, Bool)] | None'
        assert res.schema['cu'] == 'Json | None'
        assert res['cv'] == [[1, 2, 3]]
        assert res['ct'] == [[1, 's', True]]
        assert res['cu'] == [None]  # u is null, so the result is null

        # a null operand yields null; a non-null, non-array operand raises
        tn = pxt.create_table('json_concat_err', {'a': pxt.Json | None, 'b': pxt.Json | None})
        tn.insert([{'a': None, 'b': [1]}, {'a': [1], 'b': {'x': 1}}])
        assert tn.where(tn.a == None).select(o=tn.a.concat(tn.b)).collect()['o'] == [None]
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'concat\(\) is only defined for two JSON arrays'):
            tn.where(tn.a != None).select(o=tn.a.concat(tn.b)).collect()

    def test_merge(self, uses_db: None) -> None:
        t = pxt.create_table(
            'json_merge',
            {'da': pxt.Json[{'a': pxt.Int}] | None, 'db': pxt.Json[{'a': pxt.String, 'b': pxt.String}] | None},
        )
        t.insert([{'da': {'a': 1}, 'db': {'a': 'z', 'b': 'y'}}])

        # object schemas combine, with the right operand winning on the shared key 'a'
        res = t.select(m=t.da.merge(t.db)).collect()
        assert res.schema['m'] == "Json[{'a': String, 'b': String}] | None"
        assert res['m'] == [{'a': 'z', 'b': 'y'}]

        # Either operand may have keys its schema doesn't declare, and the right operand wins, so the result declares
        # a key that the right operand makes optional only if the left operand declares it too ('a' but not 'b'),
        # and leaves undeclared a key that only the left operand declares ('c'). An insert rejects undeclared keys,
        # but a cast doesn't (the second row).
        class Overrides(TypedDict, total=False):
            a: int
            b: str

        to = pxt.create_table(
            'json_merge_opt',
            {'id': pxt.Int, 'da': pxt.Json[{'a': pxt.Int, 'c': pxt.Int}] | None, 'db': pxt.Json | None},
        )
        to.insert(
            [
                {'id': 1, 'da': {'a': 1, 'c': 3}, 'db': {'b': 'y'}},
                {'id': 2, 'da': {'a': 1, 'c': 3}, 'db': {'a': 2, 'c': 'x'}},
            ]
        )
        res = to.select(m=to.da.merge(to.db.astype(Overrides))).order_by(to.id).collect()
        assert res.schema['m'] == "Json[{'a': Int}] | None"
        assert res['m'] == [{'a': 1, 'b': 'y', 'c': 3}, {'a': 2, 'c': 'x'}]

        # A literal has a closed schema, so as the right operand it can't override the keys that only the left operand
        # declares. The result is closed only if both operands are.
        res = to.select(m=to.da.merge({'b': 'w'})).collect()
        assert res.schema['m'] == "Json[{'a': Int, 'c': Int, 'b': String}] | None"
        assert res['m'] == [{'a': 1, 'c': 3, 'b': 'w'}] * 2
        res = to.select(m=pxtf.json.merge({'a': 1, 'c': 2}, {'a': 'x'})).collect()
        assert res.schema['m'] == "Json[{'a': String, 'c': Int}, closed=True] | None"
        assert res['m'] == [{'a': 'x', 'c': 2}] * 2

        # a closed return type is stored, so a computed column that depends on one stays valid after a reload
        to.add_computed_column(nested=to.da.merge(pxtf.json.merge({'a': 1}, {'b': 2})))
        reload_catalog()
        with warnings.catch_warnings():
            warnings.simplefilter('error', pxt.PixeltableWarning)
            to = pxt.get_table('json_merge_opt')
        assert to.select(to.nested).collect()['nested'] == [{'a': 1, 'b': 2, 'c': 3}] * 2

        # a null operand yields null; a non-null, non-object operand raises
        tn = pxt.create_table('json_merge_err', {'a': pxt.Json | None, 'b': pxt.Json | None})
        tn.insert([{'a': None, 'b': {'x': 1}}, {'a': [1], 'b': {'x': 1}}])
        assert tn.where(tn.a == None).select(o=tn.a.merge(tn.b)).collect()['o'] == [None]
        with pxt_raises(pxt.ErrorCode.INVALID_ARGUMENT, match=r'merge\(\) is only defined for two JSON objects'):
            tn.where(tn.a != None).select(o=tn.a.merge(tn.b)).collect()

    @pytest.mark.resource_intensive  # Downloads a Hugging Face model
    @pytest.mark.xdist_group('large_model')
    @rerun_on_network_error()
    def test_list_iterator_appl(self, uses_db: None, sample_file_server: SampleFileServer) -> None:
        """
        Fully worked example of flattening object detection output.
        """
        skip_test_if_no_config('token', 'hf')
        skip_test_if_not_installed('transformers')

        t = pxt.create_table('img_table', {'id': pxt.Int | None, 'img': pxt.Image | None})
        t.insert(
            {'id': id, 'img': sample_file_server.url(f'docs/resources/images/{name}')}
            for id, name in enumerate(('000000000009.jpg', '000000000016.jpg'))
        )
        t.add_computed_column(
            detections=pxtf.huggingface.detr_for_object_detection(
                t.img, model_id='facebook/detr-resnet-50', threshold=0.8
            )
        )
        v = pxt.create_view(
            'detections_view',
            t,
            iterator=pxtf.json.list_iterator(
                score=t.detections.scores,
                label=t.detections.labels,
                label_text=t.detections.label_text,
                box=t.detections.boxes,
            ),
        )
        res = v.order_by(v.id, v.pos).collect()
        assert len(res) == 13
        assert set(res['label_text']) == {'baseball bat', 'bowl', 'broccoli', 'orange', 'person', 'sports ball'}

    def test_list_iterator_errors(self, uses_db: None) -> None:
        t = pxt.create_table(
            'test_table',
            {
                'col_1': pxt.Json[[{'a': pxt.Int}]] | None,
                'col_2': pxt.Json[[int]] | None,
                'col_3': pxt.String | None,  # primitive type
                'col_4': pxt.Json | None,  # untyped json
                'col_5': pxt.Json[list] | None,  # typed json, but with an untyped subscript
                'col_6': pxt.Json[list[str]] | None,
            },
        )

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'list_iterator\(\): `mode` argument cannot be used with `elements`',
        ):
            pxtf.json.list_iterator(t.col_1, mode='truncated')

        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION,
            match=r'list_iterator\(\): Cannot specify both `elements` and keyword arguments',
        ):
            pxtf.json.list_iterator(t.col_1, my_int=t.col_2)

        for expr in (t.col_2, t.col_6):
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=r'list_iterator\(\): a list of values that are not dicts needs the keyword form, which names the '
                rf'output column: `list_iterator\(value={expr!s}\)`',
            ):
                pxtf.json.list_iterator(expr)
        with pxt_raises(
            pxt.ErrorCode.UNSUPPORTED_OPERATION, match=r'list_iterator\(\): `elements` needs a Json list of dicts'
        ):
            pxtf.json.list_iterator(t.col_3)
        for expr in (t.col_4, t.col_5):
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=r'cast an untyped value with `.astype\(pxt.Json\[list\[Item\]\] \| None\)`',
            ):
                pxtf.json.list_iterator(expr)

        # the form the error message suggests works on untyped json
        class Item(TypedDict):
            a: int

        t.insert([{'col_2': [7], 'col_4': {'stops': [{'a': 1}, {'a': 2}]}, 'col_6': ['fault']}])
        v = pxt.create_view(
            'test_view', t, iterator=pxtf.json.list_iterator(t.col_4.stops.astype(pxt.Json[list[Item]] | None))
        )
        assert v.order_by(v.pos).collect()['a'] == [1, 2]
        v2 = pxt.create_view('test_view_2', t, iterator=pxtf.json.list_iterator(value=t.col_2, code=t.col_6))
        assert v2.collect()['value'] == [7]
        assert v2.collect()['code'] == ['fault']

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'list_iterator\(\): No inputs provided'):
            pxtf.json.list_iterator()

        with pxt_raises(pxt.ErrorCode.MISSING_REQUIRED, match=r'list_iterator\(\): No inputs provided'):
            pxtf.json.list_iterator(mode='padded')

        invalid_type_cases_2 = (t.col_3, t.col_4)
        for expr in invalid_type_cases_2:
            with pxt_raises(
                pxt.ErrorCode.UNSUPPORTED_OPERATION,
                match=r'list_iterator\(\): `my_int` needs a typed Json list, such as `pxt.Json\[list\[str\]\]`; '
                r'cast an untyped value with `.astype\(pxt.Json\[list\[str\]\] \| None\)`',
            ):
                pxtf.json.list_iterator(my_int=expr)
