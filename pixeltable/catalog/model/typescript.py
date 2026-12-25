"""Models defined in a TypeScript schema file, through the TypeScript SDK (npm's pixeltable package).

Node evaluates the file and prints each model as data: its columns, in order, with every computed value as a tree of
name-based nodes. This module replays that data through the Python DSL, so the result is the model a Python class body
with the same definitions would produce, and the CLI handles it like one.
"""

from __future__ import annotations

import base64
import datetime
import functools
import json
import operator
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, cast

import numpy as np
from typing_extensions import TypeForm

import pixeltable as pxt
from pixeltable import exceptions as excs, exprs, func, type_system as ts
from pixeltable.config import Config
from pixeltable.func.symbols import resolve_symbol

from .base import model_base
from .definition import BtreeIndex, Column, EmbeddingIndex, IndexDefinition, ModelBody, TableModelMeta, define_model

SUFFIXES = frozenset(('.ts', '.tsx', '.mts'))

_EXPORT_VERSION = 1
_NODE_TIMEOUT_S = 120
# the TypeScript SDK's floor (its package.json's engines): Node.js strips TypeScript types without a flag from 22.18 on,
# and 22.19 is conda-forge's oldest build since then, which CI tests
_NODE_MIN_VERSION = (22, 19)
_STDERR_TAIL_LINES = 20

# runs from the project root, which resolves the package from its node_modules; a bigint, such as an int64 array
# element, is written as the exact integer
_EXPORT_SCRIPT = (
    "const { exportModels } = await import('pixeltable/export');"
    'const exact = (_, v) => (typeof v === "bigint" ? JSON.rawJSON(v.toString()) : v);'
    'process.stdout.write(JSON.stringify(await exportModels(process.argv[1]), exact));'
)

# the type each name in a type spec stands for, as a class body would annotate it
_TYPE_FORMS: dict[str, TypeForm] = {
    'string': pxt.String,
    'int': pxt.Int,
    'float': pxt.Float,
    'bool': pxt.Bool,
    'timestamp': pxt.Timestamp,
    'date': pxt.Date,
    'uuid': pxt.UUID,
    'binary': pxt.Binary,
    'json': pxt.Json,
    'array': pxt.Array,
    'image': pxt.Image,
    'video': pxt.Video,
    'audio': pxt.Audio,
    'document': pxt.Document,
}

# the dtypes of ts.ARRAY_SUPPORTED_NUMPY_DTYPES, by the names the SDK gives them
_ARRAY_DTYPES: dict[str, type] = {
    'str' if dtype is np.str_ else np.dtype(dtype).name: dtype for dtype in ts.ARRAY_SUPPORTED_NUMPY_DTYPES
}

_BINARY_OPS: dict[str, Callable[[Any, Any], Any]] = {
    'eq': operator.eq,
    'ne': operator.ne,
    'lt': operator.lt,
    'lte': operator.le,
    'gt': operator.gt,
    'gte': operator.ge,
    'add': operator.add,
    'sub': operator.sub,
    'mul': operator.mul,
    'div': operator.truediv,
    'mod': operator.mod,
    'floorDiv': operator.floordiv,
    'pow': operator.pow,
    'concat': operator.add,
}

# associative: more than two operands fold left
_VARIADIC_OPS: dict[str, Callable[[Any, Any], Any]] = {'and': operator.and_, 'or': operator.or_}

_UNARY_OPS: dict[str, Callable[[Any], Any]] = {
    'neg': operator.neg,
    'not': operator.invert,
    'isNull': lambda e: e == None,
    'isNotNull': lambda e: e != None,
}

# Python's names for the column options a spec can set
_COLUMN_OPTIONS = {
    'primaryKey': 'primary_key',
    'stored': 'stored',
    'mediaValidation': 'media_validation',
    'customMetadata': 'custom_metadata',
    'comment': 'comment',
    'destination': 'destination',
}

_MODEL_OPTIONS = {
    'comment': 'comment',
    'customMetadata': 'custom_metadata',
    'mediaValidation': 'media_validation',
    'hasDefaultIdxs': 'has_default_idxs',
}


def is_typescript_file(file: str) -> bool:
    return Path(file).suffix in SUFFIXES


def model_bases(app_file: str) -> list[TableModelMeta]:
    """The model base holding every model app_file exports."""
    path = Path(app_file).resolve()
    root = Config.get().project_root or path.parent
    return [models_from_export(_export_models(path, root), module=path.stem)]


def models_from_export(exported: Any, module: str) -> TableModelMeta:
    """A fresh model base holding one model per spec in exported, the output of the package's exportModels()."""
    if not isinstance(exported, dict) or exported.get('v') != _EXPORT_VERSION:
        raise _invalid(f'unsupported model export format (expected version {_EXPORT_VERSION})')
    base = model_base()
    # a view's base model has to exist before the view; the export lists models in the file's order
    defined: dict[str, TableModelMeta] = {}
    pending = list(exported.get('models', []))
    while len(pending) > 0:
        ready = [spec for spec in pending if _base_name(spec) is None or _base_name(spec) in defined]
        if len(ready) == 0:
            names = ', '.join(repr(_base_name(spec)) for spec in pending)
            raise _invalid(f'the base of each remaining view is not a model the file exports: {names}')
        for spec in ready:
            defined[spec['name'].lower()] = _define(base, spec, module, defined)
            pending.remove(spec)
    return base


def _base_name(spec: Any) -> str | None:
    """The folded table name of a view spec's base, or None for a table."""
    if not isinstance(spec, dict) or not isinstance(spec.get('name'), str):
        raise _invalid(f'malformed model spec: {spec!r}')
    base = spec.get('base')
    if base is None:
        return None
    if not isinstance(base, dict) or not isinstance(base.get('from'), str):
        raise _invalid(f'malformed base in model spec: {base!r}')
    return base['from'].lower()


def _node(app_file: Path) -> str:
    """The Node.js on PATH, refused if it is older than the first release that runs TypeScript itself."""
    node = shutil.which('node')
    version = ''
    if node is not None:
        proc = subprocess.run([node, '--version'], capture_output=True, text=True, timeout=_NODE_TIMEOUT_S, check=False)
        version = proc.stdout.strip()
    m = re.match(r'v(\d+)\.(\d+)', version)
    if node is None or m is None or (int(m[1]), int(m[2])) < _NODE_MIN_VERSION:
        found = '' if version == '' else f', and found Node.js {version}'
        raise excs.RequestError(
            excs.ErrorCode.INVALID_CONFIGURATION,
            f'{app_file.name} is a TypeScript schema file, which needs Node.js '
            f'{_NODE_MIN_VERSION[0]}.{_NODE_MIN_VERSION[1]} or later on PATH{found}',
        )
    return node


def _export_models(app_file: Path, cwd: Path) -> Any:
    node = _node(app_file)
    try:
        proc = subprocess.run(
            [
                node,
                '--disable-warning=ExperimentalWarning',
                '--input-type=module',
                '--eval',
                _EXPORT_SCRIPT,
                str(app_file),
            ],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=_NODE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise _invalid(f'{app_file.name}: Node.js did not finish evaluating it within {_NODE_TIMEOUT_S}s') from e
    if proc.returncode != 0:
        if "Cannot find package 'pixeltable'" in proc.stderr:
            # Node's message reads as if the Python package were missing
            raise _invalid(
                f'{app_file.name}: the Pixeltable TypeScript SDK is not installed in this project. '
                f'To install it, run: `npm install pixeltable`'
            )
        tail = '\n'.join(proc.stderr.strip().splitlines()[-_STDERR_TAIL_LINES:])
        raise _invalid(f'{app_file.name}: Node.js failed to evaluate it:\n{tail}')
    try:
        return json.loads(proc.stdout)
    except ValueError as e:
        raise _invalid(f'{app_file.name}: Node.js printed something other than the model export') from e


def _define(base: TableModelMeta, spec: Any, module: str, defined: dict[str, TableModelMeta]) -> TableModelMeta:
    if not isinstance(spec, dict) or not isinstance(spec.get('cls'), str) or not isinstance(spec.get('name'), str):
        raise _invalid(f'malformed model spec: {spec!r}')
    cls_name = spec['cls']
    options = spec.get('options', {})
    table_kwargs: dict[str, Any] = {'name': spec['name']}
    for key, value in options.items():
        if key not in _MODEL_OPTIONS:
            raise _invalid(f'model `{cls_name}`: unknown option {key!r}')
        table_kwargs[_MODEL_OPTIONS[key]] = value
    base_name = _base_name(spec)
    if base_name is not None:
        base_model = defined[base_name]
        ref = _model_columns(base_model)
        try:
            where = spec['base'].get('where')
            table_kwargs['base'] = base_model if where is None else base_model.where(resolve(where, ref))
            if spec.get('iterator') is not None:
                table_kwargs['iterator'] = _iterator_call(spec['iterator'], ref)
        except excs.Error as e:
            e.args = (f'model `{cls_name}`: {e.message}',)
            raise
        except Exception as e:
            raise _invalid(f'model `{cls_name}`: {e}') from e
    elif spec.get('iterator') is not None:
        raise _invalid(f'model `{cls_name}`: an iterator needs a base')

    def body(model_body: ModelBody) -> None:
        for entry in spec.get('columns', []):
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str):
                raise _invalid(f'model `{cls_name}`: malformed column entry {entry!r}')
            col_name, col_spec = entry
            try:
                value = _column(col_spec, model_body)
            except excs.Error as e:
                # no traceback points into the schema file, so the message carries the model and column; augmenting
                # in place keeps the error's type and code
                e.args = (f'model `{cls_name}`, column {col_name!r}: {e.message}',)
                raise
            except Exception as e:
                # the DSL signals a misuse (an operator on the wrong types, say) with a plain Python exception
                raise _invalid(f'model `{cls_name}`, column {col_name!r}: {e}') from e
            model_body.define(col_name, value)
        indexes = spec.get('indexes', [])
        if len(indexes) > 0:
            try:
                model_body.set_indexes([_index(idx_spec, model_body) for idx_spec in indexes])
            except excs.Error as e:
                e.args = (f'model `{cls_name}`, indexes: {e.message}',)
                raise
            except Exception as e:
                raise _invalid(f'model `{cls_name}`, indexes: {e}') from e

    return define_model(base, cls_name, module, body, **table_kwargs)


# the embedding-function keys of an index spec, with their Python argument names
_EMBEDDING_FNS = {
    'embedding': 'embedding',
    'stringEmbed': 'string_embed',
    'imageEmbed': 'image_embed',
    'audioEmbed': 'audio_embed',
    'videoEmbed': 'video_embed',
    'documentEmbed': 'document_embed',
}


def _index(spec: Any, model_body: ModelBody) -> IndexDefinition:
    if not isinstance(spec, dict) or not isinstance(spec.get('column'), str):
        raise _invalid(f'malformed index spec {spec!r}')
    column = model_body.ref(spec['column'])
    if column is None:
        raise _invalid(f'unknown column {spec["column"]!r}')
    if spec.get('kind') == 'btree':
        return BtreeIndex(column)
    if spec.get('kind') != 'embedding':
        raise _invalid(f'unknown index kind {spec.get("kind")!r}')
    kwargs: dict[str, Any] = {}
    for key, py_name in _EMBEDDING_FNS.items():
        if spec.get(key) is not None:
            kwargs[py_name] = _function_ref(spec[key])
    for key in ('metric', 'precision', 'name'):
        if spec.get(key) is not None:
            kwargs[key] = spec[key]
    return EmbeddingIndex(column, **kwargs)


def _function_ref(spec: Any) -> func.Function:
    """A function an index takes as a value, with the arguments its spec binds, as Python's `.using()` binds them."""
    if not isinstance(spec, dict) or 'fn' not in spec:
        raise _invalid(f'malformed function reference {spec!r}')
    fn = _function(spec['fn'])
    bound = spec.get('kwargs') or {}
    return fn.using(**bound) if len(bound) > 0 else fn


def _model_columns(model: TableModelMeta) -> Callable[[str], exprs.Expr | None]:
    """Look up the columns of model, before it is bound, as a view's base filter and iterator refer to them."""

    def ref(name: str) -> exprs.Expr | None:
        for key in (name, name.lower()):
            value = vars(model).get(key)
            if isinstance(value, exprs.ColumnRefByName):
                return value
        return None

    return ref


def _iterator_call(node: Any, ref: Callable[[str], exprs.Expr | None]) -> func.GeneratingFunctionCall:
    if not isinstance(node, dict) or 'call' not in node:
        raise _invalid(f'malformed iterator {node!r}')
    path = node['call']
    it = _symbol(path)
    if not isinstance(it, func.GeneratingFunction):
        raise _invalid(f'{path!r} is not a Pixeltable iterator')
    return it(*resolve(node.get('args', []), ref), **_kwargs(node, ref))


def _column(col_spec: Any, model_body: ModelBody) -> Column | exprs.Expr:
    if not isinstance(col_spec, dict):
        raise _invalid(f'malformed column spec {col_spec!r}')
    options: dict[str, Any] = {}
    for key, value in col_spec.items():
        if key in ('type', 'value'):
            continue
        if key not in _COLUMN_OPTIONS:
            raise _invalid(f'unknown column option {key!r}')
        options[_COLUMN_OPTIONS[key]] = value
    if 'type' in col_spec:
        return Column(type=type_form(col_spec['type']), **options)
    if 'value' not in col_spec:
        raise _invalid('a column spec needs a type or a value')
    value = resolve(col_spec['value'], model_body.ref)
    if len(options) == 0:
        return value
    return Column(value=value, **options)


def type_form(type_spec: Any) -> TypeForm:
    if not isinstance(type_spec, dict) or type_spec.get('type') not in _TYPE_FORMS:
        raise _invalid(f'unsupported column type {type_spec!r}')
    form = _TYPE_FORMS[type_spec['type']]
    try:
        if type_spec['type'] == 'array' and type_spec.get('dtype') is not None:
            if type_spec['dtype'] not in _ARRAY_DTYPES:
                raise _invalid(f'unsupported array dtype {type_spec["dtype"]!r}')
            dtype = _ARRAY_DTYPES[type_spec['dtype']]
            shape = type_spec.get('shape')
            form = pxt.Array[dtype] if shape is None else pxt.Array[tuple(shape), dtype]
        elif type_spec['type'] == 'image' and (type_spec.get('size') is not None or type_spec.get('mode') is not None):
            params = [p for p in (_tuple(type_spec.get('size')), type_spec.get('mode')) if p is not None]
            form = pxt.Image[tuple(params)] if len(params) > 1 else pxt.Image[params[0]]
        elif type_spec['type'] == 'json' and type_spec.get('schema') is not None:
            form = pxt.Json[_json_schema(type_spec['schema'])]
    except (TypeError, ValueError) as e:
        raise _invalid(f'unsupported column type {type_spec!r}: {e}') from e
    # a union of type forms is one too; mypy types the expression as UnionType
    return cast(TypeForm, form | None) if type_spec.get('nullable', False) else form


def _tuple(value: Any) -> tuple | None:
    return None if value is None else tuple(value)


def _json_schema(spec: Any) -> Any:
    """The `pxt.Json[...]` argument for a schema: a dict of schemas, a one-item list, or a type form."""
    if isinstance(spec, dict) and 'fields' in spec:
        return {key: _json_schema(value) for key, value in spec['fields'].items()}
    if isinstance(spec, dict) and 'items' in spec:
        return [_json_schema(spec['items'])]
    return type_form(spec)


def column_type(type_spec: Any) -> ts.ColumnType:
    return ts.ColumnType.normalize_type(type_form(type_spec), allow_builtin_types=False)


def resolve(node: Any, ref: Callable[[str], exprs.Expr | None]) -> Any:
    """The Python value or expression that node denotes; ref() looks up a column by name.

    A column is reached only through ref(), and a method only through the function registry, never through
    getattr(), which would also reach an expression's internals.
    """
    if node is None or isinstance(node, (bool, int, float, str)):
        return node
    if isinstance(node, list):
        return [resolve(n, ref) for n in node]
    if not isinstance(node, dict):
        raise _invalid(f'malformed expression node {node!r}')
    if 'col' in node:
        name = node['col']
        col = ref(name) if isinstance(name, str) else None
        if col is None:
            raise _invalid(f'unknown column {name!r}')
        return col
    if 'lit' in node:
        return _literal(node)
    if 'dict' in node:
        # a dict that holds expressions, which the DSL makes an InlineDict
        items = node['dict']
        if not isinstance(items, dict):
            raise _invalid(f'malformed dict in {node!r}')
        return {key: resolve(value, ref) for key, value in items.items()}
    if 'op' in node:
        return _operator(node['op'], [resolve(arg, ref) for arg in node.get('args', [])])
    if 'method' in node or 'prop' in node:
        return _method(node, ref)
    if 'call' in node:
        fn = _function(node['call'])
        return fn(*resolve(node.get('args', []), ref), **_kwargs(node, ref))
    if 'cast' in node:
        return _on(node, ref).astype(column_type(node['cast']))
    if 'get' in node:
        return _on(node, ref)[node['get']]
    if 'at' in node:
        return _on(node, ref)[node['at']]
    if 'slice' in node:
        start, stop, step = (node['slice'] + [None, None, None])[:3]
        return _on(node, ref)[slice(start, stop, step)]
    if 'isIn' in node:
        values = resolve(node['isIn'], ref)
        if isinstance(values, list):
            # isin() keeps only values of the column's type, so a typed literal, such as a timestamp, goes as its value
            values = [v.val if isinstance(v, exprs.Literal) else v for v in values]
        return _on(node, ref).isin(values)
    raise _invalid(f'unknown expression node {node!r}')


def _on(node: dict, ref: Callable[[str], exprs.Expr | None]) -> exprs.Expr:
    base = resolve(node.get('on'), ref)
    if not isinstance(base, exprs.Expr):
        raise _invalid(f'{node!r} applies to {base!r}, which is not an expression')
    return base


def _kwargs(node: dict, ref: Callable[[str], exprs.Expr | None]) -> dict[str, Any]:
    kwargs = node.get('kwargs', {})
    if not isinstance(kwargs, dict):
        raise _invalid(f'malformed kwargs in {node!r}')
    return {key: resolve(value, ref) for key, value in kwargs.items()}


def _literal(node: dict) -> exprs.Expr:
    value = node['lit']
    # a Json literal is data, even with a key that reads as a value tag
    if isinstance(value, dict) and '$pxt' in value and node.get('type') != 'json':
        tag, v = value['$pxt'], value.get('v')
        if tag == 'timestamp':
            value = datetime.datetime.fromisoformat(v)
        elif tag == 'date':
            value = datetime.date.fromisoformat(v)
        elif tag == 'uuid':
            value = uuid.UUID(v)
        elif tag == 'int':
            value = int(v)
        elif tag == 'bytes':
            value = base64.b64decode(v)
        else:
            raise _invalid(f'unknown value tag {tag!r}')
    type_spec = node.get('type')
    if type_spec is None:
        return exprs.Literal(value)
    col_type = column_type(type_spec if isinstance(type_spec, dict) else {'type': type_spec})
    return exprs.Literal(value, col_type=col_type)


def _operator(op: Any, args: list[Any]) -> Any:
    if op in _BINARY_OPS:
        if len(args) != 2:
            raise _invalid(f'{op} takes 2 operands, got {len(args)}')
        return _BINARY_OPS[op](*args)
    if op in _VARIADIC_OPS:
        if len(args) < 2:
            raise _invalid(f'{op} takes 2 or more operands, got {len(args)}')
        return functools.reduce(_VARIADIC_OPS[op], args)
    if op in _UNARY_OPS:
        if len(args) != 1:
            raise _invalid(f'{op} takes 1 operand, got {len(args)}')
        return _UNARY_OPS[op](args[0])
    raise _invalid(f'unknown operator {op!r}')


def _method(node: dict, ref: Callable[[str], exprs.Expr | None]) -> exprs.Expr:
    is_prop = 'prop' in node
    name = node['prop'] if is_prop else node['method']
    base = _on(node, ref)
    if not isinstance(name, str):
        raise _invalid(f'malformed method name {name!r}')
    try:
        method_ref = exprs.MethodRef(base, name)
    except AttributeError as e:
        raise _invalid(f'{base!s} (of type {base.col_type}) has no method or property {name!r}') from e
    # is_property is None on a method declared without it
    if bool(method_ref.fn.is_property) != is_prop:
        kind = 'a property' if method_ref.fn.is_property else 'a method'
        raise _invalid(f'{name!r} is {kind} of {base.col_type}')
    if is_prop:
        return method_ref.fn(method_ref.base_expr)
    return method_ref(*resolve(node.get('args', []), ref), **_kwargs(node, ref))


def _symbol(path: Any) -> object | None:
    if not isinstance(path, str) or any(not el.isidentifier() or el.startswith('_') for el in path.split('.')):
        raise _invalid(f'invalid function path {path!r}')
    try:
        return resolve_symbol(path)
    except (ImportError, AttributeError):
        return None


def _function(path: Any) -> func.Function:
    fn = _symbol(path)
    if not isinstance(fn, func.Function):
        raise _invalid(f'{path!r} is not a Pixeltable function')
    return fn


def _invalid(msg: str) -> excs.Error:
    return excs.RequestError(excs.ErrorCode.INVALID_SCHEMA, msg)
