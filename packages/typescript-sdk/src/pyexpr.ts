/**
 * Encodes expressions the way Python's `Expr.as_dict()` does, for queries sent over /rpc. A column becomes a
 * ColumnRef by table and column id, taken from the table's metadata. A function call carries only its Python path:
 * the daemon resolves the function and computes the call's type.
 */

import { PixeltableError } from './errors.ts';
import { readFileSync } from 'node:fs';

import { Expr, type AnyExpr, type SimilarityQuery, type TypeName, type TypeSpec } from './expr.ts';
import { isTypedArray, NDArray, ndarray } from './ndarray.ts';

const CALLABLE = 'pixeltable.func.callable_function.CallableFunction';
const AGGREGATE = 'pixeltable.func.aggregate_function.AggregateFunction';

const COMPARISON: Record<string, number> = { lt: 0, lte: 1, eq: 2, ne: 3, gt: 4, gte: 5 };
const ARITHMETIC: Record<string, number> = { add: 0, sub: 1, mul: 2, div: 3, mod: 4, floorDiv: 5, pow: 6 };
const LOGICAL = { and: 0, or: 1, not: 2 } as const;
const CONCAT = 0;

const TYPE_CLASSES: Record<TypeName, string> = {
  string: 'StringType',
  int: 'IntType',
  float: 'FloatType',
  bool: 'BoolType',
  timestamp: 'TimestampType',
  date: 'DateType',
  uuid: 'UUIDType',
  json: 'JsonType',
  array: 'ArrayType',
  binary: 'BinaryType',
  image: 'ImageType',
  video: 'VideoType',
  audio: 'AudioType',
  document: 'DocumentType',
};

export type PyDict = Record<string, unknown>;

export interface Scope {
  /** The column an expression object stands for, if it is one of the table's columns. */
  columnName(expr: AnyExpr): string | undefined;
  /** The ColumnRef for a column name. */
  columnRef(name: string): PyDict;
  /** The table, column and embedding index that a similarity search on the column uses. */
  similarity(name: string, idx: string | undefined): PyDict;
  /** The binary parts of the request, for an image to search by. */
  readonly parts?: Uint8Array[];
}

export function columnType(spec: TypeSpec): PyDict {
  const dict: PyDict = { _classname: TYPE_CLASSES[spec.type], nullable: spec.nullable };
  if (spec.type === 'array') {
    return { ...dict, shape: spec.shape ?? null, numpy_dtype: spec.dtype ?? null };
  }
  if (spec.type === 'image') {
    return { ...dict, width: spec.size?.[0] ?? null, height: spec.size?.[1] ?? null, mode: spec.mode ?? null };
  }
  return dict;
}

export function encode(expr: AnyExpr, scope: Scope): PyDict {
  const name = scope.columnName(expr);
  if (name !== undefined) {
    return scope.columnRef(name);
  }
  const node = expr.node;
  const operand = (value: unknown): PyDict =>
    value instanceof Expr
      ? encode(value as AnyExpr, scope)
      : holdsExpr(value)
        ? inline(value as object, operand)
        : literal(value);
  switch (node.kind) {
    case 'col':
      throw new PixeltableError('INVALID_ARGUMENT', `column '${node.def.name ?? '?'}' is not a column of this table`);
    case 'column':
      return encode(node.of, scope);
    case 'lit':
      return literal(node.value, node.type);
    case 'op': {
      const [a, b] = node.args;
      if (node.op in COMPARISON) {
        if (b === null || b === undefined) {
          // as in Python, comparing with None tests for null
          const isNull = { _classname: 'IsNull', components: [operand(a)] };
          return node.op === 'eq' ? isNull : node.op === 'ne' ? not(isNull) : invalid(`${node.op}(null)`);
        }
        return { _classname: 'Comparison', operator: COMPARISON[node.op], components: [operand(a), operand(b)] };
      }
      if (node.op in ARITHMETIC) {
        return { _classname: 'ArithmeticExpr', operator: ARITHMETIC[node.op], components: [operand(a), operand(b)] };
      }
      switch (node.op) {
        case 'and':
        case 'or':
          return { _classname: 'CompoundPredicate', operator: LOGICAL[node.op], components: node.args.map(operand) };
        case 'not':
          return not(operand(a));
        case 'isNull':
          return { _classname: 'IsNull', components: [operand(a)] };
        case 'isNotNull':
          return not({ _classname: 'IsNull', components: [operand(a)] });
        case 'concat':
          return { _classname: 'StringOp', operator: CONCAT, components: [operand(a), operand(b)] };
        case 'neg':
          // Python's -e is e * -1
          return { _classname: 'ArithmeticExpr', operator: ARITHMETIC['mul'], components: [operand(a), literal(-1)] };
      }
      return invalid(`operator ${node.op}`);
    }
    case 'method':
      return functionCall(node.path, false, [encode(node.on, scope), ...node.args.map(operand)], kwargs(node.kwargs, operand), true);
    case 'prop':
      return functionCall(node.path, false, [encode(node.on, scope)], {}, false);
    case 'call':
      return functionCall(node.path, node.aggregate, node.args.map(operand), kwargs(node.kwargs, operand), false);
    case 'cast':
      return { _classname: 'TypeCast', new_type: columnType(node.type), components: [encode(node.on, scope)] };
    case 'get':
    case 'at':
    case 'slice': {
      const element = node.kind === 'get' ? node.key : node.kind === 'at' ? node.index : [node.start, node.stop, node.step];
      const base = encode(node.on, scope);
      // a path into a path extends it, as e['a']['b'] does in Python
      if (base['_classname'] === 'JsonPath') {
        return { ...base, path_elements: [...(base['path_elements'] as unknown[]), element] };
      }
      return { _classname: 'JsonPath', path_elements: [element], root_type: null, components: [base] };
    }
    case 'similarity': {
      const column = scope.columnName(node.on);
      if (column === undefined) {
        return invalid('similarity() on an expression other than a column');
      }
      return {
        _classname: 'SimilarityExpr',
        ...scope.similarity(column, node.query.idx),
        components: [similarityItem(node.query, scope)],
      };
    }
    case 'isIn': {
      if (node.values instanceof Expr) {
        // a Json expression whose value is the list, as Python's isin() takes it
        return {
          _classname: 'InPredicate',
          value_list: null,
          components: [encode(node.on, scope), encode(node.values as AnyExpr, scope)],
        };
      }
      return {
        _classname: 'InPredicate',
        value_list: (node.values as readonly unknown[]).map(listValue),
        components: [encode(node.on, scope)],
      };
    }
  }
}

/**
 * A value of an isIn() list as the daemon decodes it. InPredicate keeps only values of its column's type, so a
 * timestamp or a date goes as a tagged value rather than as a string.
 */
function listValue(value: unknown): unknown {
  if (value instanceof Date) {
    return { $pxt: 'datetime', v: value.toISOString() };
  }
  if (value instanceof Expr && value.node.kind === 'lit') {
    return value.node.type === 'date' ? { $pxt: 'date', v: value.node.value } : value.node.value;
  }
  return value;
}

/** Whether a JSON value written in the program holds an expression, which makes it an InlineList or InlineDict. */
export function holdsExpr(value: unknown): boolean {
  if (value instanceof Expr) {
    return true;
  }
  if (Array.isArray(value)) {
    return value.some(holdsExpr);
  }
  return isPlainObject(value) && Object.values(value).some(holdsExpr);
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && Object.getPrototypeOf(value) === Object.prototype;
}

/** A list or dict whose elements are expressions, as Python's `[t.a, 1]` and `{'k': t.a}` are. */
function inline(value: object, operand: (v: unknown) => PyDict): PyDict {
  if (Array.isArray(value)) {
    return { _classname: 'InlineList', components: value.map(operand) };
  }
  const entries = Object.entries(value).filter(([, v]) => v !== undefined);
  return { _classname: 'InlineDict', keys: entries.map(([k]) => k), components: entries.map(([, v]) => operand(v)) };
}

function not(component: PyDict): PyDict {
  return { _classname: 'CompoundPredicate', operator: LOGICAL.not, components: [component] };
}

function kwargs(values: Readonly<Record<string, unknown>>, operand: (v: unknown) => PyDict): Record<string, PyDict> {
  const out: Record<string, PyDict> = {};
  for (const [key, value] of Object.entries(values)) {
    if (value !== undefined) {
      out[key] = operand(value);
    }
  }
  return out;
}

function functionCall(
  path: string,
  aggregate: boolean,
  args: PyDict[],
  kwargs: Record<string, PyDict>,
  isMethodCall: boolean,
): PyDict {
  const kwargIdxs: Record<string, number> = {};
  const components = [...args];
  for (const [name, value] of Object.entries(kwargs)) {
    kwargIdxs[name] = components.length;
    components.push(value);
  }
  return {
    _classname: 'FunctionCall',
    fn: { _classpath: aggregate ? AGGREGATE : CALLABLE, path },
    // the daemon computes the return type from the function it resolves
    return_type: null,
    arg_idxs: args.map((_, i) => i),
    kwarg_idxs: kwargIdxs,
    group_by_start_idx: 0,
    group_by_stop_idx: 0,
    order_by_start_idx: components.length,
    is_method_call: isMethodCall,
    components,
  };
}

/** The literal a similarity search compares with, as Python's ColumnRef.similarity() makes it. */
function similarityItem(query: SimilarityQuery, scope: Scope): PyDict {
  if ('string' in query) {
    return literal(query.string, 'string');
  }
  if ('vector' in query) {
    const v = query.vector;
    return literal(v instanceof NDArray ? v : ndarray(v as readonly number[] | Float32Array | Float64Array, Array.isArray(v) ? 'float32' : undefined));
  }
  const image = query.image;
  const bytes = image instanceof Uint8Array ? image : typeof image === 'string' ? readImage(image) : image.data;
  if (scope.parts === undefined) {
    return invalid('similarity({ image }) outside a query');
  }
  scope.parts.push(bytes);
  // an in-memory image, which the daemon opens from its bytes
  return {
    _classname: 'Literal',
    val: { $pxt: 'image', format: null, v: scope.parts.length - 1 },
    col_type: { _classname: 'ImageType', nullable: false, width: null, height: null, mode: null },
  };
}

function readImage(path: string): Uint8Array {
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(path) && !path.startsWith('file://')) {
    throw new PixeltableError('INVALID_ARGUMENT', `similarity({ image }) takes bytes or a local file, not the URL ${path}`);
  }
  try {
    return readFileSync(path.startsWith('file://') ? decodeURIComponent(path.slice('file://'.length)) : path);
  } catch {
    throw new PixeltableError('NOT_FOUND', `cannot read image file ${path}`);
  }
}

/**
 * A literal, typed as Python types a plain value: an integral number is an Int, any other number a Float. An
 * NDArray or a typed array other than a Uint8Array is an Array, and a Uint8Array is Binary.
 */
export function literal(value: unknown, type?: TypeName): PyDict {
  if (value instanceof NDArray || (isTypedArray(value) && !(value instanceof Uint8Array))) {
    const arr = value instanceof NDArray ? value : ndarray(value as Float32Array);
    return {
      _classname: 'Literal',
      val: arr.toList(),
      col_type: { _classname: 'ArrayType', nullable: false, shape: arr.shape, numpy_dtype: arr.dtype },
    };
  }
  if (value instanceof Uint8Array) {
    return { _classname: 'Literal', val: base64(value), col_type: { _classname: 'BinaryType', nullable: false } };
  }
  if (value === null) {
    // a null is nullable; untyped, it is Python's Literal(None), whose type is InvalidType
    const colType = { _classname: type === undefined ? 'InvalidType' : TYPE_CLASSES[type], nullable: true };
    return { _classname: 'Literal', val: null, col_type: colType };
  }
  const inferred: TypeName =
    type ??
    (typeof value === 'string'
      ? 'string'
      : typeof value === 'boolean'
        ? 'bool'
        : typeof value === 'number'
          ? Number.isInteger(value)
            ? 'int'
            : 'float'
          : typeof value === 'bigint'
            ? 'int'
            : value instanceof Date
              ? 'timestamp'
              : 'json');
  // a bigint travels as the exact integer
  const val = value instanceof Date ? value.toISOString() : value;
  return { _classname: 'Literal', val, col_type: { _classname: TYPE_CLASSES[inferred], nullable: false } };
}

function invalid(what: string): never {
  throw new PixeltableError('UNSUPPORTED_OPERATION', `${what} is not supported in queries yet`);
}

export function base64(bytes: Uint8Array): string {
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(text);
}
