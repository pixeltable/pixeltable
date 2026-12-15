/**
 * Encodes models and expressions as name-based JSON nodes. Nothing in the output is a table id, column id or
 * resolved type: the Python side replays it through the Pixeltable DSL.
 */

import { columnDef } from './columns.ts';
import { Expr, type AnyExpr, type ColumnOptions, type TypeSpec } from './expr.ts';
import type { FunctionRef } from './functions/call.ts';
import type { IndexDef } from './indexes.ts';
import { layout, type DefinedModel, type Layout } from './model.ts';
import { isTypedArray, NDArray, ndarray } from './ndarray.ts';
import { base64, holdsExpr, isPlainObject } from './pyexpr.ts';

export const EXPORT_VERSION = 1;

export type ColumnSpec = { readonly type: TypeSpec } | { readonly value: unknown };

export interface ModelSpec {
  readonly cls: string;
  readonly name: string;
  readonly options: Record<string, unknown>;
  /** A view's base: the table name of the model it selects from, and its filter. */
  readonly base?: { readonly from: string; readonly where: unknown };
  readonly iterator?: unknown;
  readonly columns: readonly (readonly [string, ColumnSpec & Record<string, unknown>])[];
  readonly indexes: readonly unknown[];
}

export interface ModelExport {
  readonly v: number;
  readonly models: readonly ModelSpec[];
}

interface Context {
  readonly binding: Layout;
  /** The expression being defined, which encodes as itself even though a field holds it. */
  readonly root: AnyExpr | undefined;
  readonly field: string;
}

export function modelSpec(cls: DefinedModel): ModelSpec {
  const binding = layout(cls);
  const columns = binding.fields
    .filter(([field]) => !binding.inherited.has(field))
    .map(([field, expr]) => [field, columnSpec(binding, field, expr)] as const);
  const indexes = binding.indexes.map((idx) => indexSpec(binding, idx));
  const spec = { cls: cls.name, name: binding.info.name, options: defined(binding.info.options), columns, indexes };
  const base = binding.info.base;
  if (base === undefined) {
    return spec;
  }
  // the base's filter and the iterator's arguments refer to the base model's columns
  const baseLayout = layout(base.model);
  const inBase = (field: string, e: AnyExpr): unknown => encodeExpr(e, { binding: baseLayout, root: e, field });
  const iterator = binding.info.iterator;
  return {
    ...spec,
    base: { from: baseLayout.info.name, where: base.predicate === undefined ? null : inBase('base', base.predicate) },
    ...(iterator === undefined
      ? {}
      : {
          iterator: {
            call: iterator.path,
            args: iterator.args.map((a) => encodeValue(a, { binding: baseLayout, root: undefined, field: 'iterator' })),
            kwargs: Object.fromEntries(
              Object.entries(iterator.kwargs).map(([k, v]) => [
                k,
                encodeValue(v, { binding: baseLayout, root: undefined, field: 'iterator' }),
              ]),
            ),
          },
        }),
  };
}

function indexSpec(binding: Layout, idx: IndexDef): Record<string, unknown> {
  const column = binding.names.get(idx.column);
  if (column === undefined) {
    throw new TypeError(`${binding.cls.name}.indexes(): an index must be on a column of ${binding.cls.name}`);
  }
  if (idx.kind === 'btree') {
    return { kind: 'btree', column };
  }
  const fnSpec = (f: FunctionRef | undefined) =>
    f === undefined ? undefined : { fn: f.path, kwargs: Object.fromEntries(Object.entries(f.bound)) };
  return defined({
    kind: 'embedding',
    column,
    embedding: fnSpec(idx.embedding),
    stringEmbed: fnSpec(idx.stringEmbed),
    imageEmbed: fnSpec(idx.imageEmbed),
    audioEmbed: fnSpec(idx.audioEmbed),
    videoEmbed: fnSpec(idx.videoEmbed),
    documentEmbed: fnSpec(idx.documentEmbed),
    metric: idx.metric,
    precision: idx.precision,
    name: idx.name,
  });
}

function columnSpec(binding: Layout, field: string, expr: AnyExpr): ColumnSpec & Record<string, unknown> {
  const node = expr.node;
  if (node.kind === 'col') {
    return { type: node.def.type, ...defined(node.def.options) };
  }
  if (node.kind === 'column') {
    return { value: encodeExpr(node.of, { binding, root: node.of, field }), ...defined(node.options) };
  }
  return { value: encodeExpr(expr, { binding, root: expr, field }) };
}

export function encodeExpr(expr: AnyExpr, ctx: Context): unknown {
  if (expr !== ctx.root) {
    const name = ctx.binding.names.get(expr);
    if (name !== undefined) {
      return { col: name };
    }
  }
  const node = expr.node;
  const child = (e: AnyExpr): unknown => encodeExpr(e, ctx);
  switch (node.kind) {
    case 'col': {
      const def = columnDef(expr);
      if (def.model !== ctx.binding.cls || def.name === undefined) {
        throw new TypeError(
          `${ctx.binding.cls.name}.${ctx.field} refers to a column that is not a field of ${ctx.binding.cls.name}`,
        );
      }
      return { col: def.name };
    }
    case 'lit':
      // bytes and arrays take the form encodeValue() gives them, which keeps an array's dtype and shape
      return node.value instanceof Uint8Array || node.value instanceof NDArray || isTypedArray(node.value)
        ? encodeValue(node.value, ctx)
        : { lit: literalValue(node.value), type: node.type };
    case 'op':
      return { op: node.op, args: node.args.map((a) => encodeValue(a, ctx)) };
    case 'method':
      return {
        method: node.name,
        on: child(node.on),
        args: node.args.map((a) => encodeValue(a, ctx)),
        kwargs: encodeKwargs(node.kwargs, ctx),
      };
    case 'prop':
      return { prop: node.name, on: child(node.on) };
    case 'call':
      return {
        call: node.path,
        args: node.args.map((a) => encodeValue(a, ctx)),
        kwargs: encodeKwargs(node.kwargs, ctx),
      };
    case 'cast':
      return { cast: node.type, on: child(node.on) };
    case 'get':
      return { get: node.key, on: child(node.on) };
    case 'at':
      return { at: node.index, on: child(node.on) };
    case 'slice':
      return { slice: [node.start, node.stop, node.step], on: child(node.on) };
    case 'isIn':
      return { isIn: encodeValue(node.values, ctx), on: child(node.on) };
    case 'column':
      return child(node.of);
    case 'similarity':
      throw new TypeError(`${ctx.binding.cls.name}.${ctx.field}: similarity() is for queries, not columns`);
  }
}

/** A plain value: bare where JSON represents it unambiguously, a typed literal otherwise. */
export function encodeValue(value: unknown, ctx: Context): unknown {
  if (value instanceof Expr) {
    return encodeExpr(value as AnyExpr, ctx);
  }
  if (value === null || typeof value === 'string' || typeof value === 'boolean') {
    return value;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new TypeError(`${ctx.binding.cls.name}.${ctx.field}: ${value} has no Pixeltable literal`);
    }
    return value;
  }
  if (typeof value === 'bigint') {
    return { lit: literalValue(value), type: 'int' };
  }
  if (value instanceof Date) {
    return { lit: literalValue(value), type: 'timestamp' };
  }
  if (value instanceof Uint8Array) {
    return { lit: { $pxt: 'bytes', v: base64(value) }, type: 'binary' };
  }
  if (value instanceof NDArray || isTypedArray(value)) {
    const arr = value instanceof NDArray ? value : ndarray(value);
    return { lit: arr.toList(), type: { type: 'array', nullable: false, dtype: arr.dtype, shape: arr.shape } };
  }
  if (Array.isArray(value)) {
    return value.map((v) => encodeValue(v, ctx));
  }
  if (isPlainObject(value) && holdsExpr(value)) {
    const entries = Object.entries(value).filter(([, v]) => v !== undefined);
    return { dict: Object.fromEntries(entries.map(([k, v]) => [k, encodeValue(v, ctx)])) };
  }
  if (typeof value === 'object') {
    // an object is always wrapped, so that it cannot read as a node
    return { lit: value, type: 'json' };
  }
  throw new TypeError(`${ctx.binding.cls.name}.${ctx.field}: cannot encode a ${typeof value}`);
}

function literalValue(value: unknown): unknown {
  if (value instanceof Date) {
    return { $pxt: 'timestamp', v: value.toISOString() };
  }
  if (typeof value === 'bigint') {
    return { $pxt: 'int', v: value.toString() };
  }
  return value;
}

function encodeKwargs(kwargs: Readonly<Record<string, unknown>>, ctx: Context): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(kwargs)) {
    if (value !== undefined) {
      out[key] = encodeValue(value, ctx);
    }
  }
  return out;
}

function defined(options: ColumnOptions | Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(options).filter(([, v]) => v !== undefined));
}
