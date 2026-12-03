/**
 * Column factories. A base column is an expression that reads the column, plus the options that define it; each
 * option returns a new column, so a field holds the result of the whole chain.
 */

import {
  ArrayExpr,
  AudioExpr,
  BinaryExpr,
  BoolExpr,
  DocumentExpr,
  ImageExpr,
  VideoExpr,
  ColumnDef,
  DateExpr,
  FloatExpr,
  IntExpr,
  JsonExpr,
  StringExpr,
  TimestampExpr,
  UuidExpr,
  type AnyExpr,
  type ColumnOptions,
  type JsonSchemaSpec,
  type Node,
  type TypeName,
  type TypeSpec,
  type ValueOf,
} from './expr.ts';
import type { DType } from './ndarray.ts';

/** Marks the expressions that define a base column, as opposed to a computed one. */
export interface BaseColumn {
  readonly __column: true;
}

function colNode(def: ColumnDef): Node {
  return { kind: 'col', def };
}

export function columnDef(expr: AnyExpr): ColumnDef {
  if (expr.node.kind !== 'col') {
    throw new TypeError('not a base column');
  }
  return expr.node.def;
}

function rebuilt<C extends AnyExpr>(col: C, type: Partial<TypeSpec>, options: ColumnOptions = {}): C {
  const ctor = col.constructor as new (node: Node) => C;
  return new ctor(colNode(columnDef(col).with(type, options)));
}

export class StringColumn<N extends boolean = false> extends StringExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): StringColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as StringColumn<true>;
  }

  primaryKey(): this {
    return rebuilt(this, {}, { primaryKey: true });
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class IntColumn<N extends boolean = false> extends IntExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): IntColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as IntColumn<true>;
  }

  primaryKey(): this {
    return rebuilt(this, {}, { primaryKey: true });
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class FloatColumn<N extends boolean = false> extends FloatExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): FloatColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as FloatColumn<true>;
  }

  primaryKey(): this {
    return rebuilt(this, {}, { primaryKey: true });
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class BoolColumn<N extends boolean = false> extends BoolExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): BoolColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as BoolColumn<true>;
  }

  primaryKey(): this {
    return rebuilt(this, {}, { primaryKey: true });
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class TimestampColumn<N extends boolean = false> extends TimestampExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): TimestampColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as TimestampColumn<true>;
  }

  primaryKey(): this {
    return rebuilt(this, {}, { primaryKey: true });
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class DateColumn<N extends boolean = false> extends DateExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): DateColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as DateColumn<true>;
  }

  primaryKey(): this {
    return rebuilt(this, {}, { primaryKey: true });
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class UuidColumn<N extends boolean = false> extends UuidExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): UuidColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as UuidColumn<true>;
  }

  primaryKey(): this {
    return rebuilt(this, {}, { primaryKey: true });
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class JsonColumn<T = unknown, N extends boolean = false> extends JsonExpr<T, N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): JsonColumn<T, true> {
    return rebuilt(this, { nullable: true }) as unknown as JsonColumn<T, true>;
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class ArrayColumn<N extends boolean = false> extends ArrayExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): ArrayColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as ArrayColumn<true>;
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class BinaryColumn<N extends boolean = false> extends BinaryExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): BinaryColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as BinaryColumn<true>;
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }
}

export class ImageColumn<N extends boolean = false> extends ImageExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): ImageColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as ImageColumn<true>;
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }

  /** When Pixeltable checks that a file is valid media: as it is inserted (the default), or as it is read. */
  mediaValidation(when: 'on_read' | 'on_write'): this {
    return rebuilt(this, {}, { mediaValidation: when });
  }
}

export class VideoColumn<N extends boolean = false> extends VideoExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): VideoColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as VideoColumn<true>;
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }

  /** When Pixeltable checks that a file is valid media: as it is inserted (the default), or as it is read. */
  mediaValidation(when: 'on_read' | 'on_write'): this {
    return rebuilt(this, {}, { mediaValidation: when });
  }
}

export class AudioColumn<N extends boolean = false> extends AudioExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): AudioColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as AudioColumn<true>;
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }

  /** When Pixeltable checks that a file is valid media: as it is inserted (the default), or as it is read. */
  mediaValidation(when: 'on_read' | 'on_write'): this {
    return rebuilt(this, {}, { mediaValidation: when });
  }
}

export class DocumentColumn<N extends boolean = false> extends DocumentExpr<N> implements BaseColumn {
  declare readonly __column: true;

  orNull(): DocumentColumn<true> {
    return rebuilt(this, { nullable: true }) as unknown as DocumentColumn<true>;
  }

  comment(text: string): this {
    return rebuilt(this, {}, { comment: text });
  }

  /** When Pixeltable checks that a file is valid media: as it is inserted (the default), or as it is read. */
  mediaValidation(when: 'on_read' | 'on_write'): this {
    return rebuilt(this, {}, { mediaValidation: when });
  }
}

function base<C>(ctor: new (node: Node) => C, type: TypeName): C {
  return new ctor(colNode(new ColumnDef({ type, nullable: false })));
}

export function string(): StringColumn {
  return base<StringColumn<false>>(StringColumn, 'string');
}

export function int(): IntColumn {
  return base<IntColumn<false>>(IntColumn, 'int');
}

export function float(): FloatColumn {
  return base<FloatColumn<false>>(FloatColumn, 'float');
}

export function bool(): BoolColumn {
  return base<BoolColumn<false>>(BoolColumn, 'bool');
}

export function timestamp(): TimestampColumn {
  return base<TimestampColumn<false>>(TimestampColumn, 'timestamp');
}

export function date(): DateColumn {
  return base<DateColumn<false>>(DateColumn, 'date');
}

export function uuid(): UuidColumn {
  return base<UuidColumn<false>>(UuidColumn, 'uuid');
}

/** A Json schema: a column type such as `pxt.int().orNull()`, an object of schemas, or a list of one, `[pxt.string()]`. */
export type JsonSchema = AnyExpr | readonly [JsonSchema] | { readonly [key: string]: JsonSchema };

/** The value a Json schema describes. */
export type JsonSchemaValue<S> = S extends AnyExpr
  ? ValueOf<S>
  : S extends readonly [infer E]
    ? JsonSchemaValue<E>[]
    : { -readonly [K in keyof S]: JsonSchemaValue<S[K]> };

/**
 * A Json column: untyped, typed only in TypeScript (`pxt.json<Credits>()`), or with a schema that Pixeltable checks
 * each value against, as `pxt.Json[...]` does in Python: `pxt.json({ title: pxt.string(), tags: [pxt.string()] })`.
 */
export function json<T = unknown>(): JsonColumn<T>;
export function json<const S extends { readonly [key: string]: JsonSchema } | readonly [JsonSchema]>(
  schema: S,
): JsonColumn<JsonSchemaValue<S>>;
export function json(schema?: JsonSchema): JsonColumn<unknown> {
  const col = base<JsonColumn<unknown, false>>(JsonColumn, 'json');
  return schema === undefined ? col : rebuilt(col, { schema: schemaSpec(schema) });
}

function schemaSpec(schema: JsonSchema): JsonSchemaSpec {
  if (Array.isArray(schema)) {
    return { items: schemaSpec(schema[0] as JsonSchema) };
  }
  if (isColumnType(schema)) {
    return columnDef(schema as AnyExpr).type;
  }
  return { fields: Object.fromEntries(Object.entries(schema).map(([k, v]) => [k, schemaSpec(v as JsonSchema)])) };
}

function isColumnType(value: unknown): boolean {
  return typeof value === 'object' && value !== null && 'node' in value && (value as AnyExpr).node.kind === 'col';
}

/**
 * An array column, with its element type and, optionally, its shape, where null is a dimension of any size:
 * `pxt.array('float32', [null, 512])`, Python's `pxt.Array[(None, 512), np.float32]`.
 */
export function array(dtype: DType, shape?: readonly (number | null)[]): ArrayColumn {
  const col = base<ArrayColumn<false>>(ArrayColumn, 'array');
  return rebuilt(col, shape === undefined ? { dtype } : { dtype, shape: [...shape] });
}

export function binary(): BinaryColumn {
  return base<BinaryColumn<false>>(BinaryColumn, 'binary');
}

/** An image column, optionally of one size, where null is a dimension of any size, and one PIL mode, such as `'RGB'`. */
export function image(options: { size?: readonly [number | null, number | null]; mode?: string } = {}): ImageColumn {
  const col = base<ImageColumn<false>>(ImageColumn, 'image');
  const type: Partial<TypeSpec> = {
    ...(options.size === undefined ? {} : { size: [options.size[0], options.size[1]] as const }),
    ...(options.mode === undefined ? {} : { mode: options.mode }),
  };
  return Object.keys(type).length === 0 ? col : rebuilt(col, type);
}

export function video(): VideoColumn {
  return base<VideoColumn<false>>(VideoColumn, 'video');
}

export function audio(): AudioColumn {
  return base<AudioColumn<false>>(AudioColumn, 'audio');
}

export function document(): DocumentColumn {
  return base<DocumentColumn<false>>(DocumentColumn, 'document');
}

/** A computed column with options, the counterpart of Python's `pxt.Column(value=..., stored=...)`. */
export function column<E extends AnyExpr>(expr: E, options: Omit<ColumnOptions, 'mediaValidation'>): E {
  const ctor = expr.constructor as new (node: Node) => E;
  return new ctor({ kind: 'column', of: expr, options });
}
