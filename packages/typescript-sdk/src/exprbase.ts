/**
 * The expression base class and the nodes that expressions record. Each expression records what it applies, by
 * name, and nothing more: the Python side replays it through the Pixeltable DSL, which resolves functions and checks
 * types. The static types mirror Python's result types, so that row types come out right.
 *
 * The class for each column type, in expr.ts, extends a class of the methods that Python registers for that type,
 * generated into generated/methods.ts, which extends Expr. Neither module is imported here except for its types, so
 * that this one loads first; expr.ts registers its classes for newExpr().
 */

import type { BoolExpr, ExprKinds } from './expr.ts';
import type { MediaFile } from './media.ts';
import type { DType, NDArray } from './ndarray.ts';

export type TypeName =
  | 'string'
  | 'int'
  | 'float'
  | 'bool'
  | 'timestamp'
  | 'date'
  | 'uuid'
  | 'json'
  | 'array'
  | 'binary'
  | 'image'
  | 'video'
  | 'audio'
  | 'document';

export interface TypeSpec {
  readonly type: TypeName;
  readonly nullable: boolean;
  /** An array's element type and shape; null in the shape is a dimension of any size. */
  readonly dtype?: DType;
  readonly shape?: readonly (number | null)[];
  /** An image's width and height, and its PIL mode, such as `'RGB'`. */
  readonly size?: readonly [number | null, number | null];
  readonly mode?: string;
  /** A Json value's schema. */
  readonly schema?: JsonSchemaSpec;
}

/** A Json schema as the CLI reads it: an object of schemas, a list of one, or a column type. */
export type JsonSchemaSpec =
  | { readonly fields: Readonly<Record<string, JsonSchemaSpec>> }
  | { readonly items: JsonSchemaSpec }
  | TypeSpec;

export interface ColumnOptions {
  readonly primaryKey?: boolean;
  readonly comment?: string;
  readonly stored?: boolean;
  readonly mediaValidation?: 'on_read' | 'on_write';
  readonly customMetadata?: unknown;
  readonly destination?: string;
}

/**
 * A base column's type and options. Laying out its model records the field it is assigned to. An inherited column
 * is one a view takes from its base or its iterator: the view refers to it by name but does not define it.
 */
export class ColumnDef {
  readonly type: TypeSpec;
  readonly options: ColumnOptions;
  readonly inherited: boolean;
  name: string | undefined;
  model: object | undefined;

  constructor(type: TypeSpec, options: ColumnOptions = {}, inherited = false) {
    this.type = type;
    this.options = options;
    this.inherited = inherited;
    this.name = undefined;
    this.model = undefined;
  }

  with(type: Partial<TypeSpec>, options: ColumnOptions = {}): ColumnDef {
    return new ColumnDef({ ...this.type, ...type }, { ...this.options, ...options });
  }
}

export type OpName =
  | 'eq'
  | 'ne'
  | 'lt'
  | 'lte'
  | 'gt'
  | 'gte'
  | 'and'
  | 'or'
  | 'not'
  | 'add'
  | 'sub'
  | 'mul'
  | 'div'
  | 'mod'
  | 'floorDiv'
  | 'pow'
  | 'neg'
  | 'concat'
  | 'isNull'
  | 'isNotNull';

export type Node =
  | { readonly kind: 'col'; readonly def: ColumnDef }
  | { readonly kind: 'lit'; readonly value: unknown; readonly type: TypeName }
  | { readonly kind: 'op'; readonly op: OpName; readonly args: readonly unknown[] }
  | {
      readonly kind: 'method';
      readonly name: string;
      /** The Python function the method calls, such as `pixeltable.functions.string.upper`. */
      readonly path: string;
      readonly on: AnyExpr;
      readonly args: readonly unknown[];
      readonly kwargs: Readonly<Record<string, unknown>>;
    }
  | { readonly kind: 'prop'; readonly name: string; readonly path: string; readonly on: AnyExpr }
  | {
      readonly kind: 'call';
      readonly path: string;
      readonly aggregate: boolean;
      readonly args: readonly unknown[];
      readonly kwargs: Readonly<Record<string, unknown>>;
    }
  | { readonly kind: 'cast'; readonly type: TypeSpec; readonly on: AnyExpr }
  | { readonly kind: 'get'; readonly key: string; readonly on: AnyExpr }
  | { readonly kind: 'at'; readonly index: number; readonly on: AnyExpr }
  | {
      readonly kind: 'slice';
      readonly start: number | null;
      readonly stop: number | null;
      readonly step: number | null;
      readonly on: AnyExpr;
    }
  | { readonly kind: 'isIn'; readonly values: unknown; readonly on: AnyExpr }
  | { readonly kind: 'similarity'; readonly on: AnyExpr; readonly query: SimilarityQuery }
  | { readonly kind: 'column'; readonly of: AnyExpr; readonly options: ColumnOptions };

export type AnyExpr = Expr<unknown, boolean>;

/**
 * What a similarity search compares a column's values with, through the column's embedding index: a string, an
 * image (its bytes, a MediaFile, or a local path), or a vector of the index's dimension.
 */
export type SimilarityQuery = (
  | { readonly string: string }
  | { readonly image: Uint8Array | MediaFile | string }
  | { readonly vector: NDArray | Float32Array | Float64Array | readonly number[] }
) & {
  /** The embedding index to use; needed when the column has more than one. */
  readonly idx?: string;
};

/** An expression of value type T, or a plain value that becomes a literal. */
export type Operand<T> = Expr<T, boolean> | T;

/** Whether an operand can be null: an expression's own flag, true for a null literal, false for any other value. */
export type NullOf<O> = O extends Expr<unknown, infer M> ? M : O extends null | undefined ? true : false;

export type Or<A extends boolean, B extends boolean> = true extends A ? true : B;

/** The value a row holds for an expression. */
export type ValueOf<E> = E extends Expr<infer T, infer N> ? (true extends N ? T | null : T) : never;

/** A JSON value written in the program; it may hold expressions, as Python's lists and dicts may. */
export type JsonLiteral =
  | string
  | number
  | boolean
  | null
  | readonly unknown[]
  // not an expression, which a Json parameter takes as an expression
  | { readonly [key: string]: unknown; readonly __nullable?: never };

/** The plain values that a parameter of each column type takes as a literal. */
interface Literals {
  string: string;
  int: number | bigint;
  float: number;
  bool: boolean;
  timestamp: Date;
  date: string;
  uuid: string;
  json: JsonLiteral;
  array: NDArray;
  binary: Uint8Array;
  image: never;
  video: never;
  audio: never;
  document: never;
}

/** The expression types that a parameter of each column type takes, as in Python: a Float takes an Int. */
interface Accepts {
  string: 'string';
  int: 'int';
  float: 'float' | 'int';
  bool: 'bool';
  timestamp: 'timestamp';
  date: 'date';
  uuid: 'uuid';
  json: 'json' | 'string' | 'int' | 'float' | 'bool';
  array: 'array';
  binary: 'binary';
  image: 'image';
  video: 'video';
  audio: 'audio';
  document: 'document';
}

/**
 * An expression of one of the column types K, with nullability M. It is typed by the base class and the type's
 * brand, rather than by the type's class, whose generated methods would make every check of an argument a deep one.
 */
export type ExprOf<K extends string, M extends boolean = boolean> = Expr<any, M> & { readonly __kind: K };

/**
 * An argument for a function parameter of type K: a literal, or an expression of a type the parameter takes, whose
 * nullability is M. A generated function has an overload for arguments that cannot be null, with M false, and one
 * for any arguments, whose result can be null; the second takes an untyped expression as well.
 */
export type Arg<K extends TypeName, M extends boolean = boolean> =
  | Literals[K]
  | ExprOf<Accepts[K], M>
  | (boolean extends M ? ExprOf<'unknown'> : never);

export abstract class Expr<T, N extends boolean> {
  declare readonly __value: T;
  declare readonly __nullable: N;
  declare readonly __kind: string;
  readonly node: Node;

  constructor(node: Node) {
    this.node = node;
  }

  eq(other: Operand<T> | null): BoolExpr<false> {
    return newExpr('bool', op('eq', this, typedOperand(this, other))) as BoolExpr<false>;
  }

  ne(other: Operand<T> | null): BoolExpr<false> {
    return newExpr('bool', op('ne', this, typedOperand(this, other))) as BoolExpr<false>;
  }

  lt(other: Operand<T>): BoolExpr<false> {
    return newExpr('bool', op('lt', this, typedOperand(this, other))) as BoolExpr<false>;
  }

  lte(other: Operand<T>): BoolExpr<false> {
    return newExpr('bool', op('lte', this, typedOperand(this, other))) as BoolExpr<false>;
  }

  gt(other: Operand<T>): BoolExpr<false> {
    return newExpr('bool', op('gt', this, typedOperand(this, other))) as BoolExpr<false>;
  }

  gte(other: Operand<T>): BoolExpr<false> {
    return newExpr('bool', op('gte', this, typedOperand(this, other))) as BoolExpr<false>;
  }

  isNull(): BoolExpr<false> {
    return newExpr('bool', op('isNull', this)) as BoolExpr<false>;
  }

  isNotNull(): BoolExpr<false> {
    return newExpr('bool', op('isNotNull', this)) as BoolExpr<false>;
  }

  isIn(values: readonly T[] | AnyExpr): BoolExpr<false> {
    const typedValues = values instanceof Expr ? values : values.map((v) => typedOperand(this, v));
    return newExpr('bool', { kind: 'isIn', values: typedValues, on: this }) as BoolExpr<false>;
  }

  /** Converts to the type of a column factory's result: `t.year.cast(pxt.string())`. */
  cast<C extends AnyExpr>(target: C): Retyped<C> {
    if (target.node.kind !== 'col') {
      throw new TypeError('cast() takes a column type, such as pxt.float() or pxt.float().orNull()');
    }
    const type = target.node.def.type;
    return newExpr(type.type, { kind: 'cast', type, on: this }) as Retyped<C>;
  }
}

/** The expression type for the column type of C, with C's nullability. */
export type Retyped<C> = C extends { readonly __kind: infer K; readonly __nullable: infer M extends boolean }
  ? K extends keyof ExprKinds<M>
    ? ExprKinds<M>[K]
    : never
  : never;

type ExprClass = new (node: Node) => AnyExpr;

let exprClasses: Readonly<Record<TypeName | 'unknown', ExprClass>> | undefined;

/** Records the expression class for each type; expr.ts calls it once, as it loads. */
export function registerExprClasses(classes: Readonly<Record<TypeName | 'unknown', ExprClass>>): void {
  exprClasses = classes;
}

export function newExpr(type: TypeName | 'unknown', node: Node): AnyExpr {
  if (exprClasses === undefined) {
    throw new Error('expr.ts has not loaded');
  }
  return new exprClasses[type](node);
}

export function op(name: OpName, ...args: unknown[]): Node {
  return { kind: 'op', op: name, args };
}

// The helpers below are for the generated wrappers. Each takes the type of the result and the Python path of the
// function; a result type that depends on the arguments is a map from the type of the first argument.

type ResultType = TypeName | 'unknown' | Readonly<Partial<Record<TypeName, TypeName>>>;

export function method(
  on: AnyExpr,
  type: ResultType,
  path: string,
  args: readonly unknown[] = [],
  kwargs: Readonly<Record<string, unknown>> = {},
): any {
  const name = path.slice(path.lastIndexOf('.') + 1);
  return newExpr(resultType(type, on), { kind: 'method', name, path, on, args, kwargs });
}

export function prop(on: AnyExpr, type: TypeName, path: string): any {
  const name = path.slice(path.lastIndexOf('.') + 1);
  return newExpr(type, { kind: 'prop', name, path, on });
}

export function call(
  type: ResultType,
  path: string,
  args: readonly unknown[],
  kwargs: Readonly<Record<string, unknown>> = {},
  aggregate = false,
): any {
  return newExpr(resultType(type, args[0]), { kind: 'call', path, aggregate, args, kwargs });
}

/**
 * The keyword arguments for an options object: each option under its Python name, from names. An option that is not
 * in names is refused, unless the function takes `**kwargs`, which take any option under its own name.
 */
export function kwargs(
  fn: string,
  options: Readonly<Record<string, unknown>> | undefined,
  names: Readonly<Record<string, string>>,
  anyKeyword = false,
): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(options ?? {})) {
    if (value === undefined) {
      continue;
    }
    const name = Object.hasOwn(names, key) ? names[key] : anyKeyword ? key : undefined;
    if (name === undefined) {
      const known = Object.keys(names).join(', ');
      throw new TypeError(`${fn}() has no option '${key}'${known === '' ? '' : `; its options are ${known}`}`);
    }
    out[name] = value;
  }
  return out;
}

/** A string compared with a date or UUID expression, as a literal of its type, which Python would read as a String. */
function typedOperand(self: AnyExpr, other: unknown): unknown {
  const type = typeOf(self);
  return type === 'date' || type === 'uuid' ? typed(other, type) : other;
}

/** A string as a literal of a date or UUID parameter, which Python would otherwise read as a String. */
export function typed(value: unknown, type: 'date' | 'uuid'): unknown {
  return typeof value === 'string' ? newExpr(type, { kind: 'lit', value, type }) : value;
}

function resultType(type: ResultType, first: unknown): TypeName | 'unknown' {
  if (typeof type === 'string') {
    return type;
  }
  const argType = typeOf(first);
  return (argType === undefined ? undefined : type[argType]) ?? 'unknown';
}

/** The column type of an expression, or the type Python infers for a literal. */
function typeOf(value: unknown): TypeName | undefined {
  if (value instanceof Expr) {
    if (value.node.kind === 'lit') {
      return value.node.type;
    }
    const entry = Object.entries(exprClasses ?? {}).find(([, cls]) => value instanceof cls);
    return entry === undefined || entry[0] === 'unknown' ? undefined : (entry[0] as TypeName);
  }
  switch (typeof value) {
    case 'string':
      return 'string';
    case 'boolean':
      return 'bool';
    case 'number':
      return Number.isInteger(value) ? 'int' : 'float';
    default:
      return value instanceof Date ? 'timestamp' : undefined;
  }
}
