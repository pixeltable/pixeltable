/**
 * The expression class for each column type. Each extends the methods and properties that Python registers for the
 * type, generated into generated/methods.ts; the members here are the ones Python spells with an operator or a
 * subscript, and the ones the SDK adds.
 */

import {
  AudioMethods,
  ArrayMethods,
  BinaryMethods,
  BoolMethods,
  DateMethods,
  DocumentMethods,
  FloatMethods,
  ImageMethods,
  IntMethods,
  JsonMethods,
  StringMethods,
  TimestampMethods,
  UuidMethods,
  VideoMethods,
} from './generated/methods.ts';
import {
  Expr,
  newExpr,
  op,
  registerExprClasses,
  type AnyExpr,
  type Node,
  type NullOf,
  type OpName,
  type Operand,
  type Or,
  type SimilarityQuery,
  type TypeName,
} from './exprbase.ts';

export * from './exprbase.ts';

export class BoolExpr<N extends boolean> extends BoolMethods<N> {
  declare readonly __kind: 'bool';

  and<O extends Operand<boolean>>(other: O): BoolExpr<Or<N, NullOf<O>>> {
    return new BoolExpr(op('and', this, other));
  }

  or<O extends Operand<boolean>>(other: O): BoolExpr<Or<N, NullOf<O>>> {
    return new BoolExpr(op('or', this, other));
  }

  not(): BoolExpr<N> {
    return new BoolExpr(op('not', this));
  }
}

export class StringExpr<N extends boolean> extends StringMethods<N> {
  declare readonly __kind: 'string';

  concat<O extends Operand<string>>(other: O): StringExpr<Or<N, NullOf<O>>> {
    return new StringExpr(op('concat', this, other));
  }

  /** The similarity of each value to `query.string`, through the column's embedding index; for `orderBy()`. */
  similarity(query: SimilarityQuery): FloatExpr<false> {
    return new FloatExpr({ kind: 'similarity', on: this, query });
  }
}

type NumOperand = Expr<number, boolean> | number;

/** Whether an operand is an Int: an Int expression, or a number literal written without a fraction. */
type IntOperand<O> = O extends { readonly __kind: 'int' }
  ? true
  : O extends AnyExpr
    ? false
    : O extends number
      ? number extends O
        ? false
        : `${O}` extends `${bigint}`
          ? true
          : false
      : false;

type NonNegIntLiteral<O> = O extends number
  ? number extends O
    ? false
    : `${O}` extends `-${string}`
      ? false
      : `${O}` extends `${bigint}`
        ? true
        : false
  : false;

type Num<IsInt extends boolean, M extends boolean> = IsInt extends true ? IntExpr<M> : FloatExpr<M>;

export class IntExpr<N extends boolean> extends IntMethods<N> {
  declare readonly __kind: 'int';

  add<O extends NumOperand>(other: O): Num<IntOperand<O>, Or<N, NullOf<O>>> {
    return arith(this, 'add', other, isInt(other));
  }

  sub<O extends NumOperand>(other: O): Num<IntOperand<O>, Or<N, NullOf<O>>> {
    return arith(this, 'sub', other, isInt(other));
  }

  mul<O extends NumOperand>(other: O): Num<IntOperand<O>, Or<N, NullOf<O>>> {
    return arith(this, 'mul', other, isInt(other));
  }

  mod<O extends NumOperand>(other: O): Num<IntOperand<O>, Or<N, NullOf<O>>> {
    return arith(this, 'mod', other, isInt(other));
  }

  floorDiv<O extends NumOperand>(other: O): Num<IntOperand<O>, Or<N, NullOf<O>>> {
    return arith(this, 'floorDiv', other, isInt(other));
  }

  /** Python's `**`: an Int only for a non-negative integer literal exponent. */
  pow<O extends NumOperand>(other: O): Num<NonNegIntLiteral<O>, Or<N, NullOf<O>>> {
    return arith(this, 'pow', other, typeof other === 'number' && Number.isInteger(other) && other >= 0);
  }

  div<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'div', other, false);
  }

  neg(): IntExpr<N> {
    return new IntExpr(op('neg', this));
  }
}

export class FloatExpr<N extends boolean> extends FloatMethods<N> {
  declare readonly __kind: 'float';

  add<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'add', other, false);
  }

  sub<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'sub', other, false);
  }

  mul<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'mul', other, false);
  }

  mod<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'mod', other, false);
  }

  floorDiv<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'floorDiv', other, false);
  }

  /** Python's `**`. */
  pow<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'pow', other, false);
  }

  div<O extends NumOperand>(other: O): FloatExpr<Or<N, NullOf<O>>> {
    return arith(this, 'div', other, false);
  }

  neg(): FloatExpr<N> {
    return new FloatExpr(op('neg', this));
  }
}

export class TimestampExpr<N extends boolean> extends TimestampMethods<N> {
  declare readonly __kind: 'timestamp';
}

/** A date; a row holds it as a `YYYY-MM-DD` string. */
export class DateExpr<N extends boolean> extends DateMethods<N> {
  declare readonly __kind: 'date';
}

export class UuidExpr<N extends boolean> extends UuidMethods<N> {
  declare readonly __kind: 'uuid';
}

export class JsonExpr<T, N extends boolean> extends JsonMethods<T, N> {
  declare readonly __kind: 'json';

  /** The value under key, as Python's `e[key]` is. */
  get(key: string): JsonExpr<unknown, true> {
    return new JsonExpr({ kind: 'get', key, on: this });
  }

  /** The element at index, as Python's `e[index]` is. */
  at(index: number): JsonExpr<unknown, true> {
    return new JsonExpr({ kind: 'at', index, on: this });
  }

  /** The elements in a range, as Python's `e[start:stop:step]` is. */
  slice(start?: number, stop?: number, step?: number): JsonExpr<unknown[], true> {
    return new JsonExpr({ kind: 'slice', start: start ?? null, stop: stop ?? null, step: step ?? null, on: this });
  }
}

/** An array; a row holds it as an NDArray. */
export class ArrayExpr<N extends boolean> extends ArrayMethods<N> {
  declare readonly __kind: 'array';
}

/** Bytes; a row holds them as a Uint8Array. */
export class BinaryExpr<N extends boolean> extends BinaryMethods<N> {
  declare readonly __kind: 'binary';
}

/** An image; a row holds it as a MediaRef. */
export class ImageExpr<N extends boolean> extends ImageMethods<N> {
  declare readonly __kind: 'image';

  /** The similarity of each image to `query.string`, through the column's embedding index; for `orderBy()`. */
  similarity(query: SimilarityQuery): FloatExpr<false> {
    return new FloatExpr({ kind: 'similarity', on: this, query });
  }
}

/** A video; a row holds it as a MediaRef. */
export class VideoExpr<N extends boolean> extends VideoMethods<N> {
  declare readonly __kind: 'video';
}

/** An audio file; a row holds it as a MediaRef. */
export class AudioExpr<N extends boolean> extends AudioMethods<N> {
  declare readonly __kind: 'audio';
}

/** A document (PDF, HTML, Markdown, text); a row holds it as a MediaRef. */
export class DocumentExpr<N extends boolean> extends DocumentMethods<N> {
  declare readonly __kind: 'document';
}

/** The result of an untyped call; `cast()` gives it a type. */
export class UnknownExpr extends Expr<unknown, boolean> {
  declare readonly __kind: 'unknown';
}

/**
 * A call to a Pixeltable iterator, such as `image.tileIterator(...)`, for a view's `iterator` option. O types the
 * output columns it adds to the view.
 */
export class IteratorCall<O> {
  declare readonly __outputs: O;
  readonly path: string;
  readonly args: readonly unknown[];
  readonly kwargs: Readonly<Record<string, unknown>>;
  /** The output columns, with the expression class for each. */
  readonly outputs: readonly (readonly [string, new (node: Node) => AnyExpr])[];

  constructor(
    path: string,
    args: readonly unknown[],
    kwargs: Readonly<Record<string, unknown>>,
    outputs: readonly (readonly [string, new (node: Node) => AnyExpr])[],
  ) {
    this.path = path;
    this.args = args;
    this.kwargs = kwargs;
    this.outputs = outputs;
  }
}

export interface ExprKinds<N extends boolean> {
  string: StringExpr<N>;
  int: IntExpr<N>;
  float: FloatExpr<N>;
  bool: BoolExpr<N>;
  timestamp: TimestampExpr<N>;
  date: DateExpr<N>;
  uuid: UuidExpr<N>;
  json: JsonExpr<unknown, N>;
  array: ArrayExpr<N>;
  binary: BinaryExpr<N>;
  image: ImageExpr<N>;
  video: VideoExpr<N>;
  audio: AudioExpr<N>;
  document: DocumentExpr<N>;
}

registerExprClasses({
  string: StringExpr,
  int: IntExpr,
  float: FloatExpr,
  bool: BoolExpr,
  timestamp: TimestampExpr,
  date: DateExpr,
  uuid: UuidExpr,
  json: JsonExpr,
  array: ArrayExpr,
  binary: BinaryExpr,
  image: ImageExpr,
  video: VideoExpr,
  audio: AudioExpr,
  document: DocumentExpr,
  unknown: UnknownExpr,
});

/** A literal of the given column type: `pxt.lit(1, 'float')`. */
export function lit<K extends TypeName>(value: unknown, type: K): ExprKinds<false>[K] {
  return newExpr(type, { kind: 'lit', value, type }) as ExprKinds<false>[K];
}

function isInt(operand: NumOperand): boolean {
  return operand instanceof IntExpr || (typeof operand === 'number' && Number.isInteger(operand));
}

function arith<R>(self: AnyExpr, name: OpName, other: NumOperand, intResult: boolean): R {
  const node = op(name, self, other);
  return (intResult ? new IntExpr(node) : new FloatExpr(node)) as unknown as R;
}
