import { UnknownExpr, type Node } from '../expr.ts';

export function callNode(
  path: string,
  args: readonly unknown[],
  kwargs: Record<string, unknown> = {},
  aggregate = false,
): Node {
  return { kind: 'call', path, aggregate, args, kwargs };
}

/** A Pixeltable function by its Python path, with the arguments that `using()` binds, under their Python names. */
export interface FunctionRef {
  readonly path: string;
  readonly bound: Readonly<Record<string, unknown>>;
}

/** A Pixeltable function by its Python path, with the arguments `using()` binds ahead of a call. */
export interface PxtFunction extends FunctionRef {
  (...args: unknown[]): UnknownExpr;
  /** Binds arguments ahead of time, as Python's `.using()` does: `fn('...embeddings').using({ model: '...' })`. */
  using(kwargs: Record<string, unknown>): PxtFunction;
}

/**
 * The Pixeltable function at a Python path, untyped: a built-in (`pixeltable.functions.string.format`) or a project
 * UDF deployed with `pxt db update` (`udfs.excerpt`). Calling it builds an expression; an embedding index takes it
 * as a function.
 */
export function fn(path: string, bound: Record<string, unknown> = {}): PxtFunction {
  const call = (...args: unknown[]) => new UnknownExpr(callNode(path, args, { ...bound }));
  return Object.assign(call, {
    path,
    bound,
    using: (kwargs: Record<string, unknown>) => fn(path, { ...bound, ...kwargs }),
  });
}
