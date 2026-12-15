/** coalesce(), written by hand: its result has the type of its arguments. */

import * as $ from '../exprbase.ts';
import type { AnyExpr, Expr, ExprKinds, ExprOf, NullOf, TypeName } from '../expr.ts';

type TypeOf<E> = E extends { readonly __kind: infer K extends keyof ExprKinds<boolean> } ? K : never;
type ValueTypeOf<E> = E extends Expr<infer T, boolean> ? T : never;

/** Whether every value can be null. */
type AllNull<V extends readonly unknown[]> = false extends NullOf<V[number]> ? false : true;

const TYPES: readonly TypeName[] = [
  'string',
  'int',
  'float',
  'bool',
  'timestamp',
  'date',
  'uuid',
  'json',
  'array',
  'image',
  'video',
  'audio',
  'document',
];

/** The result type for each type of the first value: the same. */
const SAME_TYPE = Object.fromEntries(TYPES.map((t) => [t, t]));

/**
 * The first of the values that is not null, or null if all of them are. The values are expressions of the first
 * one's type, or literals of that type; the result has that type, and can be null only if every value can.
 */
export function coalesce<
  E extends AnyExpr,
  const R extends readonly (ExprOf<TypeOf<E>> | ValueTypeOf<E>)[],
>(first: E, ...rest: R): ExprKinds<AllNull<[E, ...R]>>[TypeOf<E>] {
  return $.call(SAME_TYPE, 'pixeltable.functions.globals.coalesce', [first, ...rest]);
}
