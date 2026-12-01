/** Wrappers for `pixeltable.functions.string`. */

import { IntExpr, IteratorCall, StringExpr, type AnyExpr, type Expr, type Operand } from '../expr.ts';
import { callNode } from './call.ts';

/** `format('{0} ({1})', t.title, t.year)`: Python's `str.format()`, evaluated per row. */
export function format(template: Operand<string>, ...args: (AnyExpr | string | number | boolean)[]): StringExpr<false> {
  return new StringExpr(callNode('pixeltable.functions.string.format', [template, ...args]));
}

/** Splits each string into sentences, for a view's `iterator`; each chunk is a row. Needs spaCy where the database runs. */
export function stringSplitter(
  text: Expr<string, boolean>,
  separators: 'sentence',
): IteratorCall<{ pos: IntExpr<false>; text: StringExpr<false> }> {
  return new IteratorCall('pixeltable.functions.string.string_splitter', [text, separators], {}, [
    ['pos', IntExpr],
    ['text', StringExpr],
  ]);
}
