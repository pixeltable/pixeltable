/** Wrappers for `pixeltable.functions.document`. */

import { IntExpr, IteratorCall, StringExpr, type Expr } from '../expr.ts';
import type { MediaRef } from '../media.ts';

/**
 * Splits each document into chunks, for a view's `iterator`; each chunk is a row. separators is a comma-separated
 * list of `heading`, `paragraph`, `sentence`, `page`, `token_limit` and `char_limit`.
 */
export function documentSplitter(
  document: Expr<MediaRef, boolean>,
  separators: string,
  options: { limit?: number; overlap?: number } = {},
): IteratorCall<{ pos: IntExpr<false>; text: StringExpr<false> }> {
  return new IteratorCall('pixeltable.functions.document.document_splitter', [document, separators], { ...options }, [
    ['pos', IntExpr],
    ['text', StringExpr],
  ]);
}
