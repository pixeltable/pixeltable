/**
 * Index declarations, the counterpart of `__indexes__` in a Python model. A model lists them in an `indexes()`
 * method, which can refer to its columns through `this`:
 *
 *     indexes() {
 *       return [pxt.btreeIndex(this.year), pxt.embeddingIndex(this.poster, { embedding: clip })];
 *     }
 */

import type { AnyExpr } from './expr.ts';
import type { FunctionRef } from './functions/call.ts';

/**
 * An embedding function is a generated function, such as `huggingface.clip`, or one by path, `pxt.fn(path)`, with
 * the arguments that `using()` binds: `huggingface.clip.using({ modelId: 'openai/clip-vit-base-patch32' })`.
 */
export interface EmbeddingIndexOptions {
  /** The embedding function for the column's own type. */
  readonly embedding?: FunctionRef;
  readonly stringEmbed?: FunctionRef;
  readonly imageEmbed?: FunctionRef;
  readonly audioEmbed?: FunctionRef;
  readonly videoEmbed?: FunctionRef;
  readonly documentEmbed?: FunctionRef;
  readonly metric?: 'cosine' | 'ip' | 'l2';
  readonly precision?: 'fp16' | 'fp32';
  /** Needed when a column has more than one embedding index. */
  readonly name?: string;
}

export type IndexDef =
  | { readonly kind: 'btree'; readonly column: AnyExpr }
  | ({ readonly kind: 'embedding'; readonly column: AnyExpr } & EmbeddingIndexOptions);

/** An embedding index, which `similarity()` queries search. */
export function embeddingIndex(column: AnyExpr, options: EmbeddingIndexOptions): IndexDef {
  return { kind: 'embedding', column, ...options };
}

/** A B-tree index. */
export function btreeIndex(column: AnyExpr): IndexDef {
  return { kind: 'btree', column };
}
