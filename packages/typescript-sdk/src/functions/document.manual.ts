/** documentSplitter(), written by hand: its output columns depend on its `elements` and `metadata` options. */

import * as $ from '../exprbase.ts';
import { ImageExpr, IntExpr, IteratorCall, JsonExpr, StringExpr, type AnyExpr, type Expr, type Node } from '../expr.ts';
import type { MediaRef } from '../media.ts';

type Trim<S extends string> = S extends ` ${infer R}` ? Trim<R> : S extends `${infer R} ` ? Trim<R> : S;

/** The field names in a comma-separated list, such as `'title, page'`. */
type Fields<S extends string> = S extends `${infer H},${infer T}` ? Fields<H> | Fields<T> : Lowercase<Trim<S>>;

interface MetadataColumns {
  title: StringExpr<true>;
  heading: JsonExpr<Record<string, string>, true>;
  page: IntExpr<true>;
}

const METADATA_CLASSES: Readonly<Record<string, new (node: Node) => AnyExpr>> = {
  title: StringExpr,
  heading: JsonExpr,
  page: IntExpr,
};

type Element = 'text' | 'image';

/** The output columns of documentSplitter(), for its elements E and its metadata list M. */
export type DocumentChunks<E extends Element, M extends string> = { pos: IntExpr<false> } & ('text' extends E
  ? { text: StringExpr<false> }
  : unknown) &
  ('image' extends E ? { image: ImageExpr<false> } : unknown) & {
    [K in Fields<M> & keyof MetadataColumns]: MetadataColumns[K];
  };

/**
 * Iterator over chunks of a document, for a view's `iterator`; each chunk is a row. separators is a comma-separated
 * list of `heading`, `paragraph`, `sentence`, `page`, `token_limit` and `char_limit`. Each chunk has its text, its
 * image with `elements: ['image']` or both with `['text', 'image']`, and the fields that `metadata` lists, among
 * `title`, `heading` and `page`.
 */
export function documentSplitter<const E extends readonly Element[] = ['text'], const M extends string = ''>(
  document: Expr<MediaRef, boolean>,
  separators: string,
  options: {
    elements?: E;
    limit?: number | null;
    overlap?: number | null;
    metadata?: M;
    skipTags?: readonly string[] | null;
    spacyModel?: string;
    tiktokenEncoding?: string | null;
    tiktokenTargetModel?: string | null;
    imageDpi?: number;
  } = {},
): IteratorCall<DocumentChunks<E[number], M>> {
  const elements: readonly Element[] = options.elements ?? ['text'];
  const fields = (options.metadata ?? '')
    .split(',')
    .map((f) => f.trim().toLowerCase())
    .filter((f) => f !== '');
  const outputs: [string, new (node: Node) => AnyExpr][] = [['pos', IntExpr]];
  if (elements.includes('text')) {
    outputs.push(['text', StringExpr]);
  }
  if (elements.includes('image')) {
    outputs.push(['image', ImageExpr]);
  }
  for (const field of fields) {
    const cls = METADATA_CLASSES[field];
    if (cls === undefined) {
      throw new TypeError(`documentSplitter(): unknown metadata field '${field}'; the fields are title, heading, page`);
    }
    outputs.push([field, cls]);
  }
  const kwargs = $.kwargs('documentSplitter', options, {
    elements: 'elements',
    limit: 'limit',
    overlap: 'overlap',
    metadata: 'metadata',
    skipTags: 'skip_tags',
    spacyModel: 'spacy_model',
    tiktokenEncoding: 'tiktoken_encoding',
    tiktokenTargetModel: 'tiktoken_target_model',
    imageDpi: 'image_dpi',
  });
  return new IteratorCall('pixeltable.functions.document.document_splitter', [document, separators], kwargs, outputs);
}
