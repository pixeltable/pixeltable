/** Wrappers for `pixeltable.functions.image`. */

import { ImageExpr, IntExpr, IteratorCall, JsonExpr, type Expr } from '../expr.ts';
import type { MediaRef } from '../media.ts';

/** Splits each image into tiles of tileSize, for a view's `iterator`; each tile is a row. */
export function tileIterator(
  image: Expr<MediaRef, boolean>,
  tileSize: readonly [number, number],
  options: { overlap?: readonly [number, number] } = {},
): IteratorCall<{
  pos: IntExpr<false>;
  tile: ImageExpr<false>;
  tile_coord: JsonExpr<[number, number], false>;
  tile_box: JsonExpr<[number, number, number, number], false>;
}> {
  return new IteratorCall(
    'pixeltable.functions.image.tile_iterator',
    [image, tileSize],
    options.overlap === undefined ? {} : { overlap: options.overlap },
    [
      ['pos', IntExpr],
      ['tile', ImageExpr],
      ['tile_coord', JsonExpr],
      ['tile_box', JsonExpr],
    ],
  );
}
