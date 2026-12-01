/** Wrappers for `pixeltable.functions.video`. */

import { ImageExpr, IntExpr, IteratorCall, JsonExpr, type Expr } from '../expr.ts';
import type { MediaRef } from '../media.ts';

export interface FrameAttrs {
  index: number;
  pts: number;
  dts: number | null;
  time: number;
  is_corrupt: boolean;
  key_frame: boolean;
  pict_type: number;
  interlaced_frame: boolean;
}

/** Extracts frames from each video, for a view's `iterator`; each frame is a row. */
export function frameIterator(
  video: Expr<MediaRef, boolean>,
  options: { fps?: number; numFrames?: number; keyframesOnly?: boolean } = {},
): IteratorCall<{ pos: IntExpr<false>; frame: ImageExpr<false>; frame_attrs: JsonExpr<FrameAttrs, false> }> {
  const kwargs: Record<string, unknown> = {};
  if (options.fps !== undefined) kwargs['fps'] = options.fps;
  if (options.numFrames !== undefined) kwargs['num_frames'] = options.numFrames;
  if (options.keyframesOnly !== undefined) kwargs['keyframes_only'] = options.keyframesOnly;
  return new IteratorCall('pixeltable.functions.video.frame_iterator', [video], kwargs, [
    ['pos', IntExpr],
    ['frame', ImageExpr],
    ['frame_attrs', JsonExpr],
  ]);
}
