// The wrappers generated from Python's function signatures: what each call records, and what it refuses.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { document, huggingface, image, openai, video } from '../src/generated/functions/index.ts';
import * as pxt from '../src/index.ts';
import { layout } from '../src/model.ts';

const TableModel = pxt.modelBase();

class Films extends TableModel('films') {
  title = pxt.string();
  year = pxt.int();
  budget = pxt.float().orNull();
  clip = pxt.video();
  script = pxt.document();
}

const f = layout(Films).instance as Films;

test('options become keyword arguments under their Python names', () => {
  const answer = openai.chatCompletions([{ role: 'user', content: f.title }], {
    model: 'gpt-4o-mini',
    modelKwargs: { max_tokens: 10 },
  });
  assert.ok(answer instanceof pxt.JsonExpr);
  assert.equal(answer.node.kind, 'call');
  assert.deepEqual(answer.node.kind === 'call' && answer.node.kwargs, {
    model: 'gpt-4o-mini',
    model_kwargs: { max_tokens: 10 },
  });
  const replaced = f.title.replaceRe('a+', 'b', { n: 1 });
  assert.deepEqual(replaced.node.kind === 'method' && [replaced.node.args, replaced.node.kwargs], [['a+', 'b'], { n: 1 }]);
});

test('an option the function does not have is refused', () => {
  assert.throws(
    () => f.title.contains('x', { cases: false } as never),
    /contains\(\) has no option 'cases'; its options are case/,
  );
});

test('a function is called by the path that defines it, and a method by its name', () => {
  const cropped = video.crop(f.clip, [0, 0, 10, 10]);
  assert.equal(cropped.node.kind === 'call' && cropped.node.path, 'pixeltable.functions.video.filters.crop');
  const upper = f.title.upper();
  assert.deepEqual(upper.node.kind === 'method' && [upper.node.name, upper.node.path], [
    'upper',
    'pixeltable.functions.string.upper',
  ]);
});

test('a generated function has its Python path, and using() binds its options under their Python names', () => {
  assert.deepEqual([huggingface.clip.path, huggingface.clip.bound], ['pixeltable.functions.huggingface.clip', {}]);
  const clip = huggingface.clip.using({ modelId: 'openai/clip-vit-base-patch32' });
  assert.deepEqual([clip.path, clip.bound], [
    'pixeltable.functions.huggingface.clip',
    { model_id: 'openai/clip-vit-base-patch32' },
  ]);
  assert.throws(() => huggingface.clip.using({ model: 'x' } as never), /clip\(\) has no option 'model'/);
  // an embedding index takes it as a function
  assert.deepEqual(pxt.embeddingIndex(f.title, { embedding: clip }), { kind: 'embedding', column: f.title, embedding: clip });
});

test("an overloaded function's result type follows its first argument", () => {
  assert.ok(pxt.sum(f.year) instanceof pxt.IntExpr);
  assert.ok(pxt.sum(f.budget) instanceof pxt.FloatExpr);
  assert.ok(pxt.max(f.title) instanceof pxt.StringExpr);
  assert.ok(pxt.coalesce(f.budget, 0) instanceof pxt.FloatExpr);
});

test('an iterator call carries its outputs', () => {
  const frames = video.frameIterator(f.clip, { numFrames: 4 });
  assert.equal(frames.path, 'pixeltable.functions.video.iterators.frame_iterator');
  assert.deepEqual(frames.kwargs, { num_frames: 4 });
  assert.deepEqual(
    frames.outputs.map(([name, cls]) => [name, cls]),
    [
      ['pos', pxt.IntExpr],
      ['frame', pxt.ImageExpr],
      ['frame_attrs', pxt.JsonExpr],
    ],
  );
  const tiles = image.tileIterator(f.clip.extractFrame({ timestamp: 1 }), [80, 80]);
  assert.deepEqual(
    tiles.outputs.map(([name]) => name),
    ['pos', 'tile', 'tile_coord', 'tile_box'],
  );
  // documentSplitter() is written by hand: its outputs depend on its options
  const chunks = document.documentSplitter(f.script, 'heading', { metadata: 'title, page', skipTags: ['nav'] });
  assert.deepEqual(
    chunks.outputs.map(([name]) => name),
    ['pos', 'text', 'title', 'page'],
  );
  assert.deepEqual(chunks.kwargs, { metadata: 'title, page', skip_tags: ['nav'] });
});
