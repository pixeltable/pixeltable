import assert from 'node:assert/strict';
import { test } from 'node:test';

import { modelSpec } from '../src/codec.ts';
import { image } from '../src/generated/functions/index.ts';
import * as pxt from '../src/index.ts';

const TableModel = pxt.modelBase();

class Films extends TableModel('films') {
  title = pxt.string();
  year = pxt.int();
  poster = pxt.image().orNull();
  decade = this.year.floorDiv(10);
}

const films = Films.cols();

class Recent extends TableModel('recent', { base: Films.where(films.year.gte(1990)).where(films.title.isNotNull()) }) {
  label = this.title.upper();
  next_decade = this.decade.add(1);
}

class Tiles extends TableModel('tiles', { base: Films, iterator: image.tileIterator(films.poster, [80, 80], { overlap: [8, 8] }) }) {
  tile_width = this.tile.width;
}

test("a filtered view's spec holds its base, a filter over the base's columns, and only its own columns", () => {
  const spec = modelSpec(Recent);
  assert.deepEqual(spec.base, {
    from: 'films',
    where: {
      op: 'and',
      args: [
        { op: 'gte', args: [{ col: 'year' }, 1990] },
        { op: 'isNotNull', args: [{ col: 'title' }] },
      ],
    },
  });
  assert.deepEqual(spec.columns, [
    ['label', { value: { method: 'upper', on: { col: 'title' }, args: [], kwargs: {} } }],
    ['next_decade', { value: { op: 'add', args: [{ col: 'decade' }, 1] } }],
  ]);
});

test("an iterator view carries the iterator's call, and its body refers to the outputs", () => {
  const spec = modelSpec(Tiles);
  assert.deepEqual(spec.base, { from: 'films', where: null });
  assert.deepEqual(spec.iterator, {
    call: 'pixeltable.functions.image.tile_iterator',
    args: [{ col: 'poster' }, [80, 80]],
    kwargs: { overlap: [8, 8] },
  });
  assert.deepEqual(spec.columns, [['tile_width', { value: { prop: 'width', on: { col: 'tile' } } }]]);
});
