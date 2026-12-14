// The schema of the proxy tests (proxy.test.ts), which needs no machine-learning packages: a table with computed columns over
// numbers, strings, Json, an array and an image, a filtered view, and an iterator view.

import * as pxt from '@pixeltable/sdk';
import { image, string } from '@pixeltable/sdk/functions';

export const TableModel = pxt.modelBase();

export class Items extends TableModel('items') {
  title = pxt.string();
  year = pxt.int();
  score = pxt.float().orNull();
  tags = pxt.json().orNull();
  emb = pxt.array('float32', [3]).orNull();
  poster = pxt.image().orNull();

  title_upper = this.title.upper();
  label = string.format('{0} ({1})', this.title, this.year);
  decade = this.year.floorDiv(10).mul(10);
  first_tag = this.tags.at(0);
  poster_width = this.poster.width;
  thumbnail = this.poster.resize([16, 16]);

  indexes() {
    return [pxt.btreeIndex(this.year)];
  }
}

const items = Items.cols();

export class Recent extends TableModel('recent', { base: Items.where(items.year.gte(2000)) }) {
  doubled = this.score.mul(2);
}

export class Tiles extends TableModel('tiles', { base: Items, iterator: image.tileIterator(items.poster, [64, 64]) }) {
  tile_width = this.tile.width;
}
