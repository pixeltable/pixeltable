// The end-to-end test: the SDK against a local proxy that runs this checkout's Pixeltable, after
// `pxt schema update app.tsx <target>` created the tables. A change on the Python side that breaks the SDK fails here.
//   node --import @pixeltable/sdk/register run.ts pxt://local:<db>

import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';

import * as pxt from '@pixeltable/sdk';

import { Items, Recent, Tiles, TableModel } from './app.tsx';

const target = process.argv[2] ?? 'pxt://local:ts-e2e';
const poster = fileURLToPath(new URL('../../../../tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG', import.meta.url));

await TableModel.bindAll(target);
const t = Items.table();
await t.delete();

// the row with an image goes last, since the daemon inserts rows that carry a file after the others
const inserted = await t.insert([
  { title: 'Heat', year: 1995, score: 8.3, tags: ['crime', 'drama'], emb: pxt.ndarray([1, 2, 3], 'float32') },
  { title: 'Primer', year: 2004, score: null, tags: null },
  { title: 'Arrival', year: 2016, score: 7.9, tags: ['scifi'], poster },
]);
assert.equal(inserted.insertedRows, 3);

// head and tail in insertion order
assert.deepEqual((await t.head(2)).map((r) => r.title), ['Heat', 'Primer']);
assert.deepEqual((await t.tail(1)).map((r) => r.title), ['Arrival']);

// where, select, orderBy; computed columns over strings, Json and numbers
const since2000 = await t
  .where(t.year.gte(2000))
  .select({ label: t.label, upper: t.title_upper, tag: t.first_tag, decade: t.decade })
  .orderBy(t.year)
  .collect();
assert.deepEqual(since2000, [
  { label: 'Primer (2004)', upper: 'PRIMER', tag: null, decade: 2000 },
  { label: 'Arrival (2016)', upper: 'ARRIVAL', tag: 'scifi', decade: 2010 },
]);

// groupBy with aggregates
const byDecade = await t.groupBy(t.decade).select({ decade: t.decade, n: pxt.count(t.title) }).orderBy(t.decade).collect();
assert.deepEqual(byDecade, [
  { decade: 1990, n: 1 },
  { decade: 2000, n: 1 },
  { decade: 2010, n: 1 },
]);

// an array comes back as an NDArray of its dtype
const [heat] = await t.where(t.title.eq('Heat')).select({ emb: t.emb }).collect();
const emb = heat!.emb!;
assert.ok(emb instanceof pxt.NDArray);
assert.deepEqual([emb.dtype, emb.toList()], ['float32', [1, 2, 3]]);

// an image inserted from a local file, a column computed from it, and one computed in the query
const [arrival] = await t
  .where(t.poster.isNotNull())
  .select({ poster: t.poster, width: t.poster_width, thumbnail: t.thumbnail, turned: t.poster.rotate(90) })
  .collect();
assert.ok((await arrival!.poster!.fetch()).length > 1000);
assert.equal(typeof arrival!.width, 'number');
assert.ok((await arrival!.thumbnail!.fetch()).length > 0);
assert.equal(arrival!.turned!.mimeType, 'image/png');

// update by an expression; the filtered view follows
const updated = await t.update({ score: t.score.add(1) }, t.title.eq('Arrival'));
assert.equal(updated.updatedRows, 1);
const recent = Recent.table();
assert.deepEqual(await recent.select({ title: recent.title, doubled: recent.doubled }).orderBy(recent.title).collect(), [
  { title: 'Arrival', doubled: 17.8 },
  { title: 'Primer', doubled: null },
]);

// the iterator view has a row per tile of the poster
const tiles = Tiles.table();
assert.ok((await tiles.count()) > 0);
const [tile] = await tiles.select({ width: tiles.tile_width }).limit(1).collect();
assert.equal(tile!.width, 64);

// delete
assert.equal((await t.delete(t.year.lt(2000))).deletedRows, 1);
assert.equal(await t.count(), 2);

console.log(`the end-to-end test passed against ${target}`);
