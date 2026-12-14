// Tests against a local proxy that runs this checkout's Pixeltable, as the Python suite's proxy tests do: the proxy gets
// the tables of proxy/app.tsx from `pxt schema update`, and the SDK reads and writes them, so that a change on the
// Python side that breaks the SDK fails here. They need the built package, which proxy/app.tsx imports as
// @pixeltable/sdk (`npm run build`), and `pxt` on PATH with the serve extra.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import * as pxt from '@pixeltable/sdk';
import '@pixeltable/sdk/register';

// imported once the register hook is in place, which a static import would precede
const { Items, Recent, Tiles, TableModel } = await import('./proxy/app.tsx');

const proxy = 'ts-proxy-tests';
const target = `pxt://local:${proxy}`;
const project = fileURLToPath(new URL('./proxy/', import.meta.url));
const poster = fileURLToPath(new URL('../../../tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG', import.meta.url));

function runPxt(...args: string[]): void {
  const result = spawnSync('pxt', args, { cwd: project, encoding: 'utf8' });
  if (result.error !== undefined || result.status !== 0) {
    const why = result.error?.message ?? result.stderr.trim();
    throw new Error(`pxt ${args.join(' ')} failed (the proxy tests need pxt on PATH, with the serve extra): ${why}`);
  }
}

before(async () => {
  runPxt('localproxy', 'start', proxy);
  runPxt('schema', 'update', 'app.tsx', target);
  await TableModel.bindAll(target);
});

// stops the proxy, and drops its database and home
after(() => runPxt('localproxy', 'delete', proxy));

// The tests run in order, on the same table.

test('rows go in, and head, tail, where, select, orderBy and groupBy read them back', async () => {
  const t = Items.table();
  // what an interrupted run left in the proxy's database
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

  // computed columns over strings, Json and numbers
  const since2000 = await t
    .where(t.year.gte(2000))
    .select({ label: t.label, upper: t.title_upper, tag: t.first_tag, decade: t.decade })
    .orderBy(t.year)
    .collect();
  assert.deepEqual(since2000, [
    { label: 'Primer (2004)', upper: 'PRIMER', tag: null, decade: 2000 },
    { label: 'Arrival (2016)', upper: 'ARRIVAL', tag: 'scifi', decade: 2010 },
  ]);

  const byDecade = await t.groupBy(t.decade).select({ decade: t.decade, n: pxt.count(t.title) }).orderBy(t.decade).collect();
  assert.deepEqual(byDecade, [
    { decade: 1990, n: 1 },
    { decade: 2000, n: 1 },
    { decade: 2010, n: 1 },
  ]);
});

test('an array comes back as an NDArray of its dtype', async () => {
  const t = Items.table();
  const [heat] = await t.where(t.title.eq('Heat')).select({ emb: t.emb }).collect();
  const emb = heat!.emb!;
  assert.ok(emb instanceof pxt.NDArray);
  assert.deepEqual([emb.dtype, emb.toList()], ['float32', [1, 2, 3]]);
});

test('an image inserted from a local file, a column computed from it, and one computed in the query', async () => {
  const t = Items.table();
  const [arrival] = await t
    .where(t.poster.isNotNull())
    .select({ poster: t.poster, width: t.poster_width, thumbnail: t.thumbnail, turned: t.poster.rotate(90) })
    .collect();
  assert.ok((await arrival!.poster!.fetch()).length > 1000);
  assert.equal(typeof arrival!.width, 'number');
  assert.ok((await arrival!.thumbnail!.fetch()).length > 0);
  assert.equal(arrival!.turned!.mimeType, 'image/png');
});

test('an update by an expression, which the filtered view follows', async () => {
  const t = Items.table();
  const updated = await t.update({ score: t.score.add(1) }, t.title.eq('Arrival'));
  assert.equal(updated.updatedRows, 1);
  const recent = Recent.table();
  assert.deepEqual(await recent.select({ title: recent.title, doubled: recent.doubled }).orderBy(recent.title).collect(), [
    { title: 'Arrival', doubled: 17.8 },
    { title: 'Primer', doubled: null },
  ]);
});

test('the iterator view has a row per tile of the poster', async () => {
  const tiles = Tiles.table();
  assert.ok((await tiles.count()) > 0);
  const [tile] = await tiles.select({ width: tiles.tile_width }).limit(1).collect();
  assert.equal(tile!.width, 64);
});

test('a delete by an expression', async () => {
  const t = Items.table();
  assert.equal((await t.delete(t.year.lt(2000))).deletedRows, 1);
  assert.equal(await t.count(), 2);
});
