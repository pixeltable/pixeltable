// Reads and writes the films table from TypeScript, over the same /rpc protocol as the Python client.
// Run after `pxt schema update app.tsx <target>`:
//   node --import pixeltable/register demo.ts pxt://org:db
// On a local proxy, CLIP needs two more Python packages: `npx pxt install transformers torch`.

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import * as pxt from 'pixeltable';
import { huggingface } from 'pixeltable/functions';

import { CLIP_MODEL, Films, PosterTiles, RecentFilms, TableModel } from './app.tsx';

const target = process.argv[2] ?? 'pxt://local:tsdemo';

// a table opened by path, as pxt.get_table() opens one in Python; its columns are its properties
const t = await pxt.getTable(`${target}/films`);
console.log(`${t.uri}: ${await t.count()} rows; columns ${t.columns().join(', ')}`);
console.log('insert:', await t.insert([{ title: 'Heat', year: 1995, budget: 60, revenue: 187.4 }]));
const recent = await t
  .where(t.year.gt(1990).and(t.title_len.gte(5)))
  .select(t.title, t.margin)
  .orderBy(t.margin, { asc: false })
  .limit(2)
  .collect();
console.log('top margins since 1990:', recent);

// the models, bound to their tables as TableModel.bind_all() binds them in Python; a model's rows are typed
await TableModel.bindAll(target);
const f = Films.table();
const hits: { label: string; roi_pct: number | null }[] = await f
  .where(f.is_hit)
  .select({ label: f.label, roi_pct: f.margin.mul(100).round({ digits: 1 }) })
  .orderBy(f.margin, { asc: false })
  .collect();
console.log('hits:');
console.table(hits);
const byDecade = await f
  .groupBy(f.decade)
  .select({ decade: f.decade, films: pxt.count(f.title), revenue: pxt.sum(f.revenue) })
  .orderBy(f.decade)
  .collect();
console.log('by decade:');
console.table(byDecade);
console.log('delete:', await f.delete(f.title.eq('Heat')));

// media: a poster inserted from a URL, a local file or bytes; a MediaRef fetches its bytes
const images = new URL('../../../../tests/data/imagenette2-160/', import.meta.url);
const status = await f.insert([
  {
    title: 'Alien',
    year: 1979,
    budget: 11,
    revenue: 184,
    poster: 'https://raw.githubusercontent.com/pixeltable/pixeltable/main/docs/resources/images/000000000009.jpg',
  },
  { title: 'Brazil', year: 1985, budget: 15, revenue: 9.9, poster: fileURLToPath(new URL('ILSVRC2012_val_00000557.JPEG', images)) },
  { title: 'Cube', year: 1997, budget: 0.4, revenue: 8.9, poster: readFileSync(fileURLToPath(new URL('ILSVRC2012_val_00001432.JPEG', images))) },
]);
console.log('insert with posters:', status);
const posters = await f
  .where(f.poster.isNotNull())
  .select({ title: f.title, poster: f.poster, width: f.poster_width, thumbnail: f.thumbnail, turned: f.poster.rotate(90) })
  .orderBy(f.title)
  .collect();
for (const p of posters) {
  const [poster, thumbnail, turned] = await Promise.all([p.poster?.fetch(), p.thumbnail?.fetch(), p.turned?.fetch()]);
  console.log(
    `${p.title}: poster ${poster?.length} bytes, ${p.width}px wide; thumbnail ${thumbnail?.length} bytes; ` +
      `rotated in the query ${turned?.length} bytes of ${p.turned?.mimeType}`,
  );
}

// similarity search, through the CLIP indexes: titles by a string, and posters by an image and by a vector
const like = f.title.similarity({ string: 'brazilian' });
console.log(
  'titles like "brazilian":',
  await f.select({ title: f.title, score: like }).orderBy(like, { asc: false }).limit(2).collect(),
);
const byImage = f.poster.similarity({ image: fileURLToPath(new URL('ILSVRC2012_val_00000557.JPEG', images)) });
console.log(
  "posters like Brazil's:",
  await f.where(f.poster.isNotNull()).select({ title: f.title, score: byImage }).orderBy(byImage, { asc: false }).limit(2).collect(),
);
// the vector is CLIP's embedding of a string, from its generated wrapper; it arrives as an NDArray
const [{ query }] = await f.select({ query: huggingface.clip('a bowl of food', { modelId: CLIP_MODEL }) }).limit(1).collect();
const byVector = f.poster.similarity({ vector: query });
console.log(
  `posters like "a bowl of food", by a ${query.dtype} vector of ${query.size}:`,
  await f.where(f.poster.isNotNull()).select({ title: f.title, score: byVector }).orderBy(byVector, { asc: false }).limit(2).collect(),
);

// update by an expression; the filtered view follows
const raised = await f.update({ revenue: f.revenue.mul(2) }, f.title.eq('Cube'), { returnRows: true });
console.log('update:', raised.updatedRows, 'row; margin now', raised.rows?.[0]?.margin, `; ${raised.cascadedRows} view rows`);

// the first and last rows in insertion order, a sample, and every row through a cursor
console.log('head:', (await f.head(2)).map((r) => r.title), 'tail:', (await f.tail(1)).map((r) => r.title));
console.log('sample:', (await f.sample({ n: 2, seed: 1 }).select({ title: f.title }).collect()).length, 'rows');
let paged = 0;
for await (const _ of f.cursor({ batchSize: 2 })) {
  paged++;
}
console.log(`cursor: ${paged} rows in pages of 2`);

// views: rows of a filtered view, and of an iterator view with one row per poster tile
const rf = RecentFilms.table();
console.log(
  'recent films:',
  await rf.select({ label: rf.label, roi_pct: rf.roi_pct }).orderBy(rf.roi_pct, { asc: false }).collect(),
);
const tiles = PosterTiles.table();
const firstTiles = await tiles
  .select({ title: tiles.title, pos: tiles.pos, box: tiles.tile_box, width: tiles.tile_width, tile: tiles.tile })
  .orderBy(tiles.title)
  .orderBy(tiles.pos)
  .limit(3)
  .collect();
console.log(`poster tiles: ${await tiles.count()}; the first three:`);
for (const t of firstTiles) {
  console.log(`  ${t.title} tile ${t.pos} at ${JSON.stringify(t.box)}: ${t.width}px wide, ${(await t.tile.fetch()).length} bytes`);
}
console.log('delete posters:', await f.delete(f.poster.isNotNull()));
console.log(`${await f.count()} rows`);
