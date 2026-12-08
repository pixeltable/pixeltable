// What a JavaScript runtime must support to run the SDK, through its public API: a model class bound to a table, a
// query, and the /rpc round trip with a local daemon, here a stand-in that answers as one does. Run it from a project
// with @pixeltable/sdk installed, under Node, Bun or Deno:
//   node smoke.mjs; bun smoke.mjs; deno run --allow-all smoke.mjs

import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';

import * as pxt from '@pixeltable/sdk';

/** u32 head length, the JSON head, u32 part count, then each part with its u32 length. */
function frame(head, parts) {
  const json = new TextEncoder().encode(JSON.stringify(head));
  const out = new Uint8Array(8 + json.length + parts.reduce((n, p) => n + 4 + p.length, 0));
  const view = new DataView(out.buffer);
  view.setUint32(0, json.length);
  out.set(json, 4);
  view.setUint32(4 + json.length, parts.length);
  let offset = 8 + json.length;
  for (const p of parts) {
    view.setUint32(offset, p.length);
    out.set(p, offset + 4);
    offset += 4 + p.length;
  }
  return out;
}

const col = (name, colType) => ({ name, col_type: colType, value_expr: null });
const FILMS_MD = {
  $pxt: 'TableVersionMd',
  v: {
    tbl_md: { tbl_id: 't1', column_md: {}, index_md: {}, view_md: null },
    version_md: { version: 1 },
    schema_version_md: {
      columns: {
        0: col('title', { _classname: 'StringType', nullable: false }),
        1: col('year', { _classname: 'IntType', nullable: false }),
        2: col('emb', { _classname: 'ArrayType', nullable: true, shape: [2], numpy_dtype: 'float32' }),
      },
    },
  },
};
const COLUMN_TYPE = (classname) => ({ $pxt: 'ColumnType', v: { _classname: classname, nullable: true } });

const requests = [];
const server = createServer((req, res) => {
  const chunks = [];
  req.on('data', (chunk) => chunks.push(chunk));
  req.on('end', () => {
    const body = new Uint8Array(Buffer.concat(chunks));
    const headLength = new DataView(body.buffer, body.byteOffset).getUint32(0);
    const head = JSON.parse(new TextDecoder().decode(body.subarray(4, 4 + headLength)));
    requests.push(head);
    // np.save() of np.array([1.5, 2], dtype=np.float32)
    const npy = Uint8Array.from(
      atob(
        'k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDIsKSwgfSAgICAgICAg' +
          'ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAMA/AAAAQA==',
      ),
      (c) => c.charCodeAt(0),
    );
    const answer =
      head.method === 'get_table'
        ? { result: [FILMS_MD], parts: [] }
        : {
            result: {
              schema: { title: COLUMN_TYPE('StringType'), emb: COLUMN_TYPE('ArrayType') },
              rows: [['Heat', { $pxt: 'ndarray', v: 0 }]],
            },
            parts: [npy],
          };
    res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
    res.end(frame({ result: answer.result, error: null, current_md: null, is_stale_md: false }, answer.parts));
  });
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));

// a local proxy is found through the port lock under PIXELTABLE_HOME
const home = mkdtempSync(`${tmpdir()}/pxt-smoke-`);
mkdirSync(`${home}/proxy_smoke`);
writeFileSync(`${home}/proxy_smoke/port.lock`, JSON.stringify({ port: server.address().port }));
process.env.PIXELTABLE_HOME = home;

function check(what, actual, expected) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error(`${what}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
}

try {
  const TableModel = pxt.modelBase();
  class Films extends TableModel('films') {
    title = pxt.string();
    year = pxt.int();
    emb = pxt.array('float32', [2]).orNull();
  }
  await TableModel.bindAll('pxt://local:smoke');
  const f = Films.table();
  const rows = await f.where(f.year.gt(1990)).select({ title: f.title, emb: f.emb }).collect();

  check('the query', requests.at(-1).args.query.where_clause._classname, 'Comparison');
  check('the title', rows[0].title, 'Heat');
  check('the array', [rows[0].emb instanceof pxt.NDArray, rows[0].emb?.dtype, rows[0].emb?.toList()], [
    true,
    'float32',
    [1.5, 2],
  ]);
  const runtime = globalThis.Bun ? `Bun ${Bun.version}` : globalThis.Deno ? `Deno ${Deno.version.deno}` : `Node ${process.version}`;
  console.log(`@pixeltable/sdk works under ${runtime}`);
} finally {
  server.close();
}
