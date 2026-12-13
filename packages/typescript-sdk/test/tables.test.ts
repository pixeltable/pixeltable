// Table writes and queries as the daemon receives them, from a fake daemon that records each request. The expected
// forms are those of Python's TableProxy and Query.as_dict().

import assert from 'node:assert/strict';
import { test } from 'node:test';

import * as pxt from '../src/index.ts';
import { NDArray } from '../src/ndarray.ts';
import { TableHandle, tableOf } from '../src/table.ts';
import type { Transport } from '../src/transport.ts';

type Head = Record<string, any>;

const BIG = 2n ** 60n + 1n;

function frame(head: unknown, parts: readonly Uint8Array[]): Uint8Array {
  const json = new TextEncoder().encode(
    JSON.stringify(head, (_k, v: unknown) => (typeof v === 'bigint' ? JSON.rawJSON(v.toString()) : v)),
  );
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

function unframe(body: Uint8Array): { head: Head; text: string; parts: Uint8Array[] } {
  const view = new DataView(body.buffer, body.byteOffset, body.byteLength);
  const n = view.getUint32(0);
  const text = new TextDecoder().decode(body.subarray(4, 4 + n));
  const parts: Uint8Array[] = [];
  let offset = 8 + n;
  for (let i = 0; i < view.getUint32(4 + n); i++) {
    const len = view.getUint32(offset);
    parts.push(body.slice(offset + 4, offset + 4 + len));
    offset += 4 + len;
  }
  return { head: JSON.parse(text) as Head, text, parts };
}

/** A daemon that answers get_table with md, and every other request with answer(request). */
function fakeDaemon(md: unknown[], answer: (req: Head, parts: Uint8Array[]) => { result: unknown; parts?: Uint8Array[] }) {
  const requests: { head: Head; text: string; parts: Uint8Array[] }[] = [];
  const transport: Transport = {
    async post(_path, body) {
      const req = unframe(body);
      requests.push(req);
      const reply = req.head['method'] === 'get_table' ? { result: md } : answer(req.head, req.parts);
      return frame({ result: reply.result, error: null, current_md: null, is_stale_md: false }, reply.parts ?? []);
    },
    async get() {
      throw new Error('no media here');
    },
  };
  return { transport, requests };
}

const col = (name: string, colType: Record<string, unknown>, computed = false) => ({
  name,
  col_type: colType,
  value_expr: computed ? {} : null,
});

function tableMd(id: string, columns: Record<string, unknown>, iterator = false, indexMd: unknown = {}): unknown {
  return {
    $pxt: 'TableVersionMd',
    v: {
      tbl_md: { tbl_id: id, column_md: {}, index_md: indexMd, view_md: iterator ? { iterator_call: {} } : null },
      version_md: { version: 4 },
      schema_version_md: { columns },
    },
  };
}

const ITEMS = [
  tableMd('t1', {
    '0': col('id', { _classname: 'IntType', nullable: false }),
    '1': col('title', { _classname: 'StringType', nullable: false }),
    '2': col('score', { _classname: 'FloatType', nullable: true }),
    '3': col('emb', { _classname: 'ArrayType', nullable: true, shape: [3], numpy_dtype: 'float32' }),
    '4': col('blob', { _classname: 'BinaryType', nullable: true }),
    '5': col('uid', { _classname: 'UUIDType', nullable: true }),
    '6': col('doubled', { _classname: 'FloatType', nullable: true }, true),
  }, false, {
    '0': { name: 'title_idx', indexed_col_tbl_id: 't1', indexed_col_id: 1, schema_version_drop: null, class_fqn: 'pixeltable.index.embedding_index.EmbeddingIndex' },
  }),
];

const STATUS = (rows: unknown[] | null = null) => ({
  $pxt: 'UpdateStatus',
  v: {
    updated_cols: ['items.score'],
    cols_with_excs: [],
    rows,
    row_count_stats: { inserted_rows: 0, deleted_rows: 0, updated_rows: 2, num_excs: 0, skipped_rows: 0 },
    cascade_row_count_stats: { inserted_rows: 0, deleted_rows: 0, updated_rows: 3, num_excs: 1, skipped_rows: 0 },
  },
});

async function items(answer: Parameters<typeof fakeDaemon>[1]) {
  const daemon = fakeDaemon(ITEMS, answer);
  const t = tableOf(await TableHandle.open('pxt://local:db/items', daemon.transport));
  return { t, requests: daemon.requests };
}

const ref = (colId: number) => ({
  _classname: 'ColumnRef',
  tbl_id: 't1',
  effective_version: null,
  col_tbl_id: 't1',
  col_tbl_effective_version: null,
  col_id: colId,
  perform_validation: false,
});

test('update() sends values and expressions as value_spec, and reads the status', async () => {
  const { t, requests } = await items(() => ({ result: STATUS([{ id: 1, score: 2.5 }]) }));
  const status = await t.update({ score: t.score.add(1), title: 'x' }, t.id.gt(0), { returnRows: true });
  const args = requests.at(-1)!.head['args'] as Head;
  assert.equal(requests.at(-1)!.head['method'], 'update');
  assert.deepEqual(args['value_spec'], {
    score: { $pxt: 'Expr', v: { _classname: 'ArithmeticExpr', operator: 0, components: [ref(2), { _classname: 'Literal', val: 1, col_type: { _classname: 'IntType', nullable: false } }] } },
    title: 'x',
  });
  assert.equal(args['where']['$pxt'], 'Expr');
  assert.equal(args['return_rows'], true);
  assert.deepEqual(status, {
    insertedRows: 0,
    updatedRows: 2,
    deletedRows: 0,
    skippedRows: 0,
    cascadedRows: 3,
    numExcs: 1,
    updatedColumns: ['items.score'],
    columnsWithErrors: [],
    rows: [{ id: 1, score: 2.5 }],
  });
});

test('arrays, bytes and big integers travel as Python sends them', async () => {
  const { t, requests } = await items(() => ({ result: STATUS() }));
  await t.insert(
    [
      { id: 1, title: 'a', emb: [1, 2, 3], blob: new Uint8Array([7, 8]) },
      { id: BIG as unknown as number, title: 'b', emb: new Float32Array([4, 5, 6]) },
    ],
    { onError: 'ignore', ifExists: 'ignore' },
  );
  const { head, text, parts } = requests.at(-1)!;
  const [first, second] = head['args']['rows'] as Head[];
  assert.deepEqual([first!['emb'], first!['blob'], second!['emb']], [
    { $pxt: 'ndarray', v: 0 },
    { $pxt: 'bytes', v: 1 },
    { $pxt: 'ndarray', v: 2 },
  ]);
  assert.deepEqual(NDArray.fromNpy(parts[0]!).toList(), [1, 2, 3]);
  assert.equal(NDArray.fromNpy(parts[0]!).dtype, 'float32'); // the column's dtype
  assert.deepEqual(parts[1], new Uint8Array([7, 8]));
  assert.ok(text.includes(`"id":${BIG}`)); // the exact integer, not a rounded one
  assert.deepEqual([head['args']['on_error'], head['args']['if_exists']], ['ignore', 'ignore']);
});

test('batchUpdate(), recomputeColumns() and compute() send their Python arguments', async () => {
  const batch = {
    $pxt: 'RowBatch',
    v: {
      schema: { title: { _classname: 'StringType', nullable: false }, doubled: { _classname: 'FloatType', nullable: true } },
      rows: [['a', 4.0], ['b', null]],
      errors: [{}, { doubled: { errortype: 'ZeroDivisionError', errormsg: 'division by zero' } }],
      index_values: [{}, {}],
    },
  };
  const { t, requests } = await items((req) => ({ result: req['method'] === 'compute' ? batch : STATUS() }));
  await t.batchUpdate([{ id: 1, score: 3 }], { ifNotExists: 'insert' });
  assert.deepEqual(requests.at(-1)!.head['args'], {
    rows: [{ id: 1, score: 3 }],
    if_not_exists: 'insert',
    return_rows: false,
  });
  await t.recomputeColumns([t.doubled], { errorsOnly: true });
  assert.deepEqual(requests.at(-1)!.head['args'], { columns: ['doubled'], where: null, errors_only: true });
  const rows = await t.compute([{ id: 1, title: 'a', score: 2 }], { outputs: ['title', 'doubled'], onError: 'ignore' });
  assert.deepEqual(requests.at(-1)!.head['args']['outputs'], ['title', 'doubled']);
  assert.deepEqual(rows, [{ title: 'a', doubled: 4 }, { title: 'b', doubled: null }]);
  assert.deepEqual(rows[1]![pxt.cellErrors], { doubled: { type: 'ZeroDivisionError', message: 'division by zero' } });
});

const queryOf = (req: Head): Head => req['args']['query'] as Head;
const rows = (ids: number[]) => ({ schema: { id: { $pxt: 'ColumnType', v: { _classname: 'IntType', nullable: false } } }, rows: ids.map((id) => [id]) });

test('head(), tail(), distinct(), sample() and offset() build the query that Python builds', async () => {
  const { t, requests } = await items(() => ({ result: rows([3, 2]) }));
  const rowid = { _classname: 'RowidRef', tbl_id: 't1', effective_version: null, normalized_base_id: 't1', normalized_base_effective_version: null, idx: 0 };
  await t.head(2);
  assert.deepEqual(queryOf(requests.at(-1)!.head)['order_by_clause'], [{ $pxt: 'tuple', v: [rowid, true] }]);
  assert.equal(queryOf(requests.at(-1)!.head)['limit_val']['val'], 2);
  // tail() reads the last rows newest first, and returns them in insertion order
  assert.deepEqual((await t.tail(2)).map((r) => r['id']), [2, 3]);
  assert.deepEqual(queryOf(requests.at(-1)!.head)['order_by_clause'], [{ $pxt: 'tuple', v: [rowid, false] }]);
  await t.select(t.title).distinct().collect();
  assert.deepEqual(queryOf(requests.at(-1)!.head)['group_by_clause'], [ref(1)]);
  await t.sample({ n: 2, seed: 7, stratifyBy: t.title }).collect();
  assert.deepEqual(queryOf(requests.at(-1)!.head)['sample_clause'], {
    _classname: 'SampleClause',
    version: 1,
    n: 2,
    n_per_stratum: null,
    fraction: null,
    seed: 7,
    stratify_exprs: [ref(1)],
  });
  await t.orderBy(t.id).limit(5).offset(10).collect();
  assert.equal(queryOf(requests.at(-1)!.head)['offset_val']['val'], 10);
  assert.throws(() => t.orderBy(t.id).sample({ n: 1 }), /sample\(\) cannot be used with orderBy\(\)/);
  assert.throws(() => t.sample({ n: 1, fraction: 0.5 }), /Exactly one of `n`, `nPerStratum`, or `fraction`/);
  await assert.rejects(t.orderBy(t.id).head(), /head\(\) cannot be used with orderBy\(\)/);
});

test('cursor() pages in insertion order until a short page', async () => {
  const pages = [[1, 2], [3, 4], [5]];
  const { t, requests } = await items(() => ({ result: rows(pages.shift()!) }));
  const seen: unknown[] = [];
  for await (const row of t.cursor({ batchSize: 2 })) {
    seen.push(row['id']);
  }
  assert.deepEqual(seen, [1, 2, 3, 4, 5]);
  const offsets = requests.slice(1).map((r) => queryOf(r.head)['offset_val']['val']);
  assert.deepEqual(offsets, [0, 2, 4]);
  for (const batchSize of [0, -1, 1.5]) {
    await assert.rejects(t.cursor({ batchSize }).next(), /cursor\(\) takes a batchSize of 1 or more/);
  }
});

test("an iterator view's insertion order has a rowid component for itself and one for its base", async () => {
  const md = [tableMd('view', { '0': col('pos', { _classname: 'IntType', nullable: false }) }, true), tableMd('base', {})];
  const daemon = fakeDaemon(md, () => ({ result: rows([]) }));
  const v = tableOf(await TableHandle.open('pxt://local:db/view', daemon.transport));
  await v.head();
  const refs = (queryOf(daemon.requests.at(-1)!.head)['order_by_clause'] as Head[]).map((o) => o['v'][0]);
  assert.deepEqual(
    refs.map((r: Head) => [r['tbl_id'], r['normalized_base_id'], r['idx']]),
    [
      ['view', 'base', 0],
      ['view', 'view', 1],
    ],
  );
});

test('a response reads an integer past 2^53 as a bigint, and an array as an NDArray', async () => {
  const npy = pxt.ndarray([1, 2], 'float32').toNpy();
  const { t } = await items(() => ({
    result: {
      schema: {
        id: { $pxt: 'ColumnType', v: { _classname: 'IntType', nullable: false } },
        emb: { $pxt: 'ColumnType', v: { _classname: 'ArrayType', nullable: true } },
      },
      rows: [[BIG, { $pxt: 'ndarray', v: 0 }]],
    },
    parts: [npy],
  }));
  const [row] = await t.collect();
  assert.equal(row!['id'], BIG);
  assert.deepEqual((row!['emb'] as NDArray).toList(), [1, 2]);
});

test('a string compared with a UUID column is a UUID literal', async () => {
  const { t, requests } = await items(() => ({ result: rows([]) }));
  await t.where(t.uid.eq('2f1e7a4c-1b6f-4c6b-9a8e-0a1b2c3d4e5f')).collect();
  const literal = queryOf(requests.at(-1)!.head)['where_clause']['components'][1];
  assert.deepEqual(literal['col_type'], { _classname: 'UUIDType', nullable: false });
});

test('similarity() compares with a vector as an array literal, and with an image as an image part', async () => {
  const { t, requests } = await items(() => ({ result: rows([]) }));
  const item = (req: { head: Head }) => queryOf(req.head)['select_list'][0]['v'][0]['components'][0];
  await t.select(t.title.similarity({ vector: [1, 0, 0] })).collect();
  assert.deepEqual(item(requests.at(-1)!), {
    _classname: 'Literal',
    val: [1, 0, 0],
    col_type: { _classname: 'ArrayType', nullable: false, shape: [3], numpy_dtype: 'float32' },
  });
  const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
  await t.select(t.title.similarity({ image: png })).collect();
  assert.deepEqual(item(requests.at(-1)!)['val'], { $pxt: 'image', format: null, v: 0 });
  assert.deepEqual(requests.at(-1)!.parts, [png]);
});

test("a view made from a select list has only its own columns, as Python's TablePath.column_md() gives them", async () => {
  const view = {
    $pxt: 'TableVersionMd',
    v: {
      tbl_md: { tbl_id: 'v1', column_md: {}, index_md: {}, view_md: { iterator_call: null, include_base_columns: false } },
      version_md: { version: 1 },
      schema_version_md: { columns: { '0': col('label', { _classname: 'StringType', nullable: false }) } },
    },
  };
  const daemon = fakeDaemon([view, ...ITEMS], () => ({ result: rows([]) }));
  const handle = await TableHandle.open('pxt://local:db/labels', daemon.transport);
  assert.deepEqual(handle.columnNames(), ['label']);
  // distinct() without a select list groups by the visible columns, as in Query.distinct()
  await tableOf(handle).distinct().collect();
  assert.deepEqual(queryOf(daemon.requests.at(-1)!.head)['group_by_clause'], [{ ...ref(0), tbl_id: 'v1', col_tbl_id: 'v1' }]);
});

test('a write that the daemon withholds for stale metadata goes again, encoded against the refreshed metadata', async () => {
  // the refreshed metadata has title under a new column id, as after it was dropped and added again elsewhere
  const refreshed = [
    tableMd('t1', {
      '0': col('id', { _classname: 'IntType', nullable: false }),
      '7': col('title', { _classname: 'StringType', nullable: false }),
    }),
  ];
  const requests: Head[] = [];
  const transport: Transport = {
    async post(_path, body) {
      const req = unframe(body).head;
      requests.push(req);
      if (req['method'] === 'get_table') {
        return frame({ result: ITEMS, error: null, current_md: null, is_stale_md: false }, []);
      }
      const stale = requests.filter((r) => r['method'] === 'delete').length === 1;
      return frame(
        { result: STATUS(), error: null, current_md: stale ? refreshed : null, is_stale_md: stale },
        [],
      );
    },
    async get() {
      throw new Error('no media here');
    },
  };
  const t = tableOf(await TableHandle.open('pxt://local:db/items', transport));
  await t.delete(t.title.eq('Heat'));
  const deletes = requests.filter((r) => r['method'] === 'delete');
  const titleId = (r: Head) => r['args']['where']['v']['components'][0]['col_id'];
  assert.deepEqual(deletes.map(titleId), [1, 7]);
});
