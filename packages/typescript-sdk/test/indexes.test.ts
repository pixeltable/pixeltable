import assert from 'node:assert/strict';
import { test } from 'node:test';

import { modelSpec } from '../src/codec.ts';
import * as pxt from '../src/index.ts';
import { layout } from '../src/model.ts';
import { encode, type PyDict, type Scope } from '../src/pyexpr.ts';

const TableModel = pxt.modelBase();
const embed = pxt.fn('pixeltable.functions.openai.embeddings').using({ model: 'text-embedding-3-small' });

class Docs extends TableModel('docs') {
  title = pxt.string();
  year = pxt.int();
  title_upper = this.title.upper();
  clip = pxt.video();

  indexes() {
    return [
      pxt.btreeIndex(this.year),
      pxt.embeddingIndex(this.title, { embedding: embed, metric: 'ip', name: 'title_idx' }),
      pxt.embeddingIndex(this.title_upper, { stringEmbed: pxt.fn('udfs.embed') }),
      pxt.embeddingIndex(this.clip, { videoEmbed: pxt.fn('udfs.video'), audioEmbed: pxt.fn('udfs.audio') }),
    ];
  }
}

test("a model's indexes() become index specs on its columns, with their functions' bound arguments", () => {
  assert.deepEqual(modelSpec(Docs).indexes, [
    { kind: 'btree', column: 'year' },
    {
      kind: 'embedding',
      column: 'title',
      embedding: { fn: 'pixeltable.functions.openai.embeddings', kwargs: { model: 'text-embedding-3-small' } },
      metric: 'ip',
      name: 'title_idx',
    },
    { kind: 'embedding', column: 'title_upper', stringEmbed: { fn: 'udfs.embed', kwargs: {} } },
    {
      kind: 'embedding',
      column: 'clip',
      audioEmbed: { fn: 'udfs.audio', kwargs: {} },
      videoEmbed: { fn: 'udfs.video', kwargs: {} },
    },
  ]);
});

test('an index on something other than a column of the model is refused', () => {
  class Bad extends TableModel('bad') {
    title = pxt.string();
    indexes() {
      return [pxt.btreeIndex(this.title.upper())];
    }
  }
  assert.throws(() => modelSpec(Bad), /an index must be on a column of Bad/);
});

test('similarity() carries the table, the indexed column and its embedding index', () => {
  const l = layout(Docs);
  const d = l.instance as Docs;
  const seen: [string, string | undefined][] = [];
  const scope: Scope = {
    columnName: (e) => l.names.get(e),
    columnRef: (name): PyDict => ({ col: name }),
    similarity: (name, idx) => {
      seen.push([name, idx]);
      return { idx_name: 'title_idx', table_version_key: { id: 't1', effective_version: null }, qcol_id: { tbl_id: 't1', col_id: 0 } };
    },
  };
  assert.deepEqual(encode(d.title.similarity({ string: 'cats', idx: 'title_idx' }), scope), {
    _classname: 'SimilarityExpr',
    idx_name: 'title_idx',
    table_version_key: { id: 't1', effective_version: null },
    qcol_id: { tbl_id: 't1', col_id: 0 },
    components: [{ _classname: 'Literal', val: 'cats', col_type: { _classname: 'StringType', nullable: false } }],
  });
  assert.deepEqual(seen, [['title', 'title_idx']]);
});

test('similarity() is refused in a column definition', () => {
  class Scored extends TableModel('scored') {
    title = pxt.string();
    score = this.title.similarity({ string: 'cats' });
  }
  assert.throws(() => modelSpec(Scored), /Scored.score: similarity\(\) is for queries, not columns/);
});
