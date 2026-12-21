// A schema file runs under a frozen catalog, as an app.py does. freezeCatalog() lasts for the process, which
// node --test gives each test file.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { call, freezeCatalog } from '../src/rpc.ts';
import type { Transport } from '../src/transport.ts';

/** A daemon that refuses every write, as one does under a frozen catalog, and records each request's head. */
function refusingDaemon(heads: Record<string, unknown>[]): Transport {
  return {
    async post(_path: string, body: Uint8Array): Promise<Uint8Array> {
      const headLength = new DataView(body.buffer, body.byteOffset).getUint32(0);
      heads.push(JSON.parse(new TextDecoder().decode(body.subarray(4, 4 + headLength))));
      const head = new TextEncoder().encode(JSON.stringify({ prohibited_write: true }));
      const answer = new Uint8Array(8 + head.length);
      new DataView(answer.buffer).setUint32(0, head.length);
      answer.set(head, 4);
      return answer;
    },
    async get(): Promise<Uint8Array> {
      return new Uint8Array();
    },
  };
}

test('after freezeCatalog(), each request runs under a frozen catalog, and a write is refused', async () => {
  const heads: Record<string, unknown>[] = [];
  freezeCatalog();
  await assert.rejects(
    call(refusingDaemon(heads), { class_name: 'Table', method: 'insert', args: {} }),
    /This schema file modifies the catalog while it is imported/,
  );
  assert.equal(heads[0]!['catalog_frozen'], true);
});
