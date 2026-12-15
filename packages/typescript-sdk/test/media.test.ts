import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import * as pxt from '../src/index.ts';
import { encodeMediaInput } from '../src/media.ts';
import { layout } from '../src/model.ts';
import { encode, type PyDict, type Scope } from '../src/pyexpr.ts';
import { decodeValue } from '../src/rpc.ts';

const TableModel = pxt.modelBase();

class Clips extends TableModel('clips') {
  poster = pxt.image().orNull();
  clip = pxt.video();
}

const l = layout(Clips);
const c = l.instance as Clips;
const ref = (name: string): PyDict => ({ col: name });
const scope: Scope = {
  columnName: (e) => l.names.get(e),
  columnRef: ref,
  similarity: (name, idx) => ({ idx_name: idx ?? `${name}_idx`, table_version_key: { id: 't1', effective_version: null }, qcol_id: { tbl_id: 't1', col_id: 0 } }),
};
const JPEG = fileURLToPath(new URL('../../../tests/data/imagenette2-160/ILSVRC2012_val_00000557.JPEG', import.meta.url));

test('media methods call their Python functions, properties included', () => {
  const rotate = encode(c.poster.rotate(90), scope) as { fn: { path: string }; is_method_call: boolean };
  assert.equal(rotate.fn.path, 'pixeltable.functions.image.rotate');
  assert.equal(rotate.is_method_call, true);
  const width = encode(c.poster.width, scope) as { fn: { path: string }; is_method_call: boolean };
  assert.equal(width.fn.path, 'pixeltable.functions.image.width');
  assert.equal(width.is_method_call, false);
  const frame = encode(c.clip.extractFrame({ timestamp: 1.5 }), scope) as { fn: { path: string }; kwarg_idxs: object };
  assert.equal(frame.fn.path, 'pixeltable.functions.video.editing.extract_frame');
  assert.deepEqual(frame.kwarg_idxs, { timestamp: 1 });
});

test('a URL is inserted as is, and a file or bytes as a binary part', async () => {
  const parts: Uint8Array[] = [];
  assert.equal(await encodeMediaInput('https://example.com/a.png', parts), 'https://example.com/a.png');
  assert.deepEqual(await encodeMediaInput(JPEG, parts), { $pxt: 'file', name: 'ILSVRC2012_val_00000557.JPEG', v: 0 });
  const jpeg = readFileSync(JPEG);
  assert.deepEqual(await encodeMediaInput(jpeg, parts), { $pxt: 'file', name: 'media.jpg', v: 1 });
  assert.deepEqual(await encodeMediaInput(pxt.file(new Uint8Array([1, 2, 3]), 'clip.mp4'), parts), {
    $pxt: 'file',
    name: 'clip.mp4',
    v: 2,
  });
  assert.equal(parts.length, 3);
  assert.equal(parts[0]!.length, jpeg.length);
  await assert.rejects(encodeMediaInput(new Uint8Array([1, 2, 3]), parts), /give them a file name with pxt.file/);
});

test('media in a response becomes a MediaRef', async () => {
  const png = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
  const stored = decodeValue({ $pxt: 'mediapath', v: 'tbl/abc.jpg' }) as pxt.MediaRef;
  assert.equal(stored.url, 'daemon:tbl/abc.jpg');
  const computed = decodeValue({ $pxt: 'image', format: null, v: 0 }, { parts: [png] }) as pxt.MediaRef;
  assert.equal(computed.mimeType, 'image/png');
  assert.deepEqual(await computed.fetch(), png);
});

test("a failed download's error leaves out the URL's credentials and query", async () => {
  const server = createServer((_req, res) => {
    res.writeHead(403);
    res.end();
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  try {
    await assert.rejects(
      new pxt.MediaRef(`${origin}/a.png?sig=secret#part`, undefined).fetch(),
      new RegExp(`^PixeltableError: Failed to download ${origin}/a.png: HTTP 403$`),
    );
    // fetch() refuses a URL with credentials, in an error that repeats it
    await assert.rejects(
      new pxt.MediaRef('http://user:secret@127.0.0.1:9/a.png', undefined).fetch(),
      /^PixeltableError: Failed to download http:\/\/127\.0\.0\.1:9\/a\.png: TypeError$/,
    );
  } finally {
    server.close();
  }
});
