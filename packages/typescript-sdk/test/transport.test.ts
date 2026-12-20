// The gateway transport against a local server that answers as the Cloud gateway does.

import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { tmpdir } from 'node:os';
import { test } from 'node:test';

import { call } from '../src/rpc.ts';
import { GatewayTransport, parseUri, transportFor } from '../src/transport.ts';

interface Seen {
  readonly method: string | undefined;
  readonly url: string | undefined;
  readonly apiKey: unknown;
  readonly contentType: unknown;
  readonly body: Uint8Array;
}

/** A gateway that answers the nth request with answers[n], and records each request. */
async function gateway(answers: readonly ((res: ServerResponse) => void)[]) {
  const seen: Seen[] = [];
  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    const chunks: Uint8Array[] = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => {
      const body = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
      chunks.reduce((offset, c) => (body.set(c, offset), offset + c.length), 0);
      seen.push({
        method: req.method,
        url: req.url,
        apiKey: req.headers['x-api-key'],
        contentType: req.headers['content-type'],
        body,
      });
      answers[Math.min(seen.length - 1, answers.length - 1)]!(res);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const transport = new GatewayTransport('org', 'db', `http://127.0.0.1:${server.address().port}`);
  return { transport, seen, close: () => server.close() };
}

const ok = (body: string) => (res: ServerResponse) => {
  res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
  res.end(body);
};
const refused = (status: number, detail: Record<string, unknown> | null) => (res: ServerResponse) => {
  res.writeHead(status, { 'Content-Type': 'application/json', 'Retry-After': '0' });
  res.end(detail === null ? 'Service Unavailable' : JSON.stringify({ detail }));
};

(process.env as Record<string, string>)['PIXELTABLE_API_KEY'] = 'sk_test';

test('a request goes to /db on the gateway, with the API key', async () => {
  const g = await gateway([ok('pong')]);
  try {
    const answer = await g.transport.post('/rpc', new TextEncoder().encode('ping'));
    assert.equal(new TextDecoder().decode(answer), 'pong');
    await g.transport.get('/media/a.png');
    assert.deepEqual(
      g.seen.map((s) => [s.method, s.url, s.apiKey]),
      [
        ['POST', '/db/rpc', 'sk_test'],
        ['GET', '/db/media/a.png', 'sk_test'],
      ],
    );
    assert.equal(g.seen[0]!.contentType, 'application/octet-stream');
    assert.equal(new TextDecoder().decode(g.seen[0]!.body), 'ping');
  } finally {
    g.close();
  }
});

test("a write goes again only when the gateway says it can, since it may otherwise have reached the daemon", async () => {
  const starting = { error_code: 'DATABASE_UNAVAILABLE', message: 'The database is starting.', retryable: true };
  const g = await gateway([refused(503, starting), ok('pong')]);
  try {
    assert.equal(new TextDecoder().decode(await g.transport.post('/rpc', new Uint8Array(1))), 'pong');
    assert.equal(g.seen.length, 2);
  } finally {
    g.close();
  }
  const bare = await gateway([refused(503, null), ok('pong')]);
  try {
    await assert.rejects(bare.transport.post('/rpc', new Uint8Array(1)), /pxt:\/\/org:db is unavailable \(HTTP 503\)/);
    assert.equal(bare.seen.length, 1);
    // a read changes nothing, so it goes again
    assert.equal(new TextDecoder().decode(await bare.transport.get('/media/a.png')), 'pong');
  } finally {
    bare.close();
  }
});

test('a redirect is not followed, since it would carry the key to another address', async () => {
  const g = await gateway([
    (res) => {
      res.writeHead(307, { Location: 'http://127.0.0.1:9/db/rpc' });
      res.end();
    },
  ]);
  try {
    await assert.rejects(g.transport.post('/rpc', new Uint8Array(1)), /got an unexpected answer \(HTTP 307\)/);
    assert.equal(g.seen.length, 1);
  } finally {
    g.close();
  }
});

test('a refused credential says so, and is not retried', async () => {
  const g = await gateway([refused(401, { error_code: 'AUTHENTICATION_FAILED', message: 'Invalid API key.' })]);
  try {
    await assert.rejects(
      g.transport.post('/rpc', new Uint8Array(1)),
      /Cannot connect to pxt:\/\/org:db: Invalid API key\. Check PIXELTABLE_API_KEY\./,
    );
    assert.equal(g.seen.length, 1);
  } finally {
    g.close();
  }
});

test('a local proxy whose lock file outlived it is reported as not running', async () => {
  const server = createServer(() => {});
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  server.close();
  const home = mkdtempSync(`${tmpdir()}/pxt-`);
  mkdirSync(`${home}/proxy_dead`);
  writeFileSync(`${home}/proxy_dead/port.lock`, JSON.stringify({ port }));
  (process.env as Record<string, string>)['PIXELTABLE_HOME'] = home;
  await assert.rejects(
    transportFor(parseUri('pxt://local:dead')).post('/rpc', new Uint8Array(1)),
    /No local proxy is running for 'dead'\. Start it with: pxt localproxy start dead/,
  );
});

test("an answer shorter or longer than its frames is refused, as Python's decode_body() refuses it", async () => {
  const answering = (body: Uint8Array) => ({ post: async () => body, get: async () => body });
  const request = { class_name: 'Query', method: 'collect', args: {} };
  // a head of 10 bytes, of which 2 arrived
  await assert.rejects(call(answering(new Uint8Array([0, 0, 0, 10, 1, 2])), request), /answer is truncated/);
  const head = new TextEncoder().encode('{}');
  const framed = new Uint8Array([0, 0, 0, head.length, ...head, 0, 0, 0, 0, 7]);
  await assert.rejects(call(answering(framed), request), /answer is followed by extra bytes/);
});
