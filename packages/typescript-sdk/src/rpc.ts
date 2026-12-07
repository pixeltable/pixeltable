/**
 * The proxy daemon's /rpc protocol, as the Python client speaks it: a framed body whose JSON head is a ProxyRequest
 * naming a catalog, table or query method and its arguments, followed by the binary parts its tagged values refer to.
 */

import { PixeltableError } from './errors.ts';
import { MediaRef, type MediaSource, type RawImage } from './media.ts';
import { isTypedArray, NDArray, ndarray } from './ndarray.ts';
import type { Transport } from './transport.ts';

/** pixeltable/service/proxy_protocol.py PROTOCOL_VERSION; the daemon refuses any other. */
export const PROTOCOL_VERSION = 12;

export interface RpcRequest {
  readonly class_name: string;
  readonly method: string;
  readonly args: Record<string, unknown>;
  readonly path_key?: unknown;
  readonly snapshot_path_key?: unknown;
}

export interface RpcResponse {
  readonly result?: unknown;
  readonly error?: Record<string, unknown> | null;
  readonly current_md?: unknown[] | null;
  readonly is_stale_md?: boolean;
  readonly prohibited_write?: boolean;
  /** The binary parts that the head's tagged values refer to by index. */
  readonly parts: readonly Uint8Array[];
}

// true while `pxt schema` evaluates a schema file: the counterpart of Python's Catalog.freeze()
let catalogFrozen = false;

/** Makes every later request run under a frozen catalog, in which the daemon refuses writes. */
export function freezeCatalog(): void {
  catalogFrozen = true;
}

export async function call(
  transport: Transport,
  request: RpcRequest,
  parts: readonly Uint8Array[] = [],
): Promise<RpcResponse> {
  const head = new TextEncoder().encode(
    JSON.stringify({ protocol_version: PROTOCOL_VERSION, catalog_frozen: catalogFrozen, ...request }, exactBigInt),
  );
  const response = decodeBody(await transport.post('/rpc', encodeBody(head, parts)));
  const error = response.error;
  if (error !== null && error !== undefined) {
    const code = String(error['error_code'] ?? 'INTERNAL_ERROR');
    const server = error['server_protocol_version'];
    const message =
      typeof server === 'number' && server !== PROTOCOL_VERSION
        ? `The daemon speaks protocol version ${server}; this SDK speaks ${PROTOCOL_VERSION}.`
        : String(error['message'] ?? 'unknown error');
    throw new PixeltableError(code, message, error['retryable'] === true);
  }
  if (response.prohibited_write === true) {
    throw new PixeltableError(
      'UNSUPPORTED_OPERATION',
      'This schema file modifies the catalog while it is imported. Define a table with a model class, and insert ' +
        "rows from a route or a script; 'pxt schema update' then creates and populates them.",
    );
  }
  return response;
}

/** u32 head length, head, u32 part count, then each part with its u32 length; big-endian. */
function encodeBody(head: Uint8Array, parts: readonly Uint8Array[]): Uint8Array {
  const size = 4 + head.length + 4 + parts.reduce((n, part) => n + 4 + part.length, 0);
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  let offset = 0;
  const put = (bytes: Uint8Array) => {
    view.setUint32(offset, bytes.length);
    out.set(bytes, offset + 4);
    offset += 4 + bytes.length;
  };
  put(head);
  view.setUint32(offset, parts.length);
  offset += 4;
  parts.forEach(put);
  return out;
}

/** The head and parts of an answer, which must hold exactly the frames it declares, as in Python's decode_body(). */
function decodeBody(body: Uint8Array): RpcResponse {
  const view = new DataView(body.buffer, body.byteOffset, body.byteLength);
  let offset = 0;
  const malformed = (what: string) => new PixeltableError('INTERNAL_ERROR', `The daemon's /rpc answer is ${what}.`);
  const u32 = (): number => {
    if (offset + 4 > body.length) {
      throw malformed('truncated');
    }
    offset += 4;
    return view.getUint32(offset - 4);
  };
  const take = (): Uint8Array => {
    const n = u32();
    if (offset + n > body.length) {
      throw malformed('truncated');
    }
    offset += n;
    return body.subarray(offset - n, offset);
  };
  const head = JSON.parse(new TextDecoder().decode(take()), bigIntReviver) as Omit<RpcResponse, 'parts'>;
  const parts = Array.from({ length: u32() }, take);
  if (offset !== body.length) {
    throw malformed('followed by extra bytes');
  }
  return { ...head, parts };
}

/** A JSON.stringify() replacer that writes a bigint as the exact integer, which JSON numbers allow. */
export function exactBigInt(_key: string, value: unknown): unknown {
  return typeof value === 'bigint' ? JSON.rawJSON(value.toString()) : value;
}

/** A JSON.parse() reviver that reads an integer past 2^53 as a bigint, rather than as a rounded number. */
function bigIntReviver(_key: string, value: unknown, context?: { source?: string }): unknown {
  if (typeof value === 'number' && !Number.isSafeInteger(value) && /^-?\d+$/.test(context?.source ?? '')) {
    return BigInt(context!.source!);
  }
  return value;
}

/**
 * A value as the protocol carries it: plain JSON, with tags for what JSON cannot represent. Bytes and arrays become
 * binary parts, appended to parts; a Uint8Array is bytes, and any other typed array a one-dimensional array.
 */
export function encodeValue(value: unknown, parts: Uint8Array[] = []): unknown {
  if (value instanceof Date) {
    return { $pxt: 'datetime', v: value.toISOString() };
  }
  if (typeof value === 'number' && !Number.isFinite(value)) {
    return { $pxt: 'float', v: Number.isNaN(value) ? 'nan' : value > 0 ? 'inf' : '-inf' };
  }
  if (value instanceof Uint8Array) {
    parts.push(value);
    return { $pxt: 'bytes', v: parts.length - 1 };
  }
  if (value instanceof NDArray || isTypedArray(value)) {
    parts.push((value instanceof NDArray ? value : ndarray(value)).toNpy());
    return { $pxt: 'ndarray', v: parts.length - 1 };
  }
  if (Array.isArray(value)) {
    return value.map((v) => encodeValue(v, parts));
  }
  if (value !== null && typeof value === 'object') {
    const entries = Object.entries(value).map(([k, v]) => [k, encodeValue(v, parts)]);
    // an object with the tag key goes as key/value pairs, as Python's _serialize() sends it, so that it reads as data
    return '$pxt' in value ? { $pxt: 'rawdict', v: entries } : Object.fromEntries(entries);
  }
  return value;
}

/** Where a response's binary parts and media come from. */
export interface DecodeContext {
  readonly parts: readonly Uint8Array[];
  readonly media?: MediaSource;
}

export function decodeValue(value: unknown, ctx: DecodeContext = { parts: [] }): unknown {
  if (Array.isArray(value)) {
    return value.map((v) => decodeValue(v, ctx));
  }
  if (value === null || typeof value !== 'object') {
    return value;
  }
  const tagged = value as Record<string, unknown>;
  const part = (): Uint8Array => {
    const index = tagged['v'];
    if (typeof index !== 'number' || ctx.parts[index] === undefined) {
      // a string reference names an out-of-band object, which only a request carries
      throw new PixeltableError('INTERNAL_ERROR', `the response refers to a binary part it does not carry: ${String(index)}`);
    }
    return ctx.parts[index];
  };
  switch (tagged['$pxt']) {
    case undefined:
      return Object.fromEntries(Object.entries(tagged).map(([k, v]) => [k, decodeValue(v, ctx)]));
    case 'datetime':
      return new Date(String(tagged['v']));
    case 'date':
    case 'UUID':
      return tagged['v'];
    case 'float': {
      const v = String(tagged['v']);
      return v === 'inf' ? Infinity : v === '-inf' ? -Infinity : Number.NaN;
    }
    case 'tuple':
      return decodeValue(tagged['v'], ctx);
    case 'rawdict':
      return Object.fromEntries(
        (tagged['v'] as [unknown, unknown][]).map(([k, v]) => [String(k), decodeValue(v, ctx)]),
      );
    case 'mediapath':
      // a file in the daemon's media store, which the daemon serves at /media/<path>
      return new MediaRef(`daemon:${String(tagged['v'])}`, ctx.media);
    case 'image':
      // an image computed by the query, sent as PNG
      return new MediaRef(undefined, ctx.media, part(), 'image/png');
    case 'rawimage':
      // an image in a mode that PNG cannot store, such as HSV: its pixels, as PIL's Image.tobytes() gives them
      return new MediaRef(undefined, ctx.media, part(), undefined, {
        mode: String(tagged['mode']),
        size: tagged['size'] as [number, number],
        palette: (tagged['palette'] ?? null) as RawImage['palette'],
      });
    case 'bytes':
    case 'file':
      return part();
    case 'ndarray':
      return NDArray.fromNpy(part());
    default:
      return tagged;
  }
}
