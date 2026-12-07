/**
 * Media values. A row holds a MediaRef, whose bytes `fetch()` reads: from the daemon that stores the file (through
 * the gateway for a hosted database), from the hosted database's home bucket through a URL the control plane signs,
 * or from the URL the media was inserted from. A value to insert is a URL, a local file path, or bytes.
 */

import { readFileSync } from 'node:fs';
import { homedir } from 'node:os';

import { PixeltableError } from './errors.ts';
import type { PxtUri, Transport } from './transport.ts';

/** Bytes with the file name they are stored under; the name's extension tells Pixeltable the media type. */
export interface MediaFile {
  readonly name: string;
  readonly data: Uint8Array;
}

/** A value for a media column: a URL, a local file path, bytes, a Blob or File, or a MediaFile. */
export type MediaInput = string | Uint8Array | Blob | MediaFile | MediaRef;

/** Bytes to insert as a media value, under a file name whose extension gives the media type: `pxt.file(png, 'a.png')`. */
export function file(data: Uint8Array, name: string): MediaFile {
  return { name, data };
}

/** Where a MediaRef's bytes come from. */
export interface MediaSource {
  readonly transport: Transport;
  readonly uri: PxtUri;
}

const DEFAULT_API_URL = 'https://internal-api.pixeltable.com';
const SIGNED_URL_TTL_S = 3600;

/** The pixels of an image that PNG cannot store, as PIL's `Image.tobytes()` gives them, and how to read them. */
export interface RawImage {
  readonly mode: string;
  /** Width and height. */
  readonly size: readonly [number, number];
  /** The palette's mode and its entries, for a palette image. */
  readonly palette: readonly [string, readonly number[]] | null;
}

/** A media value in a row. */
export class MediaRef {
  /** Where Pixeltable stores the media: a URL, a home-bucket address, or a path on the daemon; undefined for media computed in the query. */
  readonly url: string | undefined;
  /** The MIME type, when the daemon reported it. */
  readonly mimeType: string | undefined;
  /** For an image computed in a mode that PNG cannot store, such as HSV: how to read the raw pixels from `fetch()`. */
  readonly rawImage: RawImage | undefined;
  readonly #source: MediaSource | undefined;
  #bytes: Uint8Array | undefined;

  constructor(
    url: string | undefined,
    source: MediaSource | undefined,
    bytes?: Uint8Array,
    mimeType?: string,
    rawImage?: RawImage,
  ) {
    this.url = url;
    this.#source = source;
    this.#bytes = bytes;
    this.mimeType = mimeType;
    this.rawImage = rawImage;
  }

  /** The media's bytes, from the first call's read on. */
  async fetch(): Promise<Uint8Array> {
    if (this.#bytes === undefined) {
      this.#bytes = await this.#read();
    }
    return this.#bytes;
  }

  async #read(): Promise<Uint8Array> {
    const url = this.url;
    if (url === undefined) {
      throw new PixeltableError('INTERNAL_ERROR', 'a media value without a URL has no bytes to fetch');
    }
    if (url.startsWith('daemon:')) {
      return this.#requireSource().transport.get(`/media/${url.slice('daemon:'.length)}`);
    }
    if (/^pxtfs:\/\/|^pxt:\/\/[^/]+\/buckets\//.test(url)) {
      return download(await this.#sign(url), url);
    }
    if (/^https?:\/\//.test(url)) {
      return download(url, redacted(url));
    }
    throw new PixeltableError('UNSUPPORTED_OPERATION', `cannot fetch media from ${url}`);
  }

  #requireSource(): MediaSource {
    if (this.#source === undefined) {
      throw new PixeltableError('INTERNAL_ERROR', `no database to fetch ${this.url ?? 'media'} from`);
    }
    return this.#source;
  }

  /** A signed GET URL for a home-bucket address, from the control plane's get_presigned_urls. */
  async #sign(address: string): Promise<string> {
    const m = /^(?:pxtfs:\/\/([^:/]+):([^/]+)\/([^/]+)|pxt:\/\/([^:/]+):([^/]+)\/buckets\/([^/]+))\/(.+)$/.exec(address);
    if (m === null) {
      throw new PixeltableError('INVALID_ARGUMENT', `not a home-bucket address: ${address}`);
    }
    const [org, db, bucket] = m[1] !== undefined ? [m[1], m[2]!, m[3]!] : [m[4]!, m[5]!, m[6]!];
    const key = m[7]!;
    const apiKey = process.env['PIXELTABLE_API_KEY'];
    if (apiKey === undefined || apiKey === '') {
      throw new PixeltableError('MISSING_CREDENTIALS', `Set PIXELTABLE_API_KEY to fetch ${address}.`);
    }
    const response = await fetch(process.env['PIXELTABLE_API_URL'] ?? DEFAULT_API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-api-key': apiKey },
      // a redirect would carry the key to another address
      redirect: 'manual',
      body: JSON.stringify({
        operation_type: 'get_presigned_urls',
        org,
        db,
        bucket_name: bucket,
        keys: [key],
        expires_in: SIGNED_URL_TTL_S,
      }),
    });
    if (!response.ok) {
      throw new PixeltableError('PROVIDER_ERROR', `Pixeltable Cloud refused to sign ${address}: HTTP ${response.status}`);
    }
    const signed = ((await response.json()) as { urls?: Record<string, string> }).urls?.[key];
    if (signed === undefined) {
      throw new PixeltableError('PROVIDER_ERROR', `Pixeltable Cloud returned no signed URL for ${address}`);
    }
    return signed;
  }
}

/** The bytes at url; an error quotes `shown` instead, since a URL's query string can hold a credential. */
async function download(url: string, shown: string): Promise<Uint8Array> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (e) {
    // the error's message can repeat the URL, so only its code goes in ours
    const reason = (e as { cause?: { code?: unknown } }).cause?.code ?? (e as Error).name;
    throw new PixeltableError('PROVIDER_ERROR', `Failed to download ${shown}: ${String(reason)}`);
  }
  if (!response.ok) {
    throw new PixeltableError('PROVIDER_ERROR', `Failed to download ${shown}: HTTP ${response.status}`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

/** A URL without its credentials, query or fragment, as Python's redact_url() writes it in an error. */
function redacted(url: string): string {
  try {
    const u = new URL(url);
    return `${u.protocol}//${u.host}${u.pathname}`;
  } catch {
    return '<redacted-url>';
  }
}

const MIME_EXTENSIONS: Record<string, string> = {
  'image/png': '.png',
  'image/jpeg': '.jpg',
  'image/gif': '.gif',
  'image/webp': '.webp',
  'application/pdf': '.pdf',
  'video/mp4': '.mp4',
  'audio/mpeg': '.mp3',
  'audio/wav': '.wav',
};

/** The extension that the leading bytes of a file identify, for bytes inserted without a file name. */
function sniffExtension(data: Uint8Array): string | undefined {
  const starts = (...bytes: number[]) => bytes.every((b, i) => data[i] === b);
  const ascii = (offset: number, s: string) => [...s].every((c, i) => data[offset + i] === c.charCodeAt(0));
  if (starts(0x89, 0x50, 0x4e, 0x47)) return '.png';
  if (starts(0xff, 0xd8, 0xff)) return '.jpg';
  if (ascii(0, 'GIF8')) return '.gif';
  if (ascii(0, 'RIFF') && ascii(8, 'WEBP')) return '.webp';
  if (ascii(0, 'RIFF') && ascii(8, 'WAVE')) return '.wav';
  if (ascii(0, '%PDF')) return '.pdf';
  if (ascii(4, 'ftyp')) return '.mp4';
  if (ascii(0, 'ID3') || starts(0xff, 0xfb)) return '.mp3';
  return undefined;
}

/** A URL with a scheme other than file://, which the daemon fetches itself. */
function isRemoteUrl(value: string): boolean {
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(value) && !value.startsWith('file://');
}

/**
 * The wire form of a value for a media column: a URL stays a string, and a local file or bytes become a `file`
 * value whose bytes travel as a binary part of the request.
 */
export async function encodeMediaInput(value: MediaInput, parts: Uint8Array[]): Promise<unknown> {
  if (value instanceof MediaRef) {
    if (value.url !== undefined && !value.url.startsWith('daemon:')) {
      return value.url;
    }
    return encodeMediaInput({ name: `media${value.mimeType === undefined ? '' : MIME_EXTENSIONS[value.mimeType] ?? ''}`, data: await value.fetch() }, parts);
  }
  let name: string;
  let data: Uint8Array;
  if (typeof value === 'string') {
    if (isRemoteUrl(value)) {
      return value;
    }
    let path = value.startsWith('file://') ? decodeURIComponent(value.slice('file://'.length)) : value;
    if (path.startsWith('~/')) {
      path = `${homedir()}${path.slice(1)}`;
    }
    try {
      data = readFileSync(path);
    } catch {
      throw new PixeltableError('NOT_FOUND', `cannot read media file ${value}`);
    }
    name = path.split('/').pop() ?? path;
  } else if (value instanceof Uint8Array) {
    const ext = sniffExtension(value);
    if (ext === undefined) {
      throw new PixeltableError(
        'INVALID_ARGUMENT',
        "bytes of an unrecognized media type; give them a file name with pxt.file(bytes, 'name.ext')",
      );
    }
    name = `media${ext}`;
    data = value;
  } else if (value instanceof Blob) {
    data = new Uint8Array(await value.arrayBuffer());
    const named = (value as Blob & { name?: string }).name;
    name = named ?? `media${MIME_EXTENSIONS[value.type] ?? sniffExtension(data) ?? ''}`;
  } else {
    name = value.name;
    data = value.data;
  }
  parts.push(data);
  return { $pxt: 'file', name, v: parts.length - 1 };
}
