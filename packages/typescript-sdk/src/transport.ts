/**
 * Reaches a Pixeltable proxy daemon: a local one over plain HTTP, or a hosted one over HTTPS through the Cloud
 * gateway, which forwards `/db/rpc` and `/db/media/{ref}` to the database's daemon and checks the API key on every
 * request, as the Python client's GatewayTransport does.
 */

import { readFileSync } from 'node:fs';
import { homedir } from 'node:os';

import { PixeltableError } from './errors.ts';

const DEFAULT_CLOUD_HOST = 'pxt.run';
const RPC_TIMEOUT_MS = 1_800_000;
// how long a request keeps retrying, and how long while the gateway answers that the database is starting
const RETRY_BUDGET_MS = 90_000;
const START_BUDGET_MS = 300_000;

/** A parsed `pxt://org:db/dir/table` URI; the org `local` stands for a local proxy. */
export interface PxtUri {
  readonly org: string;
  readonly db: string;
  readonly path: readonly string[];
}

export function parseUri(uri: string): PxtUri {
  const m = /^pxt:\/\/([A-Za-z0-9_-]+):([A-Za-z0-9_-]+)(?:\/(.*))?$/.exec(uri);
  if (m === null) {
    throw new PixeltableError('INVALID_ARGUMENT', `Not a pxt://org:db/path URI: '${uri}'`);
  }
  const path = (m[3] ?? '').split('/').filter((p) => p !== '');
  return { org: m[1]!, db: m[2]!, path };
}

export interface Transport {
  post(path: string, body: Uint8Array): Promise<Uint8Array>;
  get(path: string): Promise<Uint8Array>;
}

/** The transport for the database a URI names. */
export function transportFor(uri: PxtUri): Transport {
  if (uri.org === 'local') {
    return new LocalTransport(uri.db);
  }
  return new GatewayTransport(uri.org, uri.db);
}

class LocalTransport implements Transport {
  readonly #db: string;

  constructor(db: string) {
    this.#db = db;
  }

  post(path: string, body: Uint8Array): Promise<Uint8Array> {
    return this.#request('POST', path, body);
  }

  get(path: string): Promise<Uint8Array> {
    return this.#request('GET', path);
  }

  async #request(method: string, path: string, body?: Uint8Array): Promise<Uint8Array> {
    const home = process.env['PIXELTABLE_HOME'] ?? `${homedir()}/.pixeltable`;
    const lockFile = `${home}/proxy_${this.#db.toLowerCase()}/port.lock`;
    let port: number;
    try {
      port = (JSON.parse(readFileSync(lockFile, 'utf8')) as { port: number }).port;
    } catch {
      throw this.#notRunning();
    }
    const response = await fetch(`http://127.0.0.1:${port}${path}`, {
      method,
      ...(body === undefined ? {} : { body, headers: { 'Content-Type': 'application/octet-stream' } }),
      signal: AbortSignal.timeout(RPC_TIMEOUT_MS),
    }).catch((e: unknown) => {
      // a lock file that outlived its proxy
      if ((e as { cause?: { code?: unknown } }).cause?.code === 'ECONNREFUSED') {
        throw this.#notRunning();
      }
      throw e;
    });
    const content = new Uint8Array(await response.arrayBuffer());
    if (response.status !== 200) {
      throw new PixeltableError('INTERNAL_ERROR', `HTTP ${response.status}: ${new TextDecoder().decode(content)}`);
    }
    return content;
  }

  #notRunning(): PixeltableError {
    return new PixeltableError(
      'SERVICE_NOT_FOUND',
      `No local proxy is running for '${this.#db}'. Start it with: pxt localproxy start ${this.#db}`,
    );
  }
}

/** Why a request failed, and whether it can go again. */
interface Failure {
  readonly error: PixeltableError;
  readonly retry: boolean;
  /** The gateway answered that the database is starting, which lengthens the time to keep retrying. */
  readonly starting?: boolean;
  readonly retryAfterMs?: number;
}

// network errors of a request that never reached the gateway, so that sending it again is safe
const UNDELIVERED = new Set([
  'ENOTFOUND',
  'EAI_AGAIN',
  'ECONNREFUSED',
  'EHOSTUNREACH',
  'ENETUNREACH',
  'UND_ERR_CONNECT_TIMEOUT',
]);
// a TLS certificate that does not verify fails the same way on every try
const CERTIFICATE_ERRORS = new Set([
  'UNABLE_TO_VERIFY_LEAF_SIGNATURE',
  'SELF_SIGNED_CERT_IN_CHAIN',
  'DEPTH_ZERO_SELF_SIGNED_CERT',
  'CERT_HAS_EXPIRED',
  'ERR_TLS_CERT_ALTNAME_INVALID',
]);

/** A hosted database, through the Cloud gateway at `https://{org}-{db}.svc.{PIXELTABLE_CLOUD_HOST}/db`. */
export class GatewayTransport implements Transport {
  readonly #uri: string;
  readonly #endpoint: string;

  /** origin replaces the gateway's, for tests. */
  constructor(org: string, db: string, origin?: string) {
    this.#uri = `pxt://${org}:${db}`;
    if (origin === undefined) {
      const domain = process.env['PIXELTABLE_CLOUD_HOST'] || DEFAULT_CLOUD_HOST;
      if (domain.includes(':')) {
        throw new PixeltableError(
          'INVALID_CONFIGURATION',
          `Invalid PIXELTABLE_CLOUD_HOST value '${domain}': expected a domain without a scheme or port, such as ` +
            'dev.pxt.run.',
        );
      }
      origin = `https://${org}-${db}.svc.${domain}`;
    }
    this.#endpoint = `${origin}/db`;
  }

  post(path: string, body: Uint8Array): Promise<Uint8Array> {
    return this.#request('POST', path, body);
  }

  get(path: string): Promise<Uint8Array> {
    return this.#request('GET', path);
  }

  async #request(method: string, path: string, body?: Uint8Array): Promise<Uint8Array> {
    const apiKey = process.env['PIXELTABLE_API_KEY'];
    if (apiKey === undefined || apiKey === '') {
      throw new PixeltableError('MISSING_CREDENTIALS', `Set PIXELTABLE_API_KEY to reach ${this.#uri}.`);
    }
    // a GET changes nothing, so it can go again whatever happened to it; a POST only if it never reached the daemon
    const idempotent = method === 'GET';
    const started = Date.now();
    let starting = false;
    for (let attempt = 0; ; attempt++) {
      let failure: Failure;
      try {
        const response = await fetch(`${this.#endpoint}${path}`, {
          method,
          headers: {
            'X-api-key': apiKey,
            ...(body === undefined ? {} : { 'Content-Type': 'application/octet-stream' }),
          },
          ...(body === undefined ? {} : { body }),
          // a redirect would carry the key to another address, and send a write again outside this loop
          redirect: 'manual',
          signal: AbortSignal.timeout(RPC_TIMEOUT_MS),
        });
        if (response.status === 200) {
          return new Uint8Array(await response.arrayBuffer());
        }
        failure = await this.#answerFailure(response, method, path, idempotent);
      } catch (e) {
        failure = this.#networkFailure(e, method, path, idempotent);
      }
      starting ||= failure.starting === true;
      const delay = failure.retryAfterMs ?? Math.min(500 * 2 ** attempt, 5000) * (0.5 + Math.random() / 2);
      if (!failure.retry || Date.now() - started + delay > (starting ? START_BUDGET_MS : RETRY_BUDGET_MS)) {
        throw failure.error;
      }
      await new Promise<void>((resolve) => setTimeout(resolve, delay));
    }
  }

  /** The failure for an answer other than 200, as GatewayTransport._answer_error() reads it in Python. */
  async #answerFailure(response: Response, method: string, path: string, idempotent: boolean): Promise<Failure> {
    const status = response.status;
    const retryAfter = Number(response.headers.get('Retry-After') ?? NaN);
    const retryAfterMs = Number.isFinite(retryAfter) ? Math.min(retryAfter, 90) * 1000 : undefined;
    const timing = retryAfterMs === undefined ? {} : { retryAfterMs };
    let detail: { error_code?: unknown; message?: unknown; retryable?: unknown } | undefined;
    try {
      const parsed = (await response.json()) as { detail?: unknown };
      if (typeof parsed.detail === 'object' && parsed.detail !== null && 'error_code' in parsed.detail) {
        detail = parsed.detail as typeof detail;
      }
    } catch {
      // not the gateway's own answer
    }
    if (detail !== undefined) {
      const code = String(detail.error_code);
      const reason = String(detail.message ?? '').replace(/\.$/, '');
      if (status === 401 || status === 403) {
        return {
          error: new PixeltableError(code, `Cannot connect to ${this.#uri}: ${reason}. Check PIXELTABLE_API_KEY.`),
          retry: false,
        };
      }
      const retryable = detail.retryable === true;
      const error = new PixeltableError(code, `${this.#uri}: ${reason}`, retryable);
      // the gateway answers DATABASE_UNAVAILABLE, retryable, while a database that was stopped for being idle starts
      if (retryable) {
        return { error, retry: true, starting: code === 'DATABASE_UNAVAILABLE', ...timing };
      }
      // 502 or 504: the daemon did not answer, and a GET changes nothing
      return { error, retry: idempotent && (status === 502 || status === 504), ...timing };
    }
    if (status === 429 || status === 503 || (idempotent && status >= 500)) {
      const error = new PixeltableError('DATABASE_UNAVAILABLE', `${this.#uri} is unavailable (HTTP ${status}).`, true);
      // without the gateway's own answer, a POST may have reached the daemon
      return { error, retry: idempotent, ...timing };
    }
    if (status >= 500) {
      return { error: this.#unanswered(`${method} ${path} got HTTP ${status}`), retry: false };
    }
    return {
      error: new PixeltableError(
        'PROVIDER_UNEXPECTED_RESPONSE',
        `A request to ${this.#uri} got an unexpected answer (HTTP ${status}).`,
      ),
      retry: false,
    };
  }

  /** The failure for a request that got no answer. */
  #networkFailure(e: unknown, method: string, path: string, idempotent: boolean): Failure {
    if (e instanceof PixeltableError) {
      return { error: e, retry: false };
    }
    const cause = (e as { cause?: { code?: unknown; message?: unknown } }).cause;
    const code = typeof cause?.code === 'string' ? cause.code : undefined;
    const reason = String(cause?.message ?? (e as Error).message);
    if (code !== undefined && CERTIFICATE_ERRORS.has(code)) {
      return {
        error: new PixeltableError(
          'DATABASE_UNAVAILABLE',
          `Cannot reach ${this.#uri}: the TLS certificate did not verify (${reason}). A proxy or firewall on this ` +
            'network may inspect TLS; set NODE_EXTRA_CA_CERTS to a file with its CA certificate.',
        ),
        retry: false,
      };
    }
    if (code !== undefined && UNDELIVERED.has(code)) {
      const host = new URL(this.#endpoint).hostname;
      return {
        error: new PixeltableError(
          'DATABASE_UNAVAILABLE',
          `Cannot reach ${this.#uri}: ${reason}. If this network limits outbound HTTPS, allow ${host} on port 443.`,
          true,
        ),
        retry: true,
      };
    }
    if (idempotent) {
      return {
        error: new PixeltableError('DATABASE_UNAVAILABLE', `${method} ${path} to ${this.#uri} failed: ${reason}`, true),
        retry: true,
      };
    }
    return { error: this.#unanswered(`${method} ${path} failed: ${reason}`), retry: false };
  }

  /** The error for a write that may have reached the daemon, which is never sent again. */
  #unanswered(what: string): PixeltableError {
    return new PixeltableError(
      'DATABASE_UNAVAILABLE',
      `${this.#uri}: ${what}, after the request may have reached the database; it was not sent again, so check ` +
        'whether it took effect.',
    );
  }
}
