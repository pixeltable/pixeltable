// The few Node.js APIs the package uses, declared here so that type checking needs no @types/node.

declare const process: {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly argv: readonly string[];
};

declare const console: {
  log(...data: unknown[]): void;
  table(data: unknown): void;
};

declare function btoa(data: string): string;
declare function atob(data: string): string;

declare class TextEncoder {
  encode(input: string): Uint8Array;
}

declare class TextDecoder {
  decode(input: Uint8Array): string;
}

/** A Uint8Array that can be a view into a larger allocation. */
declare const Buffer: { concat(list: readonly Uint8Array[]): Uint8Array };

declare class URL {
  constructor(url: string, base?: string | URL);
  readonly href: string;
  readonly protocol: string;
  readonly host: string;
  readonly hostname: string;
  readonly pathname: string;
}

interface ImportMeta {
  readonly url: string;
}

declare class Blob {
  readonly type: string;
  readonly size: number;
  arrayBuffer(): Promise<ArrayBuffer>;
}

declare class File extends Blob {
  readonly name: string;
}

declare class AbortSignal {
  static timeout(ms: number): AbortSignal;
}

declare function setTimeout(callback: () => void, ms: number): unknown;

interface Response {
  readonly ok: boolean;
  readonly status: number;
  readonly headers: { get(name: string): string | null };
  arrayBuffer(): Promise<ArrayBuffer>;
  json(): Promise<unknown>;
  text(): Promise<string>;
}

declare function fetch(
  url: string,
  init?: {
    method?: string;
    headers?: Record<string, string>;
    body?: string | Uint8Array;
    redirect?: 'follow' | 'manual' | 'error';
    signal?: AbortSignal;
  },
): Promise<Response>;

declare module 'node:fs' {
  export function readFileSync(path: string, encoding: 'utf8'): string;
  export function readFileSync(path: string): Uint8Array;
  export function writeFileSync(path: string, data: string): void;
  export function mkdirSync(path: string): void;
  export function mkdtempSync(prefix: string): string;
}

declare module 'node:os' {
  export function homedir(): string;
  export function tmpdir(): string;
}

declare module 'node:url' {
  export function pathToFileURL(path: string): { readonly href: string };
  export function fileURLToPath(url: string | URL): string;
}

declare module 'node:http' {
  export interface IncomingMessage {
    readonly method?: string;
    readonly url?: string;
    readonly headers: Record<string, string | string[] | undefined>;
    on(event: 'data', listener: (chunk: Uint8Array) => void): this;
    on(event: 'end', listener: () => void): this;
  }
  export interface ServerResponse {
    writeHead(status: number, headers?: Record<string, string>): this;
    end(body?: string | Uint8Array): void;
  }
  export interface Server {
    listen(port: number, host: string, callback: () => void): this;
    address(): { port: number };
    close(): void;
  }
  export function createServer(handler: (req: IncomingMessage, res: ServerResponse) => void): Server;
}

declare module 'node:module' {
  export interface LoadResult {
    format: string;
    source?: string;
    shortCircuit?: boolean;
  }
  export function registerHooks(hooks: {
    load?: (url: string, context: unknown, nextLoad: (url: string, context: unknown) => LoadResult) => LoadResult;
  }): unknown;
  export function stripTypeScriptTypes(code: string, options?: { mode?: 'strip' | 'transform' }): string;
}

declare module 'node:test' {
  export function test(name: string, fn: () => void | Promise<void>): void;
}

declare module 'node:assert/strict' {
  const assert: {
    deepEqual(actual: unknown, expected: unknown, message?: string): void;
    equal(actual: unknown, expected: unknown, message?: string): void;
    ok(value: unknown, message?: string): void;
    throws(fn: () => unknown, expected?: RegExp): void;
    rejects(promise: Promise<unknown>, expected?: RegExp): Promise<void>;
  };
  export default assert;
}

// JSON.rawJSON() and the source text a reviver gets, which Node.js has from version 21
interface JSON {
  rawJSON(text: string): unknown;
  parse(text: string, reviver: (this: unknown, key: string, value: unknown, context?: { source?: string }) => unknown): unknown;
}
