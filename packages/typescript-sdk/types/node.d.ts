// The few Node.js APIs the package uses, declared here so that type checking needs no @types/node.

declare const process: {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly argv: readonly string[];
  readonly platform: string;
  readonly arch: string;
  readonly pid: number;
  readonly execPath: string;
  readonly versions: Readonly<Record<string, string | undefined>>;
  readonly stderr: { write(text: string): boolean };
  exit(code?: number): never;
  kill(pid: number, signal?: string | number): boolean;
  on(event: string, listener: () => void): unknown;
  off(event: string, listener: () => void): unknown;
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
  export function writeFileSync(path: string, data: string | Uint8Array): void;
  export function mkdirSync(path: string, options?: { recursive?: boolean }): void;
  export function mkdtempSync(prefix: string): string;
  export function readdirSync(path: string): string[];
  export function existsSync(path: string): boolean;
  export function statSync(path: string): { isFile(): boolean; readonly mtimeMs: number; readonly mode: number };
  export function rmSync(path: string, options?: { recursive?: boolean; force?: boolean }): void;
  export function renameSync(from: string, to: string): void;
  export function chmodSync(path: string, mode: number): void;
  export function utimesSync(path: string, atime: Date, mtime: Date): void;
}

declare module 'node:child_process' {
  export interface ChildProcess {
    kill(signal?: string): boolean;
    on(event: 'error', listener: (error: Error) => void): this;
    on(event: 'exit', listener: (code: number | null, signal: string | null) => void): this;
  }
  type Stdio = 'inherit' | 'ignore' | 'pipe' | readonly ('inherit' | 'ignore' | 'pipe' | number)[];
  interface Options {
    readonly stdio?: Stdio;
    readonly env?: Readonly<Record<string, string | undefined>>;
    readonly cwd?: string;
  }
  export function spawn(command: string, args: readonly string[], options?: Options): ChildProcess;
  export function spawnSync(
    command: string,
    args: readonly string[],
    options?: Options & { readonly encoding?: 'utf8' },
  ): {
    readonly status: number | null;
    readonly signal: string | null;
    readonly error?: Error;
    readonly stdout: string;
    readonly stderr: string;
  };
}

declare module 'node:crypto' {
  export function createHash(algorithm: 'sha256'): {
    update(data: string | Uint8Array): ReturnType<typeof createHash>;
    digest(encoding: 'hex'): string;
  };
  export function randomBytes(size: number): { toString(encoding: 'hex'): string };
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
  export function before(fn: () => void | Promise<void>): void;
  export function after(fn: () => void | Promise<void>): void;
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
