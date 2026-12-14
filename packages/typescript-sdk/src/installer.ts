/**
 * What `npx pxt` runs: the Pixeltable CLI, from an environment that the first run sets up in the user's cache. The
 * environment is global CLI support for the SDK, the same in every directory: Python and ffmpeg from conda-forge, as
 * a hosted database's image has them, and the Pixeltable release this SDK release pins, which micromamba and pip
 * install.
 */

import { spawn, spawnSync } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';

/** The conda-forge packages of every environment. The ffmpeg spec is the one Pixeltable's CI tests with. */
export const PYTHON_SPEC = 'python=3.12';
export const FFMPEG_SPEC = 'ffmpeg==7.1.1=gpl*';

/** The micromamba release to download when none is on PATH, and the SHA-256 of each platform's binary. */
export const MICROMAMBA_VERSION = '2.10.0-0';
const MICROMAMBA_SHA256: Readonly<Record<string, string>> = {
  'osx-arm64': 'c547639f5caf742236641c362746abb4a3505774753ecd08fe341643670c4c01',
  'osx-64': '8421462a1ef1df9f7acd114f9e2a24c1332ce4f4e29f44465b4acb44e2755172',
  'linux-64': '701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd',
  'linux-aarch64': '3bb56786e21b9b24024f599fe9185b4a59dc3f9f59937a42311ee583adbbb23c',
  'win-64': 'f8b4284bd4eb1134122eaf93b3ea6c7be567e596de5829e1a6f478e34e41974a',
};
const MICROMAMBA_RELEASES = 'https://github.com/mamba-org/micromamba-releases/releases/download';

// a first run that has not finished in this long is taken to have died, and its lock to be stale
const STALE_LOCK_MS = 30 * 60_000;
const LOCK_POLL_MS = 1_000;
// a takeover's guard is held for microseconds, so one this old was left by a process that died holding it
const STALE_GUARD_MS = 10_000;
const MARKER = 'pixeltable-ts-sdk.json';

/** A failure to report as one line, without a stack trace. */
export class InstallerError extends Error {}

type Env = Readonly<Record<string, string | undefined>>;

/** What the environment installs, and the name of its directory under `envs/`. */
export interface Requirement {
  /** A pip requirement, or `-e <path>` for an editable checkout. */
  readonly requirement: string;
  readonly key: string;
}

/**
 * The Pixeltable that SDK version `version` pins: the release of the same version, which the same tag publishes, with
 * the serve extra, which `pxt localproxy` needs. PIXELTABLE_REQUIREMENT replaces it.
 */
export function pixeltableRequirement(version: string, env: Env): Requirement {
  const override = env['PIXELTABLE_REQUIREMENT']?.trim();
  if (override) {
    const digest = createHash('sha256').update([override, PYTHON_SPEC, FFMPEG_SPEC].join('\n')).digest('hex');
    return { requirement: override, key: `custom-${digest.slice(0, 16)}` };
  }
  if (!/^\d+\.\d+\.\d+$/.test(version)) {
    throw new InstallerError(
      `@pixeltable/sdk ${version} is not a release, so it pins no Pixeltable. Set PIXELTABLE_REQUIREMENT to the ` +
        'Pixeltable to install, with its serve extra for pxt localproxy: a pip requirement, or -e <path>[serve] for ' +
        'a pixeltable checkout.',
    );
  }
  return { requirement: `pixeltable[serve]==${version}`, key: version };
}

/** The user cache directory that holds micromamba and the environments. */
export function cacheDir(platform: string, env: Env, home: string): string {
  if (platform === 'darwin') {
    return `${home}/Library/Caches/pixeltable/ts-sdk`;
  }
  if (platform === 'win32') {
    return `${env['LOCALAPPDATA'] || `${home}\\AppData\\Local`}\\pixeltable\\ts-sdk`;
  }
  return `${env['XDG_CACHE_HOME'] || `${home}/.cache`}/pixeltable/ts-sdk`;
}

/** The micromamba release asset for a platform; Windows on arm runs the x64 binary. */
export function micromambaAsset(platform: string, arch: string): string {
  const asset =
    platform === 'darwin'
      ? { arm64: 'osx-arm64', x64: 'osx-64' }[arch]
      : platform === 'linux'
        ? { x64: 'linux-64', arm64: 'linux-aarch64' }[arch]
        : platform === 'win32'
          ? { x64: 'win-64', arm64: 'win-64' }[arch]
          : undefined;
  if (asset === undefined) {
    throw new InstallerError(`pxt has no micromamba for ${platform} on ${arch}; install micromamba and put it on PATH.`);
  }
  return asset;
}

/** The first file named name in PATH's directories, with Windows' executable extensions. */
function onPath(name: string, platform: string, env: Env): string | undefined {
  const separator = platform === 'win32' ? ';' : ':';
  const extensions = platform === 'win32' ? (env['PATHEXT'] ?? '.EXE;.CMD;.BAT').split(';') : [''];
  for (const dir of (env['PATH'] ?? '').split(separator)) {
    for (const ext of extensions) {
      const candidate = `${dir}${platform === 'win32' ? '\\' : '/'}${name}${ext.toLowerCase()}`;
      if (dir !== '' && existsSync(candidate) && statSync(candidate).isFile()) {
        return candidate;
      }
    }
  }
  return undefined;
}

/** Downloads url to dest, refusing it unless its SHA-256 is sha256, and makes it executable. */
export async function download(url: string, sha256: string, dest: string): Promise<void> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (e) {
    const reason = (e as { cause?: { code?: unknown } }).cause?.code ?? (e as Error).message;
    throw new InstallerError(`Cannot download ${url}: ${String(reason)}`);
  }
  if (!response.ok) {
    throw new InstallerError(`Cannot download ${url}: HTTP ${response.status}`);
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  const actual = createHash('sha256').update(bytes).digest('hex');
  if (actual !== sha256) {
    throw new InstallerError(`${url} has SHA-256 ${actual}, not the expected ${sha256}; it was not used.`);
  }
  mkdirSync(dirOf(dest), { recursive: true });
  // written beside dest and renamed, so that dest is never a partial file; under a name of this run's own, since first
  // runs for different requirements share dest
  const partial = `${dest}.${process.pid}-${randomBytes(4).toString('hex')}.partial`;
  writeFileSync(partial, bytes);
  chmodSync(partial, 0o755);
  try {
    renameSync(partial, dest);
  } catch (e) {
    rmSync(partial, { force: true });
    // another run put the same checked binary there first, which Windows refuses to replace while it runs
    if (!existsSync(dest)) {
      throw e;
    }
  }
}

/** The micromamba on PATH, or the pinned release in the cache, downloaded on first use. */
async function micromamba(cache: string, platform: string, arch: string, env: Env): Promise<string> {
  const found = onPath('micromamba', platform, env);
  if (found !== undefined) {
    return found;
  }
  const dest = `${cache}/micromamba/${MICROMAMBA_VERSION}/micromamba${platform === 'win32' ? '.exe' : ''}`;
  if (!existsSync(dest)) {
    const asset = micromambaAsset(platform, arch);
    log(`Downloading micromamba ${MICROMAMBA_VERSION}`);
    await download(`${MICROMAMBA_RELEASES}/${MICROMAMBA_VERSION}/micromamba-${asset}`, MICROMAMBA_SHA256[asset]!, dest);
  }
  return dest;
}

/**
 * Holds the lock directory path while fn runs: mkdir() either creates it or finds another process's lock. A lock whose
 * process has exited, such as one a Ctrl-C ended, or one older than STALE_LOCK_MS, is taken over.
 */
export async function withLock<T>(path: string, fn: () => Promise<T>, staleMs = STALE_LOCK_MS): Promise<T> {
  mkdirSync(dirOf(path), { recursive: true });
  // in the lock, so that a run whose lock was taken over as stale does not release its successor's
  const token = `${process.pid}-${randomBytes(8).toString('hex')}`;
  let waited = false;
  for (;;) {
    try {
      mkdirSync(path);
      writeFileSync(`${path}/pid`, String(process.pid));
      writeFileSync(`${path}/token`, token);
      break;
    } catch (e) {
      if ((e as { code?: unknown }).code !== 'EEXIST') {
        throw e;
      }
      if (takeOverStale(path, staleMs)) {
        continue;
      }
      if (!waited) {
        log('Waiting for another pxt to finish setting up its environment');
        waited = true;
      }
      await new Promise<void>((resolve) => setTimeout(resolve, LOCK_POLL_MS));
    }
  }
  try {
    return await fn();
  } finally {
    if (readOr(`${path}/token`) === token) {
      rmSync(path, { recursive: true, force: true });
    }
  }
}

/**
 * Removes the lock at path if it is stale, and says whether to try for it again. Takeovers happen one at a time, under
 * a guard, and each checks again under it: two runs that both found the same stale lock would otherwise both remove
 * it, the second removing the lock that the first had made since.
 */
function takeOverStale(path: string, staleMs: number): boolean {
  const guard = `${path}.takeover`;
  try {
    mkdirSync(guard);
  } catch (e) {
    if ((e as { code?: unknown }).code !== 'EEXIST') {
      throw e;
    }
    if (ageMs(guard) > STALE_GUARD_MS) {
      rmSync(guard, { recursive: true, force: true });
      return true;
    }
    return false;
  }
  try {
    const age = ageMs(path);
    // NaN: released since mkdir() found it
    if (Number.isNaN(age)) {
      return true;
    }
    if (age > staleMs || holderExited(path)) {
      rmSync(path, { recursive: true, force: true });
      return true;
    }
    return false;
  } finally {
    rmSync(guard, { recursive: true, force: true });
  }
}

/** How long ago path was made, or NaN if it is gone. */
function ageMs(path: string): number {
  try {
    return Date.now() - statSync(path).mtimeMs;
  } catch {
    return Number.NaN;
  }
}

/** The text of the file at path, or undefined if there is none. */
function readOr(path: string): string | undefined {
  try {
    return readFileSync(path, 'utf8');
  } catch {
    return undefined;
  }
}

/** Whether the process that holds the lock at path has exited. */
function holderExited(path: string): boolean {
  let pid: number;
  try {
    pid = Number(readFileSync(`${path}/pid`, 'utf8'));
  } catch {
    // its holder has yet to write it
    return false;
  }
  try {
    process.kill(pid, 0);
    return false;
  } catch (e) {
    return (e as { code?: unknown }).code === 'ESRCH';
  }
}

/** Whether envDir holds a finished installation of requirement. */
export function isInstalled(envDir: string, requirement: string): boolean {
  try {
    const marker = JSON.parse(readFileSync(`${envDir}/${MARKER}`, 'utf8')) as { requirement?: unknown };
    return marker.requirement === requirement;
  } catch {
    return false;
  }
}

/** The environment for req, which the first call creates. */
export async function ensureEnvironment(
  req: Requirement,
  options: { platform: string; arch: string; env: Env; home: string },
): Promise<string> {
  const cache = cacheDir(options.platform, options.env, options.home);
  const envDir = `${cache}/envs/${req.key}`;
  if (isInstalled(envDir, req.requirement)) {
    return envDir;
  }
  await withLock(`${envDir}.lock`, async () => {
    if (isInstalled(envDir, req.requirement)) {
      return;
    }
    // what a run that died left behind
    rmSync(envDir, { recursive: true, force: true });
    log(`Setting up Pixeltable for TypeScript in ${envDir} (the first run only)`);
    const mm = await micromamba(cache, options.platform, options.arch, options.env);
    const conda = ['--override-channels', '--channel', 'conda-forge', PYTHON_SPEC, FFMPEG_SPEC];
    const mambaEnv = { ...options.env, MAMBA_ROOT_PREFIX: `${cache}/mamba` };
    run('micromamba create', mm, ['create', '--yes', '--prefix', envDir, ...conda], mambaEnv);
    const python = options.platform === 'win32' ? `${envDir}\\python.exe` : `${envDir}/bin/python`;
    const editable = /^(-e|--editable)\s+(.+)$/.exec(req.requirement);
    const target = editable === null ? [req.requirement] : ['--editable', editable[2]!];
    run('pip install', python, ['-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', ...target], options.env);
    const marker = { requirement: req.requirement, conda: [PYTHON_SPEC, FFMPEG_SPEC], installed: new Date().toISOString() };
    writeFileSync(`${envDir}/${MARKER}`, JSON.stringify(marker));
  });
  return envDir;
}

/** Runs a setup step with its output on stderr, so that stdout carries only what pxt prints. */
function run(step: string, command: string, args: readonly string[], env: Env): void {
  const result = spawnSync(command, args, { stdio: ['ignore', 2, 2], env });
  if (result.error !== undefined || result.status !== 0) {
    const how = result.error?.message ?? (result.signal ? `signal ${result.signal}` : `exit code ${result.status}`);
    // without the arguments, since PIXELTABLE_REQUIREMENT can be a URL with credentials
    throw new InstallerError(`Setting up the environment failed at ${step} (${how}); its output is above.`);
  }
}

/** The environment's pxt, and an environment whose PATH starts with its bin directories, where ffmpeg is. */
export function pxtCommand(envDir: string, platform: string, env: Env): { command: string; env: Env } {
  if (platform === 'win32') {
    const dirs = [envDir, `${envDir}\\Library\\bin`, `${envDir}\\Scripts`];
    return { command: `${envDir}\\Scripts\\pxt.exe`, env: { ...env, PATH: [...dirs, env['PATH'] ?? ''].join(';') } };
  }
  return { command: `${envDir}/bin/pxt`, env: { ...env, PATH: `${envDir}/bin:${env['PATH'] ?? ''}` } };
}

/** Runs pxt with args and the terminal's stdio, and resolves to its exit code, or to the signal that ended it. */
export function runPxt(
  envDir: string,
  args: readonly string[],
  platform: string,
  env: Env,
): Promise<{ code: number | null; signal: string | null }> {
  const { command, env: childEnv } = pxtCommand(envDir, platform, env);
  const child = spawn(command, args, { stdio: 'inherit', env: childEnv });
  // the child gets the terminal's signals too; this process outlives it to report its exit
  const forward = (signal: string) => () => child.kill(signal);
  const handlers = { SIGINT: forward('SIGINT'), SIGTERM: forward('SIGTERM') };
  for (const [signal, handler] of Object.entries(handlers)) {
    process.on(signal, handler);
  }
  return new Promise((resolve, reject) => {
    child.on('error', (e: Error) => reject(new InstallerError(`Cannot run ${command}: ${e.message}`)));
    child.on('exit', (code: number | null, signal: string | null) => {
      for (const [name, handler] of Object.entries(handlers)) {
        process.off(name, handler);
      }
      resolve({ code, signal });
    });
  });
}

function dirOf(path: string): string {
  return path.slice(0, Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\')));
}

function log(message: string): void {
  process.stderr.write(`pxt: ${message}\n`);
}

/** `npx pxt <args>`. */
export async function main(args: readonly string[]): Promise<void> {
  try {
    const packageJson = fileURLToPath(new URL('../package.json', import.meta.url));
    const { version } = JSON.parse(readFileSync(packageJson, 'utf8')) as { version: string };
    const options = { platform: process.platform, arch: process.arch, env: process.env, home: homedir() };
    const envDir = await ensureEnvironment(pixeltableRequirement(version, process.env), options);
    const { code, signal } = await runPxt(envDir, args, process.platform, process.env);
    if (signal !== null) {
      process.kill(process.pid, signal);
    }
    process.exit(code ?? 1);
  } catch (e) {
    if (!(e instanceof InstallerError)) {
      throw e;
    }
    process.stderr.write(`pxt: ${e.message}\n`);
    process.exit(1);
  }
}
