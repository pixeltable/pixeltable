/**
 * `npx pxt`. `npx pxt install` installs the Pixeltable CLI into this package's own folder, `npx pxt install <package>`
 * adds a Python package to it, and any other command runs on it. The CLI is Python and ffmpeg from conda-forge, as a
 * hosted database's image has them, and the Pixeltable release that this SDK release pins. Nothing is kept outside the
 * folder, apart from pip's usual cache, so whatever replaces or removes the package, such as `npm ci` or
 * `npm uninstall`, removes the CLI with it.
 */

import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

/** The conda-forge packages of the CLI's environment. The ffmpeg spec is the one Pixeltable's CI tests with. */
export const PYTHON_SPEC = 'python=3.12';
export const FFMPEG_SPEC = 'ffmpeg==7.1.1=gpl*';

/** The micromamba release to download when none is on PATH, and the SHA-256 of each platform's binary. */
export const MICROMAMBA_VERSION = '2.10.0-0';
const MICROMAMBA_SHA256: Readonly<Record<string, string>> = {
  'osx-arm64': 'ac64879196cd2dac613001da3ca6692d50a2ae1610abea22de054de24dae6476',
  'osx-64': '7145a006d7885546b4e3fdfb5115eafa8a8a19b7e11f3d1fdb7ae3ac25bae2dc',
  'linux-64': '443d1d661dae658b6759b11202ab3f914678e4a0fff571d27c0d574182d1b520',
  'linux-aarch64': '5a4b89f59e08f077d2110b791b803ee0984478e2768fe3274d9300ee6bff603d',
  'win-64': 'f8b4284bd4eb1134122eaf93b3ea6c7be567e596de5829e1a6f478e34e41974a',
};
const MICROMAMBA_RELEASES = 'https://github.com/mamba-org/micromamba-releases/releases/download';

// written into the environment last; the CLI also recognizes the environment by it
const MARKER = 'pixeltable-ts-sdk.json';

/** A failure to report without a stack trace. */
export class InstallerError extends Error {}

type Env = Readonly<Record<string, string | undefined>>;

/** Where a CLI is installed, or to be installed, and for what. */
export interface Target {
  /** This package's folder for the CLI. */
  readonly cliDir: string;
  /** This package's version. */
  readonly version: string;
  readonly platform: string;
  readonly arch: string;
  readonly env: Env;
}

/**
 * The Pixeltable to install: PXT_TS_PIN, or else the release of this SDK's version, which the same tag publishes, with
 * the serve extra, which `pxt localproxy` needs. A dev build has no such release, so without PXT_TS_PIN it has none.
 */
export function pixeltablePin({ version, env }: Pick<Target, 'version' | 'env'>): string | undefined {
  return env['PXT_TS_PIN']?.trim() || (/^\d+\.\d+\.\d+$/.test(version) ? `pixeltable[serve]==${version}` : undefined);
}

/** What the marker records: a pin can be a URL with credentials, so only its hash. */
const hashOf = (pin: string): string => createHash('sha256').update(pin).digest('hex');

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
  let bytes: Uint8Array;
  try {
    response = await fetch(url);
    bytes = new Uint8Array(await response.arrayBuffer());
  } catch (e) {
    const reason = (e as { cause?: { code?: unknown } }).cause?.code ?? (e as Error).message;
    throw new InstallerError(`Cannot download ${url}: ${String(reason)}`);
  }
  if (!response.ok) {
    throw new InstallerError(`Cannot download ${url}: HTTP ${response.status}`);
  }
  const actual = createHash('sha256').update(bytes).digest('hex');
  if (actual !== sha256) {
    throw new InstallerError(`${url} has SHA-256 ${actual}, not the expected ${sha256}; it was not used.`);
  }
  writeFileSync(dest, bytes);
  chmodSync(dest, 0o755);
}

/** Installs the CLI, replacing the one that is there, which stays if the installation fails. */
export async function installCli(target: Target): Promise<void> {
  const { cliDir, version, platform, arch, env } = target;
  const pin = pixeltablePin(target);
  if (pin === undefined) {
    throw new InstallerError(
      `pixeltable ${version} is a dev build of the Pixeltable TypeScript SDK. You must set PXT_TS_PIN in order to ` +
        "proceed; for example:\nexport PXT_TS_PIN='pixeltable[serve] @ git+https://github.com/pixeltable/pixeltable@<sha>'",
    );
  }
  const envDir = `${cliDir}/env`;
  // micromamba and its downloads; not kept, since the environment shares files with them
  const setupDir = `${cliDir}/setup`;
  // the CLI that is there. It moves, and not the new one, since an environment holds absolute paths.
  const previousDir = `${cliDir}/previous`;
  rmSync(setupDir, { recursive: true, force: true });
  rmSync(previousDir, { recursive: true, force: true });
  mkdirSync(setupDir, { recursive: true });
  if (existsSync(envDir)) {
    renameSync(envDir, previousDir);
  }
  try {
    log('Installing Python and ffmpeg (step 1 of 3)...');
    let micromamba = onPath('micromamba', platform, env);
    if (micromamba === undefined) {
      const asset = micromambaAsset(platform, arch);
      micromamba = `${setupDir}/micromamba${platform === 'win32' ? '.exe' : ''}`;
      await download(`${MICROMAMBA_RELEASES}/${MICROMAMBA_VERSION}/micromamba-${asset}`, MICROMAMBA_SHA256[asset]!, micromamba);
    }
    const conda = ['--override-channels', '--channel', 'conda-forge', PYTHON_SPEC, FFMPEG_SPEC];
    const mambaEnv = { ...env, MAMBA_ROOT_PREFIX: `${setupDir}/mamba` };
    run('micromamba create', micromamba, ['create', '--quiet', '--yes', '--prefix', envDir, ...conda], mambaEnv);

    log(`Installing Pixeltable ${env['PXT_TS_PIN']?.trim() ? 'from PXT_TS_PIN' : version} (step 2 of 3)...`);
    const editable = /^(-e|--editable)\s+(.+)$/.exec(pin);
    pipInstall(target, editable === null ? [pin] : ['--editable', editable[2]!]);

    // macOS checks each new binary as it is first loaded, about half a minute for all of Pixeltable's, which the first
    // command would otherwise spend waiting for its daemon
    log('Loading Pixeltable for the first time (step 3 of 3)...');
    run('loading Pixeltable', pythonOf(target), ['-c', 'import pixeltable, pixeltable_cli.server.daemon'], env);
    writeFileSync(`${envDir}/${MARKER}`, JSON.stringify({ version, pinSha256: hashOf(pin), envDir }));
  } catch (e) {
    rmSync(envDir, { recursive: true, force: true });
    if (existsSync(previousDir)) {
      renameSync(previousDir, envDir);
    }
    throw e;
  } finally {
    rmSync(setupDir, { recursive: true, force: true });
  }
  rmSync(previousDir, { recursive: true, force: true });
  log('Installed the Pixeltable CLI. Run `npx pxt --help` to see its commands.');
}

/** Adds Python packages, such as those that some of Pixeltable's functions need, to the installed CLI. */
export function installPackages(target: Target, packages: readonly string[]): void {
  installedEnv(target);
  if (packages.some((name) => name.startsWith('-'))) {
    throw new InstallerError(
      '`npx pxt install` takes no options. By itself, it installs the Pixeltable CLI; with the names of Python packages, ' +
        'as in `npx pxt install torch`, it adds them to the CLI.',
    );
  }
  log('Installing...');
  // the newest version, for a package that is there but too old for the function that needs it
  pipInstall(target, ['--upgrade', ...packages]);
  // a library can check for another as it loads, and remember that it was missing, as transformers does for torch
  log(
    'Done. If a local proxy is running, restart it to use the new packages: `npx pxt localproxy stop <name>`, then ' +
      '`npx pxt localproxy start <name>`.',
  );
}

function pythonOf({ cliDir, platform }: Target): string {
  return platform === 'win32' ? `${cliDir}/env\\python.exe` : `${cliDir}/env/bin/python`;
}

function pipInstall(target: Target, args: readonly string[]): void {
  const pip = ['-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', '--no-input', ...args];
  run('pip install', pythonOf(target), pip, target.env);
}

/** The environment of the installed CLI. */
export function installedEnv(target: Target): string {
  const envDir = `${target.cliDir}/env`;
  let marker: { version?: unknown; pinSha256?: unknown; envDir?: unknown } = {};
  try {
    marker = JSON.parse(readFileSync(`${envDir}/${MARKER}`, 'utf8')) as typeof marker;
  } catch {
    // not installed, or not completely
  }
  // an environment holds absolute paths, so one whose project has moved since does not run
  if (marker.envDir !== envDir || !existsSync(pxtCommand(envDir, target.platform, {}).command)) {
    throw new InstallerError(
      'Please install the Pixeltable CLI before running `npx pxt`. To do this, run `npx pxt install`.',
    );
  }
  // without PXT_TS_PIN, the CLI is the one that it was given when it was installed
  const pin = target.env['PXT_TS_PIN']?.trim();
  if (marker.version !== target.version || (pin && marker.pinSha256 !== hashOf(pin))) {
    throw new InstallerError(
      'The installed version of the TypeScript SDK has changed; please run `npx pxt install` again to update the ' +
        'Pixeltable CLI.',
    );
  }
  return envDir;
}

/** Runs a setup step with its output on stderr, so that stdout carries only what pxt prints. */
function run(step: string, command: string, args: readonly string[], env: Env): void {
  const result = spawnSync(command, args, { stdio: ['ignore', 2, 2], env });
  if (result.error !== undefined || result.status !== 0) {
    const how = result.error?.message ?? (result.signal ? `signal ${result.signal}` : `exit code ${result.status}`);
    // without the arguments, since a package can be a URL with credentials
    throw new InstallerError(`Could not complete the installation: ${step} failed (${how}). Its output is above.`);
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
  // this process outlives the child, to report its exit. On Ctrl-C, the terminal sends SIGINT to the child as well, and a
  // second one would interrupt the child's own handling of the first.
  const handlers = { SIGINT: () => undefined, SIGTERM: () => child.kill('SIGTERM') };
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

function log(message: string): void {
  process.stderr.write(`pxt: ${message}\n`);
}

/** `npx pxt <args>`: `install` installs the CLI, or packages into it, and the CLI runs anything else. */
export async function main(args: readonly string[]): Promise<void> {
  try {
    const packageJson = fileURLToPath(new URL('../package.json', import.meta.url));
    const { version } = JSON.parse(readFileSync(packageJson, 'utf8')) as { version: string };
    const cliDir = fileURLToPath(new URL('../cli', import.meta.url));
    const target = { cliDir, version, platform: process.platform, arch: process.arch, env: process.env };
    if (args[0] === 'install') {
      await (args.length === 1 ? installCli(target) : installPackages(target, args.slice(1)));
      return;
    }
    const { code, signal } = await runPxt(installedEnv(target), args, target.platform, target.env);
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
