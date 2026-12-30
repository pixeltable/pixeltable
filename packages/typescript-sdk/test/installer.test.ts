// The installer behind `npx pxt`, without the network: a local server stands in for the micromamba releases, and a
// script stands in for the environment's pxt.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { test } from 'node:test';

import {
  download,
  FFMPEG_SPEC,
  installCli,
  installedEnv,
  installPackages,
  micromambaAsset,
  pixeltablePin,
  pxtCommand,
  runPxt,
} from '../src/installer.ts';

const scratch = (): string => mkdtempSync(`${tmpdir()}/pxt-installer-`);

test('a release installs the Pixeltable of its own version, and PXT_TS_PIN replaces it', () => {
  assert.equal(pixeltablePin({ version: '0.7.28', env: {} }), 'pixeltable[serve]==0.7.28');
  assert.equal(pixeltablePin({ version: '0.7.28', env: { PXT_TS_PIN: ' -e /src/pixeltable ' } }), '-e /src/pixeltable');
  assert.equal(pixeltablePin({ version: '0.7.28-dev.1', env: {} }), undefined);
  assert.equal(pixeltablePin({ version: '0.7.28-dev.1', env: { PXT_TS_PIN: '-e /src/pixeltable' } }), '-e /src/pixeltable');
});

test('each platform gets its micromamba release asset', () => {
  assert.equal(micromambaAsset('darwin', 'arm64'), 'osx-arm64');
  assert.equal(micromambaAsset('darwin', 'x64'), 'osx-64');
  assert.equal(micromambaAsset('linux', 'x64'), 'linux-64');
  assert.equal(micromambaAsset('linux', 'arm64'), 'linux-aarch64');
  assert.equal(micromambaAsset('win32', 'arm64'), 'win-64');
  assert.throws(() => micromambaAsset('freebsd', 'x64'), /no micromamba for freebsd on x64; install micromamba/);
});

test('a download is used only if its SHA-256 is the pinned one', async () => {
  const body = new TextEncoder().encode('#!/bin/sh\necho micromamba\n');
  const server = createServer((req, res) => {
    res.writeHead(200, { 'content-length': String(body.length) });
    if (req.url === '/dropped') {
      // the connection drops partway
      res.write(body.slice(0, 5), () => res.destroy());
    } else {
      res.end(body);
    }
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${server.address().port}/micromamba`;
  const dir = scratch();
  try {
    await assert.rejects(download(url, '0'.repeat(64), `${dir}/micromamba`), /has SHA-256 [0-9a-f]{64}, not the expected 0{64}/);
    const dropped = new URL('/dropped', url).href;
    await assert.rejects(download(dropped, '0'.repeat(64), `${dir}/micromamba`), /^Error: Cannot download .*\/dropped: /);
    assert.equal(existsSync(`${dir}/micromamba`), false);
    await download(url, createHash('sha256').update(body).digest('hex'), `${dir}/micromamba`);
    assert.deepEqual(new Uint8Array(readFileSync(`${dir}/micromamba`)), body);
    assert.equal(statSync(`${dir}/micromamba`).mode & 0o111, 0o111);
  } finally {
    server.close();
  }
});

const windows = process.platform === 'win32';

/** A target in dir, with version and env, and with the stand-in for micromamba that install() writes first on PATH. */
function targetIn(dir: string, version = '0.7.28', env: Record<string, string> = {}): Parameters<typeof installCli>[0] {
  const path = { PATH: `${dir}/bin:/usr/bin:/bin` };
  return { cliDir: `${dir}/cli`, version, platform: process.platform, arch: process.arch, env: { ...path, ...env } };
}

/**
 * Runs installCli() in dir with stand-ins for micromamba and for the environment's python, which runs the shell script
 * pip in place of `pip install`.
 */
async function install(dir: string, pip: string, version?: string, env?: Record<string, string>): Promise<void> {
  mkdirSync(`${dir}/bin`, { recursive: true });
  writeFileSync(`${dir}/python`, `#!/bin/sh\nbin=$(dirname "$0")\n${pip}\n`);
  writeFileSync(
    `${dir}/bin/micromamba`,
    `#!/bin/sh
while [ $# -gt 0 ]; do if [ "$1" = --prefix ]; then prefix=$2; fi; shift; done
mkdir -p "$prefix/bin" "$MAMBA_ROOT_PREFIX" && cp "${dir}/python" "$prefix/bin/python"
`,
  );
  chmodSync(`${dir}/python`, 0o755);
  chmodSync(`${dir}/bin/micromamba`, 0o755);
  await installCli(targetIn(dir, version, env));
}

const pipWorks = 'touch "$bin/pxt"';
const notInstalled = /^Error: Please install the Pixeltable CLI before running `npx pxt`\. To do this, run `npx pxt install`\.$/;
const changed =
  /^Error: The installed version of the TypeScript SDK has changed; please run `npx pxt install` again to update the Pixeltable CLI\.$/;

test('npx pxt runs the CLI that npx pxt install installed, and otherwise asks for it', async () => {
  if (windows) {
    return;
  }
  const dir = scratch();
  assert.throws(() => installedEnv(targetIn(dir)), notInstalled);
  // an install that failed, then one that replaces what it left
  await assert.rejects(install(dir, 'touch "$bin/leftover"; exit 1'));
  assert.throws(() => installedEnv(targetIn(dir)), notInstalled);
  await install(dir, pipWorks);
  assert.equal(installedEnv(targetIn(dir)), `${dir}/cli/env`);
  assert.deepEqual(readdirSync(`${dir}/cli`), ['env']);
  assert.deepEqual(readdirSync(`${dir}/cli/env/bin`).sort(), ['pxt', 'python']);

  // a new install that fails leaves the CLI that was there
  await assert.rejects(install(dir, 'touch "$bin/leftover"; exit 1'));
  assert.equal(installedEnv(targetIn(dir)), `${dir}/cli/env`);
  assert.deepEqual(readdirSync(`${dir}/cli`), ['env']);
  assert.deepEqual(readdirSync(`${dir}/cli/env/bin`).sort(), ['pxt', 'python']);

  // in a project that has moved since
  assert.throws(() => installedEnv({ ...targetIn(dir), cliDir: `${dir}/./cli` }), notInstalled);
  rmSync(`${dir}/cli/env/bin/pxt`);
  assert.throws(() => installedEnv(targetIn(dir)), notInstalled);
});

test('npx pxt asks for a new install when this SDK no longer matches the CLI', async () => {
  if (windows) {
    return;
  }
  const dir = scratch();
  await install(dir, pipWorks);
  assert.throws(() => installedEnv(targetIn(dir, '0.7.29')), changed);
  assert.throws(() => installedEnv(targetIn(dir, '0.7.28', { PXT_TS_PIN: '-e /src/pixeltable' })), changed);

  // PXT_TS_PIN is for installing the CLI, not for running it: a release keeps the CLI that it was given
  const pin = { PXT_TS_PIN: 'pixeltable[serve] @ git+https://user:secret@example.com/pixeltable@abc' };
  await install(dir, pipWorks, '0.7.28', pin);
  assert.equal(installedEnv(targetIn(dir)), `${dir}/cli/env`);
  assert.equal(installedEnv(targetIn(dir, '0.7.28', pin)), `${dir}/cli/env`);
  assert.equal(readFileSync(`${dir}/cli/env/pixeltable-ts-sdk.json`, 'utf8').includes('secret'), false);

  // a dev build cannot be installed without it
  await assert.rejects(
    install(dir, pipWorks, '0.7.29-dev.1'),
    /pixeltable 0\.7\.29-dev\.1 is a dev build .* You must set PXT_TS_PIN .*\nexport PXT_TS_PIN='pixeltable\[serve\] @ git/,
  );
  await install(dir, pipWorks, '0.7.29-dev.1', pin);
  assert.equal(installedEnv(targetIn(dir, '0.7.29-dev.1')), `${dir}/cli/env`);
  assert.equal(installedEnv(targetIn(dir, '0.7.29-dev.1', pin)), `${dir}/cli/env`);
});

test('npx pxt install <package> adds packages to the installed CLI', async () => {
  if (windows) {
    return;
  }
  const dir = scratch();
  assert.throws(() => installPackages(targetIn(dir), ['torch']), notInstalled);
  // pip writes down the packages it gets after its options
  await install(dir, `touch "$bin/pxt"; echo "$@" | sed 's/.*--no-input //' >> "${dir}/pip"`);
  installPackages(targetIn(dir), ['torch', 'transformers==5.12.1']);
  assert.equal(readFileSync(`${dir}/pip`, 'utf8').trim().split('\n').at(-1), '--upgrade torch transformers==5.12.1');
  assert.throws(() => installPackages(targetIn(dir), ['--help']), /takes no options.*`npx pxt install torch`/);
});

test("a failed install's error leaves out the arguments, which can hold credentials", async () => {
  if (windows) {
    return;
  }
  await assert.rejects(
    install(scratch(), 'exit 1', '0.7.28', { PXT_TS_PIN: 'pixeltable @ https://user:secret@example.com/pixeltable.whl' }),
    // the whole message, which has no room for the password
    /^Error: Could not complete the installation: pip install failed \(exit code 1\)\. Its output is above\.$/,
  );
});

test("pxt runs from the environment, with its bin directory first on PATH, and its exit code is pxt's", async () => {
  assert.deepEqual(pxtCommand('C:\\env', 'win32', { PATH: 'C:\\bin' }), {
    command: 'C:\\env\\Scripts\\pxt.exe',
    env: { PATH: 'C:\\env;C:\\env\\Library\\bin;C:\\env\\Scripts;C:\\bin' },
  });
  if (process.platform === 'win32') {
    return;
  }
  const env = scratch();
  mkdirSync(`${env}/bin`);
  writeFileSync(`${env}/bin/pxt`, `#!/bin/sh\nprintf '%s\\n' "\${PATH%%:*}" "$@" > "${env}/seen"\nexit 3\n`);
  chmodSync(`${env}/bin/pxt`, 0o755);
  const result = await runPxt(env, ['schema', 'check', 'app file.tsx'], process.platform, { PATH: '/usr/bin:/bin' });
  assert.deepEqual(result, { code: 3, signal: null });
  assert.equal(readFileSync(`${env}/seen`, 'utf8'), `${env}/bin\nschema\ncheck\napp file.tsx\n`);
});

test('Ctrl-C reaches pxt once, from the terminal, and npx pxt waits for it to finish', async () => {
  if (windows) {
    return;
  }
  const env = scratch();
  mkdirSync(`${env}/bin`);
  writeFileSync(`${env}/bin/pxt`, `#!/bin/sh\ntrap 'touch "${env}/interrupted"' INT\nsleep 1\nexit 5\n`);
  chmodSync(`${env}/bin/pxt`, 0o755);
  const running = runPxt(env, ['ls'], process.platform, { PATH: '/usr/bin:/bin' });
  // the signal that this process gets from the terminal; the terminal would send pxt its own
  await new Promise<void>((resolve) => setTimeout(resolve, 300));
  process.kill(process.pid, 'SIGINT');
  assert.deepEqual(await running, { code: 5, signal: null });
  assert.equal(existsSync(`${env}/interrupted`), false);
});

test('npx pxt passes SIGTERM on to pxt, and reports the signal that ended it', async () => {
  if (windows) {
    return;
  }
  const env = scratch();
  mkdirSync(`${env}/bin`);
  writeFileSync(`${env}/bin/pxt`, '#!/bin/sh\nexec sleep 30\n');
  chmodSync(`${env}/bin/pxt`, 0o755);
  const running = runPxt(env, ['ls'], process.platform, { PATH: '/usr/bin:/bin' });
  await new Promise<void>((resolve) => setTimeout(resolve, 300));
  process.kill(process.pid, 'SIGTERM');
  assert.deepEqual(await running, { code: null, signal: 'SIGTERM' });
});

test("the environment's ffmpeg is the one Pixeltable's CI tests with", () => {
  const workflow = readFileSync(new URL('../../../.github/workflows/pytest.yml', import.meta.url).pathname, 'utf8');
  assert.equal(`ffmpeg==${/'ffmpeg==([^']+)'/.exec(workflow)?.[1]}`, FFMPEG_SPEC);
});
