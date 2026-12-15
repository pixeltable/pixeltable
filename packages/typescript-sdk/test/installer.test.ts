// The installer behind `npx pxt`, without the network: a local server stands in for the micromamba releases, and a
// script stands in for the environment's pxt.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { test } from 'node:test';

import {
  cacheDir,
  download,
  ensureEnvironment,
  FFMPEG_SPEC,
  isInstalled,
  micromambaAsset,
  pixeltableRequirement,
  pxtCommand,
  runPxt,
} from '../src/installer.ts';

const scratch = (): string => mkdtempSync(`${tmpdir()}/pxt-installer-`);

test('a release pins the Pixeltable of its own version, and PXT_TS_PIN replaces it', () => {
  assert.deepEqual(pixeltableRequirement('0.7.27', {}), { requirement: 'pixeltable[serve]==0.7.27', key: '0.7.27' });
  const custom = pixeltableRequirement('0.7.27', { PXT_TS_PIN: '-e /src/pixeltable' });
  assert.equal(custom.requirement, '-e /src/pixeltable');
  assert.ok(/^custom-[0-9a-f]{16}$/.test(custom.key));
  assert.deepEqual(pixeltableRequirement('0.0.0-prototype', { PXT_TS_PIN: '-e /src/pixeltable' }), custom);
  assert.throws(
    () => pixeltableRequirement('0.7.28-dev.1', {}),
    /@pixeltable\/sdk 0\.7\.28-dev\.1 is a dev build .* You must set PXT_TS_PIN .*\nexport PXT_TS_PIN='pixeltable\[serve\] @ git/,
  );
});

test("the environments live in the user's cache directory", () => {
  assert.equal(cacheDir('darwin', {}, '/Users/a'), '/Users/a/Library/Caches/pixeltable/ts-sdk');
  assert.equal(cacheDir('linux', {}, '/home/a'), '/home/a/.cache/pixeltable/ts-sdk');
  assert.equal(cacheDir('linux', { XDG_CACHE_HOME: '/cache' }, '/home/a'), '/cache/pixeltable/ts-sdk');
  assert.equal(cacheDir('win32', { LOCALAPPDATA: 'C:\\L' }, 'C:\\Users\\a'), 'C:\\L\\pixeltable\\ts-sdk');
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
  const server = createServer((_req, res) => {
    res.writeHead(200);
    res.end(body);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${server.address().port}/micromamba`;
  const dir = scratch();
  try {
    await assert.rejects(download(url, '0'.repeat(64), `${dir}/bad/micromamba`), /has SHA-256 [0-9a-f]{64}, not the expected 0{64}/);
    assert.equal(existsSync(`${dir}/bad/micromamba`), false);
    // first runs for different requirements share the download, and may make it at once
    const sha256 = createHash('sha256').update(body).digest('hex');
    await Promise.all([download(url, sha256, `${dir}/good/micromamba`), download(url, sha256, `${dir}/good/micromamba`)]);
    assert.deepEqual(new Uint8Array(readFileSync(`${dir}/good/micromamba`)), body);
    assert.equal(statSync(`${dir}/good/micromamba`).mode & 0o111, 0o111);
    assert.deepEqual(readdirSync(`${dir}/good`), ['micromamba']);
  } finally {
    server.close();
  }
});

/**
 * Runs ensureEnvironment() in dir with stand-ins for micromamba and for the environment's python, which runs the shell
 * script pip in place of `pip install`.
 */
function setUp(dir: string, pip: string, requirement = 'pixeltable'): Promise<string> {
  mkdirSync(`${dir}/bin`, { recursive: true });
  writeFileSync(`${dir}/python`, `#!/bin/sh\nbin=$(dirname "$0")\n${pip}\n`);
  writeFileSync(
    `${dir}/bin/micromamba`,
    `#!/bin/sh
while [ $# -gt 0 ]; do if [ "$1" = --prefix ]; then prefix=$2; fi; shift; done
mkdir -p "$prefix/bin" && cp "${dir}/python" "$prefix/bin/python"
`,
  );
  chmodSync(`${dir}/python`, 0o755);
  chmodSync(`${dir}/bin/micromamba`, 0o755);
  const env = { PATH: `${dir}/bin:/usr/bin:/bin`, XDG_CACHE_HOME: dir };
  const options = { platform: process.platform, arch: process.arch, env, home: dir };
  return ensureEnvironment({ requirement, key: 'custom-0' }, options);
}

const envsOf = (dir: string): string => `${cacheDir(process.platform, { XDG_CACHE_HOME: dir }, dir)}/envs`;

test('the first run sets up the environment that later runs use, and removes what a run that died left', async () => {
  if (process.platform === 'win32') {
    return;
  }
  const dir = scratch();
  const exited = spawnSync(process.execPath, ['-e', 'process.stdout.write(String(process.pid))'], { encoding: 'utf8' });
  mkdirSync(`${envsOf(dir)}/custom-0-${exited.stdout}-dead`, { recursive: true });
  // another first run, which is still setting up its own
  const other = `custom-0-${process.pid}-other`;
  mkdirSync(`${envsOf(dir)}/${other}`);

  const env = await setUp(dir, 'touch "$bin/pxt"');
  assert.deepEqual(readdirSync(envsOf(dir)).sort(), [other, env.slice(envsOf(dir).length + 1)].sort());
  assert.equal(await setUp(dir, 'exit 1'), env);
});

test('first runs at the same time all use the environment that is finished first', async () => {
  if (process.platform === 'win32') {
    return;
  }
  const dir = scratch();
  // another run finishes its environment during this one's pip install
  const first = `${envsOf(dir)}/custom-0-1-first`;
  const marker = JSON.stringify({ requirement: 'pixeltable' });
  const env = await setUp(
    dir,
    `mkdir -p "${first}/bin" && touch "${first}/bin/pxt" "$bin/pxt" && echo '${marker}' > "${first}/pixeltable-ts-sdk.json"`,
  );
  assert.equal(env, first);
  assert.deepEqual(readdirSync(envsOf(dir)), ['custom-0-1-first']);
});

test("a failed setup step's error leaves out its arguments, which can hold credentials", async () => {
  if (process.platform === 'win32') {
    return;
  }
  await assert.rejects(
    setUp(scratch(), 'exit 1', 'pixeltable @ https://user:secret@example.com/pixeltable.whl'),
    // the whole message, which has no room for the requirement's password
    /^Error: Setting up the environment failed at pip install \(exit code 1\); its output is above\.$/,
  );
});

test('an environment counts as installed only with its pxt, and a marker for the same requirement', () => {
  const env = scratch();
  assert.equal(isInstalled(env, 'pixeltable==0.7.27', 'linux'), false);
  writeFileSync(`${env}/pixeltable-ts-sdk.json`, JSON.stringify({ requirement: 'pixeltable==0.7.27' }));
  assert.equal(isInstalled(env, 'pixeltable==0.7.27', 'linux'), false);
  mkdirSync(`${env}/bin`);
  writeFileSync(`${env}/bin/pxt`, '');
  assert.equal(isInstalled(env, 'pixeltable==0.7.27', 'linux'), true);
  assert.equal(isInstalled(env, 'pixeltable==0.7.28', 'linux'), false);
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

test("the environment's ffmpeg is the one Pixeltable's CI tests with", () => {
  const workflow = readFileSync(new URL('../../../.github/workflows/pytest.yml', import.meta.url).pathname, 'utf8');
  assert.equal(`ffmpeg==${/'ffmpeg==([^']+)'/.exec(workflow)?.[1]}`, FFMPEG_SPEC);
});
