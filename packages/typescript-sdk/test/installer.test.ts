// The installer behind `npx pxt`, without the network: a local server stands in for the micromamba releases, and a
// script stands in for the environment's pxt.

import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  statSync,
  utimesSync,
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
  withLock,
} from '../src/installer.ts';

const scratch = (): string => mkdtempSync(`${tmpdir()}/pxt-installer-`);

test('a release pins the Pixeltable of its own version, and PIXELTABLE_REQUIREMENT replaces it', () => {
  assert.deepEqual(pixeltableRequirement('0.7.27', {}), { requirement: 'pixeltable[serve]==0.7.27', key: '0.7.27' });
  const custom = pixeltableRequirement('0.7.27', { PIXELTABLE_REQUIREMENT: '-e /src/pixeltable' });
  assert.equal(custom.requirement, '-e /src/pixeltable');
  assert.ok(/^custom-[0-9a-f]{16}$/.test(custom.key));
  assert.deepEqual(pixeltableRequirement('0.0.0-prototype', { PIXELTABLE_REQUIREMENT: '-e /src/pixeltable' }), custom);
  assert.throws(() => pixeltableRequirement('0.0.0-prototype', {}), /0\.0\.0-prototype is not a release.*Set PIXELTABLE_REQUIREMENT/);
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

test('a second first run waits for the lock, and a lock left by a run that died is taken over', async () => {
  const dir = scratch();
  const events: string[] = [];
  const first = withLock(`${dir}/env.lock`, async () => {
    events.push('first starts');
    await new Promise<void>((resolve) => setTimeout(resolve, 300));
    events.push('first ends');
  });
  const second = withLock(`${dir}/env.lock`, async () => {
    events.push('second runs');
  });
  await Promise.all([first, second]);
  assert.deepEqual(events, ['first starts', 'first ends', 'second runs']);
  assert.equal(existsSync(`${dir}/env.lock`), false);

  mkdirSync(`${dir}/stale.lock`);
  const old = new Date(Date.now() - 60_000);
  utimesSync(`${dir}/stale.lock`, old, old);
  assert.equal(await withLock(`${dir}/stale.lock`, async () => 'taken over', 1_000), 'taken over');

  // a lock whose process has exited, as a Ctrl-C during the first run leaves it, is taken over at once
  const exited = spawnSync(process.execPath, ['-e', 'process.stdout.write(String(process.pid))'], { encoding: 'utf8' });
  mkdirSync(`${dir}/interrupted.lock`);
  writeFileSync(`${dir}/interrupted.lock/pid`, exited.stdout);
  assert.equal(await withLock(`${dir}/interrupted.lock`, async () => 'taken over'), 'taken over');
});

test('a run whose lock was taken over as stale leaves its successor holding it', async () => {
  const lock = `${scratch()}/env.lock`;
  const first = withLock(lock, () => new Promise<void>((resolve) => setTimeout(resolve, 300)), 100);
  await new Promise<void>((resolve) => setTimeout(resolve, 150));
  const second = withLock(
    lock,
    async () => {
      // past the end of the first, whose release must not remove this lock
      await new Promise<void>((resolve) => setTimeout(resolve, 300));
      return existsSync(lock);
    },
    100,
  );
  await first;
  assert.equal(await second, true);
  assert.equal(existsSync(lock), false);
});

test('first runs that find the same lock left by a run that died take it over one at a time', async () => {
  const dir = scratch();
  const exited = spawnSync(process.execPath, ['-e', 'process.stdout.write(String(process.pid))'], { encoding: 'utf8' });
  mkdirSync(`${dir}/env.lock`);
  writeFileSync(`${dir}/env.lock/pid`, exited.stdout);
  const installer = new URL('../src/installer.ts', import.meta.url).pathname;
  writeFileSync(
    `${dir}/run.mjs`,
    `import { appendFileSync, existsSync } from 'node:fs';
import { withLock } from ${JSON.stringify(installer)};
const [lock, log, go] = process.argv.slice(2);
while (!existsSync(go)) await new Promise((resolve) => setTimeout(resolve, 2));
await withLock(lock, async () => {
  appendFileSync(log, 'in ' + process.pid + '\\n');
  await new Promise((resolve) => setTimeout(resolve, 50));
  appendFileSync(log, 'out ' + process.pid + '\\n');
});
`,
  );
  const runs = Array.from({ length: 4 }, () =>
    spawn(process.execPath, [`${dir}/run.mjs`, `${dir}/env.lock`, `${dir}/log`, `${dir}/go`], { stdio: 'ignore' }),
  );
  const exits = runs.map((run) => new Promise<number | null>((resolve) => run.on('exit', resolve)));
  // all at once, once every run has started
  await new Promise<void>((resolve) => setTimeout(resolve, 500));
  writeFileSync(`${dir}/go`, '');
  assert.deepEqual(await Promise.all(exits), [0, 0, 0, 0]);
  const lines = readFileSync(`${dir}/log`, 'utf8').trim().split('\n');
  assert.equal(lines.length, 8);
  for (let i = 0; i < lines.length; i += 2) {
    assert.equal(lines[i + 1], lines[i]!.replace('in', 'out'), lines.join(', '));
  }
});

test("a failed setup step's error leaves out its arguments, which can hold credentials", async () => {
  if (process.platform === 'win32') {
    return;
  }
  const dir = scratch();
  // a micromamba whose environment's python fails, as pip does when it cannot install the requirement
  mkdirSync(`${dir}/bin`);
  writeFileSync(
    `${dir}/bin/micromamba`,
    [
      '#!/bin/sh',
      'while [ $# -gt 0 ]; do if [ "$1" = --prefix ]; then prefix=$2; fi; shift; done',
      'mkdir -p "$prefix/bin" && printf \'#!/bin/sh\\nexit 1\\n\' > "$prefix/bin/python" && chmod 755 "$prefix/bin/python"',
      '',
    ].join('\n'),
  );
  chmodSync(`${dir}/bin/micromamba`, 0o755);
  const requirement = 'pixeltable @ https://user:secret@example.com/pixeltable.whl';
  await assert.rejects(
    ensureEnvironment(
      { requirement, key: 'custom-0' },
      { platform: process.platform, arch: process.arch, env: { PATH: `${dir}/bin:/usr/bin:/bin`, XDG_CACHE_HOME: dir }, home: dir },
    ),
    // the whole message, which has no room for the requirement's password
    /^Error: Setting up the environment failed at pip install \(exit code 1\); its output is above\.$/,
  );
});

test('an environment counts as installed only with a marker for the same requirement', () => {
  const env = scratch();
  assert.equal(isInstalled(env, 'pixeltable==0.7.27'), false);
  writeFileSync(`${env}/pixeltable-ts-sdk.json`, JSON.stringify({ requirement: 'pixeltable==0.7.27' }));
  assert.equal(isInstalled(env, 'pixeltable==0.7.27'), true);
  assert.equal(isInstalled(env, 'pixeltable==0.7.28'), false);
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
