const { spawn } = require('node:child_process');
const { accessSync, closeSync, mkdirSync, openSync } = require('node:fs');
const { join, resolve } = require('node:path');

const { RUNNER_TEMP, GITHUB_RUN_ATTEMPT, INPUT_LABEL } = process.env;
const directory = join(RUNNER_TEMP, 'pxt-runner-observation');
// The workflow's upload step makes the official action bundle available before the job starts.
const uploadAction = resolve(RUNNER_TEMP, '../_actions/actions/upload-artifact/v4/dist/upload/index.js');
accessSync(uploadAction);
if (!process.env.ACTIONS_RUNTIME_TOKEN || !process.env.ACTIONS_RESULTS_URL) {
  throw new Error('The Actions artifact service is unavailable');
}
mkdirSync(directory, { recursive: true, mode: 0o700 });
const log = openSync(join(directory, 'observer.log'), 'a', 0o600);
const env = {};
for (const name of [
  'PATH', 'HOME', 'GITHUB_WORKSPACE', 'GITHUB_RUN_ID', 'GITHUB_RUN_ATTEMPT',
  'RUNNER_TEMP', 'RUNNER_TRACKING_ID',
  'ACTIONS_RUNTIME_URL', 'ACTIONS_RUNTIME_TOKEN', 'ACTIONS_RESULTS_URL',
]) {
  if (process.env[name] !== undefined) env[name] = process.env[name];
}
env.PXT_RUNNER_IMAGE = process.env.ImageVersion || '';
env.PXT_RUNNER_IMAGE_OS = process.env.ImageOS || '';
const observer = spawn('/usr/bin/python3', [
  join(__dirname, '../../scripts/observe_runner.py'),
  directory,
  'runner-observation-' + INPUT_LABEL + '-a' + GITHUB_RUN_ATTEMPT,
  process.execPath,
  uploadAction,
], { detached: true, stdio: ['ignore', log, log], env });
closeSync(log);
observer.on('spawn', () => {
  console.log('Runner observer started as PID ' + observer.pid);
  observer.unref();
});
observer.on('error', () => {
  console.error('Runner observer could not start');
  process.exitCode = 1;
});
