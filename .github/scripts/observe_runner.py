"""Capture sanitized Ubuntu runner health and persist it while pytest is still running."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

CGROUP = Path('/sys/fs/cgroup')
CGROUP_FILES = (
    'memory.current',
    'memory.peak',
    'memory.high',
    'memory.max',
    'memory.swap.current',
    'memory.events',
    'memory.events.local',
    'cpu.stat',
    'cpu.max',
    'pids.current',
    'pids.max',
    'pids.events',
)
VM_KEYS = ('oom_kill', 'pswpin', 'pswpout', 'pgmajfault', 'pgscan', 'pgsteal')
SUPERVISOR = ('Runner.Listener', 'Runner.Worker')


def read(path: Path | str) -> str | None:
    try:
        return Path(path).read_text(encoding='utf8', errors='replace').strip()
    except OSError:
        return None


def capture(*args: str, timeout: float = 3) -> tuple[int, str]:
    try:
        run = subprocess.run(
            args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=timeout, check=False
        )
        return run.returncode, run.stdout
    except (OSError, subprocess.TimeoutExpired):
        return -1, ''


def cgroup_levels() -> list[Path]:
    for line in (read('/proc/self/cgroup') or '').splitlines():
        if line.startswith('0::'):
            own = CGROUP / line[3:].lstrip('/')
            return [path for path in reversed(own.parents) if path.is_relative_to(CGROUP)] + [own]
    return [CGROUP]


def process_sample() -> dict[str, object]:
    _, result = capture('ps', '-eo', 'pid=,ppid=,state=,rss=,pcpu=,nlwp=,time=,comm=', '--sort=-rss')
    rows: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for line in result.splitlines():
        fields = line.split(maxsplit=7)
        if len(fields) != 8:
            continue
        pid, ppid, state, rss, cpu, threads, cpu_time, command = fields
        role = command if command in (*SUPERVISOR, 'pytest', 'postgres', 'ffmpeg') else 'other'
        if command.startswith(('python', 'pytest')):
            args = read(f'/proc/{pid}/cmdline') or ''
            if 'from pixeltable.serving.udf_server import UdfServer' in args:
                role = 'udf-server'
            elif 'exec(eval(sys.stdin.readline()))' in args:
                role = 'xdist-worker'
        counts[role] += 1
        if len(rows) < 18 or role != 'other':
            rows.append(
                {
                    'pid': pid,
                    'ppid': ppid,
                    'state': state,
                    'rss_kib': rss,
                    'cpu_pct_since_start': cpu,
                    'threads': threads,
                    'cpu_time': cpu_time,
                    'role': role,
                    'comm': command,
                }
            )
    return {'counts': counts, 'processes': rows}


def network_sample() -> dict[str, object]:
    urls = {'github-api': 'https://api.github.com/'}
    for label, variable in [('actions-runtime', 'ACTIONS_RUNTIME_URL'), ('actions-results', 'ACTIONS_RESULTS_URL')]:
        host = urlsplit(os.environ.get(variable, '')).hostname
        if host:
            urls[label] = f'https://{host}/'
    results: dict[str, object] = {}
    for label, url in urls.items():
        code, times = capture(
            'curl',
            '-q',
            '--silent',
            '--head',
            '--output',
            '/dev/null',
            '--connect-timeout',
            '1.5',
            '--max-time',
            '2',
            '--write-out',
            '%{http_code} %{time_namelookup} %{time_connect} %{time_appconnect} %{time_total}',
            url,
        )
        results[label] = {'curl_exit': code, 'http_dns_tcp_tls_total': times.strip()}
    return results


def kernel_sample() -> dict[str, object]:
    code, output = capture('sudo', '-n', 'dmesg', '--color=never')
    events = re.findall(
        r'^\[\s*([\d.]+)\].*?('
        r'oom-kill:|invoked oom-killer|Out of memory:|Killed process \d+|'
        r'blocked for more than \d+ seconds|NETDEV WATCHDOG|Link is Down|I/O error)',
        output,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    return {'dmesg_exit': code, 'events': events[-20:]}


def test_sample(log: Path, offset: int, active: dict[str, dict[str, object]], recent: deque[dict[str, object]]) -> int:
    if not log.is_file():
        return offset
    with log.open('rb') as source:
        source.seek(offset)
        for line in source:
            if not line.endswith(b'\n'):
                break
            offset += len(line)
            event = json.loads(line)
            worker = event['worker']
            if event['phase'] == 'start':
                active[worker] = event
            elif worker in active:
                del active[worker]
            recent.append(event)
    return offset


def sample(levels: list[Path], directory: Path, network: bool) -> dict[str, object]:
    stat = os.statvfs(directory)
    return {
        'time': datetime.now(timezone.utc).isoformat(),
        'monotonic_s': time.monotonic(),
        'available_disk_bytes': stat.f_bavail * stat.f_frsize,
        'available_inodes': stat.f_favail,
        'proc_meminfo': read('/proc/meminfo'),
        'proc_vmstat': [s for s in (read('/proc/vmstat') or '').splitlines() if s.startswith(VM_KEYS)],
        'proc_stat': [s for s in (read('/proc/stat') or '').splitlines() if s.startswith(('cpu ', 'procs_'))],
        'loadavg': read('/proc/loadavg'),
        'pressure': {resource: read(f'/proc/pressure/{resource}') for resource in ('cpu', 'memory', 'io')},
        'net_dev': read('/proc/net/dev'),
        'net_tcp': [s for s in (read('/proc/net/snmp') or '').splitlines() if s.startswith('Tcp:')],
        'cgroup': [{name: read(path / name) for name in CGROUP_FILES} for path in levels],
        **process_sample(),
        **({'reachability': network_sample(), 'kernel': kernel_sample()} if network else {}),
    }


def upload(log: Path, name: str, number: int, node: str, action: str) -> subprocess.Popen[bytes]:
    # The action reads a stable copy while subsequent samples continue to append to the live log.
    snapshot = log.with_name('runner-snapshot.jsonl')
    shutil.copyfile(log, snapshot)
    env = {
        **os.environ,
        'INPUT_NAME': f'{name}-{number:03}',
        'INPUT_PATH': str(snapshot),
        'INPUT_RETENTION-DAYS': '7',
        'INPUT_COMPRESSION-LEVEL': '6',
        'INPUT_IF-NO-FILES-FOUND': 'error',
        'INPUT_OVERWRITE': 'false',
        'INPUT_INCLUDE-HIDDEN-FILES': 'false',
        'GITHUB_OUTPUT': str(log.with_name('upload-output')),
    }
    return subprocess.Popen([node, action], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def record(log: Path, data: dict[str, object]) -> None:
    with log.open('a', encoding='utf8') as output:
        print(json.dumps(data, separators=(',', ':')), file=output)


def main(directory: Path, name: str, node: str, action: str) -> None:
    log = directory / 'runner.jsonl'
    stop = directory / 'stop'
    offset = 0
    active: dict[str, dict[str, object]] = {}
    recent: deque[dict[str, object]] = deque(maxlen=40)
    event_log = directory / 'pytest-events.jsonl'
    levels = cgroup_levels()
    started = time.monotonic()
    next_network = started
    next_upload = started
    upload_id = 0
    upload_process = None
    record(
        log,
        {
            'image': os.environ.get('PXT_RUNNER_IMAGE'),
            'image_os': os.environ.get('PXT_RUNNER_IMAGE_OS'),
            'cpus': os.cpu_count(),
            'kernel': os.uname().release,
            'tracking_pid': os.getpid(),
        },
    )
    while time.monotonic() - started < 6000 and not stop.exists():
        now = time.monotonic()
        offset = test_sample(event_log, offset, active, recent)
        record(
            log,
            {
                **sample(levels, directory, network=now >= next_network),
                'pytest': {'active': active, 'recent_events': list(recent)},
            },
        )
        if now >= next_network:
            next_network = now + 30
        if upload_process is not None:
            status = upload_process.poll()
            if status is None and now >= next_upload:
                upload_process.kill()
                status = upload_process.wait()
            if status is not None:
                record(log, {'upload': upload_id, 'exit_code': status})
                upload_process = None
        if now >= next_upload:
            upload_id += 1
            upload_process = upload(log, name, upload_id, node, action)
            next_upload = now + 60
        time.sleep(max(0, 10 - (time.monotonic() - now)))
    if upload_process is not None:
        try:
            upload_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            upload_process.kill()
            upload_process.wait()
    offset = test_sample(event_log, offset, active, recent)
    record(
        log,
        {
            **sample(levels, directory, network=False),
            'pytest': {'active': active, 'recent_events': list(recent)},
            'final': True,
        },
    )
    (directory / 'done').touch()


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
