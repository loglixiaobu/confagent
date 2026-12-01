#!/usr/bin/env python3
"""Monitor GPUs 0/1 and pause only verified project vLLM EngineCore workers.

Start this before the project servers. The collector must require a fresh
``thermal_health.json`` with ``can_submit: true`` before every model request,
and stop submitting before terminating this monitor. Shutdown resumes workers
that this monitor paused. SIGSTOP is a software backstop, not a hardware limit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GPUS = (0, 1)
PID_PATTERN = re.compile(r"confagent_gpu([01])_port(1800\d+)\.pid\Z")


@dataclass(frozen=True)
class Worker:
    gpu: int
    pid: int
    start_ticks: int
    server_pid: int
    server_start_ticks: int


def process_info(pid: int, proc_root: Path = Path('/proc')) -> dict[str, Any]:
    directory = proc_root / str(pid)
    stat = directory.joinpath('stat').read_text()
    fields = stat[stat.rfind(')') + 2:].split()
    return {
        'uid': directory.stat().st_uid,
        'ppid': int(fields[1]),
        'start_ticks': int(fields[19]),
        'name': directory.joinpath('comm').read_text().strip(),
    }


def validate_server(pid: int, gpu: int, port: int, root: Path = ROOT,
                    proc_root: Path = Path('/proc')) -> dict[str, Any] | None:
    """PID files alone never authorize a signal: check command, owner and GPU."""
    try:
        info = process_info(pid, proc_root)
        directory = proc_root / str(pid)
        argv = [x.decode(errors='replace') for x in directory.joinpath('cmdline').read_bytes().split(b'\0') if x]
        environ = directory.joinpath('environ').read_bytes().split(b'\0')
        models = str(root / 'models') + '/'
        has_model = any(value.startswith(models) for value in argv)
        has_vllm = any('vllm' in Path(value).name.lower() for value in argv)
        has_port = any((value == '--port' and i + 1 < len(argv) and argv[i + 1] == str(port))
                       or value == f'--port={port}' for i, value in enumerate(argv))
        if (info['uid'] != os.getuid() or not has_model or not has_vllm or not has_port
                or f'CUDA_VISIBLE_DEVICES={gpu}'.encode() not in environ):
            return None
        return info
    except (OSError, ValueError, IndexError):
        return None


def discover_workers(root: Path = ROOT, proc_root: Path = Path('/proc')) -> dict[int, Worker]:
    """Discover workers repeatedly, including workers created after guard startup."""
    found: dict[int, Worker] = {}
    for file in sorted((root / 'logs').glob('confagent_gpu[01]_port1800*.pid')):
        match = PID_PATTERN.fullmatch(file.name)
        if match is None:
            continue
        gpu, port = map(int, match.groups())
        try:
            server = int(file.read_text().strip())
        except (OSError, ValueError):
            continue
        server_info = validate_server(server, gpu, port, root, proc_root)
        if server_info is None:
            continue
        pending = [server]
        visited: set[int] = set()
        while pending and len(visited) < 256:
            parent = pending.pop()
            if parent in visited:
                continue
            visited.add(parent)
            try:
                children = (proc_root / str(parent) / f'task/{parent}/children').read_text().split()
            except OSError:
                continue
            for text in children:
                try:
                    child = int(text)
                    info = process_info(child, proc_root)
                    if info['uid'] != os.getuid() or info['ppid'] != parent:
                        continue
                    pending.append(child)
                    if info['name'].startswith('VLLM::EngineCor'):
                        found[child] = Worker(gpu, child, info['start_ticks'], server,
                                              server_info['start_ticks'])
                except (OSError, ValueError, IndexError):
                    continue
    return found


def same_worker(worker: Worker, proc_root: Path = Path('/proc')) -> bool:
    try:
        info = process_info(worker.pid, proc_root)
        return (info['uid'] == os.getuid() and info['start_ticks'] == worker.start_ticks
                and info['name'].startswith('VLLM::EngineCor'))
    except (OSError, ValueError, IndexError):
        return False


def signal_worker(worker: Worker, signum: int) -> bool:
    """Use pidfd when available, so process exit/reuse cannot redirect a signal."""
    if not same_worker(worker):
        return False
    fd = None
    try:
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            fd = os.pidfd_open(worker.pid)
            if not same_worker(worker):
                return False
            signal.pidfd_send_signal(fd, signum)
        else:
            if not same_worker(worker):
                return False
            os.kill(worker.pid, signum)
        return True
    except ProcessLookupError:
        return False
    finally:
        if fd is not None:
            os.close(fd)


def read_temperatures() -> dict[int, int]:
    raw = subprocess.run(
        ['nvidia-smi', '-i', '0,1', '--query-gpu=index,temperature.gpu',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=3, check=True,
    )
    temperatures: dict[int, int] = {}
    for line in raw.stdout.splitlines():
        values = line.split(',')
        if len(values) != 2:
            raise ValueError('Malformed GPU temperature sample')
        gpu, temperature = map(int, values)
        if gpu not in GPUS or gpu in temperatures or not 0 <= temperature <= 120:
            raise ValueError('Invalid or duplicate GPU temperature sample')
        temperatures[gpu] = temperature
    if set(temperatures) != set(GPUS):
        raise ValueError('Both authorized GPU temperature sensors are required')
    return temperatures


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n')
    os.replace(temporary, path)


class ThermalGuard:
    def __init__(self, out_dir: Path, pause_at: float = 62, resume_at: float = 54):
        self.out_dir = out_dir
        self.pause_at = pause_at
        self.resume_at = resume_at
        self.paused: dict[int, Worker] = {}
        self.temperatures: dict[int, int] = {}
        self.workers: dict[int, Worker] = {}
        self.error: str | None = None

    def append(self, filename: str, value: dict[str, Any]) -> None:
        with (self.out_dir / filename).open('a') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n')

    def event(self, kind: str, **values: Any) -> None:
        value = {'time': time.time(), 'event': kind, **values}
        self.append('thermal_events.jsonl', value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def health(self, status: str | None = None) -> dict[str, Any]:
        by_gpu = {str(gpu): sorted(w.pid for w in self.workers.values() if w.gpu == gpu)
                  for gpu in GPUS}
        ready = all(by_gpu[str(gpu)] for gpu in GPUS)
        sensor_ready = set(self.temperatures) == set(GPUS)
        hot = sensor_ready and any(t >= self.pause_at for t in self.temperatures.values())
        if status is None:
            status = ('error' if self.error else ('paused' if self.paused or hot
                      else ('healthy' if ready and sensor_ready else 'starting')))
        value = {
            'schema_version': 1, 'updated_at': time.time(), 'monitor_pid': os.getpid(),
            'status': status, 'can_submit': status == 'healthy',
            'authorized_gpus': list(GPUS),
            'temperatures': {str(k): v for k, v in self.temperatures.items()},
            'workers': by_gpu, 'paused_workers': sorted(self.paused),
            'error': self.error, 'pause_at': self.pause_at, 'resume_at': self.resume_at,
        }
        atomic_json(self.out_dir / 'thermal_health.json', value)
        return value

    def pause(self, worker: Worker, reason: str) -> None:
        if worker.pid not in self.paused and signal_worker(worker, signal.SIGSTOP):
            self.paused[worker.pid] = worker
            self.event('pause_worker', gpu=worker.gpu, worker_pid=worker.pid,
                       temperature=self.temperatures.get(worker.gpu), reason=reason)

    def sample(self) -> dict[str, Any]:
        self.workers = discover_workers()
        self.paused = {pid: w for pid, w in self.paused.items() if same_worker(w)}
        try:
            self.temperatures = read_temperatures()
            if self.error:
                self.event('sensor_recovered', previous_error=self.error)
            self.error = None
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.temperatures = {}
            message = f'{type(exc).__name__}: {exc}'
            for worker in self.workers.values():
                self.pause(worker, 'sensor_unavailable')
            if message != self.error:
                self.event('sensor_error', error=message)
            self.error = message
        if not self.error:
            for worker in self.workers.values():
                if self.temperatures[worker.gpu] >= self.pause_at:
                    self.pause(worker, 'temperature_threshold')
            for pid, worker in list(self.paused.items()):
                if self.temperatures[worker.gpu] <= self.resume_at:
                    if signal_worker(worker, signal.SIGCONT):
                        self.event('resume_worker', gpu=worker.gpu, worker_pid=pid,
                                   temperature=self.temperatures[worker.gpu], reason='cooled')
                    self.paused.pop(pid)
        value = self.health()
        self.append('thermal_samples.jsonl', value)
        return value

    def close(self) -> None:
        # A collector observing this state must stop requests before workers resume.
        try:
            self.health('stopping')
        except OSError as exc:
            print(f'Cannot write stopping health: {exc}', file=sys.stderr, flush=True)
        for pid, worker in list(self.paused.items()):
            try:
                if signal_worker(worker, signal.SIGCONT):
                    self.event('resume_worker', gpu=worker.gpu, worker_pid=pid,
                               temperature=self.temperatures.get(worker.gpu), reason='guard_shutdown')
            except OSError as exc:
                print(f'Worker {pid} shutdown recovery: {exc}', file=sys.stderr, flush=True)
            finally:
                self.paused.pop(pid)
        try:
            self.health('stopped')
            self.event('guard_stopped')
        except OSError as exc:
            print(f'Cannot write stopped health: {exc}', file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/new_signals_v1')
    parser.add_argument('--pause-at', type=float, default=62)
    parser.add_argument('--resume-at', type=float, default=54)
    parser.add_argument('--poll', type=float, default=1)
    parser.add_argument('--inspect', action='store_true', help='Print verified workers without monitoring/signalling')
    args = parser.parse_args()
    if not (math.isfinite(args.pause_at) and math.isfinite(args.resume_at)
            and 0 <= args.resume_at < args.pause_at <= 62):
        parser.error('Require 0 <= resume-at < pause-at <= 62 (user GPU limit: 65 C)')
    if not math.isfinite(args.poll) or not 0 < args.poll <= 1:
        parser.error('poll must be in (0, 1] seconds')
    if args.inspect:
        print(json.dumps([w.__dict__ for w in discover_workers().values()], sort_keys=True))
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stop = False

    def request_stop(signum: int, frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    # One project-wide owner prevents two output runs from fighting over signals.
    (ROOT / 'logs').mkdir(exist_ok=True)
    lock_path = ROOT / 'logs/.signal_thermal_guard.lock'
    pid_path = args.out_dir / 'signal_thermal_guard.pid'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A thermal guard already owns this output directory')
        pid_path.write_text(str(os.getpid()) + '\n')
        guard = ThermalGuard(args.out_dir, args.pause_at, args.resume_at)
        guard.health('starting')
        guard.event('guard_started', monitor_pid=os.getpid(), pause_at=args.pause_at,
                    resume_at=args.resume_at, poll=args.poll)
        try:
            while not stop:
                started = time.monotonic()
                guard.sample()
                remaining = args.poll - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
        except BaseException as exc:
            guard.error = f'{type(exc).__name__}: {exc}'
            for worker in guard.workers.values():
                guard.pause(worker, 'guard_failure')
            guard.health('error')
            guard.event('guard_error', error=guard.error)
            raise
        finally:
            guard.close()
            if pid_path.exists() and pid_path.read_text().strip() == str(os.getpid()):
                pid_path.unlink()


if __name__ == '__main__':
    main()
