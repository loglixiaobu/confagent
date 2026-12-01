#!/usr/bin/env python3
"""Own and supervise the confidence experiment's physical GPUs 2 and 3.

``start`` launches a background supervisor; ``monitor`` runs it in the foreground.
Only processes launched by this run, verified by owner/start time/command/run ID
and CUDA device, may be signalled. Clients must require a fresh gpu_health.json
with can_submit=true before every request, and stop requests before ``stop``.
SIGSTOP at 62 C is a software backstop; it cannot guarantee a hardware ceiling.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
GPUS = (2, 3)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n')
    os.replace(temporary, path)


def proc_info(pid: int, proc_root: Path = Path('/proc')) -> dict[str, Any]:
    directory = proc_root / str(pid)
    stat = directory.joinpath('stat').read_text()
    rest = stat[stat.rfind(')') + 2:].split()
    return {'pid': pid, 'uid': directory.stat().st_uid, 'ppid': int(rest[1]),
            'start_ticks': int(rest[19]), 'state': rest[0],
            'name': directory.joinpath('comm').read_text().strip(),
            'command': [x.decode(errors='replace') for x in directory.joinpath('cmdline').read_bytes().split(b'\0') if x],
            'environment': directory.joinpath('environ').read_bytes().split(b'\0')}


@dataclass(frozen=True)
class OwnedProcess:
    pid: int
    start_ticks: int
    uid: int
    command: list[str]
    kind: str
    gpu: int | None = None
    port: int | None = None


def identity(pid: int, kind: str, gpu: int | None = None, port: int | None = None,
             proc_root: Path = Path('/proc')) -> OwnedProcess:
    info = proc_info(pid, proc_root)
    return OwnedProcess(pid, info['start_ticks'], info['uid'], info['command'], kind, gpu, port)


def matches(process: OwnedProcess, run_id: str, proc_root: Path = Path('/proc')) -> bool:
    try:
        current = proc_info(process.pid, proc_root)
        if (current['uid'] != os.getuid() or current['uid'] != process.uid
                or current['start_ticks'] != process.start_ticks or current['state'] == 'Z'
                or current['command'] != process.command):
            return False
        if process.kind == 'monitor':
            return (any(Path(value).name == Path(__file__).name for value in current['command'])
                    and 'monitor' in current['command'])
        return (process.gpu in GPUS
                and f'CUDA_VISIBLE_DEVICES={process.gpu}'.encode() in current['environment']
                and f'CONFAGENT_GPU_RUN_ID={run_id}'.encode() in current['environment'])
    except (OSError, ValueError, IndexError):
        return False


def send_owned(process: OwnedProcess, run_id: str, signum: int) -> bool:
    if not matches(process, run_id):
        return False
    fd = None
    try:
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            fd = os.pidfd_open(process.pid)
            if not matches(process, run_id):
                return False
            signal.pidfd_send_signal(fd, signum)
        else:
            if not matches(process, run_id):
                return False
            os.kill(process.pid, signum)
        return True
    except ProcessLookupError:
        return False
    finally:
        if fd is not None:
            os.close(fd)


def descendants(server: OwnedProcess, run_id: str,
                proc_root: Path = Path('/proc')) -> dict[int, OwnedProcess]:
    if server.kind != 'server' or not matches(server, run_id, proc_root):
        return {}
    found: dict[int, OwnedProcess] = {}
    pending = [server.pid]
    seen: set[int] = set()
    while pending and len(seen) < 256:
        parent = pending.pop()
        if parent in seen:
            continue
        seen.add(parent)
        try:
            children = (proc_root / str(parent) / f'task/{parent}/children').read_text().split()
        except OSError:
            continue
        for child in children:
            try:
                child_pid = int(child)
                info = proc_info(child_pid, proc_root)
                kind = 'worker' if info['name'].startswith('VLLM::EngineCor') else 'child'
                process = identity(child_pid, kind, server.gpu, server.port, proc_root)
                if info['ppid'] == parent and matches(process, run_id, proc_root):
                    found[child_pid] = process
                    pending.append(child_pid)
            except (OSError, ValueError, IndexError):
                continue
    return found


def gpu_sample() -> dict[int, dict[str, Any]]:
    raw = subprocess.run(['nvidia-smi', '-i', '2,3',
                          '--query-gpu=index,uuid,temperature.gpu,memory.used,utilization.gpu',
                          '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True, timeout=2)
    found: dict[int, dict[str, Any]] = {}
    for line in raw.stdout.splitlines():
        values = [x.strip() for x in line.split(',')]
        if len(values) != 5:
            raise ValueError('Malformed GPU sensor sample')
        gpu, device_uuid, temperature, memory, utilization = values
        index, temperature, memory, utilization = int(gpu), int(temperature), int(memory), int(utilization)
        if (index not in GPUS or index in found or not device_uuid.startswith('GPU-')
                or not 0 <= temperature <= 120 or memory < 0 or not 0 <= utilization <= 100):
            raise ValueError('Invalid GPU sensor sample')
        found[index] = {'uuid': device_uuid, 'temperature': temperature,
                        'memory_used_mib': memory, 'utilization': utilization}
    if set(found) != set(GPUS):
        raise ValueError('Both physical GPU 2/3 sensors must be available')
    return found


def assert_idle(samples: dict[int, dict[str, Any]]) -> None:
    for gpu in GPUS:
        sample = samples[gpu]
        if sample['memory_used_mib'] > 128 or sample['utilization'] > 10:
            raise RuntimeError(f'GPU {gpu} is busy; refusing to share it')
        if sample['temperature'] > 54:
            raise RuntimeError(f'GPU {gpu} must cool to <=54 C before startup')
    raw = subprocess.run(['nvidia-smi', '-i', '2,3',
                          '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True, timeout=2)
    if raw.stdout.strip():
        raise RuntimeError('GPU 2/3 have existing compute processes; refusing to share them')


def verify_cuda_mapping(gpu: int, expected_uuid: str, run_id: str) -> None:
    if gpu not in GPUS:
        raise ValueError('Only physical GPUs 2 and 3 are authorized')
    program = ("import sys,torch; actual=str(torch.cuda.get_device_properties(0).uuid); "
               "expected=sys.argv[1]; "
               "assert actual.removeprefix('GPU-')==expected.removeprefix('GPU-'), "
               "f'CUDA/NVML UUID mismatch: {actual} != {expected}'")
    environment = service_environment(gpu, run_id)
    subprocess.run([sys.executable, '-c', program, expected_uuid], env=environment,
                   check=True, capture_output=True, text=True, timeout=60)


def service_environment(gpu: int, run_id: str) -> dict[str, str]:
    if gpu not in GPUS:
        raise ValueError('Only physical GPUs 2 and 3 are authorized')
    # vLLM names EngineCore using setproctitle. By default that overwrites
    # /proc/PID/environ, which would remove the strict ownership evidence.
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                CONFAGENT_GPU_RUN_ID=run_id, SPT_NOENV='1')


def service_command(model: Path, port: int) -> list[str]:
    return [sys.executable, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model),
            '--served-model-name', 'Qwen3-8B', '--host', '127.0.0.1', '--port', str(port),
            '--dtype', 'bfloat16', '--max-model-len', '8192', '--gpu-memory-utilization', '0.85',
            '--max-num-seqs', '2', '--enable-auto-tool-choice', '--tool-call-parser', 'hermes',
            '--generation-config', 'vllm']


def port_free(port: int) -> bool:
    with socket.socket() as connection:
        try:
            connection.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def service_ready(port: int) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f'http://127.0.0.1:{port}/v1/models', timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


class Supervisor:
    def __init__(self, out_dir: Path, run_id: str, ports: list[int], poll: float = 1):
        self.out_dir, self.run_id, self.ports, self.poll = out_dir, run_id, ports, poll
        self.servers: dict[int, OwnedProcess] = {}
        self.known: dict[int, OwnedProcess] = {}
        self.paused: dict[int, OwnedProcess] = {}
        self.samples: dict[int, dict[str, Any]] = {}
        self.ready: set[int] = set()
        self.sensor_error: str | None = None
        self.fatal: str | None = None
        self.closing = False
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.thread: threading.Thread | None = None
        self.monitor = identity(os.getpid(), 'monitor')

    def event(self, kind: str, **extra: Any) -> None:
        row = {'time': time.time(), 'event': kind, 'run_id': self.run_id, **extra}
        with self.lock, (self.out_dir / 'gpu_events.jsonl').open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')

    def manifest(self) -> None:
        with self.lock:
            atomic_json(self.out_dir / 'gpu_services.json',
                        {'schema_version': 1, 'run_id': self.run_id, 'authorized_gpus': list(GPUS),
                         'monitor': asdict(self.monitor), 'servers': [asdict(p) for p in self.servers.values()],
                         'known_processes': [asdict(p) for p in self.known.values()]})

    def health(self, forced_status: str | None = None) -> dict[str, Any]:
        with self.lock:
            workers = {str(gpu): sorted(p.pid for p in self.known.values()
                                       if p.gpu == gpu and p.kind == 'worker' and matches(p, self.run_id))
                       for gpu in GPUS}
            hot = any(s['temperature'] >= 62 for s in self.samples.values())
            ready = set(self.samples) == set(GPUS) and self.ready == set(GPUS) and all(workers.values())
            error = self.fatal or self.sensor_error
            status = forced_status or ('stopping' if self.closing else 'error' if error else
                                       'paused' if self.paused or hot else 'healthy' if ready else 'starting')
            row = {'schema_version': 1, 'updated_at': time.time(), 'monitor_pid': os.getpid(),
                   'run_id': self.run_id, 'status': status, 'can_submit': status == 'healthy',
                   'authorized_gpus': list(GPUS),
                   'temperatures': {str(gpu): s['temperature'] for gpu, s in self.samples.items()},
                   'workers': workers, 'paused_workers': sorted(self.paused), 'error': error,
                   'ports': {str(g): p for g, p in zip(GPUS, self.ports)},
                   'pause_at': 62, 'resume_at': 54,
                   'sensor_samples': {str(gpu): sample for gpu, sample in self.samples.items()}}
            atomic_json(self.out_dir / 'gpu_health.json', row)
            return row

    def pause(self, process: OwnedProcess, reason: str) -> None:
        if process.pid not in self.paused and send_owned(process, self.run_id, signal.SIGSTOP):
            self.paused[process.pid] = process
            self.event('pause_process', gpu=process.gpu, pid=process.pid,
                       process_kind=process.kind, reason=reason)

    def sample_once(self) -> dict[str, Any]:
        with self.lock:
            for server in self.servers.values():
                self.known.update(descendants(server, self.run_id))
            self.known = {pid: p for pid, p in self.known.items() if matches(p, self.run_id)}
            self.paused = {pid: p for pid, p in self.paused.items() if matches(p, self.run_id)}
            targets = {**self.servers, **self.known}
            # Servers are keyed by GPU; key the combined map by PID instead.
            targets = {p.pid: p for p in targets.values() if p.kind in ('server', 'worker')}
            try:
                samples = gpu_sample()
                if self.sensor_error:
                    self.event('sensor_recovered', previous_error=self.sensor_error)
                self.samples, self.sensor_error = samples, None
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.samples = {}
                message = f'{type(exc).__name__}: {exc}'
                for process in targets.values():
                    self.pause(process, 'sensor_unavailable')
                if message != self.sensor_error:
                    self.event('sensor_error', error=message)
                self.sensor_error = message
            if not self.sensor_error:
                for process in targets.values():
                    if self.samples[process.gpu]['temperature'] >= 62:
                        self.pause(process, 'temperature_threshold')
                for pid, process in list(self.paused.items()):
                    if self.samples[process.gpu]['temperature'] <= 54 and not self.closing:
                        if send_owned(process, self.run_id, signal.SIGCONT):
                            self.event('resume_process', gpu=process.gpu, pid=pid, reason='cooled')
                        self.paused.pop(pid)
                if any(sample['temperature'] >= 65 for sample in self.samples.values()):
                    self.fatal = 'Emergency thermal ceiling reached; shutting down owned services'
            row = self.health()
            with (self.out_dir / 'gpu_samples.jsonl').open('a') as stream:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
            self.manifest()
            return row

    def loop(self) -> None:
        while not self.done.is_set():
            started = time.monotonic()
            try:
                self.sample_once()
            except BaseException as exc:
                self.fatal = f'Monitor failure: {type(exc).__name__}: {exc}'
                for process in list(self.known.values()) + list(self.servers.values()):
                    if process.kind in ('server', 'worker'):
                        try:
                            self.pause(process, 'monitor_failure')
                        except OSError:
                            pass
                try:
                    self.health('error')
                finally:
                    return
            self.done.wait(max(0, self.poll - (time.monotonic() - started)))

    def start_monitor(self) -> None:
        self.manifest()
        self.health('starting')
        self.thread = threading.Thread(target=self.loop, name='confidence-thermal-monitor', daemon=True)
        self.thread.start()

    def launch(self, model: Path, startup_timeout: float, stop: threading.Event) -> None:
        deadline = time.monotonic() + startup_timeout
        initial = gpu_sample()
        assert_idle(initial)
        if not model.is_dir():
            raise FileNotFoundError(f'Model directory not found: {model}')
        for port in self.ports:
            if not port_free(port):
                raise RuntimeError(f'Port {port} is already occupied; refusing to touch its process')
        # The guard is already running while CUDA initializes and weights load.
        for gpu, port in zip(GPUS, self.ports):
            if stop.is_set() or self.fatal:
                raise RuntimeError(self.fatal or 'Startup interrupted')
            verify_cuda_mapping(gpu, initial[gpu]['uuid'], self.run_id)
            with self.lock:
                if self.sensor_error:
                    raise RuntimeError('GPU sensors unavailable during startup')
                environment = service_environment(gpu, self.run_id)
                command = service_command(model, port)
                log_path = self.out_dir / f'vllm_gpu{gpu}_port{port}.log'
                with log_path.open('ab') as log:
                    child = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
                server = identity(child.pid, 'server', gpu, port)
                if not matches(server, self.run_id):
                    raise RuntimeError(f'Cannot verify newly started GPU {gpu} service')
                self.servers[gpu] = server
                self.manifest()
                self.event('server_started', gpu=gpu, pid=child.pid, port=port)
        while not stop.is_set():
            if self.fatal:
                raise RuntimeError(self.fatal)
            for gpu, server in list(self.servers.items()):
                if not matches(server, self.run_id):
                    raise RuntimeError(f'Owned GPU {gpu} server exited during startup')
                if service_ready(server.port):
                    with self.lock:
                        self.ready.add(gpu)
            if self.ready == set(GPUS):
                self.event('services_ready')
                return
            if time.monotonic() >= deadline:
                raise TimeoutError('Model startup timed out; owned services will be stopped')
            stop.wait(1)

    def close(self) -> None:
        self.closing = True
        self.done.set()
        if self.thread:
            self.thread.join(timeout=5)
        try:
            self.health('stopping')
        except OSError:
            pass
        manifest = {'run_id': self.run_id, 'servers': [asdict(p) for p in self.servers.values()],
                    'known_processes': [asdict(p) for p in self.known.values()]}
        cleanup_services(manifest)
        self.paused.clear()
        try:
            self.health('stopped')
            self.event('supervisor_stopped')
        except OSError:
            pass


def cleanup_services(manifest: dict[str, Any], grace: float = 15) -> None:
    """No process groups or broad matching: every signal checks one recorded PID."""
    run_id = manifest['run_id']
    servers = [OwnedProcess(**item) for item in manifest.get('servers', [])]
    known = {p.pid: p for p in [OwnedProcess(**item) for item in manifest.get('known_processes', [])]}
    for server in servers:
        known.update(descendants(server, run_id))
        known[server.pid] = server
    eligible = {pid: p for pid, p in known.items() if p.kind in ('server', 'worker', 'child')
                and matches(p, run_id)}
    for process in eligible.values():
        send_owned(process, run_id, signal.SIGTERM)
    # Deliver pending SIGTERM to stopped processes without leaving them suspended.
    for process in eligible.values():
        send_owned(process, run_id, signal.SIGCONT)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(matches(p, run_id) for p in eligible.values()):
        time.sleep(.2)
    for process in eligible.values():
        if matches(process, run_id):
            send_owned(process, run_id, signal.SIGKILL)


def read_manifest(out_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((out_dir / 'gpu_services.json').read_text())
    except FileNotFoundError:
        return None


def run_monitor(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / 'logs').mkdir(exist_ok=True)
    with (ROOT / 'logs/.confidence_gpu_2_3.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another confidence GPU 2/3 supervisor is active')
        previous = read_manifest(args.out_dir)
        if previous and any(matches(OwnedProcess(**p), previous['run_id'])
                            for p in previous.get('servers', []) + previous.get('known_processes', [])):
            raise SystemExit('Previous owned services are still alive; run --action stop first')
        supervisor = Supervisor(args.out_dir, uuid.uuid4().hex, args.ports, args.poll)
        stop = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        (args.out_dir / 'gpu_monitor.pid').write_text(str(os.getpid()) + '\n')
        supervisor.start_monitor()
        try:
            supervisor.launch(args.model, args.startup_timeout, stop)
            while not stop.wait(.5):
                if supervisor.fatal:
                    raise RuntimeError(supervisor.fatal)
                for server in list(supervisor.servers.values()):
                    if not matches(server, supervisor.run_id):
                        raise RuntimeError(f'Owned GPU {server.gpu} server exited')
        except BaseException as exc:
            supervisor.fatal = f'{type(exc).__name__}: {exc}'
            supervisor.event('supervisor_error', error=supervisor.fatal)
            raise
        finally:
            supervisor.close()
            pidfile = args.out_dir / 'gpu_monitor.pid'
            if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
                pidfile.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('start', 'monitor', 'stop', 'status'), required=True)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/confidence_minimal_v1')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/Qwen3-8B')
    parser.add_argument('--ports', type=int, nargs=2, default=[18200, 18201])
    parser.add_argument('--poll', type=float, default=1)
    parser.add_argument('--startup-timeout', type=float, default=900)
    args = parser.parse_args()
    args.out_dir, args.model = args.out_dir.resolve(), args.model.resolve()
    if len(set(args.ports)) != 2 or any(not 1024 <= p <= 65535 for p in args.ports):
        parser.error('Two distinct ports in 1024..65535 are required')
    if not math.isfinite(args.poll) or not 0 < args.poll <= 1:
        parser.error('poll must be in (0,1] seconds')
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error('startup-timeout must be positive')
    if args.action == 'monitor':
        run_monitor(args)
        return
    manifest = read_manifest(args.out_dir)
    monitor = OwnedProcess(**manifest['monitor']) if manifest else None
    alive = bool(monitor and matches(monitor, manifest['run_id']))
    if args.action == 'status':
        path = args.out_dir / 'gpu_health.json'
        health = json.loads(path.read_text()) if path.exists() else {}
        health['monitor_alive'] = alive
        health['health_age_seconds'] = time.time() - health['updated_at'] if 'updated_at' in health else None
        health['can_submit'] = bool(health.get('can_submit') and alive and health['health_age_seconds'] <= 10)
        print(json.dumps(health, sort_keys=True))
    elif args.action == 'stop':
        health_path = args.out_dir / 'gpu_health.json'
        if health_path.exists():
            old_health = json.loads(health_path.read_text())
            old_health.update(status='stopping', can_submit=False, updated_at=time.time())
            atomic_json(health_path, old_health)
        if alive:
            send_owned(monitor, manifest['run_id'], signal.SIGTERM)
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline and matches(monitor, manifest['run_id']):
                time.sleep(.2)
            if matches(monitor, manifest['run_id']):
                cleanup_services(read_manifest(args.out_dir) or manifest)
                raise SystemExit('Services stopped; supervisor has not yet exited')
        elif manifest:
            cleanup_services(manifest)
        if health_path.exists():
            old_health = json.loads(health_path.read_text())
            old_health.update(status='stopped', can_submit=False, updated_at=time.time())
            atomic_json(health_path, old_health)
        print(json.dumps({'status': 'stopped', 'owned_run_id': manifest['run_id'] if manifest else None}))
    else:
        if alive:
            raise SystemExit('Supervisor already active; use --action status')
        args.out_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), '--action', 'monitor',
                   '--out-dir', str(args.out_dir), '--model', str(args.model),
                   '--ports', *map(str, args.ports), '--poll', str(args.poll),
                   '--startup-timeout', str(args.startup_timeout)]
        with (args.out_dir / 'gpu_supervisor.log').open('ab') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise SystemExit(f'Supervisor startup failed; inspect {args.out_dir / "gpu_supervisor.log"}')
            current = read_manifest(args.out_dir)
            if current and current.get('monitor', {}).get('pid') == process.pid:
                print(json.dumps({'status': 'starting', 'monitor_pid': process.pid,
                                  'health_file': str(args.out_dir / 'gpu_health.json')}))
                return
            time.sleep(.1)
        raise SystemExit('Supervisor did not publish its ownership manifest within 10 seconds')


if __name__ == '__main__':
    main()
