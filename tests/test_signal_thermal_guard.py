"""CPU-only safety checks: no GPU queries or process signals are performed."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import signal_thermal_guard as guard


class ThermalGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.proc = self.root / 'proc'
        self.proc.mkdir()
        self.project = self.root / 'project'
        (self.project / 'logs').mkdir(parents=True)
        self.out = self.root / 'out'
        self.out.mkdir()
        self.workers = {101: guard.Worker(0, 101, 1000, 100, 999),
                        201: guard.Worker(1, 201, 2000, 200, 1999)}

    def tearDown(self):
        self.temporary.cleanup()

    def process(self, pid, ppid=1, start=100, name='python', children=(), argv=(), environ=()):
        directory = self.proc / str(pid)
        directory.mkdir()
        fields = ['S', str(ppid)] + ['0'] * 17 + [str(start)] + ['0'] * 8
        (directory / 'stat').write_text(f'{pid} ({name}) ' + ' '.join(fields))
        (directory / 'comm').write_text(name + '\n')
        (directory / 'cmdline').write_bytes(b'\0'.join(str(x).encode() for x in argv) + b'\0')
        (directory / 'environ').write_bytes(b'\0'.join(str(x).encode() for x in environ) + b'\0')
        task = directory / 'task' / str(pid)
        task.mkdir(parents=True)
        (task / 'children').write_text(' '.join(map(str, children)))

    def test_discovery_rejects_unmanaged_gpu_wrong_port_and_forged_server(self):
        argv = ['vllm', 'serve', self.project / 'models/Qwen3-8B', '--port', '18000']
        self.process(100, start=999, children=[101], argv=argv, environ=['CUDA_VISIBLE_DEVICES=0'])
        self.process(101, ppid=100, start=1000, name='VLLM::EngineCore')
        (self.project / 'logs/confagent_gpu0_port18000.pid').write_text('100')
        (self.project / 'logs/confagent_gpu1_port18001.pid').write_text('100')
        (self.project / 'logs/confagent_gpu2_port18000.pid').write_text('100')
        self.assertEqual(guard.discover_workers(self.project, self.proc), {101: self.workers[101]})
        (self.proc / '100/environ').write_bytes(b'CUDA_VISIBLE_DEVICES=2\0')
        self.assertEqual(guard.discover_workers(self.project, self.proc), {})

    def test_nested_worker_discovery_and_missing_workers_at_startup(self):
        self.assertEqual(guard.discover_workers(self.project, self.proc), {})
        argv = ['python', '/venv/bin/vllm', 'serve', self.project / 'models/Qwen3-8B', '--port=18000']
        self.process(100, start=999, children=[102], argv=argv, environ=['CUDA_VISIBLE_DEVICES=0'])
        self.process(102, ppid=100, children=[101])
        self.process(101, ppid=102, start=1000, name='VLLM::EngineCore')
        (self.project / 'logs/confagent_gpu0_port18000.pid').write_text('100')
        self.assertEqual(guard.discover_workers(self.project, self.proc), {101: self.workers[101]})

    def test_pid_reuse_is_rejected(self):
        self.process(101, ppid=100, start=1001, name='VLLM::EngineCore')
        self.assertFalse(guard.same_worker(self.workers[101], self.proc))
        (self.proc / '101/stat').write_text('101 (VLLM::EngineCore) ' + ' '.join(['S', '100'] + ['0'] * 17 + ['1000']))
        self.assertTrue(guard.same_worker(self.workers[101], self.proc))

    def test_sensor_failure_pauses_both_workers_then_requires_cool_recovery(self):
        monitor = guard.ThermalGuard(self.out)
        samples = [subprocess.TimeoutExpired('nvidia-smi', 3), {0: 60, 1: 55}, {0: 54, 1: 54}]
        with patch.object(guard, 'discover_workers', return_value=self.workers), \
             patch.object(guard, 'same_worker', return_value=True), \
             patch.object(guard, 'read_temperatures', side_effect=samples), \
             patch.object(guard, 'signal_worker', return_value=True) as send, \
             contextlib.redirect_stdout(io.StringIO()):
            failed = monitor.sample()
            self.assertEqual(failed['status'], 'error')
            self.assertFalse(failed['can_submit'])
            self.assertEqual(failed['paused_workers'], [101, 201])
            warm = monitor.sample()
            self.assertEqual(warm['status'], 'paused')
            cool = monitor.sample()
            self.assertTrue(cool['can_submit'])
            self.assertEqual(send.call_args_list, [
                unittest.mock.call(self.workers[101], signal.SIGSTOP),
                unittest.mock.call(self.workers[201], signal.SIGSTOP),
                unittest.mock.call(self.workers[101], signal.SIGCONT),
                unittest.mock.call(self.workers[201], signal.SIGCONT),
            ])
        self.assertEqual(json.loads((self.out / 'thermal_health.json').read_text()), cool)
        self.assertEqual(len((self.out / 'thermal_samples.jsonl').read_text().splitlines()), 3)

    def test_threshold_and_shutdown_only_resume_owned_paused_workers(self):
        monitor = guard.ThermalGuard(self.out)
        with patch.object(guard, 'discover_workers', return_value=self.workers), \
             patch.object(guard, 'same_worker', return_value=True), \
             patch.object(guard, 'read_temperatures', return_value={0: 62, 1: 61}), \
             patch.object(guard, 'signal_worker', return_value=True) as send, \
             contextlib.redirect_stdout(io.StringIO()):
            state = monitor.sample()
            self.assertFalse(state['can_submit'])
            self.assertEqual(state['paused_workers'], [101])
            monitor.close()
            self.assertEqual(send.call_args_list, [
                unittest.mock.call(self.workers[101], signal.SIGSTOP),
                unittest.mock.call(self.workers[101], signal.SIGCONT),
            ])
        stopped = json.loads((self.out / 'thermal_health.json').read_text())
        self.assertEqual(stopped['status'], 'stopped')
        self.assertFalse(stopped['can_submit'])

    def test_no_workers_never_grants_permission(self):
        monitor = guard.ThermalGuard(self.out)
        with patch.object(guard, 'discover_workers', return_value={}), \
             patch.object(guard, 'read_temperatures', return_value={0: 40, 1: 40}):
            state = monitor.sample()
        self.assertEqual(state['status'], 'starting')
        self.assertFalse(state['can_submit'])

    def test_sensor_parser_rejects_missing_and_duplicate_indices(self):
        for output in ['0, 40\n', '0, 40\n0, 40\n', '0, N/A\n1, 40\n', '0, 40\n2, 40\n']:
            with self.subTest(output=output), patch.object(guard.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, output, '')):
                with self.assertRaises(ValueError):
                    guard.read_temperatures()


if __name__ == '__main__':
    unittest.main()
