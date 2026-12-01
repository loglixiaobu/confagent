"""CPU-only ownership, startup and thermal-interlock checks."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import confidence_gpu_services as services


class ConfidenceGpuServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.proc = self.root / 'proc'
        self.proc.mkdir()
        self.out = self.root / 'output'
        self.out.mkdir()
        self.run_id = 'test-run-id'
        self.server = services.OwnedProcess(100, 1000, os.getuid(), ['python', '-m', 'vllm'], 'server', 2, 18200)
        self.worker2 = services.OwnedProcess(101, 1001, os.getuid(), ['VLLM::EngineCore'], 'worker', 2, 18200)
        self.worker3 = services.OwnedProcess(201, 2001, os.getuid(), ['VLLM::EngineCore'], 'worker', 3, 18201)

    def tearDown(self):
        self.temporary.cleanup()

    def fake_process(self, process, ppid=1, children=(), run_id=None, gpu=None):
        path = self.proc / str(process.pid)
        path.mkdir()
        fields = ['S', str(ppid)] + ['0'] * 17 + [str(process.start_ticks)] + ['0'] * 8
        name = 'VLLM::EngineCor' if process.kind == 'worker' else 'python'
        (path / 'stat').write_text(f'{process.pid} ({name}) ' + ' '.join(fields))
        (path / 'comm').write_text(name + '\n')
        (path / 'cmdline').write_bytes(b'\0'.join(v.encode() for v in process.command) + b'\0')
        environment = [f'CUDA_VISIBLE_DEVICES={process.gpu if gpu is None else gpu}',
                       f'CONFAGENT_GPU_RUN_ID={self.run_id if run_id is None else run_id}']
        (path / 'environ').write_bytes(b'\0'.join(v.encode() for v in environment) + b'\0')
        task = path / 'task' / str(process.pid)
        task.mkdir(parents=True)
        (task / 'children').write_text(' '.join(map(str, children)))

    def sample(self, t2=40, t3=40, memory=2, utilization=0):
        return {gpu: {'uuid': f'GPU-device{gpu}', 'temperature': temperature,
                      'memory_used_mib': memory, 'utilization': utilization}
                for gpu, temperature in ((2, t2), (3, t3))}

    def supervisor(self):
        supervisor = services.Supervisor(self.out, self.run_id, [18200, 18201])
        supervisor.known = {101: self.worker2, 201: self.worker3}
        supervisor.ready = {2, 3}
        return supervisor

    def test_identity_requires_gpu_run_id_command_and_start_ticks(self):
        self.fake_process(self.server)
        self.assertTrue(services.matches(self.server, self.run_id, self.proc))
        self.assertFalse(services.matches(self.server, 'foreign-run', self.proc))
        path = self.proc / '100/environ'
        path.write_bytes(b'CUDA_VISIBLE_DEVICES=0\0CONFAGENT_GPU_RUN_ID=test-run-id\0')
        self.assertFalse(services.matches(self.server, self.run_id, self.proc))
        path.write_bytes(b'CUDA_VISIBLE_DEVICES=2\0CONFAGENT_GPU_RUN_ID=test-run-id\0')
        (self.proc / '100/cmdline').write_bytes(b'python\0other-program\0')
        self.assertFalse(services.matches(self.server, self.run_id, self.proc))

    def test_pid_reuse_and_unverified_processes_never_receive_signal(self):
        self.fake_process(self.server)
        stat = self.proc / '100/stat'
        stat.write_text(stat.read_text().replace('1000', '9999'))
        self.assertFalse(services.matches(self.server, self.run_id, self.proc))
        with patch.object(services, 'matches', return_value=False), patch.object(services.os, 'kill') as kill:
            self.assertFalse(services.send_owned(self.server, self.run_id, signal.SIGTERM))
            kill.assert_not_called()

    def test_descendants_only_accept_same_run_and_authorized_gpu(self):
        self.fake_process(self.server, children=[101, 102])
        self.fake_process(self.worker2, ppid=100)
        foreign = services.OwnedProcess(102, 1002, os.getuid(), ['VLLM::EngineCore'], 'worker', 2, 18200)
        self.fake_process(foreign, ppid=100, run_id='unrelated-run')
        self.assertEqual(services.descendants(self.server, self.run_id, self.proc), {101: self.worker2})

    def test_cuda_mapping_checks_uuid_and_only_uses_physical_2_3(self):
        with patch.object(services.subprocess, 'run') as run:
            services.verify_cuda_mapping(2, 'GPU-example', self.run_id)
            options = run.call_args.kwargs
            self.assertEqual(options['env']['CUDA_VISIBLE_DEVICES'], '2')
            self.assertEqual(options['env']['CONFAGENT_GPU_RUN_ID'], self.run_id)
            self.assertEqual(options['env']['SPT_NOENV'], '1')
            self.assertEqual(options['env']['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
            self.assertIn('GPU-example', run.call_args.args[0])
            with self.assertRaises(ValueError):
                services.verify_cuda_mapping(0, 'GPU-example', self.run_id)
            self.assertEqual(run.call_count, 1)

    def test_setproctitle_preserves_ownership_environment_in_real_cpu_child(self):
        program = (
            "import json,os; from pathlib import Path; import setproctitle; "
            "setproctitle.setproctitle('VLLM::EngineCore'); "
            "environment=Path('/proc/self/environ').read_bytes().split(b'\\0'); "
            "print(json.dumps({'gpu':b'CUDA_VISIBLE_DEVICES=2' in environment, "
            "'run_id':b'CONFAGENT_GPU_RUN_ID=test-run-id' in environment, "
            "'name':Path('/proc/self/comm').read_text().strip()}))"
        )
        raw = subprocess.run([sys.executable, '-c', program],
                             env=services.service_environment(2, self.run_id),
                             check=True, capture_output=True, text=True, timeout=10)
        result = json.loads(raw.stdout)
        self.assertTrue(result['gpu'])
        self.assertTrue(result['run_id'])
        self.assertTrue(result['name'].startswith('VLLM::EngineCor'))

    def test_idle_checks_refuse_memory_utilization_heat_and_compute_process(self):
        for sample in [self.sample(memory=129), self.sample(utilization=11), self.sample(t2=55)]:
            with self.subTest(sample=sample), patch.object(services.subprocess, 'run') as run:
                with self.assertRaises(RuntimeError):
                    services.assert_idle(sample)
                run.assert_not_called()
        with patch.object(services.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, 'GPU-device2, 99\n')):
            with self.assertRaises(RuntimeError):
                services.assert_idle(self.sample())

    def test_service_command_uses_requested_model_limits_and_parser(self):
        command = services.service_command(Path('/project/models/Qwen3-8B'), 18200)
        for flag, value in [('--port', '18200'), ('--max-model-len', '8192'),
                            ('--max-num-seqs', '2'), ('--dtype', 'bfloat16'),
                            ('--gpu-memory-utilization', '0.85'), ('--tool-call-parser', 'hermes'),
                            ('--generation-config', 'vllm')]:
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn('--enable-auto-tool-choice', command)

    def test_sensor_fail_closed_recovery_requires_54_degrees(self):
        supervisor = self.supervisor()
        with patch.object(services, 'matches', return_value=True), \
             patch.object(services, 'gpu_sample', side_effect=[ValueError('sensor missing'), self.sample(55, 60), self.sample(54, 54)]), \
             patch.object(services, 'send_owned', return_value=True) as send:
            failed = supervisor.sample_once()
            self.assertEqual(failed['status'], 'error')
            self.assertFalse(failed['can_submit'])
            self.assertEqual(failed['paused_workers'], [101, 201])
            self.assertEqual(supervisor.sample_once()['status'], 'paused')
            healthy = supervisor.sample_once()
            self.assertTrue(healthy['can_submit'])
            self.assertEqual(send.call_args_list, [call(self.worker2, self.run_id, signal.SIGSTOP),
                                                   call(self.worker3, self.run_id, signal.SIGSTOP),
                                                   call(self.worker2, self.run_id, signal.SIGCONT),
                                                   call(self.worker3, self.run_id, signal.SIGCONT)])
        self.assertEqual(json.loads((self.out / 'gpu_health.json').read_text()), healthy)
        self.assertEqual(len((self.out / 'gpu_samples.jsonl').read_text().splitlines()), 3)

    def test_pause_at_62_and_emergency_shutdown_flag_at_65(self):
        supervisor = self.supervisor()
        with patch.object(services, 'matches', return_value=True), \
             patch.object(services, 'gpu_sample', side_effect=[self.sample(62, 61), self.sample(65, 61)]), \
             patch.object(services, 'send_owned', return_value=True) as send:
            row = supervisor.sample_once()
            self.assertEqual(row['status'], 'paused')
            self.assertEqual(row['paused_workers'], [101])
            self.assertEqual(supervisor.sample_once()['status'], 'error')
            self.assertIn('Emergency', supervisor.fatal)
            self.assertEqual(send.call_args_list, [call(self.worker2, self.run_id, signal.SIGSTOP)])

    def test_startup_missing_worker_never_grants_permission(self):
        supervisor = self.supervisor()
        supervisor.samples = self.sample()
        supervisor.known = {101: self.worker2}
        with patch.object(services, 'matches', return_value=True):
            row = supervisor.health()
        self.assertEqual(row['status'], 'starting')
        self.assertFalse(row['can_submit'])

    def test_sensor_parser_rejects_other_gpus_missing_and_na(self):
        outputs = ['2, GPU-two, 40, 2, 0\n', '2, GPU-two, N/A, 2, 0\n3, GPU-three, 40, 2, 0\n',
                   '0, GPU-zero, 40, 2, 0\n3, GPU-three, 40, 2, 0\n']
        for output in outputs:
            with self.subTest(output=output), patch.object(services.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, output)):
                with self.assertRaises(ValueError):
                    services.gpu_sample()

    def test_cleanup_checks_every_process_and_releases_paused_owned_workers(self):
        manifest = {'run_id': self.run_id, 'servers': [asdict(self.server)],
                    'known_processes': [asdict(self.worker2), asdict(self.worker3)]}
        with patch.object(services, 'descendants', return_value={}), \
             patch.object(services, 'matches', side_effect=lambda process, run_id: process.pid in (100, 101)), \
             patch.object(services, 'send_owned', return_value=True) as send:
            services.cleanup_services(manifest, grace=0)
        self.assertTrue(send.called)
        self.assertTrue(all(c.args[0].pid in (100, 101) for c in send.call_args_list))
        self.assertIn(call(self.worker2, self.run_id, signal.SIGTERM), send.call_args_list)
        self.assertIn(call(self.worker2, self.run_id, signal.SIGCONT), send.call_args_list)
        self.assertIn(call(self.worker2, self.run_id, signal.SIGKILL), send.call_args_list)


if __name__ == '__main__':
    unittest.main()
