import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from run_minimal_validation import ResourceGate, run_task


class MinimalValidationRunnerTests(unittest.TestCase):
    def test_confidence_is_requested_before_current_tool_execution(self):
        order = []
        doc = {'name': 'Lookup', 'description': 'Lookup a name',
               'input_parameters': {'name': {'type': 'str'}}}

        class Environment:
            def __init__(self, task):
                pass

            def tools(self):
                return [{'type': 'function', 'function': {'name': 'Lookup'}}]

            def label(self, action, history):
                order.append('label')
                self_test.assertEqual(history, [])
                return {'y': 1, 'reason': 'supported', 'unsupported_fields': []}

            def call(self, action):
                order.append('execute')
                return {'secret_current_result': 'only-after-confidence'}

        class Broker:
            gate = type('Gate', (), {'wait': lambda self: True})()

            def send(self, request_id, kind, payload):
                order.append('primary')
                return {'choices': [{'finish_reason': 'tool_calls', 'message': {
                    'content': '', 'tool_calls': [{'id': 'new-call', 'type': 'function',
                    'function': {'name': 'Lookup', 'arguments': '{"name":"Alice"}'}}]}}]}

        self_test = self

        def score(**kwargs):
            order.append('score')
            self.assertNotIn('only-after-confidence', json.dumps(kwargs['messages']))
            self.assertNotIn('execute', order)
            self.assertEqual(kwargs['candidate']['arguments'], {'name': 'Alice'})
            return {'raw_consistency': 1., 'p_correct': .94, 'needs_verification': False,
                    'quality': {'n_gate_blocks': 0}, 'samples': [], 'cost': {}}

        task = {'task_id': 'fresh-test', 'source_record_index': 1, 'requirement': 'Lookup Alice',
                'api_documents': [doc], 'apis': [{'api_name': 'Lookup', 'input': {'name': 'Alice'}}]}
        with tempfile.TemporaryDirectory() as tmp, patch('run_minimal_validation.RecordedTask', Environment), \
                patch('run_minimal_validation.estimate_step_confidence', score), patch('run_minimal_validation.time.sleep'):
            steps, labels = run_task(task, Path(tmp), Broker(), {}, max_steps=1)
            self.assertEqual(order, ['primary', 'label', 'score', 'execute'])
            self.assertEqual(labels[0]['y'], 1)
            self.assertNotIn('confidence', labels[0])
            self.assertEqual(steps[0]['observation']['secret_current_result'], 'only-after-confidence')

    def test_resource_gate_requires_fresh_authorized_healthy_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gpu_health.json'
            record = {'updated_at': time.time(), 'monitor_pid': os.getpid(), 'status': 'healthy',
                      'can_submit': True, 'temperatures': {'2': 50, '3': 51}, 'error': None}
            path.write_text(json.dumps(record))
            self.assertTrue(ResourceGate(tmp).wait(timeout=0))
            record['temperatures'] = {'0': 30, '1': 30}
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(RuntimeError, 'authorized'):
                ResourceGate(tmp).wait(timeout=0)
            record['temperatures'] = {'2': 50, '3': 51}
            record['updated_at'] -= 30
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                ResourceGate(tmp).wait(timeout=0)


if __name__ == '__main__':
    unittest.main()
