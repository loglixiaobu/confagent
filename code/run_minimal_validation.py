#!/usr/bin/env python
"""Exercise the frozen step-confidence interface on complete new mock rollouts.

Confidence is measured before executing each candidate. Verification is only a
recommendation here: it never changes the candidate or the subsequent rollout.
All model inputs/responses are retained; labels live in a separate audit file.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from confidence_runtime import digest, estimate_step_confidence, sample_action
from minimal_validation_data import RecordedTask, file_sha, prepare, read_lines, write_lines
from react_agent import SYSTEM_PROMPT, _THINK_RE, extract_confidence_features

ROOT = Path(__file__).resolve().parents[1]


def append(path, record):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()


def atomic_json(path, record):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def objects(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: objects(v) for k, v in value.items()})
    if isinstance(value, list):
        return [objects(v) for v in value]
    return value


class ResourceGate:
    def __init__(self, out):
        self.path = Path(out) / 'gpu_health.json'

    def wait(self, timeout=900):
        deadline = time.monotonic() + timeout
        while True:
            try:
                state = json.loads(self.path.read_text())
            except (OSError, ValueError) as exc:
                raise RuntimeError('GPU supervisor health is unavailable') from exc
            if time.time() - state['updated_at'] > 10:
                raise RuntimeError('GPU supervisor health is stale')
            os.kill(state['monitor_pid'], 0)
            if state['status'] in ('error', 'stopping', 'stopped'):
                raise RuntimeError('GPU supervisor stopped or failed: ' + str(state.get('error')))
            if state.get('error'):
                raise RuntimeError('GPU supervisor reports an error: ' + str(state['error']))
            temperatures = state.get('temperatures', {})
            if set(temperatures) != {'2', '3'}:
                raise RuntimeError('Temperature health must cover only authorized GPUs 2 and 3')
            if state.get('can_submit') is True and max(temperatures.values()) < 60:
                return True
            if time.monotonic() >= deadline:
                raise TimeoutError('GPU service readiness/cooling timed out')
            time.sleep(2)


class LoggedRequests:
    def __init__(self, out, gate):
        import httpx
        from openai import OpenAI
        self.out, self.gate = Path(out), gate
        self.clients = [OpenAI(base_url=f'http://127.0.0.1:{p}/v1', api_key='EMPTY', max_retries=0,
                              http_client=httpx.Client(trust_env=False, timeout=900)) for p in (18200, 18201)]
        self.log = self.out / 'validation_requests.jsonl'
        records = read_lines(self.log) if self.log.exists() else []
        self.cache = {r['request_id']: r for r in records if r.get('response')}
        self.count = len(records)

    def send(self, request_id, kind, payload):
        signature = digest(payload)
        cached = self.cache.get(request_id)
        if cached:
            if cached['payload_sha256'] != signature:
                raise ValueError('A cached model request changed: ' + request_id)
            return copy.deepcopy(cached['response'])
        self.gate.wait()
        row = {'request_id': request_id, 'kind': kind, 'payload_sha256': signature,
               'request': copy.deepcopy(payload), 'started_at': time.time(), 'endpoint_index': self.count % 2}
        started = time.monotonic()
        try:
            response = self.clients[self.count % 2].chat.completions.create(**payload)
            row['response'] = response.model_dump()
            self.cache[request_id] = row
            return copy.deepcopy(row['response'])
        except Exception as exc:
            row['error'] = type(exc).__name__ + ': ' + str(exc)[:600]
            raise
        finally:
            row['latency_s'] = time.monotonic() - started
            self.count += 1
            append(self.log, row)

    def close(self):
        for client in self.clients:
            client.close()


def run_task(task, out, requests, calibrator, max_steps=8):
    environment = RecordedTask(task)
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': 'Requirement: ' + task['requirement']}]
    history, steps, labels = [], [], []
    final_response, stop_reason = None, 'max_steps'
    last_signature, repeated = None, 0
    for i in range(max_steps):
        step_id = len(steps) + 1
        namespace = f"{task['task_id']}:{step_id}"
        tools = environment.tools()
        prefix = copy.deepcopy(messages)
        payload = {'model': 'Qwen3-8B', 'messages': prefix, 'tools': tools, 'tool_choice': 'auto',
                   'temperature': 0, 'max_tokens': 2048, 'seed': 20261019 + int(digest(namespace + ':primary')[:7], 16),
                   'logprobs': True, 'top_logprobs': 5,
                   'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}}
        try:
            response = requests.send(namespace + ':primary', 'primary', payload)
        finally:
            time.sleep(1)
        choice = response['choices'][0]
        msg = choice['message']
        action = sample_action(response)
        if action is None:
            final_response = response
            stop_reason = 'truncated_no_call' if choice['finish_reason'] == 'length' else 'final_answer'
            break
        if not isinstance(action.get('arguments'), dict):
            action['arguments'] = {'_invalid_arguments': action.get('arguments')}
        # Adjudication never receives the confidence result or current return.
        label = environment.label(action, history)
        label_record = {'task_id': task['task_id'], 'step_id': step_id, **label,
                        'requirement': task['requirement'], 'action': copy.deepcopy(action),
                        'prior_history': copy.deepcopy(history), 'api_documents': copy.deepcopy(task['api_documents']),
                        'reference_arguments': [r['input'] for r in task['apis'] if r['api_name'] == action['api_name']]}

        def sample_request(**kwargs):
            sample_index = next(j for j in range(3) if kwargs['seed'] ==
                                20261019 + int(digest(namespace + f':sample_{j}')[:7], 16))
            return requests.send(namespace + f':sample_{sample_index}', 'confidence_probe', kwargs)

        confidence = estimate_step_confidence(
            messages=prefix, tools=tools, candidate=action, api_documents=task['api_documents'],
            calibrator=calibrator, request_fn=sample_request, before_request=requests.gate.wait,
            request_namespace=namespace, seed=20261019, cooldown_s=1)
        if confidence['quality']['n_gate_blocks']:
            raise RuntimeError('Resource gate blocked confidence sampling; stopping new inference')
        observation = environment.call(action)
        features = extract_confidence_features(objects(choice))
        step = {'task_id': task['task_id'], 'step_id': step_id, 'action': action,
                'confidence': confidence, 'raw_logprobs': features, 'observation': observation,
                'messages_before': prefix, 'tools': tools, 'api_documents': copy.deepcopy(task['api_documents']),
                'primary_response': response, 'source_record_index': task['source_record_index']}
        # The label and scored event are separate files for independent review.
        append(out / 'validation_labels.jsonl', label_record)
        append(out / 'validation_steps.jsonl', step)
        steps.append(step)
        labels.append(label_record)
        print(json.dumps({'task': task['task_id'], 'step': step_id, 'api': action['api_name'],
                          'raw_consistency': confidence['raw_consistency'], 'p_correct': confidence['p_correct'],
                          'needs_verification': confidence['needs_verification']}, ensure_ascii=False), flush=True)
        history.append({'action': copy.deepcopy(action), 'observation': copy.deepcopy(observation)})
        calls = msg.get('tool_calls') or []
        first = calls[0]
        messages.extend([{'role': 'assistant', 'content': _THINK_RE.sub('', msg.get('content') or '').strip(),
                          'tool_calls': [copy.deepcopy(first)]},
                         {'role': 'tool', 'tool_call_id': first['id'],
                          'content': json.dumps(observation, ensure_ascii=False, default=str)[:4000]}])
        signature = digest(action)
        repeated = repeated + 1 if signature == last_signature else 0
        last_signature = signature
        if repeated >= 2:
            stop_reason = 'repeated_call'
            break
        if repeated == 1 and isinstance(observation, dict) and observation.get('error'):
            messages.append({'role': 'user', 'content': 'The same call failed again. Read the error and change the arguments before retrying.'})
    trajectory = {'task_id': task['task_id'], 'source_record_index': task['source_record_index'],
                  'requirement': task['requirement'], 'steps': len(steps), 'stop_reason': stop_reason,
                  'final_response': final_response, 'final_messages': messages,
                  'recommendations_applied': False, 'real_tool_executions': 0}
    append(out / 'validation_trajectories.jsonl', trajectory)
    return steps, labels


def run(out):
    out = Path(out)
    tasks, protocol = prepare(out)
    calibrator = out / 'calibrator.json'
    if not calibrator.exists():
        raise FileNotFoundError('Freeze the development calibrator before new-task validation')
    manifest = {'version': 'confidence-minimal-live-run-v1', 'calibrator_sha256': file_sha(calibrator),
                'validation_protocol_sha256': file_sha(out / 'validation_protocol.json'),
                'runner_sha256': file_sha(__file__), 'runtime_sha256': file_sha(ROOT / 'code/confidence_runtime.py'),
                'data_adapter_sha256': file_sha(ROOT / 'code/minimal_validation_data.py'),
                'confidence_precedes_current_execution': True, 'complete_model_inputs_saved': True,
                'recommendations_applied': False, 'real_tool_executions': 0}
    manifest_path = out / 'validation_run_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Validation source/runtime/calibrator changed; use a separate experiment output')
    atomic_json(manifest_path, manifest)
    old_steps = read_lines(out / 'validation_steps.jsonl') if (out / 'validation_steps.jsonl').exists() else []
    old_labels = read_lines(out / 'validation_labels.jsonl') if (out / 'validation_labels.jsonl').exists() else []
    done = read_lines(out / 'validation_trajectories.jsonl') if (out / 'validation_trajectories.jsonl').exists() else []
    done_ids = {t['task_id'] for t in done}
    # Crash recovery rolls back only an incomplete task; immutable request cache
    # permits exact replay without charging for its completed model requests.
    old_steps = [r for r in old_steps if r['task_id'] in done_ids]
    old_labels = [r for r in old_labels if r['task_id'] in done_ids]
    write_lines(out / 'validation_steps.jsonl', old_steps)
    write_lines(out / 'validation_labels.jsonl', old_labels)
    broker = LoggedRequests(out, ResourceGate(out))
    started = time.time()
    try:
        for i, task in enumerate(tasks):
            if i >= protocol['initial_tasks']:
                error_count = sum(r['y'] == 0 for r in old_labels)
                if error_count >= 10:
                    break
            if task['task_id'] in done_ids:
                continue
            broker.gate.wait()
            print(f"[task {i+1}/{len(tasks)}] {task['task_id']}", flush=True)
            steps, labels = run_task(task, out, broker, calibrator)
            old_steps.extend(steps)
            old_labels.extend(labels)
            done_ids.add(task['task_id'])
            atomic_json(out / 'validation_progress.json', {'tasks_completed': len(done_ids), 'steps': len(old_steps),
                'errors': sum(r['y'] == 0 for r in old_labels), 'elapsed_s': time.time() - started})
    finally:
        broker.close()
    if old_steps:
        sample = old_steps[0]
        atomic_json(out / 'runtime_example_input.json', {'messages': sample['messages_before'], 'tools': sample['tools'],
                    'candidate': sample['action'], 'api_documents': sample['api_documents']})
        atomic_json(out / 'runtime_example_output.json', {k: v for k, v in sample['confidence'].items() if k != 'samples'})
    atomic_json(out / 'validation_complete.json', {'complete': True, 'tasks': len(done_ids), 'steps': len(old_steps),
        'correct': sum(r['y'] == 1 for r in old_labels), 'errors': sum(r['y'] == 0 for r in old_labels),
        'calibrator_sha256': file_sha(calibrator), 'calibrator_unchanged': file_sha(calibrator) == manifest['calibrator_sha256'],
        'real_tool_executions': 0, 'recommendations_applied': False})
    print((out / 'validation_complete.json').read_text(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/confidence_minimal_v1')
    args = parser.parse_args()
    run(args.out_dir)
