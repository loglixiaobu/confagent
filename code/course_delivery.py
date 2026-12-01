#!/usr/bin/env python
"""Bounded course-project handoff experiment; old artifacts remain immutable."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import time

from calibrate_consistency import fit_sigmoid
from confidence_runtime import load_calibrator
from minimal_validation_data import file_sha, parse_response_record, read_lines, write_lines
from run_minimal_validation import LoggedRequests, ResourceGate, atomic_json, run_task

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/confidence_delivery_v2'
SEED = 20261023


def freeze_json(path, value):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('Frozen artifact changed: ' + path.name)
    atomic_json(path, value)


def freeze_lines(path, rows):
    path = Path(path)
    if path.exists() and read_lines(path) != rows:
        raise ValueError('Frozen records changed: ' + path.name)
    write_lines(path, rows)


def prepare(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    previous = ROOT / 'outputs/confidence_minimal_v1'
    old_rows = read_lines(previous / 'oof_predictions.jsonl')
    new_steps = read_lines(previous / 'validation_steps.jsonl')
    labels = {(r['task_id'], r['step_id']): r for r in read_lines(previous / 'validation_labels.jsonl')}
    development = [{'task_id': r['task_id'], 'step_id': r['step_id'], 'y': r['y'],
                    'raw_consistency': r['raw_consistency'], 'cohort': 'legacy198'} for r in old_rows]
    development += [{'task_id': r['task_id'], 'step_id': r['step_id'],
                     'y': labels[r['task_id'], r['step_id']]['y'],
                     'raw_consistency': r['confidence']['raw_consistency'], 'cohort': 'observed50'} for r in new_steps]
    assert len(development) == 248 and sum(r['y'] for r in development) == 207
    freeze_lines(out / 'development_rows.jsonl', development)
    normalize = lambda text: ' '.join(text.lower().split())
    old_tasks = json.loads((ROOT / 'data/api-bank/test-data/level-3.json').read_text())
    prior_tasks = read_lines(previous / 'validation_tasks.jsonl')
    seen = {normalize(t['requirement']) for t in old_tasks + prior_tasks}
    source = ROOT / 'data/api-bank/training-data/lv3-response-train.json'
    remaining = []
    for index, record in enumerate(json.loads(source.read_text())):
        try:
            task = parse_response_record(record, index)
        except (ValueError, SyntaxError, KeyError, TypeError):
            continue
        signature = normalize(task['requirement'])
        if signature in seen:
            continue
        seen.add(signature)
        remaining.append(task)
    random.Random(SEED).shuffle(remaining)
    tasks = remaining[:20]
    assert len(tasks) == 20
    assert not ({r['task_id'] for r in development} & {t['task_id'] for t in tasks})
    freeze_lines(out / 'validation_tasks.jsonl', tasks)
    protocol = {
        'version': 'course-handoff-v2', 'seed': SEED, 'fixed_test_tasks': 20,
        'eligible_unexecuted_tasks': len(remaining), 'selected_task_ids': [t['task_id'] for t in tasks],
        'source_file': str(source.relative_to(ROOT)), 'source_sha256': file_sha(source),
        'selection': 'shuffle all remaining parseable tasks; first 20; no error-count extension',
        'split_scope': 'different records and exact requirements; related tool/task families may overlap',
        'development': {'calls': 248, 'correct': 207, 'errors': 41, 'source': 'old198 + previously observed50'},
        'primary_policy': {'model': 'Qwen3-8B', 'thinking': True, 'temperature': 0,
                           'max_tokens': 4096, 'max_steps': 8},
        'primary_change': '4096 tokens, up from 2048, to reduce known generation truncation; do not compare success rates causally',
        'probe_policy': {'model': 'Qwen3-8B', 'thinking': False, 'temperature': .7, 'k': 3, 'max_tokens': 4096},
        'decision_rule': 'raw_consistency < 1; missing score also requests review',
        'comparison_budget': {'fraction': .2, 'rounding': 'floor', 'tie_seed': SEED},
        'calibration': 'single sigmoid C=1 fit on 248 development calls; frozen before test',
        'metrics': ['AUROC', 'Brier', 'ECE_5bins', 'error_capture_at_20pct', 'cost'],
        'labels': 'binary visible-evidence review; preserve original labels; independent human review not claimed',
        'recommendations_applied': False, 'real_tool_executions': 0,
        'limitations': ['finite recorded-response mock', 'small course-project validation',
                        'no guarantee of sufficient natural errors', 'no tuning or task extension on test outcomes'],
    }
    freeze_json(out / 'validation_protocol.json', protocol)
    legacy = json.loads((previous / 'calibrator.json').read_text())
    freeze_json(out / 'calibrator_legacy.json', legacy)
    fitted = fit_sigmoid([r['raw_consistency'] for r in development], [r['y'] for r in development])
    model = {**legacy, **fitted,
             'fit_tasks': len({r['task_id'] for r in development}),
             'artifact_id': 'course-delivery-248-v2',
             'provenance': {'development_rows_sha256': file_sha(out / 'development_rows.jsonl'),
                            'code_sha256': file_sha(__file__)},
             'development_evaluation': {'scope': 'fit only; no in-sample performance claim; old198 OOF reported separately'}}
    load_calibrator(model)
    freeze_json(out / 'calibrator.json', model)
    return tasks, protocol


class CourseRequests(LoggedRequests):
    def send(self, request_id, kind, payload):
        payload = copy.deepcopy(payload)
        if kind == 'primary':
            payload['max_tokens'] = 4096
        return super().send(request_id, kind, payload)


def collect(out):
    out = Path(out)
    tasks, _ = prepare(out)
    calibrator = out / 'calibrator.json'
    manifest = {'version': 'course-delivery-v2', 'calibrator_sha256': file_sha(calibrator),
                'protocol_sha256': file_sha(out / 'validation_protocol.json'),
                'runner_sha256': file_sha(__file__),
                'dependencies': {p: file_sha(ROOT / 'code' / p) for p in (
                    'run_minimal_validation.py', 'confidence_runtime.py', 'minimal_validation_data.py', 'apibank_env.py')},
                'confidence_precedes_execution': True, 'recommendations_applied': False}
    freeze_json(out / 'run_manifest.json', manifest)
    trajectory_path = out / 'validation_trajectories.jsonl'
    done = {r['task_id'] for r in read_lines(trajectory_path)} if trajectory_path.exists() else set()
    # Recover only incomplete tasks; cached requests replay without new inference.
    for name in ('validation_steps.jsonl', 'validation_labels.jsonl'):
        path = out / name
        if path.exists():
            write_lines(path, [r for r in read_lines(path) if r['task_id'] in done])
    broker = CourseRequests(out, ResourceGate(out))
    started = time.time()
    try:
        for i, task in enumerate(tasks):
            if task['task_id'] in done:
                continue
            print(f"[task {i+1}/{len(tasks)}] {task['task_id']}", flush=True)
            run_task(task, out, broker, calibrator)
            done.add(task['task_id'])
            steps = read_lines(out / 'validation_steps.jsonl') if (out / 'validation_steps.jsonl').exists() else []
            atomic_json(out / 'progress.json', {'tasks_completed': len(done), 'tasks_total': len(tasks),
                                              'calls': len(steps), 'elapsed_s': time.time() - started})
    finally:
        broker.close()
    assert file_sha(calibrator) == manifest['calibrator_sha256']
    atomic_json(out / 'collection_complete.json', {'tasks': len(done), 'complete': len(done) == len(tasks),
                'calibrator_unchanged': True, 'recommendations_applied': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'collect'])
    parser.add_argument('--out-dir', type=Path, default=OUT)
    args = parser.parse_args()
    if args.action == 'prepare':
        tasks, protocol = prepare(args.out_dir)
        print(json.dumps({'fixed_test_tasks': len(tasks), 'development': protocol['development']}, ensure_ascii=False))
    else:
        collect(args.out_dir)
