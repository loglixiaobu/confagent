#!/usr/bin/env python
"""CPU-only interface demonstration with explicit simulated sample outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from confidence_runtime import calibrate_consistency
from step_monitor import StepConfidenceMonitor, ReviewBudget, execution_feedback, ending_feedback


def demo(calibrator):
    monitor = StepConfidenceMonitor(calibrator)
    results = []
    scenarios = [
        ('consistent_call', 1., {'value': 42}, True),
        ('inconsistent_call', 1/3, {'value': 42}, True),
        ('environment_error', 1., {'error': 'Mock has no recorded response'}, False),
        ('missing_score', None, None, False),
    ]
    for name, score, observation, complete in scenarios:
        budget = ReviewBudget(max_checks=1)
        pre = monitor.summarize(calibrate_consistency(score, monitor.calibrator), task_id=name, step_id=1)
        pre_reserved = budget.claim(pre)
        post = execution_feedback(observation)
        post_reserved = budget.claim(post)
        end = ending_feedback(stop_reason='final_answer', task_complete=complete)
        end_reserved = budget.claim(end)
        results.append({'scenario': name, 'pre_call': pre, 'post_call': post, 'ending': end,
                        'review_reservations': {'pre_call': pre_reserved, 'post_call': post_reserved, 'ending': end_reserved},
                        'checks_reserved': budget.used, 'actual_checker_calls': 0})
    return {'mode': 'synthetic_interface_demo_no_model_no_correction', 'scenarios': results}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibrator', type=Path, required=True)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    result = demo(a.calibrator)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if a.output:
        a.output.write_text(text)
    print(text)
