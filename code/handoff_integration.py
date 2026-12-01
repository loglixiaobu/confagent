"""Connect the scorer to a caller-supplied checker and tool executor.

This module supplies orchestration, not the checker. A checker returns a tool
action, or None when it needs more user information. No live service is used
unless the caller explicitly supplies one as execute.
"""
from __future__ import annotations

import copy

from step_monitor import execution_feedback


def execute_with_review(*, candidate, confidence, budget, checker, execute):
    """At most one checker invocation and one execution in this function call.

The supplied confidence must refer to the original candidate. Changes do not
inherit that probability. None from the checker leaves the task incomplete.
"""
    original = copy.deepcopy(candidate)
    action = copy.deepcopy(candidate)
    reviewed = checker is not None and budget.claim(confidence)
    if reviewed:
        action = checker(copy.deepcopy(candidate))
        if action is None:
            return {'status': 'needs_more_information', 'reviewed': True, 'executed': False,
                    'original_action': original, 'executed_action': None,
                    'original_confidence': copy.deepcopy(confidence), 'execution_confidence': None,
                    'observation': None, 'task_complete': False}
    if (not isinstance(action, dict) or not isinstance(action.get('api_name'), str)
            or not isinstance(action.get('arguments'), dict)):
        raise ValueError('The checker must return a valid action or None')
    changed = action != original
    # Exceptions remain execution feedback; they are never automatic call labels.
    exception = None
    try:
        observation = execute(copy.deepcopy(action))
    except Exception as exc:
        exception = type(exc).__name__ + ': ' + str(exc)
        observation = None
    return {'status': 'execution_exception' if exception else 'executed',
            'reviewed': reviewed, 'changed': changed, 'executed': True,
            'original_action': original, 'executed_action': action,
            'original_confidence': copy.deepcopy(confidence),
            'execution_confidence': None if changed else confidence.get('p_correct'),
            'observation': observation, 'feedback': execution_feedback(observation, exception=exception),
            'task_complete': None}
