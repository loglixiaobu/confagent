import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from confidence_runtime import calibrate_consistency, load_calibrator
from step_monitor import StepConfidenceMonitor, ReviewBudget, execution_feedback, ending_feedback
from handoff_integration import execute_with_review

CALIBRATOR = Path(__file__).resolve().parents[1] / 'outputs/confidence_delivery_v2/calibrator.json'


class HandoffTests(unittest.TestCase):
    def test_live_adapter_forwards_only_pre_call_inputs(self):
        model = load_calibrator(CALIBRATOR)
        score = calibrate_consistency(1/3, model)
        messages = [{'role': 'user', 'content': 'Find a hotel'}]
        action = {'api_name': 'Search', 'arguments': {'city': 'Boston'}}
        state = copy.deepcopy((messages, action))
        monitor = StepConfidenceMonitor(model)
        with patch('step_monitor.estimate_step_confidence', return_value=score) as scorer:
            result = monitor.before_call(messages=messages, tools=[], candidate=action,
                                         api_documents=[], task_id='taskA', step_id=1)
        self.assertEqual(result['p_correct'], score['p_correct'])
        self.assertTrue(result['needs_verification'])
        self.assertEqual(scorer.call_args.kwargs['request_namespace'], 'taskA:1')
        self.assertNotIn('observation', scorer.call_args.kwargs)
        self.assertEqual((messages, action), state)

    def test_missing_score_stays_missing_and_requests_review(self):
        m = StepConfidenceMonitor(CALIBRATOR)
        result = m.summarize(calibrate_consistency(None, m.calibrator), task_id='A', step_id=1)
        self.assertIsNone(result['p_correct'])
        self.assertTrue(result['needs_verification'])
        self.assertEqual(result['score_status'], 'missing')

    def test_error_is_risk_not_a_call_label(self):
        result = execution_feedback({'error': 'finite mock unavailable'})
        self.assertTrue(result['needs_verification'])
        self.assertNotIn('y', result)
        self.assertNotIn('p_correct', result)
        self.assertEqual(result['call_correctness'], 'not_determined_by_execution_status')

    def test_empty_error_field_is_not_failure(self):
        self.assertFalse(execution_feedback({'error': None, 'value': 0})['needs_verification'])
        self.assertFalse(execution_feedback(0)['needs_verification'])
        self.assertFalse(execution_feedback(False)['needs_verification'])

    def test_missing_return_and_exception(self):
        result = execution_feedback(None, exception='TimeoutError')
        self.assertEqual(result['flags'], ['execution_exception', 'missing_return'])

    def test_end_without_completion_evidence_is_not_success(self):
        result = ending_feedback(stop_reason='final_answer')
        self.assertIsNone(result['task_complete'])
        self.assertTrue(result['needs_verification'])

    def test_truncation_cannot_be_hidden_by_claimed_completion(self):
        result = ending_feedback(finish_reason='length', task_complete=True)
        self.assertIn('generation_truncated', result['flags'])
        self.assertTrue(result['needs_verification'])

    def test_budget_shared_between_all_three_stages(self):
        b = ReviewBudget(1)
        self.assertFalse(b.claim({'needs_verification': False}))
        self.assertEqual(b.used, 0)
        self.assertTrue(b.claim({'needs_verification': True}))
        self.assertFalse(b.claim(execution_feedback({'error': 'failed'})))
        self.assertFalse(b.claim(ending_feedback(task_complete=False)))
        self.assertEqual(b.used, 1)

    def test_zero_budget_and_invalid_budget(self):
        self.assertFalse(ReviewBudget(0).claim({'needs_verification': True}))
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                ReviewBudget(value)

    def test_invalid_task_completion_type(self):
        with self.assertRaises(ValueError):
            ending_feedback(task_complete='yes')

    def test_repaired_action_does_not_inherit_original_confidence(self):
        action = {'api_name': 'Distance', 'arguments': {'meters': 1}}
        result = execute_with_review(candidate=action, confidence={'p_correct': .6, 'needs_verification': True},
            budget=ReviewBudget(), checker=lambda _: {'api_name': 'Distance', 'arguments': {'meters': 1000}},
            execute=lambda a: {'received': a['arguments']['meters']})
        self.assertEqual(result['observation']['received'], 1000)
        self.assertEqual(action['arguments']['meters'], 1)
        self.assertTrue(result['changed'])
        self.assertIsNone(result['execution_confidence'])
        self.assertIsNone(result['task_complete'])

    def test_asking_for_information_does_not_execute_or_complete(self):
        with patch('builtins.print') as executor:
            result = execute_with_review(candidate={'api_name':'A','arguments':{}},
                confidence={'p_correct':.6,'needs_verification':True}, budget=ReviewBudget(),
                checker=lambda _: None, execute=executor)
        executor.assert_not_called()
        self.assertFalse(result['executed'])
        self.assertFalse(result['task_complete'])

    def test_exception_is_reported_without_second_execution(self):
        from unittest.mock import Mock
        executor=Mock(side_effect=TimeoutError('test timeout'))
        result=execute_with_review(candidate={'api_name':'A','arguments':{}},
            confidence={'p_correct':.9,'needs_verification':False}, budget=ReviewBudget(),
            checker=None,execute=executor)
        executor.assert_called_once()
        self.assertTrue(result['feedback']['needs_verification'])
        self.assertEqual(result['status'],'execution_exception')


if __name__ == '__main__':
    unittest.main()
