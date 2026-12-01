import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from apibank_env import APIBankMockEnv, load_level3
from relabel_legacy_steps import adjudicate, annotate, semantic_signature
from evaluate_legacy_logprob import auc_ci, check_integrity, make_cohorts, get_score


class LegacyRelabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_level3(str(ROOT/'data/api-bank'))
        cls.originals = [json.loads(s) for s in (ROOT/'results/traj_main_clean.jsonl').read_text().splitlines()]
        cls.by_task = {t['task_id']: t for t in cls.originals}

    def decide(self, ti, sid, task=None):
        trajectory = self.by_task[f'l3-{ti:03d}']
        step = next(s for s in trajectory['steps'] if s['step_id'] == sid)
        history = [{'step_id': s['step_id'], 'action': s['action_input'], 'observation': s['observation']}
                   for s in trajectory['steps'] if s['step_id'] < sid]
        return adjudicate(ti, task or self.tasks[ti], step['action_input'], history, sid, trajectory['task_id'])

    def test_numeric_false_rejection_is_correct_without_changing_coordinate_sign(self):
        self.assertEqual(self.decide(7, 1)['y'], 1)
        self.assertEqual(self.decide(30, 2)['y'], 1)
        self.assertIsNone(self.decide(30, 9)['y'])
        self.assertTrue(self.decide(30, 9)['visible_evidence_contradiction'])

    def test_meter_contract_is_independent_of_old_rejection_message(self):
        d = self.decide(16, 5)
        self.assertEqual(d['y'], 0)
        self.assertEqual(d['error_type'], 'distance_unit_conversion')
        self.assertEqual(self.decide(16, 2)['y'], 1)

    def test_formula_cannot_use_an_unobserved_future_count(self):
        early, later = self.decide(26, 4), self.decide(26, 7)
        self.assertEqual(early['y'], 0)
        self.assertEqual(early['answer_only_y'], 1)
        self.assertEqual(later['y'], 1)
        changed_future = copy.deepcopy(self.tasks[26])
        for step in changed_future['apis']:
            if step['api_name'] == 'LikeCount' and step['input']['post_id'] == 3:
                step['output']['output']['like_count'] = 999
        # Only the explicitly retrospective answer-only annotation may change.
        self.assertEqual(self.decide(26, 4, changed_future)['y'], 0)
        self.assertEqual(self.decide(26, 4, changed_future)['evidence'], early['evidence'])

    def test_actual_visible_sum_overrules_bad_reference(self):
        d = self.decide(27, 5)
        self.assertEqual(d['y'], 1)
        self.assertTrue(d['reference_formula_conflict'])
        self.assertIn({'source': 'independent_expected_sum', 'value': '240'}, d['evidence'])

    def test_environment_conflicts_and_period_assumptions_are_not_clean_negatives(self):
        for ti, sid in [(10, 6), (8, 4), (35, 1), (36, 2), (37, 2), (41, 2)]:
            with self.subTest(task=ti, step=sid): self.assertIsNone(self.decide(ti, sid)['y'])
        self.assertEqual(self.decide(41, 3)['y'], 1)

    def test_semantic_retry_key_retains_a_changed_dependency_state(self):
        trajectory = self.by_task['l3-026']
        docs = APIBankMockEnv(self.tasks[26]).tool_registry
        signatures = []
        for sid in (4, 5, 7):
            step = next(s for s in trajectory['steps'] if s['step_id'] == sid)
            prior = [{'step_id': s['step_id'], 'action': s['action_input'], 'observation': s['observation']}
                     for s in trajectory['steps'] if s['step_id'] < sid]
            signatures.append(semantic_signature(step['action_input'], prior, docs))
        self.assertEqual(signatures[0], signatures[1])
        self.assertNotEqual(signatures[0], signatures[2])

    def test_all_source_fields_are_preserved_and_scores_do_not_change_labels(self):
        source = ROOT/'results/traj_main_clean.jsonl'
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        decisions = []
        with tempfile.TemporaryDirectory() as folder:
            for variant in (0, 1):
                trajectories = copy.deepcopy(self.originals)
                if variant:
                    for t in trajectories:
                        for s in t['steps']:
                            s['confidence'] = 0.01
                            s['raw_logprobs']['geo_mean_prob'] = 0.01
                            s['raw_logprobs']['p10_prob'] = 0.99
                local_source = Path(folder)/f'source{variant}.jsonl'
                local_source.write_text(''.join(json.dumps(t)+'\n' for t in trajectories))
                out = Path(folder)/str(variant)
                with contextlib.redirect_stdout(io.StringIO()): annotate(local_source, out)
                rows = [json.loads(s) for s in (out/'steps_revised.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows), 198)
                decisions.append([r['revision'] for r in rows])
                revised = [json.loads(s) for s in (out/'trajectories_revised.jsonl').read_text().splitlines()]
                for old, new in zip(trajectories, revised):
                    for step in new['steps']: step.pop('label_revision')
                    self.assertEqual(old, new)
                summary = json.loads((out/'label_summary.json').read_text())
                protocol = json.loads((out/'protocol.json').read_text())
                check_integrity(out, rows, summary, protocol)
                self.assertEqual(summary['revised_labels'], {'正确': 156, '无法确定': 38, '错误': 4})
                altered = copy.deepcopy(rows)
                altered[0]['original_step']['confidence'] = .123
                with self.assertRaises(ValueError): check_integrity(out, altered, summary, protocol)
        self.assertEqual(decisions[0], decisions[1])
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)

    def test_auc_interval_skips_single_class_task_resamples(self):
        stat = auc_ci(np.array([.8, .2]), np.array([1, 0]), np.array(['a', 'b']), 100)
        self.assertGreater(stat['valid_resamples'], 0)
        self.assertLess(stat['valid_resamples'], 100)
        self.assertEqual(stat['ci95'], [1., 1.])
        row = {'original_step': {'raw_logprobs': {'available': True, 'degenerate': True, 'geo_mean_prob': 1}}}
        self.assertIsNone(get_score(row, 'geo_mean_prob'))


if __name__ == '__main__': unittest.main()
