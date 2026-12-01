import json
import sys
import tempfile
import unittest
import contextlib
import io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from apibank_env import (APIBankMockEnv, arithmetic_value, load_level3,
                        api_schema_to_tool, numeric_equal, typed_equal)
from step_confidence import (label_candidate, parse_verifier, prepare,
                             read_jsonl, schema_valid)
from evaluate_step_confidence import tied_risk, capture
from evaluate_step_confidence import fit as fit_confidence
import joblib
import numpy as np


class EvaluationRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_level3(str(Path(__file__).resolve().parents[1] / 'data/api-bank'))

    def test_numeric_storage_does_not_make_valid_weather_call_wrong(self):
        env = APIBankMockEnv(self.tasks[7])
        result = env.call('GetWeatherForCoordinates', {'latitude': 51.5074, 'longitude': 0.1278})
        self.assertTrue(result.matched_gold)
        self.assertFalse(result.strict_matched_gold)
        self.assertFalse(APIBankMockEnv(self.tasks[7]).call(
            'GetWeatherForCoordinates', {'latitude': 51.5074, 'longitude': -0.1278}).matched_gold)

    def test_numeric_coercion_does_not_change_identifiers_or_booleans(self):
        self.assertTrue(typed_equal(74.006, '74.0060', 'float'))
        self.assertFalse(typed_equal('00123', '123', 'str'))
        self.assertFalse(numeric_equal(True, 1))
        self.assertFalse(numeric_equal(float('nan'), 'NaN'))
        self.assertFalse(typed_equal(1.2, '1.2', 'int'))

    def test_attendees_is_array_and_rejects_comma_separated_string(self):
        api = APIBankMockEnv(self.tasks[10]).tool_registry['AddMeeting']
        props = api_schema_to_tool(api)['function']['parameters']['properties']
        self.assertEqual(props['attendees']['type'], 'array')
        self.assertTrue(schema_valid(['Mary', 'Peter'], props['attendees']))
        self.assertFalse(schema_valid('Mary, Peter', props['attendees']))

    def test_reordered_reminders_match_without_consuming_other_api_blocks(self):
        task = self.tasks[0]
        env = APIBankMockEnv(task)
        business = [s for s in task['apis'] if s['api_name'] != 'ToolSearcher']
        self.assertTrue(env.call(business[0]['api_name'], business[0]['input']).matched_gold)
        self.assertTrue(env.call(business[2]['api_name'], business[2]['input']).matched_gold)
        self.assertTrue(env.call(business[1]['api_name'], business[1]['input']).matched_gold)
        self.assertTrue(env.success())

    def test_safe_arithmetic_equivalence_and_unsafe_input(self):
        self.assertEqual(arithmetic_value('10 + 20 + 30'), arithmetic_value('(10+20+30)'))
        self.assertNotEqual(arithmetic_value('10+20'), arithmetic_value('10+21'))
        for text in ["__import__('os').system('echo unsafe')", '2**1000000', 'True', '1/0']:
            with self.assertRaises((ValueError, ArithmeticError)):
                arithmetic_value(text)

    def test_wrong_reference_formula_does_not_overrule_visible_like_counts(self):
        env=APIBankMockEnv(self.tasks[27])
        for step in self.tasks[27]['apis']:
            if step['api_name'] not in ('Calculator','ToolSearcher'):
                self.assertTrue(env.call(step['api_name'],step['input']).matched_gold)
        self.assertTrue(env.call('Calculator',{'formula':'70+80+90'}).matched_gold)

    def test_probability_and_argument_validation(self):
        action = {'api_name': 'X', 'arguments': {'id': 1}}
        with self.assertRaises(ValueError):
            parse_verifier('{"api_suitable":true,"arguments":{},"confidence":0.8}', action)
        with self.assertRaises(ValueError):
            parse_verifier('{"api_suitable":true,"arguments":{},"confidence":NaN}', action)

    def test_ties_do_not_get_an_ordering_advantage(self):
        scores=np.array([0.8,0.8,0.8,0.8,0.8])
        labels=np.array([1,1,0,0,0])
        self.assertAlmostEqual(capture(scores,labels,.2),.2)
        _,risk=tied_risk(scores,labels)
        np.testing.assert_allclose(risk,.6)
        np.testing.assert_allclose(tied_risk(scores,labels[::-1])[1],risk)

    def test_known_json_wrapper_defect_can_be_repaired_without_guessing_values(self):
        text='{"api_suitable":true,"arguments":{"id":{"status":"supported","evidence":"ID 2"}},{"confidence":0.8}}'
        obj, features=parse_verifier(text,{'arguments':{'id':2}})
        self.assertEqual(features['verifier'],.8)
        self.assertIn('_format_repaired',obj)
        with self.assertRaises(ValueError):
            parse_verifier(text.replace('0.8','1.8'),{'arguments':{'id':2}})

    def test_fitted_models_are_independent_of_test_labels(self):
        scores=[]
        for flip_test in (False,True):
            with tempfile.TemporaryDirectory() as folder:
                out=Path(folder)
                split={'dev':[f't{i}'for i in range(6)],'test':['t6']}
                (out/'split.json').write_text(json.dumps(split))
                rows=[]
                for ti in range(7):
                    for y in [0,1]:
                        rows.append({'sample_id':f't{ti}-s{y}','state_id':f't{ti}-g{y}','task_id':f't{ti}',
                                     'label':{'y':1-y if flip_test and ti==6 else y,'reason':'semantic_match'},
                                     'features':{'logprob':.6+.1*y,'verifier':.2+.6*y,'grounding':float(y),'support_ratio':float(y)}})
                (out/'labeled.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows))
                (out/'states.jsonl').write_text(''.join(json.dumps({'state_id':r['state_id'],'task_id':r['task_id']})+'\n'for r in rows))
                with contextlib.redirect_stdout(io.StringIO()):fit_confidence(out)
                bundle=joblib.load(out/'frozen_models.joblib')
                scores.append({name:est.predict_proba([[.4,.4,.4]] if name=='fusion'else [[.4]])[0,1]
                               for name,est in bundle['models'].items()})
        self.assertEqual(scores[0],scores[1])

    def test_no_natural_errors_does_not_produce_a_fake_calibrator(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            (out/'split.json').write_text(json.dumps({'dev':['a'],'test':['b']}))
            row={'task_id':'a','state_id':'a-g0','sample_id':'a-s0',
                 'label':{'y':1,'reason':'semantic_match'},'features':{'verifier':.8}}
            (out/'states.jsonl').write_text(json.dumps({'task_id':'a','state_id':'a-g0'})+'\n')
            (out/'labeled.jsonl').write_text(json.dumps(row)+'\n')
            with contextlib.redirect_stdout(io.StringIO()):fit_confidence(out)
            bundle=joblib.load(out/'frozen_models.joblib')
            self.assertEqual(bundle['models'],{})
            self.assertEqual(json.loads((out/'frozen_model_spec.json').read_text())['status'],'insufficient_label_diversity')

    def test_prepared_protocol_has_no_current_gold_in_model_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):prepare(folder)
            states = read_jsonl(Path(folder) / 'states.jsonl')
            oracles = {s['state_id']: s for s in read_jsonl(Path(folder) / 'oracle.jsonl')}
            self.assertEqual(len(states), 120)
            split = json.loads((Path(folder) / 'split.json').read_text())
            self.assertFalse(set(split['dev']) & set(split['test']))
            self.assertEqual(len(split['test']), 20)
            first = next(s for s in states if s['state_id'] == 'l3-007-g01')
            self.assertEqual(first['history'], [])
            self.assertFalse({'gold', 'choices', 'reference_index', 'label'} & set(first))
            # A future clothing API with guessed hidden output cannot be a correct current step.
            fake = {'action': {'api_name': 'ClothingRecommendation', 'arguments': {
                'temperature': 5, 'humidity': 0.9, 'weather_conditions': 'Rainy'}}, 'tool_call_count': 1}
            self.assertEqual(label_candidate(first, oracles[first['state_id']], fake)['y'], 0)
            update=next(s for s in states if s['state_id']=='l3-045-g01')
            direct={'action':{'api_name':'PersonalInfoUpdate','arguments':{
                'username':'John','password':'123456','address':'123 Main St'}},'tool_call_count':1}
            self.assertEqual(label_candidate(update,oracles[update['state_id']],direct)['y'],1)


if __name__ == '__main__':
    unittest.main()
