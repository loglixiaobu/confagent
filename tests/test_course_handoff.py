import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from confidence_runtime import calibrate_consistency
from evaluate_course_delivery import evaluate
from build_stage1_handoff import build
from minimal_validation_data import file_sha, write_lines
from reproduce_handoff_metrics import verify
from review_course_delivery import task_review_input, validate_review

ROOT=Path(__file__).resolve().parents[1]


class CoursePipelineTests(unittest.TestCase):
    def test_review_input_excludes_scores_and_original_labels(self):
        task={'requirement':'test','api_documents':[]}
        step={'step_id':1,'action':{'api_name':'A','arguments':{}},'observation':{'x':1},
              'confidence':{'p_correct':.1},'raw_logprobs':{'geo_mean_prob':.01},'y':0}
        value=task_review_input(task,[step],{'stop_reason':'final_answer','final_response':None})
        text=json.dumps(value)
        for field in ('confidence','logprobs','p_correct','geo_mean_prob','"y"'):
            self.assertNotIn(field,text)

    def test_review_rejects_missing_steps_and_nonbinary_labels(self):
        good={'calls':[{'step_id':1,'y':1,'reason':'supported'}],
              'task_complete':False,'category':'premature_stop','task_reason':'not delivered'}
        validate_review(good,[1])
        with self.assertRaises(ValueError):validate_review(good,[1,2])
        bad=copy.deepcopy(good);bad['calls'][0]['y']='unknown'
        with self.assertRaises(ValueError):validate_review(bad,[1])

    def test_end_to_end_metrics_and_portable_package(self):
        # A synthetic CPU fixture; never written to the real experiment output.
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)/'experiment';out.mkdir()
            model=json.loads((ROOT/'outputs/confidence_delivery_v2/calibrator.json').read_text())
            def save(name,value):(out/name).write_text(json.dumps(value))
            save('calibrator.json',model);save('calibrator_legacy.json',model)
            tids=[f'synthetic-{i}' for i in range(20)]
            save('validation_protocol.json',{'selected_task_ids':tids,'comparison_budget':{'fraction':.2,'tie_seed':20261023}})
            save('run_manifest.json',{'calibrator_sha256':file_sha(out/'calibrator.json'),
                'protocol_sha256':file_sha(out/'validation_protocol.json')})
            save('collection_complete.json',{'complete':True})
            write_lines(out/'development_rows.jsonl',[{'task_id':'dev','step_id':1,'y':1,'raw_consistency':1}])
            steps=[];labels=[];trajectories=[];outcomes=[]
            for i,tid in enumerate(tids):
                raw=(i%4)/3;y=int(i%4!=0)
                steps.append({'task_id':tid,'step_id':1,'confidence':calibrate_consistency(raw,model),
                    'raw_logprobs':{'available':True,'degenerate':False,'geo_mean_prob':.9 if y else .2},'observation':{'value':1}})
                labels.append({'task_id':tid,'step_id':1,'y':y,'reason':'fixture'})
                trajectories.append({'task_id':tid,'stop_reason':'final_answer','final_response':None})
                outcomes.append({'task_id':tid,'task_complete':bool(y),'category':'completed' if y else 'premature_stop','reason':'fixture'})
            for name,rows in [('validation_steps.jsonl',steps),('reviewed_labels.jsonl',labels),
                              ('validation_trajectories.jsonl',trajectories),('task_outcomes.jsonl',outcomes),
                              ('validation_requests.jsonl',[{'kind':'primary','response':{'usage':{'total_tokens':10}}}])]:
                write_lines(out/name,rows)
            save('label_review.json',{'fixture':True})
            evaluate(out)
            result=verify(out)
            self.assertTrue(result['matched_saved_metrics'])
            self.assertEqual(result['signals']['logprob']['AUROC'],1.)
            build(out,Path(temporary)/'handoff_stage1')
            self.assertTrue((Path(temporary)/'第一阶段交接包.zip').is_file())


if __name__=='__main__':unittest.main()
