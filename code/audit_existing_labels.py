#!/usr/bin/env python
"""Diagnose old fixed calls at their original alignment; do not replay corrected trajectories."""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

from apibank_env import APIBankMockEnv, load_level3, numeric_equal
from step_confidence import ROOT, read_jsonl, write_json, write_jsonl


def main():
    out=ROOT/'outputs/confidence_v1'
    source=out/'source_before/apibank_env.py'
    spec=importlib.util.spec_from_file_location('legacy_apibank_audit',source)
    legacy=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=legacy
    spec.loader.exec_module(legacy)
    tasks=load_level3(str(ROOT/'data/api-bank'))
    numeric=Counter()
    changes=Counter()
    records=[]
    for trajectory in read_jsonl(ROOT/'results/traj_main_clean.jsonl'):
        ti=int(trajectory['task_id'].split('-')[-1])
        old=legacy.APIBankMockEnv(tasks[ti])
        corrected=APIBankMockEnv(tasks[ti])
        for step in trajectory['steps']:
            action=step['action_input']
            original=old.call(action['api_name'],action['arguments'])
            if original.matched_gold!=step['matched_gold']:
                raise ValueError('Cannot reproduce original labels; stop audit')
            decision=None
            all_numeric_equal=False
            if original.gold_args is not None:
                decision=corrected._compare_args(action['arguments'],original.gold_args,action['api_name'])[0]
                meta=corrected.tool_registry.get(action['api_name'],{}).get('input_parameters',{})
                all_numeric_equal=bool(original.mismatch_fields) and all(
                    meta.get(k,{}).get('type') in ('float','int','number','integer')
                    and numeric_equal(action['arguments'].get(k),original.gold_args.get(k))
                    for k in original.mismatch_fields)
                if not original.matched_gold and decision: changes[action['api_name']]+=1
                if not original.matched_gold and all_numeric_equal: numeric[action['api_name']]+=1
            records.append({'task_id':trajectory['task_id'],'step_id':step['step_id'],'family':ti//5,
                            'requirement':tasks[ti]['requirement'],'action':action,
                            'reference_arguments_at_original_alignment':original.gold_args,
                            'original_label':original.matched_gold,'relaxed_reference_agreement':decision,
                            'numeric_representation_only':all_numeric_equal,
                            'note':'Fixed-action diagnostic, not a corrected online trajectory'})
    write_jsonl(out/'legacy_label_audit.jsonl',records)
    # Pick two distinct calls per family, without consulting confidence scores.
    selected=[]
    for family in range(10):
        family_rows=[r for r in records if r['family']==family]
        seen=set()
        for row in family_rows:
            key=json.dumps(row['action'],sort_keys=True)
            if key in seen:continue
            seen.add(key);selected.append(row)
            if len(seen)==2:break
    write_jsonl(out/'audit_cases_20.jsonl',selected)
    summary={'original_steps':len(records),'numeric_representation_false_negatives':dict(numeric),
             'numeric_representation_total':sum(numeric.values()),
             'fixed_action_relaxed_reference_agreement_changes':dict(changes),
             'caveat':'Relaxed reference agreement is not independent semantic truth. Other ambiguous references are separately excluded.'}
    write_json(out/'legacy_audit_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
