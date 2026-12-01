#!/usr/bin/env python
"""Supplementary paired parameter-corruption test, never a natural-error benchmark."""
import argparse
import copy
import json
from pathlib import Path

import httpx
import joblib
import numpy as np
from openai import OpenAI

from step_confidence import (ROOT, VERIFIER_PROMPT, ConservativeGuard, label_candidate,
                             literal_grounding, parse_verifier, read_jsonl, request, write_json, write_jsonl)
from evaluate_step_confidence import metrics, model


def alternatives(key,value):
    """Deterministic, schema-valid single-field mutations; never hallucinated labels."""
    if isinstance(value,bool): return []
    if isinstance(value,(int,float)): return [value+1,value+100]
    if isinstance(value,list):
        if value and isinstance(value[0],str):
            return [['Documentary' if value[0]!='Documentary' else 'Animation']+value[1:]]
        return []
    if not isinstance(value,str) or key=='content': return []
    if key=='formula': return ['('+value+')+1']
    if key=='recipient': return ['other_'+value]
    if key in ('user_name','username','member_name'): return ['Alice','Bob','John','Mary']
    if key=='organization': return ['Alibaba','Tencent','Different Organization']
    if key=='occupation': return ['Software Engineer','Doctor']
    if key=='address': return ['999 Different St']
    if key=='destination': return ['Tokyo','London']
    if key=='source': return ['Paris','Tokyo']
    if key=='password': return ['incorrect_password']
    return [value+'_different']


def pairs(out,partition):
    states={s['state_id']:s for s in read_jsonl(out/'states.jsonl')}
    oracles={s['state_id']:s for s in read_jsonl(out/'oracle.jsonl')}
    split=json.loads((out/'split.json').read_text())
    rows=[r for r in read_jsonl(out/'labeled.jsonl') if r['task_id'] in split[partition]
          and r['label']['y']==1 and r['features'].get('verifier') is not None]
    selected=[]
    for family in range(10):
        used=set()
        for row in sorted(rows,key=lambda r:r['sample_id']):
            if row['family']!=family or row['task_id'] in used: continue
            action=row['action']
            found=None
            for key,value in action['arguments'].items():
                for replacement in alternatives(key,value):
                    if replacement==value: continue
                    mutated=copy.deepcopy(action);mutated['arguments'][key]=replacement
                    trial={**row,'action':mutated,'tool_call_count':1}
                    decision=label_candidate(states[row['state_id']],oracles[row['state_id']],trial)
                    if decision['y']==0 and decision['reason']=='argument_mismatch':
                        found={'pair_id':row['sample_id']+'-corruption','partition':partition,
                               'task_id':row['task_id'],'state_id':row['state_id'],
                               'positive_score':row['features']['verifier'],'positive_action':action,
                               'negative_action':mutated,'mutated_field':key,
                               'positive_grounding':literal_grounding(action,states[row['state_id']]),
                               'negative_grounding':literal_grounding(mutated,states[row['state_id']]),
                               'label_provenance':'deterministic one-field corruption; offline reference check',
                               'negative_label':0}
                        break
                if found: break
            if found:
                selected.append(found);used.add(row['task_id'])
            if len(used)==2:break
    return states,selected


def collect(out,partition):
    states,selected=pairs(out,partition)
    target=out/f'stress_{partition}.jsonl'
    done={r['pair_id'] for r in read_jsonl(target)}
    clients=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',max_retries=0,
                    http_client=httpx.Client(trust_env=False,timeout=240)) for port in [18000,18001]]
    guard=ConservativeGuard(out,cooldown=10,pause_at=60,resume_at=50)
    for i,pair in enumerate(selected):
        if pair['pair_id'] in done:continue
        state=states[pair['state_id']]
        payload={'requirement':state['requirement'],'api_documents':state['api_documents'],
                 'history':state['history'],'proposed_call':pair['negative_action']}
        pair['calls']=[]
        for attempt in range(2):
            try:
                response=request(clients[i%2],dict(model='Qwen3-8B',messages=[
                    {'role':'system','content':VERIFIER_PROMPT},
                    {'role':'user','content':json.dumps(payload,ensure_ascii=False)}],
                    temperature=0,max_tokens=768,seed=20261015+i+attempt,
                    extra_body={'chat_template_kwargs':{'enable_thinking':False}}),
                    pair['calls'],'stress_verify',guard)
                raw=response.choices[0].message.content or ''
                pair.setdefault('raw',[]).append(raw)
                parsed,features=parse_verifier(raw,pair['negative_action'])
                pair['negative_score']=features['verifier'];pair['verifier_output']=parsed
                break
            except (ValueError,KeyError,TypeError) as exc:pair['parse_error']=str(exc)
        with target.open('a') as f:f.write(json.dumps(pair,ensure_ascii=False)+'\n')
        print(f"{partition} {i+1}/{len(selected)} {pair['pair_id']} score={pair.get('negative_score')}",flush=True)


def fit(out):
    path=out/'stress_platt.joblib'
    if path.exists():raise ValueError('Stress calibrator already frozen')
    rows=[r for r in read_jsonl(out/'stress_dev.jsonl') if 'negative_score'in r]
    scores=np.array([v for r in rows for v in [r['positive_score'],r['negative_score']]])
    y=np.tile([1,0],len(rows))
    estimator=model().fit(scores.reshape(-1,1),y)
    joblib.dump(estimator,path)
    grounding=np.array([v for r in rows for v in [r['positive_grounding'],r['negative_grounding']]])
    joblib.dump(model().fit(grounding.reshape(-1,1),y),out/'stress_grounding_platt.joblib')
    joblib.dump(model().fit(np.column_stack([scores,grounding]),y),out/'stress_fusion.joblib')
    write_json(out/'stress_frozen_spec.json',{'dev_pairs':len(rows),'cohort':[r['pair_id']for r in rows],
               'target':'balanced synthetic one-parameter corruption, not natural correctness',
               'selection':'Fixed comparisons: verifier Platt, literal-grounding Platt, two-feature logistic fusion. No test selection.',
               'features':{'stress_platt':['verifier'],'stress_grounding_platt':['literal_grounding'],
                           'stress_fusion':['verifier','literal_grounding']}})
    print('Frozen stress Platt calibrator on',len(rows),'development pairs')


def evaluate(out):
    rows=[r for r in read_jsonl(out/'stress_test.jsonl') if 'negative_score'in r]
    scores=np.array([v for r in rows for v in [r['positive_score'],r['negative_score']]])
    y=np.tile([1,0],len(rows))
    estimator=joblib.load(out/'stress_platt.joblib')
    p=estimator.predict_proba(scores.reshape(-1,1))[:,1]
    grounding=np.array([v for r in rows for v in [r['positive_grounding'],r['negative_grounding']]])
    gp=joblib.load(out/'stress_grounding_platt.joblib').predict_proba(grounding.reshape(-1,1))[:,1]
    fp=joblib.load(out/'stress_fusion.joblib').predict_proba(np.column_stack([scores,grounding]))[:,1]
    result={'test_pairs':len(rows),'raw':metrics(scores,y),'platt':metrics(p,y),
            'cheap_literal_grounding':metrics(grounding,y),
            'grounding_platt':metrics(gp,y),'fusion':metrics(fp,y),
            'constant':metrics(np.full(len(y),.5),y),
            'warning':'Supplementary balanced synthetic corruptions only. This AUROC is not an API-Bank natural-error AUROC. Calibrated probabilities apply to this constructed distribution.'}
    rng=np.random.default_rng(20261015)
    aucs=[]
    for _ in range(1000):
        idx=np.concatenate([np.array([2*i,2*i+1]) for i in rng.integers(0,len(rows),len(rows))])
        aucs.append(metrics(scores[idx],y[idx])['AUROC'])
    result['raw_AUROC_pair_bootstrap_ci95']=np.quantile(aucs,[.025,.975]).tolist()
    write_json(out/'stress_evaluation.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ['raw','platt','grounding_platt','fusion']:
        bins=result[name]['bins']
        axes[0].plot([b['confidence']for b in bins],[b['accuracy']for b in bins],marker='o',label=name)
    axes[0].plot([0,1],[0,1],'k--',alpha=.4)
    axes[0].set(xlabel='Predicted correctness',ylabel='Observed correctness',title='Synthetic pairs: reliability',xlim=(0,1),ylim=(0,1))
    axes[1].hist(scores[y==1],bins=np.linspace(0,1,11),alpha=.6,label='Original valid calls')
    axes[1].hist(scores[y==0],bins=np.linspace(0,1,11),alpha=.6,label='Controlled corruptions')
    axes[1].set(xlabel='Raw verifier confidence',ylabel='Count',title='Supplementary stress test only')
    for ax in axes:ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'stress_evaluation.png',dpi=170);plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['collect-dev','fit','collect-test','evaluate'])
    parser.add_argument('--out-dir',type=Path,default=ROOT/'outputs/confidence_v1')
    args=parser.parse_args()
    if args.command.startswith('collect'):collect(args.out_dir,args.command.split('-')[1])
    elif args.command=='fit':fit(args.out_dir)
    else:evaluate(args.out_dir)
