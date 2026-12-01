#!/usr/bin/env python
"""Fit on development tasks, freeze models, and evaluate an untouched internal holdout."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step_confidence import read_jsonl, write_json, write_jsonl

FEATURES = {'logprob_platt': ['logprob'], 'verifier_platt': ['verifier'],
            'grounding_platt': ['grounding'],
            'fusion': ['verifier', 'support_ratio', 'logprob']}


def matrix(rows, names):
    return np.array([[np.nan if r['features'].get(k) is None else r['features'][k]
                      for k in names] for r in rows], dtype=float)


def model():
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def tied_risk(p, y):
    """Expected risk at each coverage under random ordering inside exact score ties."""
    order = np.argsort(-p, kind='stable')
    scores, errs = p[order], 1-y[order]
    risks=[]
    i=0
    previous_errors=0.0
    while i<len(y):
        j=i+1
        while j<len(y) and scores[j] == scores[i]: j+=1
        mean_error=float(errs[i:j].mean())
        for k in range(1,j-i+1): risks.append((previous_errors+k*mean_error)/(i+k))
        previous_errors += float(errs[i:j].sum())
        i=j
    return np.arange(1,len(y)+1)/len(y), np.array(risks)


def capture(p, y, budget=0.2):
    if not (1-y).sum(): return None
    remaining=budget*len(y)
    detected=0.0
    for score in sorted(set(p)):
        idx=p==score
        fraction=min(1.0,max(0.0,remaining/int(idx.sum())))
        detected+=fraction*float((1-y[idx]).sum())
        remaining-=min(remaining,int(idx.sum()))
        if remaining<=0: break
    return detected/float((1-y).sum())


def metrics(p, y):
    p=np.clip(np.asarray(p,dtype=float),0,1)
    y=np.asarray(y,dtype=int)
    result={'n':len(y),'correct':int(y.sum()),'errors':int((1-y).sum()),
            'AUROC':None,'error_AUPRC':None,'Brier':None,'NLL':None,'ECE':None,
            'AURC':None,'error_capture_at_20pct':None}
    if not len(y): return result
    q=np.clip(p,1e-6,1-1e-6)
    result['Brier']=float(np.mean((p-y)**2))
    result['NLL']=float(np.mean(-y*np.log(q)-(1-y)*np.log(1-q)))
    ece=0.0
    bins=[]
    for i in range(5):
        mask=(p>=i/5)&((p<(i+1)/5) if i<4 else (p<=1))
        n=int(mask.sum())
        if n:
            avg,acc=float(p[mask].mean()),float(y[mask].mean())
            ece+=n/len(y)*abs(avg-acc)
            bins.append({'lo':i/5,'hi':(i+1)/5,'n':n,'confidence':avg,'accuracy':acc})
    result['ECE']=ece
    result['bins']=bins
    if len(set(y))==2:
        result['AUROC']=float(roc_auc_score(y,p))
        result['error_AUPRC']=float(average_precision_score(1-y,1-p))
    result['AURC']=float(tied_risk(p,y)[1].mean())
    result['error_capture_at_20pct']=capture(p,y)
    return result


def bootstrap(predictions,y,tasks,n_boot=1000):
    rng=np.random.default_rng(20261015)
    groups=sorted(set(tasks))
    indices={g:np.flatnonzero(tasks==g) for g in groups}
    samples={name:{k:[] for k in ['AUROC','Brier','error_capture_at_20pct']} for name in predictions}
    deltas={name:[] for name in predictions if name!='logprob_raw'}
    for _ in range(n_boot):
        idx=np.concatenate([indices[g] for g in rng.choice(groups,len(groups),replace=True)])
        yy=y[idx]
        base_auc=float(roc_auc_score(yy,predictions['logprob_raw'][idx])) if len(set(yy))==2 else None
        for name,p in predictions.items():
            pp=p[idx]
            auc=float(roc_auc_score(yy,pp)) if len(set(yy))==2 else None
            values={'AUROC':auc,'Brier':float(np.mean((pp-yy)**2)),
                    'error_capture_at_20pct':capture(pp,yy)}
            for key,value in values.items():
                if value is not None: samples[name][key].append(value)
            if name in deltas and auc is not None: deltas[name].append(auc-base_auc)
    result={}
    for name,stats in samples.items():
        result[name]={}
        for key,values in stats.items():
            result[name][key]={'ci95':np.quantile(values,[.025,.975]).tolist() if values else None,
                               'valid_resamples':len(values),'total_resamples':n_boot}
        if name in deltas:
            values=deltas[name]
            result[name]['AUROC_difference_vs_logprob']={
                'ci95':np.quantile(values,[.025,.975]).tolist() if values else None,
                'valid_resamples':len(values),'total_resamples':n_boot}
    return result


def eligible(rows):
    return [r for r in rows if r['label']['y'] is not None]


def protocol_hashes(out):
    return {name:hashlib.sha256((out/name).read_bytes()).hexdigest()
            for name in ['states.jsonl','oracle.jsonl','protocol_amendments.json'] if (out/name).exists()}


def fit(out):
    path=out/'frozen_models.joblib'
    if path.exists(): raise ValueError('Models already frozen; use a new run directory for refitting')
    split=json.loads((out/'split.json').read_text())
    collected=[r for r in read_jsonl(out/'labeled.jsonl') if r['task_id'] in split['dev']]
    expected={s['state_id'] for s in read_jsonl(out/'states.jsonl') if s['task_id'] in split['dev']}
    amendments=out/'protocol_amendments.json'
    if amendments.exists():
        expected-={sid for item in json.loads(amendments.read_text()) for sid in item.get('state_ids',[])}
    if expected-set(r['state_id'] for r in collected):
        raise ValueError('Development collection is incomplete; refusing premature model freezing')
    if any(r['label']['reason']=='free_text_review' and r['label']['y'] is None for r in collected):
        raise ValueError('Development email labels still need score-blind review')
    rows=eligible(collected)
    if set(r['task_id'] for r in rows)-set(split['dev']): raise AssertionError('Split contamination')
    y=np.array([r['label']['y'] for r in rows])
    if len(set(y))<2:
        if not len(y): raise ValueError('No labeled development calls')
        # Do not fabricate a discriminative fit when natural errors are absent.
        # Freeze only the empirical-prior baseline so the held-out diagnostic
        # can still be completed, and clearly record that calibration is not identified.
        bundle={'models':{},'constant':float(y.mean()),'primary':'constant','features':FEATURES}
        joblib.dump(bundle,path)
        spec={'primary':'constant','status':'insufficient_label_diversity',
              'protocol_hashes':protocol_hashes(out),
              'selection':'No discriminative calibrator fitted: only one development label class.',
              'dev_n':len(rows),'dev_errors':int((1-y).sum()),'dev_tasks':len(set(r['task_id']for r in rows)),
              'features':FEATURES,'dev_oof_metrics':{},'coefficients':{},
              'split_sha256':hashlib.sha256((out/'split.json').read_bytes()).hexdigest(),
              'dev_labels_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}
        write_json(out/'frozen_model_spec.json',spec)
        print(json.dumps(spec,ensure_ascii=False,indent=2))
        return
    groups=np.array([r['task_id'] for r in rows])
    fitted={}
    oof={name:np.full(len(rows),np.nan) for name in FEATURES}
    for train,valid in GroupKFold(n_splits=3).split(np.zeros(len(rows)),y,groups):
        if len(set(y[train]))<2: continue
        for name,features in FEATURES.items():
            xx=matrix(rows,features)
            est=model().fit(xx[train],y[train])
            oof[name][valid]=est.predict_proba(xx[valid])[:,1]
    dev_metrics={}
    for name,features in FEATURES.items():
        fitted[name]=model().fit(matrix(rows,features),y)
        mask=np.isfinite(oof[name])
        dev_metrics[name]=metrics(oof[name][mask],y[mask])
    # Predeclared development selection criterion: lowest grouped OOF Brier.
    valid_methods=[name for name in FEATURES if np.isfinite(oof[name]).all()]
    primary=min(valid_methods,key=lambda n:dev_metrics[n]['Brier']) if valid_methods else 'verifier_platt'
    bundle={'models':fitted,'constant':float(y.mean()),'primary':primary,'features':FEATURES}
    joblib.dump(bundle,path)
    coefficients={}
    for name,est in fitted.items():
        lr=est[-1]
        coefficients[name]={'scaled_feature_coefficients':lr.coef_[0].tolist(),'intercept':float(lr.intercept_[0])}
    spec={'primary':primary,'selection':'lowest three-fold task-grouped development OOF Brier; no test selection',
          'protocol_hashes':protocol_hashes(out),
          'dev_n':len(rows),'dev_errors':int((1-y).sum()),'dev_tasks':len(set(groups)),
          'features':FEATURES,'dev_oof_metrics':dev_metrics,'coefficients':coefficients,
          'split_sha256':hashlib.sha256((out/'split.json').read_bytes()).hexdigest(),
          'dev_labels_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
          'note':'Coefficients apply after imputation/standardization; serialized pipeline is authoritative.'}
    write_json(out/'frozen_model_spec.json',spec)
    write_jsonl(out/'dev_oof_predictions.jsonl',[{'sample_id':r['sample_id'],'y':int(y[i]),
        'predictions':{name:float(values[i]) if np.isfinite(values[i]) else None for name,values in oof.items()}}
        for i,r in enumerate(rows)])
    print(json.dumps({'primary':primary,'dev_samples':len(rows),'dev_errors':int((1-y).sum()),
                      'dev_oof':{n:{k:m[k] for k in ['AUROC','Brier','n']} for n,m in dev_metrics.items()}},indent=2))


def evaluate(out,n_boot):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    split=json.loads((out/'split.json').read_text())
    spec=json.loads((out/'frozen_model_spec.json').read_text())
    if spec.get('protocol_hashes')!=protocol_hashes(out):
        raise ValueError('Reference states or labeling protocol changed after freezing')
    if spec['split_sha256']!=hashlib.sha256((out/'split.json').read_bytes()).hexdigest():
        raise ValueError('Task split changed after model freezing')
    bundle=joblib.load(out/'frozen_models.joblib')
    all_rows=read_jsonl(out/'labeled.jsonl')
    dev_rows=[r for r in eligible(all_rows) if r['task_id'] in split['dev']]
    if spec['dev_labels_sha256']!=hashlib.sha256(json.dumps(dev_rows,sort_keys=True).encode()).hexdigest():
        raise ValueError('Development labels changed after freezing; use a new experiment version')
    test=[r for r in all_rows if r['task_id'] in split['test']]
    labeled=eligible(test)
    # A common complete-case subset for fair raw-score comparison; probability
    # models additionally report all labeled actions with imputation.
    rows=[r for r in labeled if r['features'].get('logprob') is not None
          and r['features'].get('verifier') is not None]
    if not rows: raise ValueError('No paired test samples')
    y=np.array([r['label']['y'] for r in rows])
    predictions={'constant':np.full(len(rows),bundle['constant']),
                 'logprob_raw':matrix(rows,['logprob'])[:,0],
                 'verifier_raw':matrix(rows,['verifier'])[:,0]}
    if all(r['features'].get('grounding') is not None for r in rows):
        predictions['grounding_raw']=matrix(rows,['grounding'])[:,0]
    for name,est in bundle['models'].items():
        predictions[name]=est.predict_proba(matrix(rows,FEATURES[name]))[:,1]
    comparisons={name:metrics(p,y) for name,p in predictions.items()}
    cis=bootstrap(predictions,y,np.array([r['task_id'] for r in rows]),n_boot)
    all_labeled_metrics={}
    if labeled:
        yy=np.array([r['label']['y'] for r in labeled])
        for name,est in bundle['models'].items():
            all_labeled_metrics[name]=metrics(est.predict_proba(matrix(labeled,FEATURES[name]))[:,1],yy)
    costs=Counter()
    calls=Counter()
    for row in all_rows:
        for call in row['calls']:
            calls[call['kind']]+=1
            for key in ['prompt_tokens','completion_tokens','total_tokens']:
                costs[key]+=call.get('usage',{}).get(key,0)
    report={'protocol':'reference-prefix-v1','primary':bundle['primary'],
            'fit_status':spec.get('status','discriminative_models_fitted'),
            'test_collected':len(test),'test_labeled':len(labeled),'paired_test_n':len(rows),
            'test_label_reasons':dict(Counter(r['label']['reason'] for r in test)),
            'test_tasks':len(set(r['task_id'] for r in rows)),
            'test_missing':{k:sum(r['features'].get(k) is None for r in test) for k in ['logprob','verifier']},
            'comparisons':comparisons,'task_bootstrap':cis,'all_labeled_metrics':all_labeled_metrics,
            'cost_all_collected_samples':dict(costs),'model_requests':dict(calls),
            'limits':['Correct reference prefixes; not online task completion.',
                      'Internal holdout on previously inspected benchmark tasks.',
                      'Small number of natural errors; task-level confidence intervals may be wide.']}
    write_json(out/'evaluation.json',report)
    write_jsonl(out/'test_predictions.jsonl',[{'sample_id':r['sample_id'],'task_id':r['task_id'],'y':int(y[i]),
        'predictions':{name:float(p[i]) for name,p in predictions.items()}} for i,r in enumerate(rows)])
    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    display=['constant','logprob_raw','verifier_raw',bundle['primary']]
    for name in dict.fromkeys(display):
        p=predictions[name]
        bins=comparisons[name]['bins']
        axes[0].plot([b['confidence'] for b in bins],[b['accuracy'] for b in bins],marker='o',label=name)
        cov,risk=tied_risk(p,y)
        axes[1].plot(cov,risk,label=name)
    axes[0].plot([0,1],[0,1],'k--',alpha=.4)
    axes[0].set(xlabel='Predicted correctness',ylabel='Observed correctness',title=f'Reliability (n={len(y)}, errors={int((1-y).sum())})',xlim=(0,1),ylim=(0,1))
    axes[1].set(xlabel='Accepted coverage',ylabel='Expected error rate',title='Risk / coverage (ties averaged)')
    for label in [0,1]:
        axes[2].hist(predictions['verifier_raw'][y==label],bins=np.linspace(0,1,11),alpha=.5,label=f'y={label}')
    axes[2].set(xlabel='Verifier confidence',ylabel='Count',title='Raw semantic signal')
    for ax in axes: ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'confidence_evaluation.png',dpi=170);plt.close(fig)
    def fmt(x): return '不可估计' if x is None else f'{x:.3f}'
    lines=['# 步骤级置信度实验报告','',f"主方法（在开发集冻结）：`{bundle['primary']}`。",'',
           f"留出集采集 {len(test)} 个候选，获得 {len(labeled)} 个明确调用标签；共同可比子集 {len(rows)} 个，错误 {(1-y).sum()} 个。",'',
           '| 方法 | AUROC | Brier | ECE | 20%预算错误捕获率 |','| --- | ---: | ---: | ---: | ---: |']
    if spec.get('status')=='insufficient_label_diversity':
        lines[2:2]=['**开发调用标签只有一个类别，因此未拟合判别校准器；constant 只是开发集正确率基线。**','']
    for name,m in comparisons.items():
        lines.append(f"| {name} | {fmt(m['AUROC'])} | {fmt(m['Brier'])} | {fmt(m['ECE'])} | {fmt(m['error_capture_at_20pct'])} |")
    lines+=['','完整指标、按任务 bootstrap 的区间、缺失率、分箱数量和成本见 `evaluation.json`。',
            '','使用正确参考历史，不代表在线任务成功率，也未验证递归能力提升。',
            '现有任务此前已被分析，结果属于内部留出评估。若错误很少，AUROC 点估计与校准结果都应谨慎解释。',
            '','![评估图](confidence_evaluation.png)']
    (out/'实验报告.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({n:{k:m[k] for k in ['n','errors','AUROC','Brier','ECE']} for n,m in comparisons.items()},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['fit','evaluate'])
    parser.add_argument('--out-dir',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/confidence_v1')
    parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    if args.command=='fit':fit(args.out_dir)
    else:evaluate(args.out_dir,args.bootstrap)


if __name__=='__main__': main()
