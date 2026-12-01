#!/usr/bin/env python
"""Recompute probability metrics using Python's standard library only."""
import argparse
import json
import math
from pathlib import Path


def compute(rows, signal):
    data=[(r['y'],r[signal]) for r in rows if r.get(signal) is not None]
    n=len(data)
    if not n:return {'n':0,'AUROC':None,'Brier':None,'ECE':None}
    pos=[p for y,p in data if y]; neg=[p for y,p in data if not y]
    auc=(sum((p>q)+.5*(p==q) for p in pos for q in neg)/(len(pos)*len(neg))) if pos and neg else None
    brier=sum((p-y)**2 for y,p in data)/n
    ece=0.
    for i in range(5):
        selected=[(y,p) for y,p in data if i/5<=p and (p<(i+1)/5 or i==4 and p<=1)]
        if selected:ece+=abs(sum(p-y for y,p in selected))/n
    return {'n':n,'AUROC':auc,'Brier':brier,'ECE':ece}


def verify(directory):
    directory=Path(directory)
    rows=[json.loads(line) for line in (directory/'test_predictions.jsonl').read_text().splitlines()]
    expected=json.loads((directory/'metrics.json').read_text())
    results={}
    for signal in expected['signals']:
        actual=compute(rows,signal)
        for key,value in actual.items():
            target=expected['signals'][signal][key]
            if value is None or target is None:
                assert value is target,(signal,key,value,target)
            else:
                assert math.isclose(value,target,abs_tol=1e-9),(signal,key,value,target)
        results[signal]=actual
    return {'matched_saved_metrics':True,'signals':results}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(verify(args.results),ensure_ascii=False,indent=2))
