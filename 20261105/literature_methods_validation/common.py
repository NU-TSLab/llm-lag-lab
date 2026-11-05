"""Shared, read-only adapters to existing feature extraction and classifiers."""
from pathlib import Path
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import sys,json,time
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,f1_score,log_loss

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'))
import analyze as a
LABELS=np.array(['低','中','高'])
START=time.monotonic()
def log(s): print(f'{time.monotonic()-START:.1f}s {s}',flush=True)
def save(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(frame).to_csv(path,index=False,encoding='utf-8-sig')
def dump(obj,path):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def initialize():
    a.r.init();g=a.r.G
    v,qc=a.r.features(a.WIN)
    assert v is not None
    meta=g['d'].drop_duplicates('participant_id').set_index('participant_id').sort_index()
    return g,v[g['aidx']],v[g['nidx']],meta
def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);pred=LABELS[p.argmax(1)];cm=confusion_matrix(y,pred,labels=LABELS)
    one=np.eye(3)[[list(LABELS).index(t) for t in y]]
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),
                macro_f1=float(f1_score(y,pred,labels=LABELS,average='macro',zero_division=0)),
                middle_recall=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else None,
                log_loss=float(-np.log(np.maximum((one*p).sum(1),1e-12)).mean()),brier=float(((one-p)**2).sum(1).mean()),
                confusion_matrix=json.dumps(cm.tolist()))
def splits(meta,scope):
    ids=meta.index.tolist();old=meta.index[meta.cohort=='old20'].tolist()
    if scope=='old20_to_new8':return [(old,[x for x in ids if x not in old])]
    pop=old if scope=='old20_LOPO' else ids
    return [([x for x in pop if x!=pid],[pid]) for pid in pop]
def probrows(scope,method,ids,p,meta,**extra):
    return [dict(scope=scope,method=method,participant_id=pid,cohort=meta.loc[pid,'cohort'],
        truth=meta.loc[pid,'true_label'],predicted=LABELS[pp.argmax()],
        p_low=float(pp[0]),p_mid=float(pp[1]),p_high=float(pp[2]),**extra) for pid,pp in zip(ids,p)]
def summarize(frame):
    rows=[]
    for (scope,method),z in frame.groupby(['scope','method'],sort=False):
        rows.append(dict(scope=scope,method=method,**metrics(z.truth,z[['p_low','p_mid','p_high']].to_numpy())))
    return pd.DataFrame(rows)
