"""32人の探索的なテキスト・後段融合比較。新規の出力ディレクトリのみ許可する。"""
from pathlib import Path
from itertools import combinations, permutations
import os, sys, json, importlib.metadata as md
os.umask(0o077)
ROOT=Path(__file__).resolve().parent
OUT=ROOT/sys.argv[1]
assert OUT.resolve().parent==ROOT
OUT.mkdir()
T=OUT/'tables'
F=OUT/'figures'
for p in (T,F,OUT/'cache'): p.mkdir()
os.environ['MPLCONFIGDIR']=str(OUT/'cache')
import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata, chi2, spearmanr
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0,str(ROOT.parent/'20261216_fusion_robustness'))
import core as c

def save(name,rows):
    pd.DataFrame(rows).to_csv(T/(name+'.csv'),index=False,encoding='utf-8-sig',mode='x')
def load(file): return pd.read_csv(ROOT.parent/file)
def holm(p):
    idx=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(np.array(p)[idx]*np.arange(len(p),0,-1)))[np.argsort(idx)]
def align(file):
    v=load(file)
    v=v.loc[v.question_id!='normal'].set_index(list(c.KEY.names),verify_integrity=True)
    assert len(v)==192
    return v.loc[c.KEY]
seed=20261221
seeds=list(range(seed,seed+10))
ids,y,K=c.IDS,c.Y,c.N
Q=c.votes(c.original_labels())
text=align('20261214_main_level_2/tables/original_features.csv')
dur=align('20261211_evidence/tables/duration_activity_chars.csv')
assert all(np.isfinite(np.asarray(a)).all() for a in (text[['sentence','vocab']],dur[['duration','activity']],c.AA,c.NN,Q))
assert text.has_text.all()
labels=c.LABEL
models=['text','A','B','C','AB','AC','BC','ABC']
parts=[['ABC'.index(i) for i in k] for k in models[1:]]
settings=dict(python=sys.version,versions={k:md.version(k) for k in ['pandas','numpy','scipy','matplotlib','scikit-learn']},
              splits=seeds,bootstrap=seed,swap=seed+1,shuffle=seed+2,effect=seed+3,lr=c.lr().get_params(),alpha=.8)
(OUT/'settings.json').write_text(json.dumps(settings,indent=2))
folds=[]
def fit(x,tr,te):
    rows=x.reshape(32,6,-1)
    m=c.lr().fit(rows[tr].reshape(len(tr)*6,-1),np.repeat(y[tr],6))
    p=m.predict_proba(rows[te].reshape(len(te)*6,-1)).reshape(len(te),6,3)
    return np.array([c.aggregate(r)[0] for r in p])
def run(key,splits):
    z=np.full((8,K,3),np.nan)
    z[0]=Q
    for j,(tr,te) in enumerate(splits):
        assert not set(tr)&set(te) and len(set(tr)|set(te))==K
        assert np.isnan(z[1:,te]).all()
        x=c.transform(c.correction(tr),c.trainmask(tr))[0]
        for m,cols in enumerate(parts,1): z[m,te]=.8*fit(x[:,cols],tr,te)+.2*Q[te]
        folds.append(dict(split=key,fold=j,train=' '.join(ids[tr]),test=' '.join(ids[te])))
    assert np.isfinite(z).all()
    return z
lopo=run('LOPO',[(tr,np.array([i])) for i,tr in enumerate(c.LOPO_TR)])
ref=load('20261215_core3_validity/results/predictions.csv').query('route=="lopo32" and mode!="audio"')
checks=[]
for m,key in enumerate(['text','T','L','R','TL','TR','LR','TLR']):
    r=ref.loc[ref.features==key].set_index('id',verify_integrity=True).loc[ids]
    err=abs(r[c.PROB].to_numpy()-lopo[m]).max()
    assert err<1e-10 and np.array_equal(labels[c.pick(lopo[m])],r.predicted) and np.array_equal(labels[y],r.truth)
    checks.append(dict(model=models[m],max_absolute_error=err,correct=int((c.pick(lopo[m])==y).sum())))
save('replay',checks)
print('Replay passed',checks,flush=True)
CV=[list(StratifiedKFold(5,shuffle=True,random_state=s).split(ids,y)) for s in seeds]
rep=np.stack([run(s,f) for s,f in zip(seeds,CV)])
save('splits',folds)

def derange(a,rng):
    while True:
        b=rng.permutation(a)
        if (a!=b).all():return b
def shuffled():
    rng=np.random.default_rng(seed+2)
    rows=[]; people=[]; assignments=[]
    for s,splits in zip(seeds,CV):
        z=np.full((100,K,3),np.nan)
        for j,(tr,te) in enumerate(splits):
            x=c.transform(c.correction(tr),c.trainmask(tr))[0].reshape(K,6,3)
            for b in range(100):
                donor=np.empty(K,int)
                for group in (tr,te):donor[group]=derange(group,rng)
                assert set(donor[tr])==set(tr) and set(donor[te])==set(te) and np.all(donor!=np.arange(K))
                assignments.append(dict(seed=s,fold=j,iteration=b,**dict(zip(ids,ids[donor]))))
                z[b,te]=.2*Q[te]+.8*fit(x[donor].reshape(-1,3),tr,te)
        for b,v in enumerate(z):
            p=c.pick(v)
            rows.append(dict(seed=s,iteration=b,**c.vals(y,p)[0]))
            people.extend(dict(seed=s,iteration=b,id=ids[i],truth=labels[y[i]],pred=labels[p[i]],**dict(zip(c.PROB,v[i]))) for i in range(K))
    save('shuffle_metrics',rows)
    save('shuffle_predictions',people)
    save('shuffle_donors',assignments)
    print('Shuffle complete',pd.DataFrame(rows).correct.describe(),flush=True)
np.savez_compressed(OUT/'scores.npz',lopo=lopo,rep=rep)
shuffled()
