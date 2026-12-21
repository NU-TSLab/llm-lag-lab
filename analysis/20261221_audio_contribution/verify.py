"""Independent arithmetic, split and block checks on written outputs."""
from pathlib import Path
import sys,os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from scipy.stats import binomtest
os.umask(0o077)
root=Path(__file__).resolve().parent
out=root/sys.argv[1]
assert out.resolve().parent==root
def read(name):return pd.read_csv(out/'tables'/(name+'.csv'))
s=read('splits')
d=read('shuffle_donors')
r=read('predictions')
p=read('people')
all_ids=set(p.id)
assert len(all_ids)==32 and len(s)==82 and len(d)==5000
for key,v in s.groupby('split'):
    assert sorted(' '.join(v.test).split())==sorted(all_ids)
    for row in v.itertuples():
        tr=set(row.train.split());te=set(row.test.split())
        assert tr|te==all_ids and tr.isdisjoint(te)
        if key=='LOPO':continue
        ds=d[(d.seed==int(key))&(d.fold==row.fold)]
        assert len(ds)==100
        for group in (tr,te):
            ix=sorted(group)
            a=ds[ix].to_numpy()
            assert (a!=ix).all() and (np.sort(a,axis=1)==ix).all()
assert len(r)==11*8*32 and not r.duplicated(['id','seed','model']).any()
for a in read('metrics').itertuples():
    b=r[(r.seed==a.seed)&(r.model==a.model)]
    assert (b.truth==b.pred).sum()==a.correct
    assert abs(f1_score(b.truth,b.pred,average='macro')-a.macro_f1)<1e-11
u=read('shuffle_predictions')
assert len(u)==32000
v=u.assign(hit=u.truth==u.pred).groupby(['seed','iteration']).hit.sum()
assert np.array_equal(v.to_numpy(),read('shuffle_metrics').correct)
for row in read('paired').query('design=="LOPO" and model!="text"').itertuples():
    assert abs(binomtest(int(row.mean_improved),int(row.mean_improved+row.mean_harmed)).pvalue-row.p)<1e-12
for ext in ['png','pdf']:
    assert len(list((out/'figures').glob('*.'+ext)))==5
print('PASS: 82 folds, 5000 separate donor maps, 2816 original and 32000 shuffled out-of-fold predictions')
print(p.groupby('truth')[['A','B','C']].median())
print(read('metrics').query('design=="5fold"').groupby('model').correct.agg(['min','max','mean']))
print('ABC vs AB changed', (r.query("model=='ABC' and seed=='LOPO'").pred.to_numpy()!=r.query("model=='AB' and seed=='LOPO'").pred.to_numpy()).sum())
print(read('controls').mean())
