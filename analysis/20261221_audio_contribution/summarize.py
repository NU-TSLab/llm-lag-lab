"""Read fixed out-of-fold scores; no refitting or parameter selection."""
import sys, os
from pathlib import Path
from itertools import permutations, combinations
import pandas as pd
import numpy as np
from scipy.stats import binomtest,chi2,spearmanr
os.umask(0o077)
root=Path(__file__).resolve().parent
out=root/sys.argv[1]
assert out.resolve().parent==root
T=out/'tables'
sys.path.insert(0,str(root.parent/'20261216_fusion_robustness'))
import core as c
def save(name,rows):
    pd.DataFrame(rows).to_csv(T/(name+'.csv'),index=False,encoding='utf-8-sig',mode='x')
def holm(p):
    idx=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(np.array(p)[idx]*np.arange(len(p),0,-1)))[np.argsort(idx)]
seed=20261221
ids,y,K=c.IDS,c.Y,c.N
labels=c.LABEL
models=['text','A','B','C','AB','AC','BC','ABC']
with np.load(out/'scores.npz') as d:
    lo=d['lopo']
    rep=d['rep']
bs=np.random.default_rng(seed).integers(K,size=(10000,K))
signs=np.random.default_rng(seed+1).choice([-1,1],size=(100000,K))
stats=[]; preds=[]; cmp=[]; shap=[]; cms=[]; singles=[]
for design,arr in [('LOPO',lo[None]),('5fold',rep)]:
    pr=c.pick(arr)
    right=(pr==y).astype(int)
    acc=right.mean(2)
    f1=np.zeros_like(acc)
    for j,pp in enumerate(pr):
        tag='LOPO' if design=='LOPO' else seed+j
        for u,key in enumerate(models):
            m,cm=c.vals(y,pp[u])
            f1[j,u]=m['macro_f1']
            stats.append(dict(design=design,seed=tag,model=key,**m))
            for i in range(K):
                preds.append(dict(design=design,seed=tag,model=key,id=ids[i],truth=labels[y[i]],pred=labels[pp[u,i]],**dict(zip(c.PROB,arr[j,u,i]))))
            for a,b in np.ndindex(3,3):
                cms.append(dict(design=design,seed=tag,model=key,truth=labels[a],pred=labels[b],count=cm[a,b]))
    here=[]
    for u,key in enumerate(models):
        change=right[:,u]-right[:,0]
        gain=change.sum(0)
        up=(change>0).sum(1)
        down=(change<0).sum(1)
        if design=='LOPO':
            p=binomtest(int(up[0]),int(up[0]+down[0])).pvalue if up[0]+down[0] else 1.
        else:
            p=(1+(abs(signs@gain)>=abs(gain.sum())).sum())/(1+len(signs))
        low,high=np.quantile(gain[bs].mean(1)/len(arr),[.025,.975])
        here.append(dict(design=design,model=key,mean_correct=acc[:,u].mean()*K,mean_accuracy=acc[:,u].mean(),
            sd_accuracy=acc[:,u].std(ddof=1) if len(arr)>1 else np.nan,mean_f1=f1[:,u].mean(),
            sd_f1=f1[:,u].std(ddof=1) if len(arr)>1 else np.nan,delta=gain.mean()/len(arr),ci_low=low,ci_high=high,
            mean_improved=up.mean(),mean_harmed=down.mean(),p=p if u else np.nan))
    for d,q in zip(here[1:],holm([v['p'] for v in here[1:]])): d['p_holm']=q
    cmp+=here
    for metric,z in [('accuracy',acc),('macro_f1',f1)]:
        v=np.zeros((len(z),3))
        for order in permutations('ABC'):
            ind=0
            for i,k in enumerate(order):
                nxt=models.index(''.join(sorted(order[:i+1])))
                v[:,'ABC'.index(k)]+=(z[:,nxt]-z[:,ind])/6
                ind=nxt
        np.testing.assert_allclose(v.sum(1),z[:,-1]-z[:,0],atol=1e-12)
        for i,k in enumerate('ABC'):
            shap.append(dict(design=design,metric=metric,feature=k,mean=v[:,i].mean(),
                           sd=v[:,i].std(ddof=1) if len(v)>1 else np.nan,min=v[:,i].min(),max=v[:,i].max()))
            for j in range(len(v)):
                singles.append(dict(design=design,metric=metric,feature=k,seed='LOPO' if len(v)==1 else seed+j,phi=v[j,i]))
save('metrics',stats)
save('confusion',cms)
save('paired',cmp)
save('shapley',shap)
save('shapley_each',singles)
save('predictions',preds)

shuf=pd.read_csv(T/'shuffle_metrics.csv')
real=pd.DataFrame(stats).query('design=="5fold" and model=="ABC"').set_index('seed')
ctrl=[]
for s,g in shuf.groupby('seed'):
    assert len(g)==100
    r=real.loc[s,'correct']
    ctrl.append(dict(seed=s,real=r,text=(c.pick(lo[0])==y).sum(),shuffle=g.correct.mean(),shuffle_sd=g.correct.std(),
                  shuffle_025=g.correct.quantile(.025),shuffle_975=g.correct.quantile(.975),
                  real_minus_shuffle=r-g.correct.mean(),met_or_beat_real=(g.correct>=r).sum(),
                  f1_real=real.loc[s,'macro_f1'],f1_shuffle=g.macro_f1.mean()))
save('controls',ctrl)
print(pd.DataFrame(cmp).round(5).to_string(index=False))
print(pd.DataFrame(shap).round(5).to_string(index=False))
print(pd.DataFrame(ctrl).round(4).to_string(index=False))
