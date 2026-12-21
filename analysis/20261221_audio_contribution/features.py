"""Balanced Gaussian random intercept ML, effect sizes and participant-level changes."""
import sys,os
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,chi2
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
def mixed(a,classes):
    # ML in the subspaces of each person's mean and centered scores.
    # Full balanced table: question effects are orthogonal to between-person covariates.
    n,k=a.shape
    group=np.array([a[classes==g].mean() for g in classes])
    within=a-a.mean(1,keepdims=True)-a.mean(0)+a.mean()
    sw=(within**2).sum()
    sb=k*((a.mean(1)-group)**2).sum()
    vw=sw/(n*(k-1))
    vb=sb/n
    if vb<vw: vb=vw=(sw+sb)/(n*k)
    dev=n*(k-1)*np.log(vw)+n*np.log(vb)+sw/vw+sb/vb
    return dev,vw,(vb-vw)/k
seed=20261224
rng=np.random.default_rng(seed)
ids,y,K=c.IDS,c.Y,c.N
lab=c.LABEL
a=np.stack([c.correction(tr,center='none').reshape(K,6,3)[i] for i,tr in enumerate(c.LOPO_TR)])
mean=a.mean(1)
duration=pd.read_csv(root.parent/'20261211_evidence/tables/duration_activity_chars.csv').set_index(list(c.KEY.names)).loc[c.KEY]
np.testing.assert_allclose(duration.wait,c.AA[:,0])
r=pd.DataFrame(dict(id=ids,cohort=c.COHORT,score=c.S,truth=lab[y],A=mean[:,0],B=mean[:,1],C=mean[:,2]))
for f in ['duration','activity']:r[f]=duration[f].to_numpy().reshape(K,6).mean(1)
for j,k in enumerate('ABC'):r['raw_'+k]=c.AA.reshape(K,6,3)[:,:,j].mean(1)
raw=c.D[list(c.KEY.names)].copy()
for j,k in enumerate('ABC'):raw[k]=a[:,:,j].ravel()
save('answers',raw)
mix=[]; effects=[]
for i,f in enumerate('ABC'):
    v=a[:,:,i]
    dev,w,b=mixed(v,y)
    stat=mixed(v,y*0)[0]-dev
    rho,p=spearmanr(mean[:,i],c.S)
    mix.append(dict(feature=f,LR=stat,p=chi2.sf(stat,2),random_intercept_variance=b,error_variance=w,
                    score_rho=rho,rho_p=p,**{k:mean[y==j,i].mean() for j,k in enumerate(['low','mid','high'])}))
    for g,h in combinations(range(3),2):
        x=mean[y==g,i];z=mean[y==h,i]
        d=np.sign(z[:,None]-x[None,:])
        boot=d[rng.integers(len(z),size=(10000,len(z),1)),rng.integers(len(x),size=(10000,1,len(x)))].mean((1,2))
        lo,hi=np.quantile(boot,[.025,.975])
        effects.append(dict(feature=f,first=lab[g],second=lab[h],cliff_delta=d.mean(),lower=lo,upper=hi))
mix=pd.DataFrame(mix)
mix['p_holm']=holm(mix.p)
mix['rho_p_holm']=holm(mix.rho_p)
save('mixed',mix)
save('cliff',effects)
save('spearman',r[list('ABC')].corr(method='spearman').rename_axis('feature').reset_index())
print(mix.round(5).to_string(index=False),pd.DataFrame(effects).round(3).to_string(index=False))

with np.load(out/'scores.npz') as d:
    lo,rep=d['lopo'],d['rep']
names=np.array(['両方誤り','改善','悪化','両方正解'])
def group(u):
    return names[2*(c.pick(u[0])==y)+(c.pick(u[-1])==y)]
r['text']=lab[c.pick(lo[0])]
r['fusion']=lab[c.pick(lo[-1])]
r['vote_share']=lo[0].max(1)
r['truth_text']=lo[0,np.arange(K),y]
r['truth_fusion']=lo[-1,np.arange(K),y]
r['change']=r.truth_fusion-r.truth_text
r['group']=group(lo)
r['cv_mean_group']=group(rep.mean(0))
r['cv_correct_count']=(c.pick(rep[:,-1])==y).sum(0)
r['cv_mean_fusion']=lab[c.pick(rep.mean(0)[-1])]
save('people',r)
cases=pd.concat([r[r.group==v].sort_values(['change','id'],ascending=[v=='悪化',True]).head(3) for v in ['改善','悪化']])
save('examples',cases)
def summary(by):
    groups=[]
    for name,g in r.groupby(by):
        row=dict(group=name,n=len(g),low=(g.truth=='低').sum(),mid=(g.truth=='中').sum(),high=(g.truth=='高').sum())
        for col in ['A','B','C','duration','activity','vote_share','raw_A','raw_B','raw_C']:
            row[col]=g[col].median()
            row[col+'_q25'],row[col+'_q75']=g[col].quantile([.25,.75])
        groups.append(row)
    save(by+'_summary',groups)
    print(pd.DataFrame(groups)[['group','n','low','mid','high','A','B','C','duration','activity','vote_share']].round(3))
summary('group')
summary('cv_mean_group')
print(cases[['id','truth','text','fusion','truth_text','truth_fusion','change','cv_correct_count']])
print('AB vs ABC prediction differences',sum(c.pick(lo[4])!=c.pick(lo[-1])))
