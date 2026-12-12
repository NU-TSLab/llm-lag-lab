"""Shared fixed-fold evaluation and participant-level statistics."""
from pathlib import Path
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

CODE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('EVIDENCE2_OUT',str(CODE))).resolve()
assert OUT==CODE or CODE in OUT.parents
ROOT=CODE.parents[1]
sys.path.insert(0,str(CODE.parent/'20261211_text_vs_audio'))
import run_primary as old
from run_models import D,S,SRC,IDS,Y,N,PS,AA,NN,OLD,QA,FEATURES,LABEL,PROB,LOPO_TR,lr
from lopo32_evaluate import aggregate
from run_primary import metric,bh,COL,COHORT
T=OUT/'tables'
SEED=20261212

def save(name,rows):
    pd.DataFrame(rows).to_csv(T/name,index=False,encoding='utf-8-sig',mode='x')

def dump(name,v):
    with (T/name).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)

def read(name):
    return pd.read_csv(T/name)

def require():
    assert json.loads((T/'replay.json').read_text())['passed']

def replay():
    # Bind only the previous implementation's in-process output directory; originals are read-only.
    old.T=T
    old.base()
    cur=read('fixed32_predictions.csv')
    ref=pd.read_csv(CODE.parent/'20261211_text_vs_audio/tables/fixed32_predictions.csv')
    for key in [*PROB,'truth','score','pred']:
        np.testing.assert_allclose(cur[key],ref[key],rtol=0,atol=1e-10)
    assert cur.participant_id.equals(ref.participant_id) and cur.model.equals(ref.model)

def trainmask(tr,qs=None):
    z=np.isin(np.repeat(PS,6),tr)
    return z if qs is None else z&np.isin(QA,qs)

def normal(tr):
    return np.maximum(.1*np.median(abs(NN[trainmask(tr)]),axis=0),.001)

def calc_audio(tr,form='relative',center='legacy',qs=None):
    trr=trainmask(tr,qs); eps=normal(tr)
    if form=='raw': v=AA.copy()
    elif form=='delta':v=AA-NN
    elif form=='log_ratio':v=np.log((AA+eps)/(NN+eps))
    else:
        factor={'half_eps':.5,'double_eps':2,'five_eps':5}.get(form,1.)
        v=(AA-NN)/(abs(NN)+factor*eps)
    if center!='none':
        old_mask=OLD if center=='legacy' else np.ones(len(AA),bool)
        for q in (range(6) if qs is None else qs):
            ii=old_mask&(QA==q)
            v[ii]-=np.median(v[ii&trr],axis=0)
    if form=='winsor':
        lim=np.quantile(v[trr],[.01,.99],axis=0); v=np.clip(v,*lim)
    return v

def xmat(tr,form='relative',center='legacy',qs=None,extra=None):
    vv=np.c_[D[list(FEATURES[:2])].to_numpy(float),calc_audio(tr,form,center,qs)]
    return vv if extra is None else np.c_[vv,extra]

def transform(raw,trained):
    imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(raw[trained])
    x=imp.transform(raw);sc=RobustScaler().fit(x[trained])
    return sc.transform(x),imp,sc

def eval_fold(raw,tr,i,cols,qs=None,heldout_raw=None):
    train=trainmask(tr,qs)
    test=trainmask([i],qs)
    x,imp,sc=transform(raw[:,cols],train)
    testx=x[test] if heldout_raw is None else sc.transform(imp.transform(heldout_raw[:,cols]))
    model=lr().fit(x[train],np.repeat(Y,6)[train])
    probs=model.predict_proba(testx)
    return aggregate(probs)[0],probs,model

def rec(name,i,p,**kw):
    return dict(model=name,participant_id=IDS[i],score=int(S[i]),truth=int(Y[i]),cohort=COHORT[i],pred=int(p.argmax()),**dict(zip(PROB,p)),**kw)

def result(name,z):
    return dict(model=name,**metric(z.truth.to_numpy(),z.pred.to_numpy())[0])

def aligned(z,m):
    sub=z[z.model==m].sort_values('participant_id')
    assert sub.participant_id.is_unique
    return sub

def paired(ref,new,truth,boot):
    a=ref==truth;b=new==truth;d=b.astype(int)-a.astype(int)
    lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
    up=int(sum(d==1));down=int(sum(d==-1))
    return dict(n=len(truth),ref_correct=int(a.sum()),new_correct=int(b.sum()),both_correct=int(sum(a&b)),improved=up,worsened=down,both_wrong=int(sum(~a&~b)),
                diff=float(d.mean()),ci_low=lo,ci_high=hi,p=binomtest(up,up+down,p=.5).pvalue if up+down else 1.)

def paired_many(df, specs, seed):
    out=[]
    for lab,ref,new in specs:
        a=aligned(df,ref);b=aligned(df,new)
        assert a.participant_id.tolist()==b.participant_id.tolist() and a.truth.tolist()==b.truth.tolist()
        n=len(a); g=np.random.default_rng(seed).integers(n,size=(10000,n))
        out.append(dict(family=lab,reference=ref,compare=new,**paired(a.pred.to_numpy(),b.pred.to_numpy(),a.truth.to_numpy(),g)))
    z=pd.DataFrame(out)
    z['q']=z.groupby('family').p.transform(bh)
    return z

def pear(x,y):
    x=x-x.mean(-1,keepdims=True); y=y-y.mean(-1,keepdims=True)
    den=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    num=np.sum(x*y,axis=-1)
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype=float),where=den>0.)

def rho(x,y):
    return pear(rankdata(x,axis=-1),rankdata(y,axis=-1))

def pc_interval(a):
    return np.nanquantile(a,[.025,.975]).tolist()

def rand_p(distrib,obs):
    return (1+int(sum(abs(distrib)>=abs(obs)-1e-12)))/(len(distrib)+1)
