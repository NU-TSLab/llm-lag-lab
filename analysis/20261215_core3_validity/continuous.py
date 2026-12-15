"""Confirm whether the 3-way cutoffs drive the leave-one-feature-out results."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from sklearn.linear_model import Ridge

from main import (HERE, AA, NN, S, Q, Y, N, IDS, COHORT, SUBS, FEATURES, SEED,
                  TR_MASK, LOPO_TR, transform, correction, write, all_models, modes, stats)

OUT=HERE/'results'


def score_regression():
    pred=np.zeros((len(SUBS),N))
    for i,(tr,mask) in enumerate(zip(LOPO_TR,TR_MASK)):
        x=transform(correction(tr,AA,NN),mask)[0]
        for j,cols in enumerate(SUBS.values()):
            z=x[:,cols]
            pred[j,i]=Ridge(alpha=1.).fit(z[mask],np.repeat(S,6)[mask]).predict(z[i*6:i*6+6]).mean()
    errs=abs(pred-S)
    rng=np.random.default_rng(SEED)
    boot=rng.integers(N,size=(20000,N))
    out=[]
    for i,k in enumerate(SUBS):
        v=errs[i]-errs[-1]
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        out.append(dict(features=k,mae=errs[i].mean(),spearman=spearmanr(pred[i],S).statistic,
                        gain_from_full_mae=v.mean(),gain_ci_low=lo,gain_ci_high=hi))
    write(OUT,'continuous_ridge_ablation.csv',out)
    write(OUT,'continuous_ridge_predictions.csv',pd.DataFrame(pred.T,columns=SUBS).assign(id=IDS,truth=S))


def partial_cohort():
    g=np.asarray(COHORT); groups=np.unique(g)
    X=np.c_[np.vstack([correction(tr,AA,NN).reshape(N,6,3)[i].mean(0) for i,tr in enumerate(LOPO_TR)]),S]
    def stat(x,g,feature):
        w=rankdata(x,axis=0)
        grouping=(g[:,None]==groups[None,:]).astype(int)
        others=[i for i in range(3) if i!=feature]
        design=np.c_[grouping,w[:,others]]
        items=w[:,[feature,3]]
        e=items-design@np.linalg.lstsq(design,items,rcond=None)[0]
        return np.corrcoef(e,rowvar=False)[0,1]
    rng=np.random.default_rng(SEED)
    ix=[np.flatnonzero(g==a) for a in groups]
    samples=np.concatenate([rng.choice(j,(10000,len(j)),replace=True) for j in ix],axis=1)
    out=[]
    for j,tag in enumerate(FEATURES):
        base=stat(X,g,j)
        lo,hi=np.nanquantile([stat(X[i],g[i],j) for i in samples],[.025,.975])
        out.append(dict(feature=tag,partial_rank_correlation_adjusting_other_two_and_group=base,
                        ci_low=lo,ci_high=hi,stratified_bootstrap_n=len(samples)))
    write(OUT,'continuous_correlation_adjusting_other_features.csv',out)


def train20():
    g=np.asarray(COHORT)
    tr=np.flatnonzero(g=='old20'); te=np.flatnonzero(g=='new8')
    assert len(tr)==20 and len(te)==8
    p=all_models(AA,NN,[(tr,te)])[:,te]
    out=[]
    for mode,m in dict(text=Q[te][None,:,:],**modes(p,te)).items():
        for key,x in zip(['text'] if mode=='text' else SUBS,m):
            out.append(dict(mode=mode,features=key,**stats(x,Y[te],mode)[0]))
    write(OUT,'old20_to_new8_comparison.csv',out)


if __name__=='__main__':
    score_regression()
    partial_cohort()
    train20()
