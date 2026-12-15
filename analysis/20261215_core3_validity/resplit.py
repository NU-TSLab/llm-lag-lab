"""20,000 paired train-26/test-6 checks, fixed online preprocessing and models."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from math import comb
from time import monotonic

import numpy as np
import pandas as pd

from main import HERE,AA,NN,Y,N,IDS,COHORT,SEED,SUBS,c,correction,transform,trainmask,fit_fold,rps,write,modes

N_DRAW=20000
N_TEST=6
OUT=HERE/'results'
K=('TLR','LR','TR','TL')
GROUP=np.asarray(COHORT)


def generate():
    rng=np.random.default_rng(SEED)
    s={}
    while len(s)<N_DRAW:
        ix=tuple(np.sort(rng.choice(N,N_TEST,replace=False)))
        s.setdefault(ix,None)
    assert len(s)==N_DRAW<=comb(N,N_TEST)
    return list(s)


def one(task):
    test=np.array(task)
    tr=np.setdiff1d(np.arange(N),test,assume_unique=True)
    trmask=trainmask(tr)
    x=transform(correction(tr,AA,NN),trmask)[0]
    p=np.array([fit_fold(x,trmask,test,SUBS[k]) for k in K])
    gt=Y[test]
    out=[]
    for mode,pro in modes(p,test).items():
        z=pro.argmax(-1) if mode=='audio' else c.pick(pro)
        ok=z==gt
        v=rps(pro,gt)
        out.append(np.c_[ok.sum(1),(ok & (gt==0)).sum(1),(ok & (gt==1)).sum(1),
                         (ok & (gt==2)).sum(1),v.mean(1)])
    return np.stack(out)


def execute():
    groups=generate()
    start=monotonic()
    res=[]
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        for i,k in enumerate(pool.map(one,groups,chunksize=10),1):
            res.append(k)
            if i%4000==0:print('Splits',i,round(monotonic()-start,1),'seconds',flush=True)
    a=np.array(res)
    ids=np.array(groups)
    split=pd.DataFrame(dict(split=np.arange(1,len(a)+1),
                            test_ids=['+'.join(IDS[x]) for x in ids],
                            n_low=(Y[ids]==0).sum(-1),n_mid=(Y[ids]==1).sum(-1),
                            n_high=(Y[ids]==2).sum(-1),
                            n_old20=(GROUP[ids]=='old20').sum(-1),n_new8=(GROUP[ids]=='new8').sum(-1),
                            n_added4=(GROUP[ids]=='added4').sum(-1)))
    write(OUT,'resplit_split_ids.csv',split)
    details=[]; summ=[]
    for j,mode in enumerate(('audio','fusion80')):
        for i,key in enumerate(K):
            z=a[:,j,i]
            f=split.assign(mode=mode,features=key,correct=z[:,0].astype(int),
                           low_correct=z[:,1].astype(int),mid_correct=z[:,2].astype(int),
                           high_correct=z[:,3].astype(int),rps=z[:,4])
            details.append(f.drop(columns='test_ids'))
            d=a[:,j,0,0]-z[:,0]
            summ.append(dict(mode=mode,features=key,trials=len(d),accuracy=z[:,0].mean()/N_TEST,
                             mid_recall=z[:,2].sum()/f.n_mid.sum(),low_recall=z[:,1].sum()/f.n_low.sum(),
                             high_recall=z[:,3].sum()/f.n_high.sum(),mean_rps=z[:,4].mean(),
                             full_wins=int(sum(d>0)),ties=int(sum(d==0)),full_loses=int(sum(d<0)),
                             mean_delta_correct=d.mean()))
    write(OUT,'resplit_details.csv',pd.concat(details,ignore_index=True))
    summary=pd.DataFrame(summ)
    write(OUT,'resplit_summary.csv',summary)
    print(summary.round(4).to_string(index=False))


if __name__=='__main__':
    execute()
