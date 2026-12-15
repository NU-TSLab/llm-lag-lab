"""Preregistered exploratory drop-one and blocked permutation diagnostics."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest,rankdata

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'20261216_fusion_robustness'
sys.path.insert(0,str(PREV))
import core as c
from core import AA, NN, IDS, Y, S, N, LOPO_TR, TR_MASK, COHORT, PROB, LABEL, lr, trainmask, transform, correction, bh

SEED=20261215
FEATURES='TLR'
SUBS={''.join(FEATURES[i] for i in s):s for n in range(1,4) for s in combinations(range(3),n)}
MODES=('audio','fusion80')
Q=c.votes(c.original_labels())
TRUTH=np.repeat(Y,6)
TR_IDX=np.arange(N)
ZZ=tuple()
BLOCKED_TRIALS=9999


def write(out,name,rows):
    pd.DataFrame(rows).to_csv(out/name,mode='x',index=False,encoding='utf-8-sig')


def fit_fold(x,trmask,test,cols,y_train=TRUTH):
    take=(np.atleast_1d(test)[:,None]*6+np.arange(6)).ravel()
    xx=x[:,cols]
    assert np.isfinite(xx).all()
    clf=lr().fit(xx[trmask],y_train[trmask])
    assert np.array_equal(clf.classes_,np.arange(3))
    prob=clf.predict_proba(xx[take]).reshape(-1,6,3)
    s=np.sort(prob,axis=2)
    w=np.maximum(s[:,:,2]-s[:,:,1],.05)
    return (w[:,:,None]*prob).sum(1)/w.sum(1)[:,None]


def all_models(a,n,folds=None):
    folds=[(tr,np.array([i])) for i,tr in enumerate(LOPO_TR)] if folds is None else folds
    P=np.full((len(SUBS),N,3),np.nan)
    for tr,test in folds:
        trmask=trainmask(tr)
        x=transform(correction(tr,a,n),trmask)[0]
        for k,cols in enumerate(SUBS.values()):
            P[k,test]=fit_fold(x,trmask,test,cols)
    return P


def modes(p,sub=slice(None)):
    q=Q[sub]
    return {'audio':p,'fusion80':.8*p+.2*q}


def rps(p,y):
    return ((np.cumsum(p,axis=-1)[...,:2]-(y[...,None]<=np.arange(2)))**2).mean(axis=-1)


def stats(p,y,mode):
    v=p.argmax(-1) if mode=='audio' else c.pick(p)
    m,cm=c.vals(y,v)
    m.update(rps=float(rps(p,y).mean()))
    return m,cm,v


def replay(out,pa):
    prev=pd.read_csv(PREV/'tables/baseline_predictions.csv').set_index(['mode','participant_id'],verify_integrity=True)
    err={}
    for mode,p in dict(text=Q,**modes(pa[-1])).items():
        s=prev.loc[mode].loc[IDS]
        assert np.array_equal(s.truth.to_numpy(),LABEL[Y])
        m,_,pred=stats(p,Y,mode)
        assert np.array_equal(s.pred.to_numpy(),pred)
        err[mode]=float(np.max(abs(s[PROB].to_numpy()-p)))
        assert err[mode]<1e-10
    with (out/'replay.json').open('x',encoding='utf-8') as f:
        json.dump(err,f,indent=2)
    print('Replay matched',err,flush=True)


def pack_row(predictions,metrics,matrices,p,y,ids,kind,mode,**tags):
    m,cm,v=stats(p,y,mode)
    k=dict(route=kind,mode=mode,**tags)
    metrics.append(dict(**k,**m))
    for j,pid in enumerate(ids):
        predictions.append(dict(**k,id=pid,truth=LABEL[y[j]],predicted=LABEL[v[j]],**dict(zip(PROB,p[j]))))
    for i,j in np.ndindex(3,3):
        matrices.append(dict(**k,truth=LABEL[i],predicted=LABEL[j],count=int(cm[i,j])))


def standard(out,pa):
    metrics=[];over=[];cms=[];pair=[];changes=[]
    for mode,p in modes(pa).items():
        for k,subset in enumerate(SUBS):
            pack_row(over,metrics,cms,p[k],Y,IDS,'lopo32',mode,features=subset,group='all')
        b=stats(p[-1],Y,mode)[2]
        ic=(b==Y).astype(int)
        rng=np.random.default_rng(SEED)
        boot=rng.integers(N,size=(20000,N))
        for j,key in enumerate(SUBS):
            if len(key)!=2:
                continue
            a=stats(p[j],Y,mode)[2]
            v=ic-(a==Y).astype(int)
            up=int(sum(v==1)); down=int(sum(v==-1))
            lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
            w=rps(p[j],Y)-rps(p[-1],Y)
            rlo,rhi=np.quantile(w[boot].mean(1),[.025,.975])
            pair.append(dict(mode=mode,features_full='TLR',without=key,removed=next(x for x in 'TLR' if x not in key),
                       full_correct=int(ic.sum()),without_correct=int(sum(a==Y)),full_only=up,without_only=down,
                       full_minus_without_accuracy=float(v.mean()),accuracy_ci_low=lo,accuracy_ci_high=hi,
                       accuracy_p=binomtest(up,up+down).pvalue if up+down else 1.,
                       rps_improvement=float(w.mean()),rps_ci_low=rlo,rps_ci_high=rhi))
            for i in range(N):
                changes.append(dict(mode=mode,subset_without=key,id=IDS[i],cohort=COHORT[i],truth=LABEL[Y[i]],
                                    full=LABEL[b[i]],without=LABEL[a[i]],correctness_change_full=v[i],
                                    full_true_score=p[-1,i,Y[i]],without_true_score=p[j,i,Y[i]]))
    pack_row(over,metrics,cms,Q,Y,IDS,'lopo32','text',features='text',group='all')
    group=np.array(COHORT)
    for name in dict.fromkeys(group):
        test=np.flatnonzero(group==name)
        p=all_models(AA,NN,[(np.flatnonzero(group!=name),test)])[:,test]
        for mode,both in modes(p,test).items():
            for key,pick in zip(SUBS,both):
                pack_row(over,metrics,cms,pick,Y[test],IDS[test],'held_out_group',mode,features=key,group=name)
        pack_row(over,metrics,cms,Q[test],Y[test],IDS[test],'held_out_group','text',features='text',group=name)
    pair=pd.DataFrame(pair)
    pair['accuracy_q_bh_6']=bh(pair.accuracy_p)
    write(out,'paired_drop_one.csv',pair)
    write(out,'person_changes_drop_one.csv',changes)
    write(out,'metrics.csv',metrics)
    write(out,'predictions.csv',over)
    write(out,'confusions.csv',cms)
    print(pd.DataFrame(metrics).query("route=='lopo32'")[['mode','features','correct','mid_correct','macro_f1','rps']]
          .round(4).to_string(index=False),flush=True)


def one_vad(task):
    name,a,n=task
    pp=all_models(a,n)
    rows=[]
    for mode,p in modes(pp).items():
        for i,key in enumerate(SUBS):
            m,_,_=stats(p[i],Y,mode)
            rows.append(dict(setting=name,mode=mode,features=key,**m))
    return rows


def vagaries(out,workers):
    with np.load(PREV/'cache/vad_features.npz') as z:
        aa,nn,names=[z[k] for k in ('a','n','names')]
    archived=pd.read_csv(PREV/'tables/vad_metrics.csv')
    keep=np.isfinite(aa).all(axis=(1,2))
    assert len(names)==243 and keep.sum()==243
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one_vad,zip(names,aa,nn),chunksize=1),1):
            rows.extend(r)
            if i%45==0: print('VAD settings complete',i,flush=True)
    df=pd.DataFrame(rows)
    full=df[df.features.eq('TLR')]
    aa=archived[archived['mode'].isin(MODES)].rename(columns={'condition':'setting','vad':'setting'})
    df1=aa.merge(full,on=['setting','mode'],validate='one_to_one')
    assert len(df1)==486 and df1.correct_x.equals(df1.correct_y)
    z=df.merge(full[['setting','mode','correct','macro_f1','mid_correct','rps']],on=['setting','mode'],suffixes=('','_full'))
    outrows=[]
    for (mode,key),g in z.groupby(['mode','features'],sort=False):
        for m,direction in [('correct',1),('mid_correct',1),('macro_f1',1),('rps',-1)]:
            d=direction*(g[m+'_full']-g[m])
            outrows.append(dict(mode=mode,subset=key,metric=m,n=len(d),full_wins=int(sum(d>1e-10)),
                                ties=int(sum(abs(d)<=1e-10)),full_loses=int(sum(d< -1e-10)),
                                minimum_delta=d.min(),median_delta=d.median(),maximum_delta=d.max(),
                                candidate_min=g[m].min(),candidate_max=g[m].max()))
    write(out,'vad_all_subsets.csv',df)
    write(out,'vad_drop_one_summary.csv',outrows)


def select_permutations(trials):
    rng=np.random.default_rng(SEED)
    group=np.asarray(COHORT)
    codes=np.tile(np.arange(N),(trials,1))
    for name in dict.fromkeys(group):
        ix=np.flatnonzero(group==name)
        for row in codes:
            row[ix]=rng.permutation(ix)
    return codes


def one_perm(idx):
    yp=Y[idx]
    p=np.vstack([fit_fold(x,flag,i,SUBS['TLR'],np.repeat(yp,6)) for i,(x,flag) in enumerate(ZZ)])
    text=int(np.sum(c.pick(Q)==yp))
    return (int(np.sum(p.argmax(1)==yp)),int(np.sum(c.pick(.8*p+.2*Q)==yp)),text)


def partial_rho_blocks(out,codes):
    rank_scores=rankdata(S)
    group=np.asarray(COHORT)
    # One description point per person: the held-out fold's corrected 6-answer mean.
    a=np.vstack([correction(tr,AA,NN).reshape(N,6,3)[i].mean(0) for i,tr in enumerate(LOPO_TR)])
    a=rankdata(a,axis=0)
    for g in dict.fromkeys(group):
        ix=group==g
        a[ix]-=np.mean(a[ix],axis=0)
        rank_scores[ix]-=np.mean(rank_scores[ix])
    coef=(rank_scores@a)/(np.linalg.norm(rank_scores)*np.linalg.norm(a,axis=0))
    null=(rank_scores[codes]@a)/(np.linalg.norm(rank_scores)*np.linalg.norm(a,axis=0))
    p=(1+(abs(null)>=abs(coef)-1e-12).sum(0))/(1+len(null))
    write(out,'continuous_within_collection_group.csv',dict(feature=list(FEATURES),rho_group_residualized=coef,
                                                            p_within_group_permutation=p,q_bh_3=bh(p),n=[N]*3))


def block_permutation(out,pa,workers):
    global ZZ
    ZZ=tuple((transform(correction(tr,AA,NN),f)[0],f) for tr,f in zip(LOPO_TR,TR_MASK))
    codes=select_permutations(BLOCKED_TRIALS)
    partial_rho_blocks(out,codes)
    begin=time.monotonic()
    rv=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for i,r in enumerate(pool.map(one_perm,codes,chunksize=6),1):
            rv.append(r)
            if i%1000==0:
                print(f'Blocked label permutations {i}/{len(codes)}, {time.monotonic()-begin:.0f}s',flush=True)
    rg=pd.DataFrame(rv,columns=['audio','fusion80','text'])
    write(out,'blocked_permutation_counts.csv',rg.assign(iteration=np.arange(1,len(rg)+1)))
    comps=[]
    for mode,p in modes(pa[-1]).items():
        real=stats(p,Y,mode)[0]['correct']-int(sum(c.pick(Q)==Y))
        null=rg[mode]-rg.text
        value=(1+int(sum(null>=real)))/(1+len(null))
        comps.append(dict(mode=mode,observed_gain_correct=real,null_mean_gain=null.mean(),
                          null_95th_gain=np.quantile(null,.95),p_one_sided=value,n_permutations=len(null)))
    z=pd.DataFrame(comps); z['q_bh_2']=bh(z.p_one_sided)
    write(out,'blocked_permutation_summary.csv',z)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['standard','vad','permutation'])
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    assert args.out.resolve().parent==HERE
    pa=all_models(AA,NN)
    if args.stage=='standard':
        args.out.mkdir(mode=0o700)
        replay(args.out,pa)
        standard(args.out,pa)
    else:
        assert (args.out/'replay.json').is_file()
        (vagaries if args.stage=='vad' else lambda out,w:block_permutation(out,pa,w))(args.out,args.workers)
