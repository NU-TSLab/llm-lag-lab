"""Repeated holdouts and group-preserving permutation tests."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import pandas as pd
from prepare import HERE
from evaluate import Batch, BASE, c, modes, pred, save, SEED, T, pack
from common import paired

B=None
Z=None
MODELS=['text','audio3','fusion80','audio2','fusion80_tl','text_lr','early5']


def split(ix):
    tr=np.setdiff1d(B.idx,ix)
    pp=modes(B.fold(tr,ix,list(BASE.values()))[0],B.q[ix])
    p=np.stack([pred(pp[k],k) for k in MODELS])
    return p


def randomized(trials=20000,workers=8):
    global B
    B=Batch()
    rng=np.random.default_rng(SEED)
    tested=set(); indices=[]
    while len(indices)<trials:
        ix=tuple(sorted(rng.choice(B.size,6,replace=False)))
        if ix not in tested:
            tested.add(ix);indices.append(np.array(ix))
    ranks=[]; predictions=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for j,p in enumerate(pool.map(split,indices,chunksize=20)):
            predictions.append(p)
            if (j+1)%4000==0:print('Repeated holdouts:',j+1,flush=True)
    pp=np.asarray(predictions)
    yy=B.y[np.asarray(indices)]
    rates=(pp==yy[:,None,:]).mean(2)
    for k,m in enumerate(MODELS):
        rate=rates[:,k]
        cc=pp[:,k]==yy
        d=rate-rates[:,0]
        ranks.append(dict(model=m,mean=rate.mean(),sd=rate.std(ddof=1),
                          q025=np.quantile(rate,.025),q975=np.quantile(rate,.975),
                          vs_text_higher=int(sum(d>1e-12)),vs_text_tied=int(sum(abs(d)<1e-12)),
                          vs_text_lower=int(sum(d< -1e-12)),
                          **{n+'_recall':cc[yy==i].mean() for i,n in enumerate(('low','mid','high'))}))
    save(ranks,'resplit_summary')
    out=pd.DataFrame(B.ids[np.asarray(indices)],columns=[f'test{i}' for i in range(1,7)])
    for k,m in enumerate(MODELS):out[m+'_correct']=(pp[:,k]==yy).sum(1)
    save(out,'resplit_details')
    rows=[];per=[]
    for k,m in enumerate(MODELS):
        for i,id0 in enumerate(B.ids):
            selected=np.asarray(indices)==i
            per.append(dict(model=m,id=id0,num_tests=int(selected.sum()),
                            err=float(np.mean(pp[:,k][selected]!=B.y[i]))))
    save(per,'resplit_person_errors')
    for grp in np.unique(B.group):
        ix=B.idx[B.group==grp]
        p=modes(B.fold(np.setdiff1d(B.idx,ix),ix,list(BASE.values()))[0],B.q[ix])
        pack(B,p,rows,[],[],grp,ix)
    save(rows,'leave_one_collection_out')


def perm_one(y):
    out=[]
    for tr,te,x,flag in Z:
        mod=c.lr().fit(x[flag],np.repeat(y[tr],6))
        score=c.aggregate(mod.predict_proba(x.reshape(B.size,6,3)[te[0]]))[0]
        out.append(score)
    out=np.array(out)
    return [int(sum(y==pred(s,k))) for k,s in [('text',B.q),('audio3',out),('fusion80',.8*out+.2*B.q)]]


def perm(trials=1000,workers=8):
    global B,Z
    B=Batch(); Z=[]
    for tr,te in B.folds:
        raw,flag=B.corr(tr)
        Z.append((tr,te,c.transform(raw[:,:3],flag)[0],flag))
    rng=np.random.default_rng(SEED)
    all_y=np.tile(B.y,(trials,1))
    for group in np.unique(B.group):
        ix=B.group==group
        for y in all_y: y[ix]=rng.permutation(y[ix])
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        results=list(pool.map(perm_one,all_y,chunksize=6))
    d=pd.DataFrame(results,columns=MODELS[:3]);save(d,'blocked_label_null')
    obs=perm_one(B.y)
    rows=[]
    for m,r in zip(MODELS[1:3],obs[1:]):
        x=d[m]-d.text
        rows.append(dict(model=m,gain=r-obs[0],n_perm=trials,null_q95=np.quantile(x,.95),
                         p=(1+sum(x>=r-obs[0]))/(trials+1)))
    q=pd.DataFrame(rows);q['q_bh']=c.bh(q.p)
    save(q,'blocked_label_evidence')


def cases_and_boundaries():
    from lopo32_evaluate import edges
    b=Batch()
    ix=np.arange(32,34)
    train=np.arange(32)
    _,[(pr,weights,model,x)]=b.fold(train,ix,[BASE['audio3']])
    rows=[]
    for j,i in enumerate(ix):
        for method,q in [('actual',-1),('equal_weight',-1),('neutralize_all_T',-1)]+[('neutralize_single_T',q) for q in range(6)]:
            v=x[j].copy()
            if method=='neutralize_all_T': v[:,0]=0.
            if method=='neutralize_single_T': v[q,0]=0.
            pp=model.predict_proba(v)
            for agg in ('fixed_weight','updated_weight'):
                if method=='equal_weight': avg=pp.mean(0)
                elif agg=='fixed_weight': avg=weights[j]@pp
                else:avg=c.aggregate(pp)[0]
                for k,w in [('audio3',1),('fusion80',.8)]:
                    s=w*avg+(1-w)*b.q[i]
                    rows.append(dict(id=b.ids[i],intervention=method,question=q+1,aggregation=agg,
                        model=k,pred=c.LABEL[pred(s[None,:],k)[0]],margin_low_mid=s[0]-s[1],**dict(zip(c.PROB,s))))
    save(rows,'new2_counterfactual')
    boot=np.random.default_rng(SEED).integers(34,size=(10000,34))
    aa=pd.read_csv(T/'predictions.csv').query("scope=='LOPO34'").set_index(['model','participant_id'])
    baseline=aa.loc['text'].loc[b.ids].pred.to_numpy()
    tests=[]
    for k in ('audio2','fusion80_tl','text_lr','early5'):
        now=aa.loc[k].loc[b.ids].pred.to_numpy()
        tests.append(dict(reference='text',comparison=k,**paired(baseline,now,c.LABEL[b.y],boot)))
    zz=pd.DataFrame(tests);zz['q_separate_exploratory']=c.bh(zz.p)
    save(zz,'paired_secondary_34')
    truth=b.y.copy()
    m=[]; p=[]; cc=[]; bd=[]
    for tag in ('equal_range','natural','tertile'):
        ps=[]; test_labels=[]
        for tr,te in b.folds:
            cut=np.array([34.,67.]) if tag=='equal_range' else edges(b.score[tr],tag)
            b.y=np.searchsorted(cut,b.score,side='right')
            ps.append(b.fold(tr,te,list(BASE.values()))[0]); test_labels.append(b.y[te[0]])
            bd.append(dict(method=tag,id=b.ids[te[0]],lower=cut[0],upper=cut[1],
                           fixed_truth=c.LABEL[truth[te[0]]],held_out_truth=c.LABEL[b.y[te[0]]]))
        b.y=np.array(test_labels)
        pack(b,modes(np.concatenate(ps,axis=1),b.q),m,p,cc,tag,b.idx)
    for z,k in [(m,'boundary_sensitivity'),(p,'boundary_predictions'),(cc,'boundary_confusion'),(bd,'boundary_held_out_labels')]:
        save(z,k)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['perm','splits','cases'])
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if a.step=='cases':cases_and_boundaries()
    else:(perm if a.step=='perm' else randomized)(workers=a.workers)
