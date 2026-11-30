"""Describe score correlations and fixed one-feature additions without tuning on test folds."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from search_score_features_classifiers import (
    Study, classify, norm_rank_matrix, rankcorr, pairmat, values, HERE, EDGES, INPUTS,
    METHODS, MODS, SEED, np, pd, sha, write,
)
from scipy.stats import rankdata

OUT=HERE/'scoring_feature_single_additions'
PROBE=None


def partial(x,y,cohort,length):
    g=np.isfinite(x)&np.isfinite(y)&np.isfinite(length)
    if g.sum()<16:return np.nan
    cov=np.c_[np.ones(g.sum()),cohort[g],rankdata(length[g])]
    xx,yy=rankdata(x[g]),rankdata(y[g])
    u=xx-cov@np.linalg.lstsq(cov,xx,rcond=None)[0]
    v=yy-cov@np.linalg.lstsq(cov,yy,rcond=None)[0]
    den=np.linalg.norm(u)*np.linalg.norm(v)
    return float(u@v/den) if den else np.nan


def correlations(probe):
    d=probe.d;idx=np.arange(28)
    _,p,pairs,score=probe.prepared(idx)
    groups={z:np.flatnonzero(d.cohort==z) for z in ('old20','new8')}
    # Answer extent is a possible confound/mediator, not an adjustment for a causal effect.
    length=np.array([probe.aud[d.person_rows[i],1].mean() for i in idx])
    rows=[]
    for how,s in score.items():
        full=norm_rank_matrix(p,s,16)
        old=norm_rank_matrix(p[groups['old20']],s[groups['old20']],5)
        new=norm_rank_matrix(p[groups['new8']],s[groups['new8']],5)
        for j,name in enumerate(probe.names):
            a=p[:,j]
            same=bool(np.isfinite([full[j],old[j],new[j]]).all() and full[j]*old[j]>0 and full[j]*new[j]>0)
            rows.append(dict(method=how,feature=name,n=int(np.isfinite(a).sum()),rho=full[j],rho_old20=old[j],rho_new8=new[j],
                             partial_rank_cohort_and_length=partial(a,s,d.cohort=='new8',length),
                             both_cohorts_same_sign=same,largest_rank_overlap_with_legacy=float(abs(pairs[j,:5]).max())))
    return pd.DataFrame(rows)


def init(methods):
    global PROBE
    PROBE=Study((('LR',.1),),methods)


def run(task):
    scope,train,test=task
    d=PROBE.d
    assert not set(train)&set(test)
    mat,per,pair,targets=PROBE.prepared(train)
    tr=d.rows(train);tt=np.concatenate([PROBE.nh[j] for j in test]);owner=d.who[tr]
    rows=[]
    for method,s in targets.items():
        lab=np.searchsorted(EDGES,np.round(s,10),side='right')
        ct=np.bincount(lab[owner],minlength=3);cl=np.flatnonzero(ct)
        w=len(tr)/(len(cl)*ct[lab[owner]])
        cache={}
        for mode in MODS:
            base=PROBE.cols[mode]
            for j in [-1]+PROBE.ext[mode]:
                cols=tuple(sorted(base+([j] if j>=0 else [])))
                if cols not in cache:
                    cache[cols]=classify('LR',.1,mat[tr][:,cols],mat[tt][:,cols],lab[owner],s[owner],w,cl,ct)[0]
                qq=cache[cols]
                rho=None if j<0 else rankcorr(per[train,j],s[train],16)
                for p,q in zip(test,qq):
                    rows.append(dict(scope=scope,method=method,mode=mode,person=d.ids[p],truth=int(lab[p]),pred=int(q.argmax()),
                                     feature='追加なし' if j<0 else PROBE.names[j],rho_train=rho))
    return rows


def summarize(df):
    out=[]
    for (scope,m,v),group in df.groupby(['scope','method','mode'],sort=False):
        base=group[group.feature.eq('追加なし')].set_index('person')
        # Per-person comparator; forecast outcomes are paired.
        for feature,g in group.groupby('feature',sort=False):
            g=g.set_index('person').loc[base.index];y=g.truth.to_numpy();z=g.pred.to_numpy()
            assert np.array_equal(y,base.truth)
            f,ba,a,c,r=values(y,z)
            old=base.pred.to_numpy()==y;new=z==y
            out.append(dict(scope=scope,method=m,mode=v,feature=feature,correct=a,n=len(y),accuracy=a/len(y),macro_f1=f,
                            uar=ba,mid_recall=r[1],middle_correct=c[1,1],mid_total=c[1].sum(),
                            mean_abs_rho_train=g.rho_train.abs().mean(),n_folds_rho_ge_03=int((g.rho_train.abs()>=.3).sum()),
                            helped=int((new&~old).sum()),harmed=int((~new&old).sum()),cm=json.dumps(c.tolist())))
    return pd.DataFrame(out)


def main(out):
    start=time.monotonic()
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    methods=list(METHODS);d=Study((('LR',.1),),methods)
    before={p:sha(p) for p in INPUTS}
    tasks=[('LOPO',[j for j in range(28) if j!=i],[i]) for i in range(28)]
    tasks.append(('旧20→追加8',d.d.old.tolist(),d.d.new.tolist()))
    rs=[]
    with ProcessPoolExecutor(max_workers=5,initializer=init,initargs=(methods,),mp_context=get_context('spawn')) as pool:
        pending=[pool.submit(run,t) for t in tasks]
        for f in as_completed(pending):rs.extend(f.result())
    all_df=pd.DataFrame(rs)
    result=summarize(all_df)
    write(out,'全特徴の相関と群別安定性.csv',correlations(d))
    write(out,'各特徴を1つ加えたときの結果.csv',result)
    write(out,'各特徴追加の被験者別予測.csv',all_df)
    assert all(sha(p)==v for p,v in before.items())
    (out/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,evaluations=len(tasks),variants=len(result),
        reason='one fixed feature at a time; does not select the best from this table for main performance',
        score='27 training people calibration for LOPO, old20 for cross-cohort evaluation',
        full_correlations='descriptive only; partial rank adjusts for cohort and average answer extent',input_unchanged=True),
        ensure_ascii=False,indent=2))
    print('one-feature diagnostic finished',len(result),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=lambda x:Path(x).resolve(),default=OUT)
    main(p.parse_args().out)
