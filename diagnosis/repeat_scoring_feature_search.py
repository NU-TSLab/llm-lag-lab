"""Sensitivity of the same nested selection to multiple fixed 22/6 splits."""
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from collections import Counter

import search_score_features_classifiers as s
from search_score_features_classifiers import np, pd, sha, write, MODS, METHODS, OPTIONS, RECIPES, SEED
from sklearn.model_selection import KFold, StratifiedKFold

OUT=s.HERE/'scoring_feature_classifier_repeated_verified'
PAST=s.ROOT/'20261112/repeated_holdout22_6/predictions_and_models.npz'


def rep(batch):
    result=[]
    d=s.STUDY.d
    for fold,tr,te in batch:
        s.STUDY.fold_sources.clear()
        tr=np.asarray(tr,dtype=int);te=np.asarray(te,dtype=int)
        cls=d.coarse[tr]
        # Same person folds for all scoring methods. Stratification uses only
        # the historical labels of the outer training subjects.
        k=4
        total=np.bincount(cls,minlength=3)
        if min(total)>=4:
            cv=StratifiedKFold(k,shuffle=True,random_state=int(SEED+fold))
        else:
            cv=KFold(k,shuffle=True,random_state=int(SEED+fold))
        inner={};truth={m:[] for m in METHODS}
        for u,v in cv.split(tr,cls):
            q,i=s.STUDY.run_fold(tr[u],tr[v],'22/6')
            for key,(p,_) in q.items():
                inner.setdefault(key,[]).extend(p.argmax(-1))
            for m in METHODS:truth[m].extend(i[m]['labels'])
        q,info=s.STUDY.run_fold(tr,te,'22/6')
        pools={} 
        for m in METHODS:
            for mode in MODS:
                scores={}
                for k in range(len(OPTIONS)):
                    for recipe in RECIPES:
                        z=np.asarray(inner[m,mode,recipe,k])
                        p,b,a,_,_=s.values(np.asarray(truth[m]),z)
                        scores[recipe,k]=(p,b,a,-RECIPES.index(recipe),-k)
                choices={
                    '基準':('legacy',0),
                    '特徴のみ':max((i for i in scores if i[1]==0),key=scores.__getitem__),
                    '分類器のみ':max((i for i in scores if i[0]=='legacy'),key=scores.__getitem__),
                    '同時選択':max(scores,key=scores.__getitem__),
                    '新特徴に限定した同時選択':max((i for i in scores if i[0]!='legacy'),key=scores.__getitem__),
                }
                for stage,(recipe,k) in choices.items():
                    p=q[m,mode,recipe,k][0].argmax(-1)
                    y=info[m]['labels']
                    # Store paired predictions split-by-split. Compact CSV data,
                    # keeping selected model/recipe and no hidden label reuse.
                    result.append(dict(trial_id=int(fold)+1,method=m,mode=mode,stage=stage,recipe=recipe,
                                       classifier=OPTIONS[k][0],param=str(OPTIONS[k][1]),
                                       correct=int((p==y).sum()),truth=''.join(map(str,y)),pred=''.join(map(str,p))))
    return result


def detail(result):
    rows=[]
    for (method,mode),g in result.groupby(['method','mode'],sort=False):
        base=g[g.stage.eq('基準')].set_index('trial_id')
        for stage,q in g.groupby('stage',sort=False):
            q=q.set_index('trial_id').loc[base.index]
            assert q.truth.equals(base.truth)
            delta=q.correct-base.correct
            y=np.array([int(x) for v in q.truth for x in v]);z=np.array([int(x) for v in q.pred for x in v])
            f,b,t,c,r=s.values(y,z)
            rows.append(dict(method=method,mode=mode,stage=stage,n_splits=len(q),
                             mean_accuracy=q.correct.mean()/6,median_accuracy=q.correct.median()/6,
                             accuracy_p025=q.correct.quantile(.025)/6,accuracy_p975=q.correct.quantile(.975)/6,
                             average_paired_delta=delta.mean()/6,better=int((delta>0).sum()),same=int((delta==0).sum()),
                             worse=int((delta<0).sum()),pooled_macro_f1=f,pooled_uar=b,pooled_mid_recall=r[1],
                             pooled_cm=json.dumps(c.tolist())))
    return pd.DataFrame(rows)


def main(n,workers,out):
    start=time.monotonic()
    if out.exists():raise FileExistsError(out)
    assert n<=20000 and n>0
    out.mkdir(parents=True); (out/'chunks').mkdir()
    before={p:sha(p) for p in [*s.INPUTS,PAST]}
    with np.load(PAST,allow_pickle=False) as a:
        tr=a['train_people'];te=a['test_people']
        chosen=np.random.default_rng(SEED+41).choice(len(te),n,replace=False)
        assert np.unique(te[chosen],axis=0).shape==(n,6)
    jobs=[(int(i),tr[i].tolist(),te[i].tolist()) for i in chosen]
    write(out,'抽選した分割.csv',[dict(trial_id=i+1,train_indices=';'.join(map(str,a)),test_indices=';'.join(map(str,b))) for i,a,b in jobs])
    batches=[jobs[i:i+6] for i in range(0,len(jobs),6)]
    entries=[]
    print('START',n,'22/6 splits and 4 internal folds each',flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=s.init,initargs=(OPTIONS,list(METHODS)),mp_context=get_context('spawn')) as pool:
        pending={pool.submit(rep,t):j for j,t in enumerate(batches)}
        done=0; milestone=50
        for f in as_completed(pending):
            data=f.result();entries.extend(data)
            batch=pending[f]
            write(out/'chunks',f'{batch:04d}.csv',data)
            done+=len(batches[batch])
            if done>=milestone or done==len(jobs):
                elapsed=time.monotonic()-start
                print(f'{done}/{len(jobs)} splits, {elapsed:.1f}s, ETA {elapsed*(len(jobs)-done)/done:.1f}s',flush=True)
                milestone+=50
    df=pd.DataFrame(entries).sort_values(['trial_id','method','mode','stage'])
    assert len(df)==n*len(MODS)*len(METHODS)*5 and all(sha(p)==h for p,h in before.items())
    summary=detail(df)
    write(out,'分割別の正誤と選択.csv',df);write(out,'反復のまとめ.csv',summary)
    (out/'検証.json').write_text(json.dumps(dict(n_splits=n,seconds=time.monotonic()-start,
        selection='uniform without replacement from the preexisting 20,000, fixed seed; no result-based selection',
        inner_cv=4,disjoint=True,stage_definitions='see script',
        caution='Exploratory sensitivity to the choice of participants; not n independent experiments; 22 rather than 27 training participants.'),
        ensure_ascii=False,indent=2))
    print(summary[summary['mode'].eq('fusion')].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    p=s.argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=1500)
    p.add_argument('--workers',type=int,default=14)
    p.add_argument('--out',type=lambda x:Path(x).resolve(),default=OUT)
    a=p.parse_args();main(a.n,a.workers,a.out)
