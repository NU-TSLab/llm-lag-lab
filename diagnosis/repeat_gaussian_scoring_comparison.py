"""Use the fixed 1,000 participant splits to test the expanded Gaussian comparison."""
from collections import Counter
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context

import search_score_features_classifiers as s
from search_regularized_gaussian_classifiers import calc,OPTIONS
from search_score_features_classifiers import np,pd,write,SEED
from sklearn.model_selection import KFold, StratifiedKFold

OUT=s.HERE/'scoring_gaussian_classifier_repeat_verified'
SPLITS=s.HERE/'scoring_feature_classifier_repeated_verified/抽選した分割.csv'
METHODS=['uniform','linear']
N=1000


def batch(tasks):
    rows=[]
    for fid,tr,te in tasks:
        r=s.STUDY; r.fold_sources.clear();y=r.d.coarse[tr]
        cv=StratifiedKFold(4,shuffle=True,random_state=SEED+fid) if np.bincount(y,minlength=3).min()>=4 else KFold(4,shuffle=True,random_state=SEED+fid)
        chosen={};inner_y={}
        for u,v in cv.split(tr,y):
            x,z=calc(tr[u],tr[v]);
            for k,n in x.items():chosen.setdefault(k,[]).extend(n)
            for k,n in z.items():inner_y.setdefault(k,[]).extend(n)
        x,z=calc(tr,te)
        for method in METHODS:
            for mode in ['fusion','flux-fusion']:
                ind={k:(*s.values(np.asarray(inner_y[method]),np.asarray(chosen[method,mode,k]))[:3],-k) for k in range(len(OPTIONS))}
                for group,k in [('従来LR',0),*[(gr,max((k for k,q in enumerate(OPTIONS) if q[0]==gr),key=ind.__getitem__))
                                             for gr in ('縮小QDA','Gaussian Naive Bayes')]]:
                    yt=z[method];yp=x[method,mode,k]
                    rows.append(dict(trial=fid,method=method,input=mode,classifier=group,shrinkage=OPTIONS[k][1],
                        correct=int((yt==yp).sum()),mid_correct=int(((yt==yp)&(yt==1)).sum()),mid_total=int((yt==1).sum()),
                        truth=''.join(map(str,yt)),pred=''.join(map(str,yp))))
    return rows


def main():
    if OUT.exists():raise FileExistsError(OUT)
    start=time.monotonic();q=pd.read_csv(SPLITS).iloc[:N]
    g=lambda x:np.array(x.split(';'),int)
    plan=[(r.trial_id,g(r.train_indices),g(r.test_indices)) for r in q.itertuples()]
    data=[]
    with ProcessPoolExecutor(max_workers=8,initializer=s.init,initargs=((('LR',.1),),METHODS),mp_context=get_context('spawn')) as pool:
        pending=[pool.submit(batch,plan[i:i+12]) for i in range(0,len(plan),12)]
        for k,f in enumerate(as_completed(pending),1):
            data.extend(f.result())
            if k%30==0:print('small Gaussian repeat:',len(data)//12,'/',N,flush=True)
    d=pd.DataFrame(data);rows=[]
    for m,z in d.groupby('method'):
        b=z.query('input=="fusion" and classifier=="従来LR"').set_index('trial')
        for key,x in z.groupby(['input','classifier']):
            x=x.set_index('trial').loc[b.index];assert len(x)==N and x.truth.equals(b.truth)
            delta=x.correct-b.correct
            rows.append(dict(method=m,input=key[0],classifier=key[1],n_splits=N,accuracy=x.correct.mean()/6,
                mid_recall=x.mid_correct.sum()/x.mid_total.sum(),baseline=b.correct.mean()/6,
                improved=int((delta>0).sum()),tied=int((delta==0).sum()),worsened=int((delta<0).sum()),
                shrinkage_counts=json.dumps(Counter(x.shrinkage))))
    ref=pd.read_csv(s.HERE/'scoring_targeted_spectral_repeat/候補絞り込み_分割別.csv')
    for m in METHODS:
        for mode,stage in [('fusion','基準LR'),('flux-fusion','補正前を固定')]:
            e=d[(d.method==m)&(d.input==mode)&(d.classifier=='従来LR')].set_index('trial').sort_index()
            z=ref[(ref.method==m)&(ref.stage==stage)].set_index('trial').sort_index()
            assert e.correct.equals(z.correct) and e.mid_correct.equals(z.mid_hit)
    OUT.mkdir();write(OUT,'ガウス分類器_反復の集計.csv',rows);write(OUT,'ガウス分類器_分割別予測.csv',d)
    (OUT/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,n=N,inner_folds=4,post_hoc_comparison=True),ensure_ascii=False))


if __name__=='__main__':main()
