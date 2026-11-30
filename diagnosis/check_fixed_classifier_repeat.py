"""Check fixed alternative classifiers under comparable 1,000 participant splits."""
import time
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write,EDGES,MODS

OUT=s.HERE/'scoring_fixed_classifier_repeat'
SPLITS=s.HERE/'scoring_feature_classifier_repeated_verified/抽選した分割.csv'
MODES=(('LR',.1),('kNN',11),('Ordinal-LR',.1),('LDA',.8),('SVM-RBF',(3.,1.)),
       ('SVM-linear',1.),('Score-Ridge',10.))
KEYS=['uniform','linear']


def work(chunk):
    d=s.STUDY.d
    out=[]
    for fold,tr,te in chunk:
        s.STUDY.fold_sources.clear()
        full,_,_,scores=s.STUDY.prepared(tr)
        train=d.rows(tr);test=np.concatenate([d.person_rows[j] for j in te]);person=d.who[train]
        assert not set(tr)&set(te)
        for method,score in scores.items():
            labels=np.searchsorted(EDGES,np.round(score,10),side='right')
            y=labels[person];c=np.bincount(y,minlength=3);pres=np.flatnonzero(c)
            w=len(y)/(len(pres)*c[y]);yt=labels[te]
            for mode in MODS:
                cols=s.STUDY.cols[mode];x=full[train][:,cols];z=full[test][:,cols]
                for typ,opt in MODES:
                    pred=s.classify(typ,opt,x,z,y,score[person],w,pres,c)[0].argmax(1)
                    out.append(dict(fold=fold,method=method,mode=mode,classifier=typ,correct=int(sum(pred==yt)),
                                    mid=int(sum((pred==1)&(yt==1))),mid_n=int(sum(yt==1))))
    return out


def main(out):
    if out.exists():raise FileExistsError(out)
    start=time.monotonic();out.mkdir()
    a=pd.read_csv(SPLITS)
    tasks=[(v.trial_id,list(map(int,v.train_indices.split(';'))),list(map(int,v.test_indices.split(';')))) for v in a.itertuples()]
    workq=[tasks[i:i+25] for i in range(0,len(tasks),25)]
    all_rows=[]
    with ProcessPoolExecutor(max_workers=5,initializer=s.init,initargs=(MODES,KEYS),
                             mp_context=get_context('spawn')) as pool:
        f=[pool.submit(work,q) for q in workq]
        for r in as_completed(f):all_rows.extend(r.result())
    df=pd.DataFrame(all_rows); summary=[]
    for (method,mode),g in df.groupby(['method','mode']):
        base=g[g.classifier.eq('LR')].set_index('fold')
        for clf,z in g.groupby('classifier'):
            z=z.set_index('fold').loc[base.index]
            diff=z.correct-base.correct
            summary.append(dict(method=method,mode=mode,classifier=clf,n=len(z),accuracy=z.correct.mean()/6,
                                mid_recall=z.mid.sum()/z.mid_n.sum(),baseline=base.correct.mean()/6,
                                delta=diff.mean()/6,improved=int((diff>0).sum()),
                                worsened=int((diff<0).sum()),same=int((diff==0).sum())))
    write(out,'固定分類器_分割別.csv',df);write(out,'固定分類器_分割別の要約.csv',summary)
    (out/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,split_count=len(a),models=MODES,
        caution='Model/study details are exploratory and use the same 28 people; this is not an independent holdout.'),
        ensure_ascii=False,indent=2))
    print('1k classifier stability tests complete',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':main(OUT)
