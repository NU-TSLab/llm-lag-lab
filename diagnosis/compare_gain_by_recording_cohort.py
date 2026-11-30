"""Locate improvements/harm by collection cohort within identical 22/6 test splits."""
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write,EDGES

OUT=s.HERE/'scoring_gain_by_cohort'
SPLITS=s.HERE/'scoring_feature_classifier_repeated_verified/抽選した分割.csv'
METHODS=['uniform','linear']


def work(batch):
    d=s.STUDY.d
    idx=s.STUDY.names.index('活動区間のスペクトル変化量（補正前）')
    rows=[]
    for fid,tr,te in batch:
        s.STUDY.fold_sources.clear()
        mat,_,_,sv=s.STUDY.prepared(tr)
        ti=d.rows(tr);tt=np.concatenate([d.person_rows[i] for i in te]);owner=d.who[ti]
        assert not set(tr)&set(te)
        for m,score in sv.items():
            y=np.searchsorted(EDGES,np.round(score,10),side='right')
            c=np.bincount(y[owner],minlength=3);cl=np.flatnonzero(c);w=len(owner)/(len(cl)*c[y[owner]])
            def fit(key,alg,par):
                p=s.classify(alg,par,mat[ti][:,key],mat[tt][:,key],y[owner],score[owner],w,cl,c)[0]
                return p.argmax(-1)
            if m=='uniform':
                old=fit([0,1],'LR',.1);new=fit([0,1],'kNN',11)
            else:
                old=fit(list(range(5)),'LR',.1);new=fit([*range(5),idx],'LR',.1)
            for i,a,b in zip(te,old,new):
                rows.append(dict(trial=fid,method=m,participant=d.ids[i],cohort=d.cohort[i],
                                 n_new_in_training=int((d.cohort[tr]=='new8').sum()),
                                 true=int(y[i]),base_pred=int(a),new_pred=int(b)))
    return rows


def metrics(key,d):
    old=d.base_pred.eq(d.true);new=d.new_pred.eq(d.true)
    mid=d.true.eq(1)
    return dict(**key,n_rows=len(d),n_people=d.participant.nunique(),
                old=old.mean(),new=new.mean(),paired_gain=(new.astype(int)-old.astype(int)).mean(),
                helped=int(sum(new&~old)),harmed=int(sum(~new&old)),
                mid_old=old[mid].mean(),mid_new=new[mid].mean(),mid_n=int(mid.sum()))


def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir();start=time.monotonic()
    q=pd.read_csv(SPLITS)
    tasks=[(r.trial_id,list(map(int,r.train_indices.split(';'))),list(map(int,r.test_indices.split(';')))) for r in q.itertuples()]
    batches=[tasks[i:i+50] for i in range(0,len(tasks),50)]
    rows=[]
    with ProcessPoolExecutor(max_workers=4,initializer=s.init,initargs=((('LR',.1),),METHODS),mp_context=get_context('spawn')) as p:
        jobs=[p.submit(work,t) for t in batches]
        for j in as_completed(jobs):rows.extend(j.result())
    d=pd.DataFrame(rows)
    assert len(d)==1000*6*2
    records=[]
    for keys in (['method','cohort'],['method','cohort','n_new_in_training'],['method','participant']):
        for key,g in d.groupby(keys):records.append(metrics(dict(zip(keys,key)),g))
    write(OUT,'収集群・被験者別の改善傾向.csv',records)
    write(OUT,'全分割の対応つき予測.csv',d)
    (OUT/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,candidate_pairs=['uniform/text: LR vs kNN',
        'linear/fusion: LR vs LR plus raw flux'],caveat='Repeated evaluations of the same subjects; conditional on studied candidates.'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
