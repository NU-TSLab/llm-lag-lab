"""Check the targeted spectral follow-up as a protocol over the same 1,000 splits."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context

import search_score_features_classifiers as s
from check_targeted_spectral_selection import predict,SCORE,ALGS,FORMS
from search_score_features_classifiers import np,pd,write,SEED
from sklearn.model_selection import KFold,StratifiedKFold

OUT=s.HERE/'scoring_targeted_spectral_repeat'
MAN=s.HERE/'scoring_feature_classifier_repeated_verified/抽選した分割.csv'


def job(batch):
    rows=[]
    for fid,tr,te in batch:
        s.STUDY.fold_sources.clear()
        labels=s.STUDY.d.coarse[tr]
        n_split=4
        splitter=(StratifiedKFold(n_split,shuffle=True,random_state=fid+SEED) if
                  np.bincount(labels,minlength=3).min()>=n_split else
                  KFold(n_split,shuffle=True,random_state=fid+SEED))
        inner={kind:([],{}) for kind in SCORE}
        for i,k in splitter.split(tr,labels):
            result=predict(tr[i],tr[k])
            for how,(y,pp) in result.items():
                inner[how][0].extend(y)
                for opt,v in pp.items():inner[how][1].setdefault(opt,[]).extend(v)
        final=predict(tr,te)
        for how,(y,ps) in inner.items():
            score={}
            for (f,m),v in ps.items():
                macro,bal,n,_,_=s.values(np.asarray(y),np.asarray(v))
                score[f,m]=(macro,bal,n,-f,-m)
            choices={'基準LR':(0,0),'特徴だけ選ぶ':max((k for k in score if k[1]==0),key=score.__getitem__),
                      '特徴と分類器を選ぶ':max(score,key=score.__getitem__),
                      '補正前を固定':(1,0),'基準補正を固定':(2,0)}
            y,p=final[how]
            for stage,(f,m) in choices.items():
                z=p[f,m]
                rows.append(dict(trial=fid,method=how,stage=stage,feature=';'.join(FORMS[f]) or 'なし',
                                 model=ALGS[m][0],correct=int((z==y).sum()),
                                 mid_n=int((y==1).sum()),mid_hit=int(((y==z)&(y==1)).sum())))
    return rows


def main(n=1000):
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir();start=time.monotonic()
    a=pd.read_csv(MAN).iloc[:n]
    rows=[(int(r.trial_id),np.array(r.train_indices.split(';'),int),np.array(r.test_indices.split(';'),int)) for r in a.itertuples()]
    tasks=[rows[i:i+8] for i in range(0,len(rows),8)];res=[]
    with ProcessPoolExecutor(max_workers=8,initializer=s.init,initargs=(ALGS,list(SCORE)),mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(job,z) for z in tasks]
        for i,f in enumerate(as_completed(jobs),1):
            res.extend(f.result())
            if i%16==0 or i==len(jobs):print('targeted splits',len(res)//(len(SCORE)*5),'/',n,round(time.monotonic()-start,1),flush=True)
    d=pd.DataFrame(res)
    assert not d.duplicated(['trial','method','stage']).any() and d.trial.nunique()==n
    w=[]
    for m,q in d.groupby('method'):
        base=q[q.stage.eq('基準LR')].set_index('trial')
        for st,z in q.groupby('stage'):
            z=z.set_index('trial').loc[base.index];delta=z.correct-base.correct
            w.append(dict(method=m,stage=st,n=len(z),accuracy=z.correct.mean()/6,baseline=base.correct.mean()/6,
                          mid_recall=z.mid_hit.sum()/z.mid_n.sum(),diff=delta.mean()/6,
                          improved=int((delta>0).sum()),tied=int((delta==0).sum()),worsened=int((delta<0).sum())))
    write(OUT,'候補絞り込み_分割別.csv',d);write(OUT,'候補絞り込み_反復集計.csv',w)
    (OUT/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,n_splits=n,internal_folds=4,
        rule='same test participants in each paired comparison and candidate choice restricted to training',
        caveat='post-hoc candidate list and repeats of same participants, not independent replication'),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=1000);main(p.parse_args().n)
