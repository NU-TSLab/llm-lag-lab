"""Exploratory follow-up: can a spectral-feature option be chosen on training people alone?"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write,EDGES

OUT=s.HERE/'scoring_targeted_spectral_selection'
PROBE={'raw':'活動区間のスペクトル変化量（補正前）',
       'relative':'活動区間のスペクトル変化量（基準補正）',
       'post2':'長いポーズ後2秒の活動割合（補正前）',
       'median':'連続発話時間中央値（補正前）'}
FORMS=((),('raw',),('relative',),('post2',),('median',),('raw','post2'),('raw','median'),('relative','median'))
ALGS=(('LR',.1),('LR',.5),('Ordinal-LR',.1),('Ordinal-LR',.5),('LDA',.8),('SVM-RBF',(3.,1.)),('kNN',11))
SCORE=('uniform','linear','blend','discr')


def predict(train,test):
    study=s.STUDY;d=study.d
    x,_,_,sv=study.prepared(train)
    tr=d.rows(train);te=np.concatenate([d.person_rows[i] for i in test]);y_owner=d.who[tr]
    pp={}
    for how,score in sv.items():
        y=np.searchsorted(EDGES,np.round(score,10),side='right')
        support=np.bincount(y[y_owner],minlength=3)
        c=np.flatnonzero(support);w=len(tr)/(len(c)*support[y[y_owner]])
        p={}
        for i,features in enumerate(FORMS):
            fr=[*study.cols['fusion'],*[study.names.index(PROBE[f]) for f in features]]
            before=x[tr][:,fr];after=x[te][:,fr]
            for j,(kind,params) in enumerate(ALGS):
                p[i,j]=s.classify(kind,params,before,after,y[y_owner],score[y_owner],w,c,support)[0].argmax(1)
        pp[how]=(y[test],p)
    return pp


def fold(z):
    scope,tr,te=z;s.STUDY.fold_sources.clear()
    inner={how:([],{}) for how in SCORE}
    for one in tr:
        a=predict([i for i in tr if i!=one],[one])
        for how,(target,values) in a.items():
            inner[how][0].extend(target)
            for k,p in values.items():inner[how][1].setdefault(k,[]).extend(p)
    res=predict(tr,te);rows=[];log=[]
    for how,(targets,ig) in inner.items():
        y=np.array(targets)
        quality={}
        for (a,b),guess in ig.items():
            f,u,c,_,_=s.values(y,np.asarray(guess))
            quality[a,b]=(f,u,c,-a,-b)
        stage={
            '従来LR':(0,0),
            '追加候補を選ぶ（LR固定、追加なしも可）':max((x for x in quality if x[1]==0),key=quality.__getitem__),
            '候補と分類器を選ぶ（追加なしも可）':max(quality,key=quality.__getitem__),
            '補正前スペクトル単独追加（固定）':(1,0),
            '基準補正スペクトル単独追加（固定）':(2,0),
        }
        for name,(i,j) in stage.items():
            actual,p=res[how]
            for patient,yhat,y in zip(te,p[i,j],actual):
                rows.append(dict(scope=scope,method=how,stage=name,
                                 participant=s.STUDY.d.ids[patient],truth=int(y),pred=int(yhat),
                                 feature_choice=';'.join(FORMS[i]) or '追加なし',classifier=ALGS[j][0],
                                 param=str(ALGS[j][1]),inner_score=quality[i,j][0]))
    return rows


def main(out):
    if out.exists():raise FileExistsError(out)
    start=time.monotonic();out.mkdir()
    d=s.Study(ALGS,list(SCORE)).d
    jobs=[('LOPO',[j for j in range(28) if j!=i],[i]) for i in range(28)]
    jobs.append(('旧20→追加8',d.old.tolist(),d.new.tolist()))
    rows=[]
    with ProcessPoolExecutor(max_workers=7,initializer=s.init,initargs=(ALGS,list(SCORE)),mp_context=get_context('spawn')) as pool:
        tasks=[pool.submit(fold,i) for i in jobs]
        for j,f in enumerate(as_completed(tasks),1):
            rows.extend(f.result())
            if j%7==0 or j==29:print('targeted',j,round(time.monotonic()-start,1),flush=True)
    df=pd.DataFrame(rows)
    c=s.summarize(df,['scope','method','stage'])
    write(out,'候補を絞ったLOPO_集計.csv',c)
    write(out,'候補を絞ったLOPO_個別予測と選択.csv',df)
    meta=dict(seconds=time.monotonic()-start,features=PROBE,forms=FORMS,classifiers=ALGS,score_definitions=SCORE,
              caveat='Follow-up proposed after seeing the same 28 participants. Inner separation reduces per-fold leakage, but does not make this independent of discovery.')
    (out/'検証.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))


if __name__=='__main__':main(OUT)
