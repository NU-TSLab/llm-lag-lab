"""Test two simple class-conditional Gaussian classifiers with training-only tuning."""
import json
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context

from scipy.special import softmax
import search_score_features_classifiers as s
from search_score_features_classifiers import EDGES, np, pd, write

OUT=s.HERE/'scoring_gaussian_classifier_followup'
FEATURE='活動区間のスペクトル変化量（補正前）'
OPTIONS=[('従来LR',.1),('縮小QDA',.35),('縮小QDA',.75),('Gaussian Naive Bayes',.15),('Gaussian Naive Bayes',.60)]


def gauss(x,z,y,cl,mode,shrink):
    dim=x.shape[1]
    grouped=[x[y==k] for k in cl];mu=np.array([g.mean(0) for g in grouped]);dev=[v-c for v,c in zip(grouped,mu)]
    pooled=sum(v.T@v for v in dev)/max(len(x)-len(cl),1)
    LL=[]
    for m,dd in zip(mu,dev):
        local=dd.T@dd/max(len(dd)-1,1)
        cov=(1-shrink)*local+shrink*pooled+np.eye(dim)*1e-5
        if mode=='Gaussian Naive Bayes':cov=np.diag(np.diag(cov))
        sign,ld=np.linalg.slogdet(cov);assert sign>0
        dd=z-m;h=np.einsum('ij,jk,ik->i',dd,np.linalg.inv(cov),dd);LL.append(-.5*(ld+h))
    pr=np.zeros((len(z),3));pr[:,cl]=softmax(np.array(LL).T,axis=1)
    assert np.isfinite(pr).all()
    return s.aggregate(pr)


def calc(tr,te):
    study=s.STUDY;d=study.d;mat,_,_,targets=study.prepared(tr);ti=d.rows(tr)
    tt=np.concatenate([d.person_rows[i] for i in te]);owner=d.who[ti]
    assert np.array_equal(d.who[tt].reshape(-1,6)[:,0],te)
    candidate={**study.cols,'flux-fusion':[*study.cols['fusion'],study.names.index(FEATURE)]}
    allp={};all_y={}
    for method,sv in targets.items():
        y=np.searchsorted(EDGES,np.round(sv,10),side='right');cnt=np.bincount(y[owner],minlength=3)
        cl=np.flatnonzero(cnt);w=len(owner)/(len(cl)*cnt[y[owner]]);all_y[method]=y[te]
        for mode,v in candidate.items():
            z=mat[tt][:,v];x=mat[ti][:,v]
            for k,(fn,scale) in enumerate(OPTIONS):
                p=(s.classify('LR',scale,x,z,y[owner],sv[owner],w,cl,cnt)[0] if k==0 else
                   gauss(x,z,y[owner],cl,fn,scale))
                allp[method,mode,k]=p.argmax(-1)
    return allp,all_y


def outer(job):
    scope,tr,te=job;d=s.STUDY.d;s.STUDY.fold_sources.clear()
    allp={};all_y={}
    for pid in tr:
        p,y=calc([a for a in tr if a!=pid],[pid]);
        for k,v in p.items():allp.setdefault(k,[]).extend(v)
        for k,v in y.items():all_y.setdefault(k,[]).extend(v)
    p,y=calc(tr,te);rows=[]
    for key in dict.fromkeys((a,b) for a,b,k in p):
        m,v=key
        score={k:(*s.values(np.asarray(all_y[m]),np.asarray(allp[m,v,k]))[:3],-k) for k in range(len(OPTIONS))}
        for group,k in [('従来LR',0),*[(gr,max((k for k,q in enumerate(OPTIONS) if q[0]==gr),key=score.__getitem__))
                                     for gr in ('縮小QDA','Gaussian Naive Bayes')]]:
            for i,t,z in zip(te,y[m],p[m,v,k]):rows.append(dict(scope=scope,method=m,input=v,person=d.ids[i],
                classifier=group,shrinkage=OPTIONS[k][1],truth=int(t),pred=int(z)))
    return rows


def main():
    if OUT.exists():raise FileExistsError(OUT)
    start=time.monotonic();r=s.Study((('LR',.1),),['uniform','linear']).d
    jobs=[('LOPO',[j for j in range(28) if j!=i],[i]) for i in range(28)]+[('旧20→追加8',r.old.tolist(),r.new.tolist())]
    chosen=[]
    with ProcessPoolExecutor(max_workers=8,initializer=s.init,initargs=((('LR',.1),),['uniform','linear']),mp_context=get_context('spawn')) as pool:
        for f in as_completed([pool.submit(outer,j) for j in jobs]):chosen.extend(f.result())
    d=pd.DataFrame(chosen);res=[]
    for key,g in d.groupby(['scope','method','input','classifier'],sort=True):
        a,b,n,c,_=s.values(g.truth.to_numpy(),g.pred.to_numpy());res.append(dict(**dict(zip(['scope','method','input','classifier'],key)),
            n=len(g),correct=n,accuracy=n/len(g),macro_f1=a,uar=b,middle_correct=int(c[1,1]),middle_total=int(c[1].sum()),cm=json.dumps(c.tolist())))
    df=pd.DataFrame(res)
    check=df.query('scope=="LOPO" and classifier=="従来LR"').set_index(['method','input']).correct
    for key,n in {( 'linear','fusion'):20,('linear','flux-fusion'):24,('uniform','fusion'):23,('uniform','text'):14}.items():assert check.loc[key]==n
    OUT.mkdir();write(OUT,'ガウス分類器比較.csv',df);write(OUT,'被験者別予測.csv',d)
    (OUT/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,condition='Nested within-person exclusion; fixed inputs; class prior uniform; tuning only shrinkage within classifier.',reproduces_reference=True),ensure_ascii=False))


if __name__=='__main__':main()
