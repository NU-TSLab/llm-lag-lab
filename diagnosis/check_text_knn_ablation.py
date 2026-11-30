"""Diagnose which settings contributed to the text-only nearest-neighbor result."""
import json

import search_score_features_classifiers as s
from search_score_features_classifiers import np,pd,write,EDGES
from sklearn.neighbors import KNeighborsClassifier

OUT=s.HERE/'scoring_text_knn_ablation'
CASES=[('距離重み・クラス補正・加重集約',11,'distance',True,True),
       ('クラス補正だけを外す',11,'distance',False,True),
       ('近傍内を等重みにする',11,'uniform',True,True),
       ('6回答集約だけを等重みにする',11,'distance',True,False),
       ('近傍数だけを5にする',5,'distance',True,True)]


def main():
    if OUT.exists():raise FileExistsError(OUT)
    d=s.Study((('LR',.1),),['uniform']);r=d.d
    loops=[('LOPO',[j for j in range(28) if j!=i],[i]) for i in range(28)]+[('旧20→追加8',r.old.tolist(),r.new.tolist())]
    records=[]
    for scope,tr,te in loops:
        r.matrices.clear()
        x=r.matrix(tuple(tr),'fusion')[:,:2];ti=r.rows(tr);tt=r.rows(te);owner=r.who[ti]
        y=r.coarse;n=np.bincount(y[owner],minlength=3);cl=np.flatnonzero(n);w=len(owner)/(len(cl)*n[y[owner]])
        methods={'従来ロジスティック回帰':s.classify('LR',.1,x[ti],x[tt],y[owner],r.scores[owner],w,cl,n)[0]}
        for name,k,ww,class_balance,weighted in CASES:
            mod=KNeighborsClassifier(n_neighbors=k,weights=ww,algorithm='brute',n_jobs=1).fit(x[ti],y[owner])
            a=mod.predict_proba(x[tt]);q=np.zeros((len(a),3))
            if class_balance:a=a/n[mod.classes_];a/=a.sum(1,keepdims=True)
            q[:,mod.classes_]=a
            out=s.aggregate(q) if weighted else q.reshape(-1,6,3).mean(1)
            if name==CASES[0][0]:assert np.allclose(out,s.classify('kNN',11,x[ti],x[tt],y[owner],r.scores[owner],w,cl,n)[0])
            methods[name]=out
        for name,pr in methods.items():
            for i,k in zip(te,pr.argmax(-1)):
                records.append(dict(scope=scope,method=name,participant=r.ids[i],truth=int(y[i]),pred=int(k)))
    allp=pd.DataFrame(records);q=[]
    for (scope,m),g in allp.groupby(['scope','method'],sort=False):
        a,b,n,cm,_=s.values(g.truth.to_numpy(),g.pred.to_numpy())
        q.append(dict(scope=scope,method=m,n=len(g),correct=n,macro_f1=a,uar=b,low_n=int(cm[0,0]),mid_n=int(cm[1,1]),
                      high_n=int(cm[2,2]),confusion=json.dumps(cm.tolist())))
    OUT.mkdir();write(OUT,'テキストk近傍法の1要因比較.csv',q);write(OUT,'被験者別の予測.csv',allp)


if __name__=='__main__':main()
