"""Sensitivity analysis: summarize six feature vectors before predicting one participant."""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import search_score_features_classifiers as s
from search_score_features_classifiers import np, pd, write, MODS, METHODS, EDGES, OPTIONS, sha

OUT=s.HERE/'scoring_feature_participant_units'
OPTIONS_PER_PERSON=tuple(OPTIONS[i] for i in (0,1,3,5,7,8,10,12,14,15))


class PersonStudy(s.Study):
    def run_fold(self,train,test,scope,outer=True):
        train=np.asarray(train,dtype=int);test=np.asarray(test,dtype=int)
        assert not np.intersect1d(train,test).size
        mat,per,pair,targets=self.prepared(train)
        a=np.array([mat[self.nh[i]].mean(0) for i in range(28)])
        yhat={};info={}
        for method,scores in targets.items():
            labels=np.searchsorted(EDGES,np.round(scores,10),side='right')
            y=labels[train];c=np.bincount(y,minlength=3);pr=np.flatnonzero(c)
            # Train objective has the same total LR regularization weight as
            # six equally weighted rows per person, without copying observations.
            sw=6*len(train)/(len(pr)*c[y]);cache={}
            if outer:
                info[method]=dict(scores=scores[test],labels=labels[test],train_counts=c)
            for mode in MODS:
                rec,rho,gr=self.recipes(train,per,pair,scores,mode)
                if outer:info[method,mode]=(rec,rho,gr)
                for recipe,cols in rec.items():
                    x,z=a[train][:,cols],a[test][:,cols]
                    for k,(f,opt) in enumerate(self.options):
                        key=(cols,k)
                        if key not in cache:
                            use=opt/6 if f=='Score-Ridge' else opt
                            # Identical repeats only on the unlabeled test side to
                            # reuse the original aggregation adapter; no effect on score.
                            cache[key]=s.classify(f,use,x,np.repeat(z,6,axis=0),y,scores[train],sw,pr,c)
                        yhat[method,mode,recipe,k]=cache[key]
        return yhat,info


def init():
    s.STUDY=PersonStudy(OPTIONS_PER_PERSON,list(METHODS))


def main(out,workers):
    if out.exists():raise FileExistsError(out)
    start=time.monotonic()
    out.mkdir(parents=True)
    before={p:sha(p) for p in s.INPUTS}
    init()
    d=s.STUDY.d;ids=np.arange(28)
    tasks=[('LOPO',ids[ids!=j].tolist(),[j]) for j in ids]
    tasks.append(('旧20→追加8',d.old.tolist(),d.new.tolist()))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,mp_context=get_context('spawn')) as pool:
        q=[pool.submit(s.outer,task) for task in tasks]
        for k,f in enumerate(as_completed(q),1):
            rows.append(f.result())
            if k%5==0 or k==len(q):
                print(k,'/',len(q),round(time.monotonic()-start,1),flush=True)
    a,b,c,d=(pd.concat([x[i] for x in rows],ignore_index=True) for i in range(4))
    sm=s.summarize(c,['scope','method','mode','stage'])
    fs=s.summarize(a,['scope','method','mode','recipe','classifier','param'])
    write(out,'被験者単位_LOPO選定.csv',sm);write(out,'被験者単位_固定条件.csv',fs)
    write(out,'被験者単位_選定の個別予測.csv',c);write(out,'被験者単位_選定と特徴量.csv',d)
    assert all(sha(p)==h for p,h in before.items())
    (out/'検証.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,models=OPTIONS_PER_PERSON,
        aggregation='arithmetic mean of six identically preprocessed feature vectors before fitting/predicting',
        comparable_baseline='legacy features and LR, weight total matched to answer-unit LR',
        model_limits='options differed for sensitivity; do not attribute a jointly optimized result solely to aggregation',
        nested_person_disjoint=True,historical_data_only=True),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=s.argparse.ArgumentParser();p.add_argument('--out',type=lambda x:Path(x).resolve(),default=OUT)
    p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    main(a.out,a.workers)
