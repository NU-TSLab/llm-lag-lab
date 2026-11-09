from study import *
from run_feature_unit import UnitEngine
from sklearn.model_selection import StratifiedKFold

def main():
    rows=[];choices=[];start=time.monotonic();reps=['answer_confidence','person_mean','person_median']
    for repeat in range(1,31):
        d=FollowData();e=UnitEngine(d)
        for scope,pool in [('all28',np.arange(28)),('old20',d.old)]:
            outer=StratifiedKFold(n_splits=4,shuffle=True,random_state=2026110900+repeat);predictions={(f,r):[] for f in ['text','fusion'] for r in reps};targets=[]
            for fold,(ii,jj) in enumerate(outer.split(pool,e.py[pool])):
                train=tuple(pool[ii]);test=tuple(pool[jj]);inner=StratifiedKFold(n_splits=3,shuffle=True,random_state=2026110950+repeat*4+fold);inner_splits=[(tuple(np.array(train)[i]),tuple(np.array(train)[j])) for i,j in inner.split(train,e.py[list(train)])]
                for family in ['text','fusion']:
                    for rep in reps:
                        scored=[]
                        for config in range(8):
                            yy=[];pp=[]
                            for itr,ite in inner_splits:
                                pp.extend(e.predict(itr,ite,family,rep,config));yy.extend(e.py[list(ite)])
                            p=np.array(pp);mm=metric(yy,p.argmax(1));scored.append((mm['macro_f1'],mm['balanced_accuracy'],mm['accuracy'],-config,config))
                        config=max(scored)[-1];prob=e.predict(train,test,family,rep,config);predictions[(family,rep)].extend(prob)
                        choices.append(dict(repeat=repeat,scope=scope,fold=fold,family=family,representation=rep,config=config))
                targets.extend(e.py[list(test)])
            for (family,rep),pp in predictions.items():
                p=np.array(pp);rows.append(dict(repeat=repeat,scope=scope,family=family,representation=rep,**metric(targets,p.argmax(1)),**probabilistic_metrics(targets,p)))
        if repeat%5==0:print('unit repeated',repeat,'elapsed',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);csv_new('unit_repeated/metrics.csv',f);csv_new('unit_repeated/choices.csv',choices);summary=[]
    for (scope,family,rep),z in f.groupby(['scope','family','representation']):
        base=f[(f.scope==scope)&(f.family=='text')&(f.representation==rep)].set_index('repeat');strong=f[(f.scope==scope)&(f.family=='text')&(f.representation=='answer_confidence')].set_index('repeat');zz=z.set_index('repeat')
        summary.append(dict(scope=scope,family=family,representation=rep,n_repeats=len(z),accuracy_mean=float(z.accuracy.mean()),accuracy_sd=float(z.accuracy.std()),f1_mean=float(z.macro_f1.mean()),
          better_than_matched_text=int((zz.accuracy>base.accuracy).sum()),better_than_answer_text=int((zz.accuracy>strong.accuracy).sum())))
    csv_new('unit_repeated/summary.csv',summary);json_new('unit_repeated/validation.json',dict(repeats=30,outer_participant_folds=4,inner_participant_folds=3,effective_person_weight=6,seconds=time.monotonic()-start,
      caution='Repeated same people; not independent experimental replications. Hyperparameters selected within training folds.'))
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
