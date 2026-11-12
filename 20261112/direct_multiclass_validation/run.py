"""Direct K-class person prediction: never merge probabilities into 3 classes."""
import os,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ['GRANULARITY_OUTPUT_DIR']=str(HERE)
sys.path.insert(0,str(HERE.parent/'hierarchical_class_granularity'))
from experiment import *


def direct_pool(p):
    ordered=np.sort(p,axis=1);w=np.maximum(ordered[:,-1]-ordered[:,-2],.05)
    w=w/w.sum()
    return w@p,w


def main():
    start=time.monotonic();d=Data();e=Experiment(d)
    protected=pd.read_csv(HERE.parent/'hierarchical_class_granularity/protected_before.csv')
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    json_new('protocol.json',dict(task='Direct K-class official-score participant prediction; NO remapping to3',
        specs=MAIN,models=['nominal','ordinal'],families=FAMILIES,
        weighting='equal total mass per DIRECT fine class, same balanced rule for all K',
        pooling='K-class top2 margin, floor .05, normalized over six answers',
        primary='fixed C=.1',secondary='training-person LOPO selects C by DIRECT K-class MacroF1, balanced accuracy, accuracy',
        caution='Different K are different tasks; all28 and new8 already explored. Boundaries exploratory.'))
    distributions=[]
    for spec,(edges,mapping) in MAIN.items():
        for name,people in [('all28',range(28)),('old20',d.old),('new8',d.new)]:
            distributions.append(dict(spec=spec,scope=name,boundaries=json.dumps(edges),counts=json.dumps(np.bincount(d.labels[spec][list(people)],minlength=len(mapping)).tolist())))
    csv_new('label_distributions.csv',distributions)
    rows=[];inners=[];selected=[];answers=[]
    for scope in ['all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            assert not set(train)&set(test)
            for family in FAMILIES:
                for model in ['nominal','ordinal']:
                    for spec in MAIN:
                        k=len(MAIN[spec][1]);truth=d.labels[spec]
                        candidates=[]
                        for order,C in enumerate(CS):
                            pp=[]
                            for person in train:
                                sub=tuple(p for p in train if p!=person)
                                fit=e.predict(sub,family,model,spec,C,'fine_balanced')
                                q,w=direct_pool(fit['p'][d.person_rows[person]])
                                pp.append(q.argmax())
                            mm=metrics(truth[list(train)],pp,k)
                            rec=dict(scope=scope,fold=fold,family=family,model=model,spec=spec,C=C,order=order,**mm)
                            candidates.append(rec);inners.append(rec)
                        best=max(candidates,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],-r['order']))
                        selected.append(dict(scope=scope,fold=fold,family=family,model=model,spec=spec,C=best['C'],train_people=';'.join(d.ids[i] for i in train)))
                        for stage,C in [('fixed',.1),('tuned',best['C'])]:
                            fit=e.predict(train,family,model,spec,C,'fine_balanced')
                            for person in test:
                                raw=fit['p'][d.person_rows[person]];q,w=direct_pool(raw)
                                r=dict(scope=scope,fold=fold,family=family,model=model,spec=spec,k=k,stage=stage,C=C,
                                    participant_id=d.ids[person],cohort=d.cohort[person],official_score=d.scores[person],
                                    truth=int(truth[person]),predicted=int(q.argmax()),
                                    train_people=';'.join(d.ids[i] for i in train),test_people=';'.join(d.ids[i] for i in test))
                                r.update({f'p{i}':float(q[i]) if i<k else np.nan for i in range(5)});rows.append(r)
                                for j in range(6):
                                    answers.append(dict(scope=scope,fold=fold,family=family,model=model,spec=spec,stage=stage,
                                        participant_id=d.ids[person],question_id=j+1,weight=float(w[j]),probabilities=json.dumps(raw[j].tolist())))
            print(scope,fold+1,'fits',e.fits,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);summary=[]
    for key,z in f.groupby(['scope','family','model','spec','stage']):
        scope,family,model,spec,stage=key;k=int(z.k.iloc[0]);mm=metrics(z.truth,z.predicted,k)
        cm=np.array(json.loads(mm['cm']));support=cm.sum(1)
        majority=max(np.bincount(d.labels[spec][d.old],minlength=k)) if scope=='old20_to_new8' else None
        # Majority predictions are learned separately in each held-out fold.
        majority_pred=[]
        for r in z.itertuples():
            tr=[d.lookup[p] for p in r.train_people.split(';')]
            majority_pred.append(int(np.bincount(d.labels[spec][tr],minlength=k).argmax()))
        baseline=metrics(z.truth,majority_pred,k)
        summary.append(dict(scope=scope,family=family,model=model,spec=spec,stage=stage,k=k,**mm,
            within_one_class=float((abs(z.truth-z.predicted)<=1).mean()),
            per_class_recall=json.dumps(np.divide(cm.diagonal(),support,out=np.zeros(k),where=support>0).tolist()),
            absent_true_classes=json.dumps(np.flatnonzero(support==0).tolist()),
            majority_correct=baseline['correct'],majority_macro_f1=baseline['macro_f1']))
    csv_new('participant_predictions.csv',f);csv_new('answer_probabilities.csv',answers)
    csv_new('metrics.csv',summary);csv_new('inner_scores.csv',inners);csv_new('selected_C.csv',selected);csv_new('fit_audit.csv',e.audits)
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    assert all(r['converged'] for r in e.audits)
    json_new('validation.json',dict(all_fits_converged=True,fits=e.fits,seconds=time.monotonic()-start,
        protected_files_unchanged=len(protected),train_test_disjoint=True,no_probability_remapping=True,
        preprocessing_train_only=True,fine_label_C_selection_train_only=True))
    print(pd.DataFrame(summary).query("model=='nominal'")[['scope','family','spec','stage','correct','macro_f1']].to_string(index=False))


if __name__=='__main__':main()
