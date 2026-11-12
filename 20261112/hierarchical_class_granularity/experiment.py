"""Nested 3/4/5 score-class learning, always evaluated on the original 3 classes."""
from pathlib import Path
import os,sys,json,hashlib,time,warnings,copy
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('GRANULARITY_OUTPUT_DIR',str(Path(__file__).resolve().parent))).resolve()
OUT.relative_to(ROOT)
os.environ['FOLLOWUP_OUTPUT_DIR']=str(OUT);os.environ['AUDIT_OUTPUT_DIR']=str(OUT)
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0,str(ROOT/'20261109/one_hour_followup'))
from study import a,Engine,aggregate,classifier,SimpleImputer,RobustScaler,make_pipeline
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from sklearn.exceptions import ConvergenceWarning
from ordinal_model import ProportionalOdds,objective

LABELS=['低','中','高'];CS=[.1,.03,.3,1.];FAMILIES=['text','audio','fusion']
MAIN={'k3':([36.,56.],[0,1,2]),'k4':([36.,44.,56.],[0,1,1,2]),
      'k5':([28.,36.,44.,56.],[0,0,1,1,2])}
SENSITIVITY={'k4_mid48':([36.,48.,56.],[0,1,1,2]),
 'k5_low24_mid44':([24.,36.,44.,56.],[0,0,1,1,2]),
 'k5_low24_mid48':([24.,36.,48.,56.],[0,0,1,1,2]),
 'k5_low28_mid48':([28.,36.,48.,56.],[0,0,1,1,2])}
SPECS=dict(MAIN,**SENSITIVITY)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new_path(name):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    return p
def csv_new(name,rows):
    with new_path(name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)
def json_new(name,obj):
    with new_path(name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def md_new(name,text):
    with new_path(name).open('x',encoding='utf-8') as f:f.write(text)
def metrics(y,p,k=3):
    y=np.asarray(y,int);p=np.asarray(p,int);cm=np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    recall=np.divide(cm.diagonal(),cm.sum(1),out=np.zeros(k),where=cm.sum(1)>0)
    precision=np.divide(cm.diagonal(),cm.sum(0),out=np.zeros(k),where=cm.sum(0)>0)
    f1=np.divide(2*recall*precision,recall+precision,out=np.zeros(k),where=recall+precision>0)
    result=dict(n=len(y),correct=int(cm.trace()),accuracy=float(cm.trace()/len(y)),macro_f1=float(f1.mean()),
        balanced_accuracy=float(recall[cm.sum(1)>0].mean()),ordinal_class_mae=float(abs(p-y).mean()),
        cm=json.dumps(cm.tolist()))
    if k==3:result.update(recall_low=float(recall[0]),recall_mid=float(recall[1]),recall_high=float(recall[2]),severe_errors=int((abs(p-y)==2).sum()))
    return result


class Data:
    def __init__(self):
        # Reuse the frozen feature pipeline without loading AI answer labels.
        a.r.init();self.g=a.r.G;self.v,_=a.r.features(a.WIN);self.ids=list(self.g['ids'])
        self.lookup={pid:i for i,pid in enumerate(self.ids)}
        self.who=np.array([self.lookup[pid] for pid in self.g['who']])
        self.person_rows={p:np.array(sorted(np.flatnonzero(self.who==p),key=lambda i:self.g['q'][i])) for p in range(28)}
        self.cohort=self.g['d'].groupby('participant_id').cohort.first().reindex(self.ids).to_numpy()
        self.old=np.flatnonzero(self.cohort=='old20');self.new=np.flatnonzero(self.cohort=='new8')
        scores=pd.read_csv(ROOT/'20261109/two_hour_research_audit/score_regression/official_scores.csv')
        self.scores=scores.set_index('participant_id').reindex(self.ids).official_score.to_numpy(float)
        self.labels={name:np.searchsorted(edges,self.scores,side='right') for name,(edges,mapping) in SPECS.items()}
        self.coarse=self.labels['k3'];self.matrices={}
        assert len(self.old)==20 and len(self.new)==8
        assert np.array_equal(np.array([LABELS.index(x) for x in self.g['d'].true_label]),self.coarse[self.who])
        for name,(edges,mapping) in SPECS.items():assert np.array_equal(np.array(mapping)[self.labels[name]],self.coarse)
    def rows(self,people):return np.flatnonzero(np.isin(self.who,list(people)))
    def matrix(self,train,family):
        key=(tuple(sorted(train)),family)
        if key not in self.matrices:
            ix=self.rows(train)
            if family=='text':raw=self.g['text']
            else:
                core=a.r.prep(self.v,ix)
                raw=core if family=='audio' else np.c_[self.g['text'],core]
            prep=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(raw[ix])
            self.matrices[key]=prep.transform(raw)
        return self.matrices[key]
    def splits(self,scope):
        if scope=='old20_to_new8':return [(tuple(self.old),tuple(self.new))]
        return [(tuple(p for p in range(28) if p!=test),(test,)) for test in range(28)]


def merge(p,mapping):
    out=np.zeros((len(p),3))
    for fine,coarse in enumerate(mapping):out[:,coarse]+=p[:,fine]
    assert np.allclose(out.sum(1),1)
    return out


def pool(p,mapping,reference_weights=None):
    coarse=merge(p,mapping);ordered=np.sort(coarse,axis=1)
    raw=np.maximum(ordered[:,-1]-ordered[:,-2],.05)
    weights=raw/raw.sum() if reference_weights is None else reference_weights
    fine=weights@p;three=merge(fine[None,:],mapping)[0]
    assert np.allclose(three,weights@coarse)
    return dict(fine=fine,three=three,weights=weights,coarse_answers=coarse)


class Experiment:
    def __init__(self,d):self.d=d;self.cache={};self.audits=[];self.inner=[];self.choices=[];self.fits=0
    def predict(self,train,family,model,spec,C,weighting='original3'):
        train=tuple(sorted(train));key=(train,family,model,spec,float(C),weighting)
        if key in self.cache:return self.cache[key]
        ix=self.d.rows(train);x=self.d.matrix(train,family);y=self.d.labels[spec][self.d.who[ix]];k=len(SPECS[spec][1])
        coarse=self.d.coarse[self.d.who[ix]];weight_target=coarse if weighting=='original3' else y
        nclasses=3 if weighting=='original3' else k
        counts=np.bincount(weight_target,minlength=nclasses)
        assert (counts>0).all() and len(set(self.d.labels[spec][list(train)]))==k
        weight=len(ix)/(nclasses*counts[weight_target]);assert np.isclose(weight.sum(),len(ix))
        if weighting=='within_coarse_balanced':
            # Supplemental diagnostic: equal original-class mass, equal fine-bin mass within each original class.
            per_coarse=np.bincount(SPECS[spec][1],minlength=3)
            fine_counts=np.bincount(y,minlength=k)
            weight=len(ix)/(3*per_coarse[coarse]*fine_counts[y])
        if weighting in ['original3','within_coarse_balanced']:
            assert np.allclose(np.bincount(coarse,weights=weight,minlength=3),len(ix)/3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            if model=='nominal':
                estimator=classifier(C,None).fit(x[ix],y,sample_weight=weight)
                assert np.array_equal(estimator.classes_,np.arange(k))
                p=estimator.predict_proba(x);success=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
                nit=int(estimator.n_iter_.max());gradient=np.nan;theta=[];beta=estimator.coef_.tolist();retried=False
            else:
                estimator=ProportionalOdds(C=C,k=k).fit(x[ix],y,sample_weight=weight)
                p=estimator.predict_proba(x);success=estimator.success_;nit=estimator.n_iter_
                gradient=estimator.gradient_norm_;theta=estimator.thresholds_.tolist();beta=estimator.coef_.tolist();retried=estimator.retried
        means=np.array([self.d.scores[list(train)][self.d.labels[spec][list(train)]==c].mean() for c in range(k)])
        assert np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(1),1)
        out=dict(p=p,score_means=means,success=success)
        self.cache[key]=out;self.fits+=1
        self.audits.append(dict(train_people=';'.join(self.d.ids[p] for p in train),family=family,model=model,
            spec=spec,C=C,weighting=weighting,n_people=len(train),n_answers=len(ix),class_counts=json.dumps(np.bincount(y,minlength=k).tolist()),
            original_class_weight_totals=json.dumps(np.bincount(coarse,weights=weight,minlength=3).tolist()),
            converged=bool(success),iterations=nit,gradient_norm=gradient,retried=retried,
            ordered_thresholds=json.dumps(theta),coefficients=json.dumps(beta),training_input_sha256=hashlib.sha256(x[ix].tobytes()).hexdigest()))
        return out
    def choose(self,train,family,model,spec):
        rows=[]
        for i,C in enumerate(CS):
            pp=[]
            for person in train:
                subset=tuple(p for p in train if p!=person)
                raw=self.predict(subset,family,model,spec,C)['p'][self.d.person_rows[person]]
                pp.append(pool(raw,SPECS[spec][1])['three'].argmax())
            m=metrics(self.d.coarse[list(train)],pp)
            rows.append(dict(C=C,order=i,**m))
        best=max(rows,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],-r['order']))
        return best,rows


def preserve():
    paths=set()
    prior=ROOT/'20261112/estimation_method_study/protected_before.csv'
    for r in pd.read_csv(prior).itertuples():
        assert sha(r.path)==r.sha256,r.path;paths.add(Path(r.path))
    paths.add(prior)
    for directory in ['20261112/estimation_method_study','20261109/one_hour_followup','20261109/two_hour_research_audit']:
        for p in (ROOT/directory).rglob('*'):
            if p.is_file() and not any(t in p.parts for t in ['vendor','.venv','.models','.pip_cache','weights','tmp','runtime_cache','__pycache__']):paths.add(p)
    csv_new('protected_before.csv',[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths)])
    return paths


def unit_tests(d):
    rng=np.random.default_rng(2026111204);rows=[]
    for k in [3,4,5]:
        x=rng.normal(size=(30,3));y=np.arange(30)%k;w=rng.uniform(.5,1.5,30);z=np.r_[rng.normal(size=3)*.1,-.8,np.repeat(.3,k-2)]
        error=check_grad(lambda t:objective(t,x,y,w,.1,k)[0],lambda t:objective(t,x,y,w,.1,k)[1],z)
        assert error<2e-5,error
        fit=ProportionalOdds(.1,k).fit(x,y,w);p=fit.predict_proba(x)
        assert fit.success_ and (np.diff(fit.thresholds_)>0).all() and p.min()>=0 and np.allclose(p.sum(1),1)
        rows.append(dict(test='ordinal_gradient_and_ordered_probability',k=k,error=float(error),passed=True))
    x=rng.normal(size=(50,3));y=np.arange(50)%2;w=rng.uniform(.5,1.5,50)
    o=ProportionalOdds(.1,2).fit(x,y,w);b=classifier(.1,None).set_params(tol=1e-10).fit(x,y,sample_weight=w)
    diff=float(abs(o.predict_proba(x)-b.predict_proba(x)).max());assert diff<1e-5,diff
    rows.append(dict(test='ordinal_binary_matches_binary_LR',max_difference=diff,passed=True))
    mapping=SPECS['k5'][1];p=rng.dirichlet(np.ones(5),6);r=pool(p,mapping)
    assert np.allclose(aggregate(merge(p,mapping)),r['three'])
    rows.append(dict(test='merge_before_confidence_aggregation',passed=True))
    train=tuple(d.old);e=Experiment(d);xx=d.matrix(train,'fusion');ix=d.rows(train)
    anchored=e.predict(train,'fusion','nominal','k3',.1)['p']
    original=classifier().fit(xx[ix],d.coarse[d.who[ix]]).predict_proba(xx)
    diff=float(abs(anchored-original).max());assert diff<1e-8,diff
    rows.append(dict(test='original3_weighting_reproduces_balanced_LR',max_difference=diff,passed=True))
    changed=copy.copy(d);changed.scores=d.scores.copy();changed.coarse=d.coarse.copy()
    changed.labels={k:v.copy() for k,v in d.labels.items()}
    changed.scores[d.new]=99;changed.coarse[d.new]=2
    for spec in changed.labels:changed.labels[spec][d.new]=len(SPECS[spec][1])-1
    for model in ['nominal','ordinal']:
        original_e=Experiment(d);changed_e=Experiment(changed)
        for spec in MAIN:
            aa=original_e.predict(train,'fusion',model,spec,.1)['p'];bb=changed_e.predict(train,'fusion',model,spec,.1)['p']
            assert np.allclose(aa,bb,atol=1e-10)
        rows.append(dict(test='heldout_score_label_mutation_does_not_change_prediction',model=model,passed=True))
    json_new('unit_tests.json',dict(checks=rows,all_passed=True))


def main():
    started=time.monotonic();paths=preserve();d=Data()
    protocol=dict(primary_question='Does finer supervised learning improve the ORIGINAL three-class participant-score prediction?',
        main_labels=MAIN,sensitivity_labels=SENSITIVITY,C_values=CS,inputs=FAMILIES,
        primary_model='nominal LR, C=.1, original3 sample weights, original coarse probability confidence pooling',
        secondary_model='joint proportional-odds logistic maximum likelihood; ordered thresholds and shared slope, L2 slopes only',
        weight_control='nominal fixed C=.1 with fine-class-balanced weights; not primary',
        scopes=['all28_LOPO','old20_to_new8'],fine_boundary_selection='Fixed before results; not selected using accuracy',
        tuning='training-person LOPO, original3 Macro-F1 then balanced accuracy then accuracy then fixed C order',
        aggregation='sum fine probabilities into original3 BEFORE computing answer confidence; same resulting weights also aggregate fine probabilities',
        diagnostics=['fixed original3-model answer weights','fine argmax mapped versus sum probabilities','boundary sensitivity at fixed C',
                     'train-only class-mean score expectation as auxiliary MAE, not score-regression learning'],
        original_targets='Official score-based person P only; no AI content Q read by this adapter',
        caution='All28 and additional8 already explored; prior feature/VAD selection bias remains; no global optimum or psychological causation claim')
    json_new('protocol.json',protocol)
    distribution=[]
    for spec,(edges,mapping) in SPECS.items():
        for scope,poolp in [('all28',np.arange(28)),('old20',d.old),('new8',d.new)]:
            distribution.append(dict(spec=spec,scope=scope,boundaries=json.dumps(edges),mapping=json.dumps(mapping),counts=json.dumps(np.bincount(d.labels[spec][poolp],minlength=len(mapping)).tolist())))
    csv_new('label_distributions.csv',distribution)
    csv_new('derived_labels_separate.csv',[dict(participant_id=d.ids[p],cohort=d.cohort[p],official_score=d.scores[p],
        original3=LABELS[d.coarse[p]],**{spec:int(d.labels[spec][p]) for spec in SPECS}) for p in range(28)])
    unit_tests(d);e=Experiment(d);predictions=[];answers=[];choices=[];inner=[]
    def record(scope,fold,train,test,family,model,spec,C,stage,weighting='original3',reference=False):
        fit=e.predict(train,family,model,spec,C,weighting);mapping=SPECS[spec][1];k=len(mapping)
        variant=f'{model}|{spec}|{family}|{weighting}|{stage}'+(f'|C={C:g}' if stage=='C_grid' else '')
        for person in test:
            ix=d.person_rows[person];raw=fit['p'][ix];refw=None
            if reference:
                raw3=e.predict(train,family,model,'k3',C)['p'][ix]
                refw=pool(raw3,[0,1,2])['weights']
            rr=pool(raw,mapping,refw);q=rr['three'];fine=rr['fine'];truth=int(d.coarse[person])
            row=dict(scope=scope,fold=fold,variant=variant,family=family,model=model,spec=spec,n_classes=k,C=C,
                stage=stage,weighting=weighting,participant_id=d.ids[person],cohort=d.cohort[person],
                official_score=d.scores[person],truth=LABELS[truth],predicted=LABELS[q.argmax()],
                truth_fine=int(d.labels[spec][person]),predicted_fine=int(fine.argmax()),
                mapped_fine_argmax=LABELS[mapping[fine.argmax()]],p_low=q[0],p_mid=q[1],p_high=q[2],
                expected_score=float(fine@fit['score_means']),max_answer_weight=float(rr['weights'].max()),
                train_people=';'.join(d.ids[p] for p in train),test_people=';'.join(d.ids[p] for p in test))
            row.update({f'p_fine{i}':float(fine[i]) if i<k else np.nan for i in range(5)})
            predictions.append(row)
            if stage in ['fixed','nested','fixed_reference_weights']:
                for j,idx in enumerate(ix):
                    ar=dict(scope=scope,variant=variant,participant_id=d.ids[person],question_id=str(d.g['q'][idx]),
                        original_person_truth=LABELS[truth],fine_person_truth=int(d.labels[spec][person]),
                        answer_weight=float(rr['weights'][j]),p_low=float(rr['coarse_answers'][j,0]),
                        p_mid=float(rr['coarse_answers'][j,1]),p_high=float(rr['coarse_answers'][j,2]))
                    ar.update({f'p_fine{i}':float(raw[j,i]) if i<k else np.nan for i in range(5)})
                    answers.append(ar)
    for scope in ['all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            assert not set(train)&set(test)
            for family in FAMILIES:
                for model in ['nominal','ordinal']:
                    for spec in MAIN:
                        winner,scores=e.choose(train,family,model,spec)
                        choices.append(dict(scope=scope,fold=fold,family=family,model=model,spec=spec,C=winner['C'],
                            train_people=';'.join(d.ids[p] for p in train),test_people=';'.join(d.ids[p] for p in test)))
                        inner.extend(dict(scope=scope,fold=fold,family=family,model=model,spec=spec,**r) for r in scores)
                        for C in CS:record(scope,fold,train,test,family,model,spec,C,'C_grid')
                        record(scope,fold,train,test,family,model,spec,.1,'fixed')
                        record(scope,fold,train,test,family,model,spec,winner['C'],'nested')
                        record(scope,fold,train,test,family,model,spec,.1,'fixed_reference_weights',reference=True)
                        if model=='nominal':record(scope,fold,train,test,family,model,spec,.1,'weight_control',weighting='fine_balanced')
                    for spec in SENSITIVITY:record(scope,fold,train,test,family,model,spec,.1,'boundary')
            if (fold+1)%2==0 or scope=='old20_to_new8':
                print(scope,fold+1,'/',len(d.splits(scope)),'fits',e.fits,'seconds',round(time.monotonic()-started,1),flush=True)
        csv_new(f'predictions_{scope}.csv',[r for r in predictions if r['scope']==scope])
    csv_new('participant_predictions.csv',predictions);csv_new('answer_probabilities.csv',answers)
    csv_new('selected_C.csv',choices);csv_new('inner_scores.csv',inner);csv_new('fit_audit.csv',e.audits)
    summary=[]
    f=pd.DataFrame(predictions)
    for (scope,variant),z in f.groupby(['scope','variant']):
        row=z.iloc[0];mm=metrics([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])
        fm=metrics(z.truth_fine,z.predicted_fine,int(row.n_classes))
        summary.append(dict(scope=scope,variant=variant,model=row.model,family=row.family,spec=row.spec,
            stage=row.stage,weighting=row.weighting,n_classes=int(row.n_classes),**mm,
            fine_correct=fm['correct'],fine_accuracy=fm['accuracy'],fine_macro_f1=fm['macro_f1'],fine_cm=fm['cm'],
            auxiliary_score_mae=float(abs(z.expected_score-z.official_score).mean())))
    csv_new('metrics.csv',summary)
    expected=pd.read_csv(ROOT/'20261112/estimation_method_study/main/predictions.csv')
    for scope in ['all28_LOPO','old20_to_new8']:
        for family in FAMILIES:
            ref=expected[(expected.scope==scope)&(expected.family==family)&(expected.method=='legacy_answer_lr')].set_index('participant_id').sort_index()
            actual=f[(f.scope==scope)&(f.family==family)&(f.model=='nominal')&(f.spec=='k3')&(f.stage=='fixed')].set_index('participant_id').sort_index()
            assert ref.predicted.equals(actual.predicted)
            assert np.allclose(ref[['p_low','p_mid','p_high']],actual[['p_low','p_mid','p_high']],atol=1e-8)
    assert all(r['converged'] for r in e.audits),'Nonconverged fit; report must not silently ignore it'
    before=pd.read_csv(OUT/'protected_before.csv')
    for r in before.itertuples():assert sha(r.path)==r.sha256,r.path
    json_new('validation_training.json',dict(seconds=time.monotonic()-started,fits=e.fits,
        all_converged=True,ordinal_retries=sum(r['retried'] for r in e.audits),
        legacy_original3_predictions_reproduced=True,protected_files=len(before),protected_files_unchanged=True,
        all_subjects_disjoint=True,preprocessing_train_only=True,no_Q_target_used=True))
    print(pd.DataFrame(summary).query("family=='fusion' and stage in ['fixed','nested']")
        [['scope','model','spec','stage','correct','macro_f1','recall_mid','fine_correct']].to_string(index=False),flush=True)


if __name__=='__main__':main()
