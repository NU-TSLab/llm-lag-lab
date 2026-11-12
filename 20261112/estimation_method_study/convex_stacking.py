"""Exploratory follow-up: OOF-learned convex expert combination, not test-picked weights."""
from foundation_engine import *
from scipy.optimize import minimize


EXPERTS=['text','fusion','raw_run','tabpfn_native_balanced']


class StackEngine:
    def __init__(self):
        self.e=FoundationEngine();self.s=self.e.s;self.d=self.e.d;self.y=self.e.y;self.cache={};self.fits=0
        pfn=json.loads((OUT/'foundation/tabpfn_local_checkpoint.json').read_text())
        self.model=TabPFNClassifier(n_estimators=8,model_path=pfn['path'],device='cpu',random_state=42,
            n_preprocessing_jobs=1,balance_probabilities=True)
        raw=self.d.v[self.d.g['aidx'],1]
        self.run=np.array([raw[self.d.person_rows[p]].mean() for p in range(28)])[:,None]

    def raw(self,train,population):
        train=tuple(sorted(train));key=(train,tuple(sorted(population)))
        if key in self.cache:return self.cache[key]
        test=[p for p in population if p not in train];result={p:[] for p in test}
        for family in ['text','fusion']:
            pp=self.s.e.raw(train,family)
            for p in test:result[p].append(aggregate(pp[self.d.person_rows[p]]))
        run=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(self.run[list(train)]).transform(self.run)
        model=classifier().fit(run[list(train)],self.y[list(train)])
        for p in test:result[p].append(model.predict_proba(run[[p]])[0])
        arr=self.d.inputs(train,'fusion');means=np.array([arr[self.d.person_rows[p]].mean(0) for p in range(28)])
        x=SimpleImputer(strategy='median').fit(means[list(train)]).transform(means)
        self.model.fit(x[list(train)],self.y[list(train)]);self.fits+=1
        for p in test:
            pp=np.zeros(3);pp[np.asarray(self.model.classes_,int)]=self.model.predict_proba(x[[p]])[0]
            result[p].append(pp);result[p]=np.asarray(result[p])
        self.cache[key]=result;return result


def fit_weights(prob,y,balanced):
    count=np.bincount(y,minlength=3);sample=len(y)/(3*count[y]) if balanced else np.ones(len(y))
    target=np.eye(3)[y]
    def objective(w):
        prediction=np.einsum('nmc,m->nc',prob,w)
        return float(np.mean(sample*np.sum((prediction-target)**2,axis=1))+.1*np.sum((w-.25)**2))
    fit=minimize(objective,np.ones(4)/4,method='SLSQP',bounds=[(0,1)]*4,
        constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options=dict(ftol=1e-10,maxiter=1000))
    assert fit.success and abs(fit.x.sum()-1)<1e-8 and fit.x.min()>-1e-8
    return fit.x


def main():
    e=StackEngine();rows=[];choices=[];start=time.monotonic()
    json_new('stacking/protocol.json',dict(experts=EXPERTS,
        rationale='Cross-validated convex stacking/Super Learner idea; avoid unstable single-model hard choice.',
        discovery='Exploratory follow-up conceived after observing current individual methods; not preregistered independent evidence.',
        methods=['equal4','OOF_Brier_L2_0.1','OOF_balanced_Brier_L2_0.1'],
        weights='nonnegative sum1, training-person OOF probabilities only; heldout labels never used',
        whole_pipeline='Models refit on outer training people; no expert sees heldout person',new8='Previously explored diagnostic cohort'))
    for scope in ['old20_to_new8','old20_LOPO','all28_LOPO']:
        pop=tuple(e.d.old) if scope!='all28_LOPO' else tuple(range(28))
        for fold,(train,test) in enumerate(e.d.splits(scope)):
            oof=[]
            for person in train:
                subset=tuple(p for p in train if p!=person);oof.append(e.raw(subset,pop)[person])
            oof=np.asarray(oof);w0=fit_weights(oof,e.y[list(train)],False);w1=fit_weights(oof,e.y[list(train)],True)
            predictions=e.raw(train,tuple(set(pop)|set(test)))
            for name,w in [('equal4',np.ones(4)/4),('OOF_Brier_L2_0.1',w0),('OOF_balanced_Brier_L2_0.1',w1)]:
                choices.append(dict(scope=scope,fold=fold,method=name,**{f'weight_{k}':v for k,v in zip(EXPERTS,w)},
                    train_people=';'.join(e.d.ids[p] for p in train),test_people=';'.join(e.d.ids[p] for p in test)))
                for person in test:
                    pp=np.average(predictions[person],axis=0,weights=w)
                    rows.append(dict(scope=scope,method=name,participant_id=e.d.ids[person],truth=LABELS[e.y[person]],
                        predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
            if (fold+1)%7==0 or scope=='old20_to_new8':print('Convex stacking',scope,fold+1,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);summary=[]
    for key,z in f.groupby(['scope','method']):summary.append(dict(zip(['scope','method'],key),
        **metric([LABELS.index(a) for a in z.truth],[LABELS.index(a) for a in z.predicted])))
    csv_new('stacking/predictions.csv',rows);csv_new('stacking/choices.csv',choices);csv_new('stacking/metrics.csv',summary)
    json_new('stacking/validation.json',dict(seconds=time.monotonic()-start,fits=e.fits,
        network_attempts=e.e.network_attempts,OOF_meta_learning_only=True,test_weights_selected=False))
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__=='__main__':main()
