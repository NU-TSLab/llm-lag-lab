"""Same LR/loss scale and training-only C selection: aggregate inputs first vs probabilities later."""
from study import *

REPRESENTATIONS=['answer_confidence','answer_uniform','person_mean','person_median','person_mean_sd']

class UnitEngine:
    def __init__(self,d):
        self.d=d;self.y=np.array([LABELS.index(x) for x in d.g['d'].true_label]);self.py=np.array([self.y[d.person_rows[p][0]] for p in range(28)]);self.matrices={};self.cache={};self.fits=0
    def matrix(self,train,family,representation):
        if representation.startswith('answer'):return self.d.matrix(train,family)
        key=(tuple(sorted(train)),family,representation)
        if key not in self.matrices:
            x=self.d.inputs(train,family);m=np.array([x[self.d.person_rows[p]].mean(0) for p in range(28)])
            if representation=='person_median':m=np.array([np.median(x[self.d.person_rows[p]],axis=0) for p in range(28)])
            if representation=='person_mean_sd':m=np.c_[m,np.array([x[self.d.person_rows[p]].std(0,ddof=0) for p in range(28)])]
            self.matrices[key]=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(m[list(train)]).transform(m)
        return self.matrices[key]
    def predict(self,train,test,family,representation,config):
        # Both answer aggregation choices reuse the exact same underlying fitted LR.
        train=tuple(sorted(train));key=(train,family,'answers' if representation.startswith('answer') else representation,config)
        if key not in self.cache:
            c,w=CONFIGS[config];x=self.matrix(train,family,representation);tr=self.d.rows(train) if representation.startswith('answer') else np.array(train)
            y=self.y if representation.startswith('answer') else self.py;clf=classifier(c,w)
            if representation.startswith('answer'):clf.fit(x[tr],y[tr])
            else:clf.fit(x[tr],y[tr],sample_weight=np.repeat(6.,len(tr)))
            assert clf.n_iter_.max()<3000;p=np.zeros((len(x),3));p[:,clf.classes_.astype(int)]=clf.predict_proba(x);self.cache[key]=p;self.fits+=1
        pp=self.cache[key]
        if representation.startswith('answer'):
            rule='confidence' if representation=='answer_confidence' else 'uniform'
            return np.array([aggregate(pp[self.d.person_rows[p]],rule) for p in test])
        return pp[list(test)]
    def choose(self,train,family,rep):
        rows=[]
        for config in range(8):
            pred=[]
            for person in train:
                subset=tuple(p for p in train if p!=person);pred.append(self.predict(subset,[person],family,rep,config)[0])
            p=np.asarray(pred);mm=metric(self.py[list(train)],p.argmax(1));rows.append(dict(config=config,**mm))
        best=max(rows,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],-r['config']))
        return best,rows

def main():
    d=FollowData();e=UnitEngine(d);rows=[];choices=[];inner=[];start=time.monotonic();families=['text','audio','fusion','fusion_activity']
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            for family in families:
                for rep in REPRESENTATIONS:
                    best,scores=e.choose(train,family,rep)
                    for r in scores:inner.append(dict(scope=scope,fold=fold,family=family,representation=rep,**r))
                    choices.append(dict(scope=scope,fold=fold,family=family,representation=rep,config=best['config'],inner_f1=best['macro_f1'],inner_balanced_accuracy=best['balanced_accuracy'],inner_accuracy=best['accuracy'],train_people=';'.join(d.ids[p] for p in train),test_people=';'.join(d.ids[p] for p in test)))
                    for stage,config in [('fixed',0),('nested',best['config'])]:
                        p=e.predict(train,test,family,rep,config)
                        for person,pr in zip(test,p):rows.append(dict(scope=scope,stage=stage,family=family,representation=rep,participant_id=d.ids[person],cohort=d.cohort[person],truth=LABELS[e.py[person]],predicted=LABELS[pr.argmax()],p_low=pr[0],p_mid=pr[1],p_high=pr[2],config=config))
            if (fold+1)%7==0:print('unit alignment',scope,fold+1,'fits',e.fits,'elapsed',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);metrics=[]
    for key,z in f.groupby(['scope','stage','family','representation']):
        y=np.array([LABELS.index(x) for x in z.truth]);p=z[['p_low','p_mid','p_high']].to_numpy();metrics.append(dict(zip(['scope','stage','family','representation'],key),**metric(y,p.argmax(1)),**probabilistic_metrics(y,p)))
    csv_new('unit/predictions.csv',f);csv_new('unit/metrics.csv',metrics);csv_new('unit/choices.csv',choices);csv_new('unit/inner_scores.csv',inner)
    # Algebraic implementation check: weight6 is equivalent to six duplicated identical rows.
    train=tuple(d.old);x=e.matrix(train,'fusion','person_mean');tr=np.array(train);c1=classifier().fit(x[tr],e.py[tr],sample_weight=np.repeat(6.,len(tr)));c2=classifier().fit(np.repeat(x[tr],6,axis=0),np.repeat(e.py[tr],6));assert np.allclose(c1.predict_proba(x),c2.predict_proba(x),atol=1e-8)
    # Mean removes any common per-question centering offset under a later location-equivariant scaler.
    a0=d.inputs(train,'fusion');mean0=np.array([a0[d.person_rows[p]].mean(0) for p in range(28)]);offset=np.arange(a0.shape[1])*.37;mean1=mean0+offset
    z0=RobustScaler().fit(mean0[tr]).transform(mean0);z1=RobustScaler().fit(mean1[tr]).transform(mean1);assert np.allclose(z0,z1,atol=1e-10)
    json_new('unit/validation.json',dict(base_fits=e.fits,seconds=time.monotonic()-start,person_rows_sample_weight=6,duplicate_loss_equivalence_checked=True,mean_translation_invariance_checked=True,
      warning='Same LR and effective loss weight, not six independent observations per person. Previous feature/VAD selection still exploratory.'))
    print(pd.DataFrame(metrics).query("scope=='old20_to_new8' and stage=='nested'")[['family','representation','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
