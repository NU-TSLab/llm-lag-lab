from common import *
from sklearn.base import clone

class Experiment:
    def __init__(self):
        self.g,self.answer,self.normal,self.meta=initialize()
        self.lookup={(p,q):i for i,(p,q) in enumerate(zip(self.g['who'],self.g['q']))}
        self.cache={};self.extras={};self.qs=[f'q{i}' for i in range(1,7)]
    def inputs(self,train,representation,mode):
        extra=self.extras.get(representation)
        base=extra['base'] if extra else representation
        tr=np.flatnonzero(np.isin(self.g['who'],train));x=self.answer.copy();b=self.normal
        if base in ['relative_all','relative_valid']:
            x=(x-b)/(abs(b)+np.maximum(np.median(abs(b[tr]),axis=0)*.1,.001))
            if base=='relative_valid':x[:,0]=self.answer[:,0]
        elif base=='difference_valid':x[:,1:]-=b[:,1:]
        elif base not in ['raw','separate_valid','baseline_only','separate_all']:
            raise ValueError(representation)
        if base!='baseline_only':
            for q in self.qs:
                ix=self.g['q']==q;x[ix]-=np.median(x[tr[self.g['q'][tr]==q]],axis=0)
        if base=='separate_valid':x=np.c_[x,b[:,1:]]
        elif base=='separate_all':x=np.c_[x,b]
        elif base=='baseline_only':x=b[:,1:]
        if extra:
            # Extension is added to the same separate-baseline design, not selected on test labels.
            e=extra['values'].copy()
            for q in self.qs:
                ix=self.g['q']==q
                with np.errstate(all='ignore'):e[ix]-=np.nanmedian(e[tr[self.g['q'][tr]==q]],axis=0)
            x=np.c_[x,e]
        return self.g['text'] if mode=='text' else x if mode=='audio' else np.c_[self.g['text'],x]
    def infer(self,train,test,representation='relative_all',mode='fusion',C=.1):
        train=tuple(sorted(train));test=tuple(sorted(test));key=(train,test,representation,mode,C)
        if key in self.cache:return self.cache[key]
        assert not set(train)&set(test)
        tr=np.flatnonzero(np.isin(self.g['who'],train));te=np.array([self.lookup[(p,q)] for p in test for q in self.qs])
        x=self.inputs(train,representation,mode)
        model=a.m.classifier().set_params(logisticregression__C=C).fit(x[tr],self.g['y'][tr])
        ans=a.m.probabilities(model,x[te]).reshape(len(test),6,3)
        person=np.array([a.m.aggregate(pp) for pp in ans])
        self.cache[key]=(person,ans)
        return person,ans
    def inner(self,train,rep,mode,C):
        train=sorted(train)
        return np.concatenate([self.infer([p for p in train if p!=pid],[pid],rep,mode,C)[0] for pid in train])

def paired_comparisons(pred):
    from scipy.stats import binomtest
    rows=[];rng=np.random.default_rng(20261105)
    for scope,z in pred.groupby('scope',sort=False):
        t=z[z.method=='text'].set_index('participant_id').sort_index()
        for method in z.method.unique():
            if method=='text':continue
            q=z[z.method==method].set_index('participant_id').reindex(t.index)
            delta=(q.predicted==q.truth).to_numpy(int)-(t.predicted==t.truth).to_numpy(int)
            up=int((delta>0).sum());down=int((delta<0).sum())
            ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975])
            rows.append(dict(scope=scope,method=method,improved=up,worsened=down,delta=delta.mean(),
                ci_low=ci[0],ci_high=ci[1],mcnemar_p=binomtest(up,up+down,.5).pvalue if up+down else 1.,
                interval_scope='fixed OOF predictions; not model-refit/bootstrap; exploratory'))
    return pd.DataFrame(rows)
