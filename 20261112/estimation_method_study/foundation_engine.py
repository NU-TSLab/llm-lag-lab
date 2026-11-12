"""Shared fixed estimators for proper nested selection and repeated grouped validation."""
from research import *
from methods import MethodStudy, class_from_score
import socket
sys.path.insert(0,str(OUT/'vendor'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TABPFN_NO_BROWSER='1',
    TABPFN_MODEL_CACHE_DIR=str(OUT/'.models'),XDG_CACHE_HOME=str(OUT/'runtime_cache'))
import torch
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabicl import TabICLRegressor

FOUNDATION_METHODS=['legacy_answer_lr','lr_mean','tabpfn35fast_class','tabpfn35fast_score','tabiclv2_score']


class FoundationEngine:
    def __init__(self):
        self.s=MethodStudy();self.d=self.s.d;self.y=self.s.y;self.cache={};self.fits=0
        self.network_attempts=[]
        def blocked(*a,**k):
            self.network_attempts.append('blocked socket');raise RuntimeError('Network disabled during inference')
        socket.socket.connect=blocked
        pfn=json.loads((OUT/'foundation/tabpfn_local_checkpoint.json').read_text())
        icl=json.loads((OUT/'foundation/regressor_weights.json').read_text())
        assert sha(pfn['path'])==pfn['sha256'] and sha(icl['path'])==icl['sha256']
        torch.set_num_threads(2)
        kwargs=dict(n_estimators=4,model_path=pfn['path'],device='cpu',random_state=42,n_preprocessing_jobs=1)
        self.models={'tabpfn35fast_class':TabPFNClassifier(**kwargs),
          'tabpfn35fast_score':TabPFNRegressor(**kwargs),
          'tabiclv2_score':TabICLRegressor(n_estimators=4,model_path=icl['path'],allow_auto_download=False,
            checkpoint_version=icl['checkpoint'],device='cpu',n_jobs=2,use_amp=False,random_state=42)}

    def raw(self,train,family,method,population):
        train=tuple(sorted(train));key=(train,family,method,tuple(sorted(population)))
        if key in self.cache:return self.cache[key]
        test=[i for i in population if i not in train]
        out={}
        if method=='legacy_answer_lr':
            p=self.s.e.raw(train,family)
            out={person:aggregate(p[self.d.person_rows[person]]) for person in test}
        elif method=='lr_mean':
            p=self.s.predict(train,family,'lr_mean',0)['p']
            out={person:p[person] for person in test}
        else:
            x=self.s.matrix(train,family);model=self.models[method];tr=list(train)
            model.fit(x[tr],self.y[tr] if method.endswith('_class') else self.s.scores[tr])
            for person in test:
                if method.endswith('_class'):
                    p=np.zeros(3);p[np.asarray(model.classes_,int)]=model.predict_proba(x[[person]])[0]
                else:
                    value=float(model.predict(x[[person]])[0]);p=np.eye(3)[class_from_score([value])[0]]
                out[person]=p
            self.fits+=1
        self.cache[key]=out
        return out

    def inner_score(self,train,family,method,population):
        pred=[]
        for person in train:
            subset=tuple(i for i in train if i!=person)
            pred.append(self.raw(subset,family,method,population)[person].argmax())
        return metric(self.y[list(train)],pred)
