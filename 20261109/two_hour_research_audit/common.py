"""Read-only input adapters; exclusive writes under this new research folder only."""
from pathlib import Path
import sys,os
sys.dont_write_bytecode=True;os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import importlib.util,json,hashlib,time,itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,f1_score,balanced_accuracy_score
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('AUDIT_OUTPUT_DIR',str(Path(__file__).resolve().parent))).resolve()
OUT.relative_to(ROOT)  # Reproduction outputs must stay under the research workspace.
spec=importlib.util.spec_from_file_location('readonly_twohour_legacy',ROOT/'20261029/six_step_diagnostics/analyze.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
SOURCE=ROOT/'20261109/answer_label_independent_trial/outputs/run_ucqyxsb4'
LABELS=['低','中','高'];CS=[.1,.03,.3,1.];WEIGHTS=['balanced',None]
CONFIGS=[(c,w) for c in CS for w in WEIGHTS]
FAMILIES=['text','audio','fusion','question_only','question_text','question_audio','question_fusion',
    'question_fusion_activity','question_fusion_temporal5','question_fusion_replace_ratio','question_fusion_raw_onset','question_fusion_raw_audio']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def new_path(name):
    p=(OUT/name).resolve();p.relative_to(OUT);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(f'No overwrite: {p}')
    return p
def csv_new(name,data):
    with new_path(name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(data).to_csv(f,index=False)
def json_new(name,data):
    with new_path(name).open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def md_new(name,data):
    with new_path(name).open('x',encoding='utf-8') as f:f.write(data)
def metric(y,p):
    cm=confusion_matrix(y,p,labels=[0,1,2]);r=np.divide(np.diag(cm),cm.sum(1),out=np.zeros(3),where=cm.sum(1)>0)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),
        macro_f1=float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)),
        balanced_accuracy=float(np.mean(r[cm.sum(1)>0])),recall_low=float(r[0]),recall_mid=float(r[1]),recall_high=float(r[2]),cm=json.dumps(cm.tolist()))
def classifier(c=.1,w='balanced'):return LogisticRegression(C=c,penalty='l2',class_weight=w,max_iter=3000,random_state=42)

class Data:
    def __init__(self):
        a.r.init();self.g=a.r.G;self.v,_=a.r.features(a.WIN)
        source=pd.read_csv(SOURCE/'新規_回答内容ラベル168.csv')
        self.frame=self.g['d'][['participant_id','question_id','cohort']].merge(source,on=['participant_id','question_id','cohort'],validate='one_to_one',sort=False)
        assert self.frame.participant_id.tolist()==list(self.g['who'])
        self.ids=list(self.g['ids']);self.people={p:i for i,p in enumerate(self.ids)}
        self.who=np.array([self.people[p] for p in self.g['who']]);self.q=np.array([int(q[1:])-1 for q in self.g['q']])
        self.cohort=self.frame.groupby('participant_id').cohort.first().reindex(self.ids).to_numpy()
        self.old=np.flatnonzero(self.cohort=='old20');self.new=np.flatnonzero(self.cohort=='new8')
        self.y=np.array([LABELS.index(x) for x in self.frame.answer_label]);self.text=self.g['text'];self.Q=np.eye(6)[self.q]
        self.person_rows={i:np.array(sorted(np.flatnonzero(self.who==i),key=lambda j:self.q[j])) for i in range(28)}
        self.scaled={};self.aux={};self.fit_count=0;S=[];W=[];N=[]
        for r in range(196):
            z=np.load(ROOT/'20261107/vad_listening_audit/private'/f'recording_{r:03d}.npz')
            raw=z['energy_unmerged'];joined=z['energy'];runs=a.m.spans(joined);first,last=runs[0][0],runs[-1][1]
            S.append(float(raw.sum()*.01));W.append(float((last-first)*.01));N.append(sum(s>first and e<last for s,e in a.m.spans(~joined)))
        self.S=np.asarray(S)[self.g['aidx']];self.W=np.asarray(W)[self.g['aidx']];self.N=np.asarray(N)[self.g['aidx']]
        self.cache_hash=sha(SOURCE/'新規_回答内容ラベル168.csv')
    def rows(self,people):return np.flatnonzero(np.isin(self.who,list(people)))
    def center(self,x,tr):
        x=np.asarray(x,float).copy()
        for q in range(6):x[self.q==q]-=np.median(x[tr[self.q[tr]==q]],axis=0)
        return x
    def inputs(self,train,family):
        tr=self.rows(train);core=a.r.prep(self.v,tr);Q=self.Q;text=self.text
        if family=='text':return text
        if family=='audio':return core
        if family=='fusion':return np.c_[text,core]
        if family=='question_only':return Q
        if family=='question_text':return np.c_[Q,text]
        if family=='question_audio':return np.c_[Q,core]
        if family=='question_fusion':return np.c_[Q,text,core]
        S=self.center(np.log1p(self.S),tr)
        if family=='question_fusion_activity':return np.c_[Q,text,core,S]
        if family=='question_fusion_temporal5':return np.c_[Q,text,core,S,self.center(np.log1p(10*self.N/np.maximum(self.S,.01)),tr)]
        if family=='question_fusion_replace_ratio':return np.c_[Q,text,core[:,:2],S]
        if family=='question_fusion_raw_onset':
            core[:,0]=self.center(self.v[self.g['aidx'],0],tr);return np.c_[Q,text,core]
        if family=='question_fusion_raw_audio':return np.c_[Q,text,self.center(self.v[self.g['aidx']],tr)]
        raise ValueError(family)
    def matrix(self,train,family):
        key=(tuple(sorted(train)),family)
        if key not in self.scaled:
            x=self.inputs(train,family);tr=self.rows(train)
            self.scaled[key]=make_pipeline(SimpleImputer(strategy='median'),RobustScaler()).fit(x[tr]).transform(x)
        return self.scaled[key]
    def splits(self,scope):
        pool=self.old if scope=='old20_LOPO' else np.arange(28)
        if scope=='old20_to_new8':return [(tuple(self.old),tuple(self.new))]
        return [(tuple(p for p in pool if p!=test),(int(test),)) for test in pool]

class Evaluator:
    def __init__(self,data,y):self.d=data;self.y=np.asarray(y);self.cache={};self.inner=[];self.fit_count=0
    def prob(self,train,test,family,config):
        assert not set(train)&set(test)
        key=(tuple(sorted(train)),family,config)
        if key not in self.cache:
            x=self.d.matrix(train,family);tr=self.d.rows(train);c,w=CONFIGS[config]
            clf=classifier(c,w).fit(x[tr],self.y[tr]);assert clf.n_iter_.max()<3000
            pp=clf.predict_proba(x);p=np.zeros((x.shape[0],3));p[:,np.asarray(clf.classes_,int)]=pp
            self.cache[key]=p;self.fit_count+=1
        return self.cache[key][self.d.rows(test)]
    def choose(self,train,family):
        scores=[]
        for config,(c,w) in enumerate(CONFIGS):
            actual=[];pred=[]
            for person in train:
                inner=tuple(p for p in train if p!=person);rows=self.d.rows([person])
                p=self.prob(inner,[person],family,config);actual.extend(self.y[rows]);pred.extend(p.argmax(1))
            mm=metric(actual,pred);scores.append((mm['macro_f1'],mm['balanced_accuracy'],mm['accuracy'],-config,config))
            self.inner.append(dict(train_people=';'.join(self.d.ids[p] for p in sorted(train)),family=family,config=config,C=c,class_weight=str(w),**mm))
        return max(scores)[-1]
    def evaluate(self,scope,families,nested=False):
        rows=[];choices=[]
        for fold,(train,test) in enumerate(self.d.splits(scope)):
            for family in families:
                config=self.choose(train,family) if nested else 0
                p=self.prob(train,test,family,config);ix=self.d.rows(test)
                for k,pr in zip(ix,p):rows.append(dict(scope=scope,stage='nested' if nested else 'fixed',family=family,
                    participant_id=self.d.ids[self.d.who[k]],question_id=f'q{self.d.q[k]+1}',cohort=self.d.frame.iloc[k].cohort,
                    truth=LABELS[self.y[k]],predicted=LABELS[pr.argmax()],p_low=pr[0],p_mid=pr[1],p_high=pr[2],config=config))
                choices.append(dict(scope=scope,fold=fold,family=family,nested=nested,train_people=';'.join(self.d.ids[p] for p in train),
                    test_people=';'.join(self.d.ids[p] for p in test),chosen=config,C=CONFIGS[config][0],class_weight=str(CONFIGS[config][1])))
            if nested and (fold+1)%7==0:print(f'{scope} nested {fold+1}/{len(self.d.splits(scope))}; fits={self.fit_count}',flush=True)
        return rows,choices
