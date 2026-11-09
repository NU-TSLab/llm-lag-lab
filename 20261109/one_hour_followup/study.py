"""New follow-up only. Import previous code read-only; exclusive outputs in this folder."""
from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent;PREVIOUS=HERE.parent/'two_hour_research_audit'
os.environ['AUDIT_OUTPUT_DIR']=str(Path(os.environ.get('FOLLOWUP_OUTPUT_DIR',str(HERE))).resolve());os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
sys.path.insert(0,str(PREVIOUS))
from common import *
from scipy.optimize import minimize_scalar
from scipy.special import softmax

CORE_RULES=['confidence','uniform','cap033','cap025','median']

def weights(p,rule,S=None):
    s=np.sort(p,axis=1);raw=np.maximum(s[:,-1]-s[:,-2],.05)
    if rule=='uniform':return np.ones(len(p))/len(p)
    if rule.startswith('activity'):
        seconds=float(rule.replace('activity',''));raw=raw*np.minimum(1,np.asarray(S)/seconds)
    w=raw/raw.sum()
    if rule.startswith('cap'):
        cap={'cap033':1/3,'cap025':.25}[rule];fixed=np.zeros(len(p),bool)
        for _ in range(len(p)+1):
            w[fixed]=cap;rest=1-cap*fixed.sum();w[~fixed]=rest*raw[~fixed]/raw[~fixed].sum()
            over=(w>cap+1e-12)&~fixed
            if not over.any():break
            fixed|=over
        assert abs(w.sum()-1)<1e-9 and w.max()<=cap+1e-9
    return w

def aggregate(p,rule='confidence',S=None):
    if rule=='median':
        out=np.median(p,axis=0);return out/out.sum()
    out=np.average(p,axis=0,weights=weights(p,rule,S));return out/out.sum()

def temperature_apply(p,T):return softmax(np.log(np.clip(p,1e-12,1))/T,axis=-1)
def fit_temperature(p,y):
    p=np.asarray(p);y=np.asarray(y,int)
    def loss(logT):return float(-np.log(np.clip(temperature_apply(p,np.exp(logT))[np.arange(len(y)),y],1e-12,1)).mean())
    result=minimize_scalar(loss,bounds=(np.log(.25),np.log(4.)),method='bounded',options={'xatol':1e-5})
    assert result.success;return float(np.exp(result.x))
def probabilistic_metrics(y,p):
    y=np.asarray(y,int);p=np.asarray(p);conf=p.max(1);correct=p.argmax(1)==y;ece=0
    for lo,hi in zip(np.linspace(0,1,6)[:-1],np.linspace(0,1,6)[1:]):
        ix=(conf>=lo)&((conf<hi) if hi<1 else (conf<=hi))
        if ix.any():ece+=ix.mean()*abs(float(correct[ix].mean())-float(conf[ix].mean()))
    return dict(nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),ece5=float(ece))

class FollowData(Data):
    def inputs(self,train,family):
        if family=='fusion_activity':return super().inputs(train,'question_fusion_activity')[:,6:]
        return super().inputs(train,family)

class Engine:
    def __init__(self,d):
        self.d=d;self.y=np.array([LABELS.index(x) for x in d.g['d'].true_label]);self.py=np.array([self.y[d.person_rows[p][0]] for p in range(28)])
        self.cache={};self.tcache={};self.ptcache={};self.fits=0;self.temperature_fits=0
    def raw(self,train,family):
        train=tuple(sorted(train));key=(train,family)
        if key not in self.cache:
            tr=self.d.rows(train);x=self.d.matrix(train,family);clf=classifier().fit(x[tr],self.y[tr]);assert clf.n_iter_.max()<3000
            out=np.zeros((168,3));out[:,clf.classes_.astype(int)]=clf.predict_proba(x);self.cache[key]=out;self.fits+=1
        return self.cache[key]
    def oof(self,train,family):
        pp=[];yy=[]
        for person in train:
            subset=tuple(p for p in train if p!=person);ix=self.d.person_rows[person];pp.extend(self.raw(subset,family)[ix]);yy.extend(self.y[ix])
        return np.asarray(pp),np.asarray(yy)
    def T(self,train,family):
        key=(tuple(sorted(train)),family)
        if key not in self.tcache:
            p,y=self.oof(train,family);self.tcache[key]=fit_temperature(p,y);self.temperature_fits+=1
        return self.tcache[key]
    def person_T(self,train,family):
        key=(tuple(sorted(train)),family)
        if key not in self.ptcache:
            pp=[];yy=[]
            for person in train:
                subset=tuple(p for p in train if p!=person);pp.append(aggregate(self.raw(subset,family)[self.d.person_rows[person]]));yy.append(self.py[person])
            self.ptcache[key]=fit_temperature(pp,yy)
        return self.ptcache[key]
    def menu(self,family,activity=False):
        rules=CORE_RULES+(['activity1','activity2'] if activity and family!='text' else [])
        return [(r,cal) for cal in [False,True] for r in rules]
    def inner_candidates(self,train,family,activity=False):
        menu=self.menu(family,activity);pred={m:[] for m in menu};truth=[]
        for person in train:
            subset=tuple(p for p in train if p!=person);ix=self.d.person_rows[person];raw=self.raw(subset,family)[ix];T=self.T(subset,family)
            for rule,cal in menu:pred[(rule,cal)].append(aggregate(temperature_apply(raw,T) if cal else raw,rule,self.d.S[ix]))
            truth.append(self.py[person])
        rows=[]
        for order,(rule,cal) in enumerate(menu):
            p=np.asarray(pred[(rule,cal)]);mm=metric(truth,p.argmax(1));rows.append(dict(rule=rule,calibrated=cal,order=order,**mm,**probabilistic_metrics(truth,p)))
        return rows
    def select(self,train,family,activity=False):
        rows=self.inner_candidates(train,family,activity)
        # Selection for classification, not for best outer score or calibration loss.
        winner=max(rows,key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],-r['order']))
        return winner,rows

def preserved_input_manifest():
    paths={p.resolve() for p in PREVIOUS.rglob('*') if p.is_file()}
    for file in [PREVIOUS/'required_source_manifest.csv',PREVIOUS/'verification/source_documents.csv']:
        paths.update(Path(p).resolve() for p in pd.read_csv(file).path)
    rows=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths)]
    csv_new('protected_before.csv',rows);return len(rows)
