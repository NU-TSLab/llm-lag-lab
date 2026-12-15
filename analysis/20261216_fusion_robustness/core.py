"""32-person, fixed-label LOPO primitives and mandatory replay gate."""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=Path(os.getenv('FUSION_ROBUST_OUT',str(HERE))).resolve()
assert OUT==HERE or HERE in OUT.parents
ROOT=HERE.parents[1]; T=OUT/'tables'
OLD=HERE.parent/'20261215_fusion_main_level_2/tables'
sys.path.insert(0,str(HERE.parent/'20261212_evidence2'))
from common import N, D, Y, IDS, COHORT, S, PROB, LABEL, LOPO_TR, AA, NN, OLD as LEGACY, QA
from common import trainmask, calc_audio, transform, lr, aggregate, bh
from run_models import correction

assert N==32 and len(D)==192 and np.bincount(Y).tolist()==[12,9,11]
KEY=pd.MultiIndex.from_product([IDS,[f'q{i}' for i in range(1,7)]],names=['participant_id','question_id'])
assert pd.MultiIndex.from_frame(D[list(KEY.names)]).equals(KEY)
LABEL_ROWS=np.repeat(Y,6)
TR_MASK=[trainmask(tr) for tr in LOPO_TR]
SEED=20261216

def csv(name,rows):
    pd.DataFrame(rows).to_csv(T/name,index=False,encoding='utf-8-sig',mode='x')

def js(name,obj):
    with (T/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)

def require():
    assert json.loads((T/'replay.json').read_text())['passed']

def pick(p):
    assert np.isfinite(p).all()
    return np.where(((p.max(-1,keepdims=True)-p)<=1e-13).sum(-1)>1,1,p.argmax(-1))

def votes(pred):
    z=np.asarray(pred,dtype=int)
    assert z.shape==(192,) and np.isin(z,[0,1,2]).all()
    return np.eye(3)[z].reshape(32,6,3).mean(1)

def original_labels():
    f=pd.read_csv(OLD/'llm_answers.csv').set_index(list(KEY.names),verify_integrity=True)
    assert len(f)==192 and f.parsed.all()
    return f.loc[KEY,'pred'].to_numpy(int)

def calculate(raw,mask,held,detail=False):
    x,_,sc=transform(raw,mask)
    m=lr().fit(x[mask],LABEL_ROWS[mask])
    assert tuple(m.classes_)==(0,1,2)
    p=m.predict_proba(x.reshape(N,6,3)[held].reshape(-1,3)).reshape(len(held),6,3)
    if detail:
        aa,ww=aggregate(p[0])
        return aa,p[0],ww,m,sc
    s=np.sort(p,axis=-1); w=np.maximum(s[:,:,-1]-s[:,:,-2],.05)
    w/=w.sum(1,keepdims=True)
    return np.einsum('ij,ijk->ik',w,p)

def conf(y,p):
    return np.bincount(3*y+p,minlength=9).reshape(3,3)

def vals(y,p):
    c=conf(y,p)
    z=c.diagonal();t=c.sum(1);d=c.sum(0); den=t+d
    row=dict(n=len(y),correct=int(z.sum()),accuracy=float(z.sum()/len(y)),
             macro_f1=float(np.divide(2*z,den,out=np.zeros(3,float),where=den>0).mean()))
    for i,k in enumerate(('low','mid','high')):
        row.update({k+'_correct':int(z[i]),k+'_true':int(t[i]),k+'_predicted':int(d[i]),
                    k+'_recall':float(z[i]/t[i]) if t[i] else np.nan,
                    k+'_precision':float(z[i]/d[i]) if d[i] else np.nan})
    return row,c

def pack(tags,p,mode,pr=None,alpha=None):
    if pr is None:pr=p.argmax(1) if mode=='audio' else pick(p)
    m,c=vals(Y,pr); a=dict(**tags,mode=mode)
    predictions=[dict(**a,participant_id=pid,truth=LABEL[Y[i]],prediction=LABEL[pr[i]],truth_code=int(Y[i]),pred=int(pr[i]),
                      audio_share=float(alpha[i]) if alpha is not None else np.nan,**dict(zip(PROB,p[i]))) for i,pid in enumerate(IDS)]
    return (dict(**a,**m),predictions,[dict(**a,actual=LABEL[i],prediction=LABEL[j],count=int(c[i,j])) for i,j in np.ndindex(c.shape)])

def replay():
    z=pd.read_csv(OLD/'original_predictions.csv').query('n_people==32 and text_variant=="model_original"')
    ap=pd.read_csv(HERE.parent/'20261214_person_level/tables/replay_answers.csv').query('cohort_size==32 and model=="audio3"')
    ap=ap.set_index(list(KEY.names),verify_integrity=True).loc[KEY]
    q=votes(original_labels()); a=[]; ans=[]; coef=[]; diffs=[]
    for i,tr in enumerate(LOPO_TR):
        raw=calc_audio(tr)
        aa,pp,w,m,sc=calculate(raw,TR_MASK[i],[i],True)
        a.append(aa)
        np.testing.assert_allclose(raw,correction(tr,AA,NN),atol=1e-12,rtol=0)
        ref=ap.iloc[i*6:i*6+6]
        diffs.extend([np.max(abs(pp-ref[PROB].to_numpy())),np.max(abs(w-ref.weight.to_numpy()))])
        for j in range(6):
            ans.append(dict(participant_id=IDS[i],question_id=f'q{j+1}',weight=w[j],**dict(zip(PROB,pp[j]))))
        for j,cls in enumerate(LABEL):
            for k,ft in enumerate(('T_onset','L_run_mean','R_ratio')):
                coef.append(dict(participant_id=IDS[i],class_label=cls,feature=ft,coefficient=m.coef_[j,k],
                                 intercept=m.intercept_[j],median=sc.center_[k],iqr_scale=sc.scale_[k]))
    a=np.array(a); f=.8*a+.2*q
    metrics=[];pr=[];cm=[]
    meta=pd.read_csv(OLD/'original_metrics.csv').query('n_people==32 and text_variant=="model_original"').set_index('model')
    for mode,k,p,expect in [('text','reference_text',q,14),('audio','audio3',a,25),
                            ('fusion80','late_080',f,25),('fusion50','late_050',.5*(a+q),20)]:
        r=z[z.model.eq(k)].set_index('participant_id',verify_integrity=True).loc[IDS]
        pp=p.argmax(1) if mode=='audio' else pick(p)
        delta=float(np.max(abs(p-r[PROB].to_numpy())))
        diffs.append(delta)
        assert np.array_equal(r.truth,Y) and np.array_equal(r.pred,pp)
        v,u,c=pack({},p,mode,pp)
        assert v['correct']==meta.loc[k,'correct']==expect
        assert abs(v['macro_f1']-meta.loc[k,'macro_f1'])<1e-12
        print(mode,v['correct'],round(v['macro_f1'],9),delta,flush=True)
        metrics.append(v);pr.extend(u);cm.extend(c)
    assert max(diffs)<1e-10
    for name,data in [('baseline_predictions.csv',pr),('baseline_metrics.csv',metrics),('baseline_confusion.csv',cm),
                      ('baseline_answer_audio.csv',ans),('coefficient_folds.csv',coef)]:csv(name,data)
    js('replay.json',dict(passed=True,n_people=32,n_answers=192,maximum_absolute_difference=float(max(diffs)),
                         tolerance=1e-10,library_seed=42))

if __name__=='__main__':replay()
