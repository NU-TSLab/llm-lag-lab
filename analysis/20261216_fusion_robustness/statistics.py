"""Paired estimates, fold coefficients, and repeated-LLM agreement."""
from argparse import ArgumentParser
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from core import T, KEY, N, Y, IDS, PROB, SEED, csv, js, require, pick, votes, original_labels, pack, bh

def base():
    f=pd.read_csv(T/'baseline_predictions.csv')
    return {k:v.set_index('participant_id',verify_integrity=True).loc[IDS] for k,v in f.groupby('mode')}

def vector_metrics(y,p):
    y,p=np.broadcast_arrays(y,p)
    correct=(y==p)
    f=[]
    for k in range(3):
        yy=(y==k);pp=(p==k);den=yy.sum(-1)+pp.sum(-1)
        f.append(np.divide(2*(yy&pp).sum(-1),den,out=np.zeros_like(den,dtype=float),where=den>0))
    nm=(y==1).sum(-1)
    mid=np.divide(((y==1)&correct).sum(-1),nm,out=np.full_like(nm,np.nan,dtype=float),where=nm>0)
    return np.stack([correct.mean(-1),np.mean(f,axis=0),mid],axis=-1)

def paired_stats():
    rs=base(); rr=rs['fusion80'].pred.to_numpy(int)
    rg=np.random.default_rng(SEED);idx=rg.integers(N,size=(10000,N))
    flip=np.random.default_rng(SEED+1).integers(2,size=(10000,N)).astype(bool)
    out=[];cases=[]
    for ref in ('audio','text'):
        t=rs[ref].pred.to_numpy(int)
        est=vector_metrics(Y,rr)-vector_metrics(Y,t)
        b=vector_metrics(Y[idx],rr[idx])-vector_metrics(Y[idx],t[idx])
        d=vector_metrics(Y,np.where(flip,rr,t))-vector_metrics(Y,np.where(flip,t,rr))
        for k,m in enumerate(('accuracy','macro_f1','mid_recall')):
            p1=(Y==t);p2=(Y==rr); mask=(Y==1) if m=='mid_recall' else np.ones(N,bool)
            c1=int((mask&~p1&p2).sum());c2=int((mask&p1&~p2).sum())
            if m=='macro_f1':
                p=(1+int((abs(d[:,k])>=abs(est[k])-1e-12).sum()))/(1+len(d))
                test='paired_swap_10000'
                c1=c2=None
            else:
                p=float(binomtest(c1,c1+c2,.5).pvalue) if c1+c2 else 1.
                test='exact_mcnemar'
            out.append(dict(reference=ref,proposed='fusion80',measure=m,
                            reference_estimate=vector_metrics(Y,t)[k],fusion_estimate=vector_metrics(Y,rr)[k],
                            difference=est[k],ci_low=np.nanquantile(b[:,k],.025),ci_high=np.nanquantile(b[:,k],.975),
                            boot_valid=int(np.isfinite(b[:,k]).sum()),test=test,n_subjects=int(mask.sum()),
                            corrected=c1,spoiled=c2,p=p))
        for i,pid in enumerate(IDS):
            cases.append(dict(reference=ref,participant_id=pid,truth=int(Y[i]),ref_pred=int(t[i]),fusion_pred=int(rr[i]),
                              reference_correct=t[i]==Y[i],fusion_correct=rr[i]==Y[i]))
    o=pd.DataFrame(out);o['bh_q']=o.groupby('measure').p.transform(bh)
    csv('paired_differences.csv',o);csv('paired_subjects.csv',cases)

def coeff():
    c=pd.read_csv(T/'coefficient_folds.csv')
    assert len(c)==32*3*3
    rows=[]
    for (l,k),g in c.groupby(['class_label','feature'],sort=False):
        v=g.coefficient.to_numpy(float)
        levels=pd.Series(np.sign(v)).value_counts()
        rows.append(dict(class_label=l,feature=k,n=len(v),mean=v.mean(),sd=v.std(ddof=1),
                         positive=int(sum(v>0)),negative=int(sum(v<0)),zero=int(sum(v==0)),
                         dominant_sign=float(levels.index[0]),sign_consistency=float(levels.iloc[0]/len(v)),
                         min=v.min(),max=v.max()))
    csv('coefficient_summary.csv',rows)

def agreement(matrix):
    x=np.asarray(matrix,int)
    pairs=list(combinations(range(x.shape[1]),2))
    if not pairs:return dict(mean_pair_agreement=None,all_equal_fraction=None,fleiss_kappa=None,n_units=x.shape[0])
    m=np.stack([np.sum(x==j,axis=1) for j in range(3)],axis=1)
    k=x.shape[1]; P=np.mean(np.sum(m*(m-1),axis=1)/(k*(k-1)))
    E=np.sum((m.mean(0)/k)**2)
    return dict(n_units=len(x),n_runs=k,mean_pair_agreement=float(P),
                all_equal_fraction=float((x==x[:,:1]).all(1).mean()),fleiss_kappa=float((P-E)/(1-E)) if E<1 else None)

def llm():
    status=json.loads((T/'llm_repeat_status.json').read_text())
    source=base();a=source['audio'][PROB].to_numpy(float); out={0:original_labels()}
    face=[];runinfo=[dict(run=0,n=192,errors=0,format_fallback=0,used=True)]
    for run in range(1,6):
        path=T/f'llm_run{run:02}.jsonl'
        if not path.exists():continue
        f=pd.DataFrame([json.loads(raw) for raw in path.read_text().splitlines()])
        f=f.set_index(list(KEY.names),verify_integrity=True).reindex(KEY)
        flag=f.pred.notna(); ok=bool(flag.all())
        runinfo.append(dict(run=run,n=int(flag.sum()),errors=int((~flag).sum()),
                            format_fallback=int(f.parsed.eq(False).sum()),used=ok))
        for (pid,qu),v in f.iterrows():
            face.append(dict(run=run,participant_id=pid,question_id=qu,
                             pred=v['pred'],parsed=v.parsed,error=v.error,seconds=v.seconds))
        if ok:out[run]=f.pred.to_numpy(int)
    for (p,q), label in zip(KEY,out[0]):
        face.append(dict(run=0,participant_id=p,question_id=q,pred=label,parsed=True,error=None,seconds=None))
    m=[];pr=[];cm=[];pclass=[];fclass=[];judge=[]
    for r,lab in out.items():
        q=votes(lab);pclass.append(pick(q));fclass.append(pick(.8*a+.2*q));judge.append(lab)
        for model,scores in [('text',q),('fusion80',.8*a+.2*q)]:
            z,x,c=pack(dict(run=r),scores,model)
            m.append(z);pr.extend(x);cm.extend(c)
    pa=[]
    for j,k in combinations(range(len(out)),2):
        ix=list(out)
        pa.append(dict(run_a=ix[j],run_b=ix[k],answer_agreement=float((judge[j]==judge[k]).mean()),
                       participant_agreement=float((pclass[j]==pclass[k]).mean())))
    b=[]
    for mode,g in pd.DataFrame(m).groupby('mode'):
        for metric in ('correct','accuracy','macro_f1','mid_recall'):
            v=g[metric]
            b.append(dict(mode=mode,measure=metric,n_runs=len(v),minimum=v.min(),mean=v.mean(),maximum=v.max()))
    for data,name in [(face,'llm_answer_labels.csv'),(runinfo,'llm_runs.csv'),(m,'llm_metrics.csv'),(pr,'llm_predictions.csv'),
                      (cm,'llm_confusion.csv'),(b,'llm_ranges.csv')]:csv(name,data)
    csv('llm_pair_agreement.csv',pd.DataFrame(pa,columns=['run_a','run_b','answer_agreement','participant_agreement']))
    js('llm_agreement.json',dict(status=status['status'],complete_runs=list(out),
                                 answer=agreement(np.array(judge).T),participant_text=agreement(np.array(pclass).T),
                                 participant_fusion80=agreement(np.array(fclass).T)))

if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('phase',choices=['static','llm']);a=ap.parse_args();require()
    if a.phase=='static':paired_stats();coeff()
    else:llm()
