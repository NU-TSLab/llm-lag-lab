"""Fixed-protocol text vs audio models. Writes only under this analysis directory."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from itertools import combinations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix,f1_score

CODE_DIR=Path(__file__).resolve().parent
HERE=Path(os.environ.get('TEXT_AUDIO_OUT',str(CODE_DIR))).resolve()
if HERE!=CODE_DIR and CODE_DIR not in HERE.parents: raise ValueError('TEXT_AUDIO_OUT must be inside the analysis directory')
ROOT=CODE_DIR.parents[1]
PREV=CODE_DIR.parent/'20261211_evidence'
sys.path.insert(0,str(PREV))
from run_models import (D,S,SRC,IDS,Y,N,PS,AA,NN,OLD,QA,FEATURES,LABEL,PROB,SEED,
                        prep,fit,predict,bh,LOPO_TR,exact_shapley)
from lopo32_evaluate import fit_modes

COL={'text2':(0,1),'audio3':(2,3,4),'joint5':(0,1,2,3,4)}
MAP={'text2':'text','audio3':'audio','joint5':'early'}
PAIRS=[('text2','audio3'),('text2','joint5'),('audio3','joint5')]
T=HERE/'tables'
COHORT=D.cohort.to_numpy()[::6]

def csv(name,rows):
    pd.DataFrame(rows).to_csv(T/name,index=False,encoding='utf-8-sig',mode='x')

def js(name,val):
    with (T/name).open('x') as f:json.dump(val,f,ensure_ascii=False,indent=2)

def read(name):
    return pd.read_csv(T/name)

def require():
    assert json.loads((T/'replay.json').read_text())['passed']

def base():
    z=pd.read_csv(SRC/'results/participant_probabilities.csv')
    p=z.query('scope=="fixed32"').set_index(['participant_id','mode'],verify_integrity=True)
    zz=pd.read_csv(SRC/'results/answer_probabilities.csv').query('scope=="fixed32"').set_index(['participant_id','mode','question_id'],verify_integrity=True).sort_index()
    rows=[]; ans=[]; max_gap=0.
    for i,tr in enumerate(LOPO_TR):
        pid=IDS[i]
        official,_=fit_modes(D,PS!=i,PS==i,Y)
        xx,_,_=prep(tr)
        assert D.iloc[i*6:i*6+6].participant_id.eq(pid).all()
        for m,cols in COL.items():
            orig=MAP[m]; x,u,w=official[orig]
            x0,u0,w0=predict(fit(xx,tr,cols),xx,i,cols)
            for a,b in [(x,x0),(u,u0),(w,w0)]:
                np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
            o=p.loc[(pid,orig)]
            s=zz.loc[(pid,orig)]
            assert list(s.index)==[f'q{k+1}' for k in range(6)]
            assert o.truth==LABEL[Y[i]] and o.prediction==LABEL[x.argmax()] and o.score==S[i]
            for a,b in [(x,o[PROB].to_numpy(float)),(u,s[PROB].to_numpy(float)),(w,s.weight.to_numpy(float))]:
                np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
                max_gap=max(max_gap,float(abs(a-b).max()))
            common=dict(participant_id=pid,model=m,score=S[i],truth=int(Y[i]),cohort=COHORT[i])
            rows.append(dict(**common,pred=int(x.argmax()),**dict(zip(PROB,x))))
            for j in range(6):
                ans.append(dict(**common,question_id=f'q{j+1}',pred=int(u[j].argmax()),weight=w[j],**dict(zip(PROB,u[j]))))
        np.testing.assert_allclose(official['late'][0],p.loc[(pid,'late'),PROB].to_numpy(float),atol=1e-10,rtol=0)
    csv('fixed32_predictions.csv',rows);csv('fixed32_answer_predictions.csv',ans)
    js('replay.json',dict(passed=True,max_abs_difference=max_gap,person_model_rows=len(rows),answer_model_rows=len(ans),
                          tolerance=1e-10,late_50_50_also_reproduced=True))
    print('Verified participant predictions, answer probabilities, weights, and 50:50 reference:',max_gap,flush=True)

def metric(y,p):
    c=confusion_matrix(y,p,labels=[0,1,2])
    t=c.sum(1);d=c.sum(0); diag=c.diagonal()
    mc=lambda k,j: float(k/j) if j else np.nan
    vals=dict(n=len(y),correct=int(diag.sum()),accuracy=mc(diag.sum(),len(y)),
              macro_f1=f1_score(y,p,labels=np.flatnonzero(t),average='macro',zero_division=0))
    for i,l in enumerate(['low','mid','high']):
        vals.update({f'{l}_true':t[i],f'{l}_predicted':d[i],f'{l}_correct':diag[i],
                     f'{l}_recall':mc(diag[i],t[i]),f'{l}_precision':mc(diag[i],d[i])})
    return vals,c

def order(z):
    assert z.participant_id.is_unique
    return z.set_index('participant_id').sort_index()

def compare(z,scope,pairs,bootstrap):
    out=[]; cases=[]
    for ref,m in pairs:
        f=order(z[z.model==ref]);g=order(z[z.model==m]);assert f.index.equals(g.index) and f.truth.equals(g.truth)
        t=f.truth.to_numpy(); a=f.pred.to_numpy(); b=g.pred.to_numpy();cor_a=a==t;cor_b=b==t
        delta=cor_b.astype(int)-cor_a.astype(int); n=len(t)
        plus=int(sum(delta==1)); minus=int(sum(delta==-1)); ca,cb=metric(t,a)[0],metric(t,b)[0]
        lo,hi=np.quantile(delta[bootstrap].mean(1),[.025,.975])
        out.append(dict(scope=scope,reference=ref,proposal=m,n=n,reference_correct=int(sum(cor_a)),proposal_correct=int(sum(cor_b)),
                        both_correct=int(sum(cor_a&cor_b)),proposal_only=plus,reference_only=minus,both_wrong=int(sum(~cor_a&~cor_b)),
                        accuracy_difference=delta.mean(),ci_low=lo,ci_high=hi,macro_f1_difference=cb['macro_f1']-ca['macro_f1'],
                        mcnemar_p=binomtest(plus,plus+minus,p=.5).pvalue if plus+minus else 1.,
                        **{k+'_difference':cb[k]-ca[k] for k in ca if k.endswith(('_recall','_precision'))}))
        for i,pid in enumerate(f.index):
            cases.append(dict(scope=scope,reference=ref,proposal=m,participant_id=pid,
                              score=f.score.iloc[i],cohort=f.cohort.iloc[i],truth=LABEL[t[i]],
                              pred_ref=LABEL[a[i]],pred_prop=LABEL[b[i]],correct_ref=bool(cor_a[i]),correct_prop=bool(cor_b[i]),
                              status=['reference_only','both_correct' if cor_a[i] else 'both_wrong','proposal_only'][delta[i]+1]))
    q=pd.DataFrame(out);q['mcnemar_q']=bh(q.mcnemar_p)
    return q,pd.DataFrame(cases)

def m_rows(z,scope):
    rows=[]; ctab=[]
    for m,g in z.groupby('model',sort=False):
        res,c=metric(g.truth.to_numpy(),g.pred.to_numpy())
        rows.append(dict(scope=scope,model=m,**res))
        for i,j in np.ndindex(c.shape):
            ctab.append(dict(scope=scope,model=m,truth=LABEL[i],pred=LABEL[j],n=c[i,j]))
    return rows,ctab

def run_comparisons():
    z=read('fixed32_predictions.csv')
    prev28=pd.read_csv(SRC/'results/participant_probabilities.csv').query('scope=="legacy28" and mode in @MAP.values()').copy()
    prev28['model']=prev28['mode'].map({v:k for k,v in MAP.items()})
    prev28['truth']=pd.Categorical(prev28.truth,categories=LABEL).codes
    prev28['pred']=pd.Categorical(prev28.prediction,categories=LABEL).codes
    old8=pd.read_csv(ROOT/'diagnosis/tables/participant_predictions.csv').query('scope=="old20_new8" and model in ["text","audio","fusion"]').copy()
    assert len(old8)==24 and old8.groupby('model').size().eq(8).all()
    old8['model']=old8['model'].map({'text':'text2','audio':'audio3','fusion':'joint5'})
    old8=old8.rename(columns={'true':'truth'})
    assert old8.groupby('model').truth.value_counts().sort_index().to_numpy().tolist()==[5,3]*3
    csv('old20_train_new8_predictions.csv',old8)
    summaries=[]; detail=[]; met=[]; cm=[]
    for idx,(name,tab) in enumerate([('all32',z),('prior28_subset',z[z.cohort!='added4']),('added4_subset',z[z.cohort=='added4']),
                                     ('legacy28_lopo',prev28),('old20_train_new8',old8)]):
        n=tab.participant_id.nunique(); boot=np.random.default_rng(SEED+idx*10).integers(0,n,(10000,n))
        a,b=compare(tab,name,PAIRS,boot); summaries.append(a);detail.append(b)
        m,c=m_rows(tab,name);met.extend(m);cm.extend(c)
    csv('paired_tests.csv',pd.concat(summaries));csv('paired_subjects.csv',pd.concat(detail))
    csv('performance_by_scope.csv',met);csv('confusion_matrices.csv',cm)

XP=None

def null_one(y):
    n=np.zeros(3,int)
    for i,tr in enumerate(LOPO_TR):
        for j,cols in enumerate(COL.values()):
            p=predict(fit(XP[i],tr,cols,y),XP[i],i,cols)[0]
            n[j]+=p.argmax()==y[i]
    return n

def permutation():
    global XP
    XP=[prep(tr)[0] for tr in LOPO_TR]
    rng=np.random.default_rng(SEED+1); yp=[rng.permutation(Y) for _ in range(1000)]
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        results=np.array(list(pool.map(null_one,yp,chunksize=4)))
    csv('permutation_null.csv',pd.DataFrame(results,columns=list(COL)).assign(trial=np.arange(1,1001)))
    z=read('fixed32_predictions.csv'); rows=[]
    for j,m in enumerate(COL):
        sub=z[z.model==m]; k=int(sum(sub.pred==sub.truth)); a=results[:,j];ge=int(sum(a>=k))
        rows.append(dict(model=m,observed=k,n=32,null_mean=a.mean(),null_sd=a.std(ddof=1),null_min=a.min(),null_max=a.max(),null_p95=np.quantile(a,.95),
                         at_least_observed=ge,p=(ge+1)/1001,seed=SEED+1,trials=1000))
    a=pd.DataFrame(rows);a['q']=bh(a.p);csv('permutation_summary.csv',a)

def preproc():
    orig=read('fixed32_predictions.csv'); text=orig[orig.model=='text2']; rows=[]; info=[]; cm=[]
    for name,baseline,center in [('current',True,True),('no_baseline',False,True),('no_center',True,False),('neither',False,False)]:
        y=[]
        for i,tr in enumerate(LOPO_TR):
            if baseline:
                x,_,_=prep(tr,center='legacy' if center else 'none')
            else:
                a=AA.copy(); tre=np.isin(np.repeat(PS,6),tr)
                if center:
                    for q in range(6):
                        mask=OLD&(QA==q); a[mask]-=np.median(a[tre&mask],axis=0)
                x,_,_=prep(tr,extra=np.c_[D[list(FEATURES[:2])],a])
            for m in ('audio3','joint5'):
                cols=COL[m]; p=predict(fit(x,tr,cols),x,i,cols)[0]
                if name=='current':
                    good=orig[(orig.model==m)&(orig.participant_id==IDS[i])]
                    np.testing.assert_allclose(p,good[PROB].iloc[0].to_numpy(float),atol=1e-10,rtol=0)
                y.append(dict(model=m,participant_id=IDS[i],truth=Y[i],score=S[i],cohort=COHORT[i],pred=p.argmax(),**dict(zip(PROB,p))))
        g=pd.DataFrame(y); rows.extend(g.assign(condition=name).to_dict('records'))
        data=pd.concat([text,g]); m,c=m_rows(data,name);info.extend(m);cm.extend(c)
    a=pd.DataFrame(rows); csv('preprocessing_predictions.csv',a);csv('preprocessing_metrics.csv',info)
    csv('preprocessing_cm.csv',cm)
    v=[];u=[];boot=np.random.default_rng(SEED+41).integers(0,N,(10000,N))
    for condition,g in a.groupby('condition',sort=False):
        x,y=compare(pd.concat([text,g]),condition,PAIRS[:2],boot); v.append(x);u.append(y)
    x=pd.concat(v,ignore_index=True);x['mcnemar_q']=bh(x.mcnemar_p)
    csv('preprocessing_paired_tests.csv',x);csv('preprocessing_paired_subjects.csv',pd.concat(u))

def d_pair(pair):
    i,j=pair; tr=PS[(PS!=i)&(PS!=j)]; x,_,_=prep(tr); out=np.empty((2,2,3))
    for u,m in enumerate(['text2','audio3']):
        cols=COL[m]; mod=fit(x,tr,cols)
        for k,p in enumerate([i,j]):out[k,u]=predict(mod,x,p,cols)[0]
    return i,j,out

def late():
    z=read('fixed32_predictions.csv')
    text=order(z[z.model=='text2'])[PROB].to_numpy();audio=order(z[z.model=='audio3'])[PROB].to_numpy()
    inner=np.full((N,N,2,3),np.nan)
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        for i,j,p in pool.map(d_pair,combinations(PS,2),chunksize=8):
            inner[j,i]=p[0];inner[i,j]=p[1]
    mix=[]; rows=[]
    for i,tr in enumerate(LOPO_TR):
        v=inner[i,tr];assert np.isfinite(v).all()
        table=[]
        for k in range(11):
            t=k/10; u=((1-t)*v[:,0]+t*v[:,1]).argmax(1)
            num=int(sum(u==Y[tr]));f=f1_score(Y[tr],u,average='macro',labels=[0,1,2],zero_division=0)
            table.append((num,f,-abs(k-5),-k,k))
            mix.append(dict(participant_id=IDS[i],audio_share=t,inner_correct=num,inner_macro_f1=f))
        w=max(table)[-1]/10
        for model,rate in [('late_equal',.5),('late_inner',w)]:
            p=(1-rate)*text[i]+rate*audio[i]
            rows.append(dict(model=model,participant_id=IDS[i],score=S[i],truth=Y[i],cohort=COHORT[i],pred=p.argmax(),audio_share=rate,**dict(zip(PROB,p))))
    g=pd.DataFrame(rows); csv('late_fusion_predictions.csv',g); csv('late_fusion_inner_grid.csv',mix)
    csv('late_fusion_weight_counts.csv',g.query('model=="late_inner"').audio_share.value_counts().rename_axis('audio_share').reset_index(name='folds'))
    a,b=m_rows(pd.concat([z,g]),'all32');csv('late_fusion_metrics.csv',a);csv('late_fusion_cm.csv',b)
    p,q=compare(pd.concat([z,g]),'late_reference',[(ref,m) for ref in ('audio3','joint5') for m in ('late_equal','late_inner')],
                np.random.default_rng(SEED+42).integers(0,N,(10000,N)))
    csv('late_fusion_paired_tests.csv',p);csv('late_fusion_paired_subjects.csv',q)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['base','compare','permutation','preproc','late']); a=p.parse_args()
    tic=time.monotonic()
    if a.stage=='base':base()
    else:
        require();{'compare':run_comparisons,'permutation':permutation,'preproc':preproc,'late':late}[a.stage]()
    print(a.stage,'seconds',round(time.monotonic()-tic,3),flush=True)
