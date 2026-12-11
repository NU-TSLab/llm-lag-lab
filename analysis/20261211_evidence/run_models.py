"""Fixed-label exploratory reanalysis. Invoke one stage at a time; never overwrite."""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import factorial
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.preprocessing import RobustScaler

ROOT=Path(__file__).resolve().parents[2]
CODE_ROOT=Path(__file__).resolve().parent
HERE=Path(os.environ.get('EVIDENCE_OUT',str(CODE_ROOT))).resolve()
if HERE!=CODE_ROOT and CODE_ROOT not in HERE.parents:
    raise ValueError('EVIDENCE_OUT must be under the analysis directory')
sys.path.insert(0,str(ROOT/'analysis/scripts'))
from lopo_feature_subsets_all import FEATURES, SUBSETS
from lopo_score_boundary_search import get_inputs
from lopo32_evaluate import aggregate, labels, LABEL, PROB

SRC=ROOT/'analysis/20261210_lopo32'
D,S=get_inputs(SRC/'results')
IDS=D.participant_id.unique()
Y=labels(S,[36.,56.])
N=len(Y)
PS=np.arange(N)
TEXT=D[list(FEATURES[:2])].to_numpy(float)
AA=D[list(FEATURES[2:])].to_numpy(float)
NN=D[['normal_'+k for k in FEATURES[2:]]].to_numpy(float)
OLD=~D.cohort.eq('added4').to_numpy()
QA=np.tile(np.arange(6),N)
PAIRS={'A':('audio3','A'),'B':('joint5','B')}
MODELS={'audio3':(2,3,4),'A':(2,3),'joint5':(0,1,2,3,4),'B':(0,2,3)}
IXS=[tuple(FEATURES.index(k) for k in s) for s in SUBSETS]
SEED=20261211
BEST_LOG=HERE/'logs/00_replay.log'

def to_csv(name,rows):
    pd.DataFrame(rows).to_csv(HERE/'tables'/name,index=False,encoding='utf-8-sig',mode='x')

def to_json(name,obj):
    with (HERE/'tables'/name).open('x') as f: json.dump(obj,f,ensure_ascii=False,indent=2)

def correction(tr,a=AA,n=NN,center='legacy'):
    mask=np.isin(np.repeat(PS,6),tr)
    floor=np.maximum(.1*np.median(abs(n[mask]),axis=0),.001)
    out=(a-n)/(abs(n)+floor)
    if center!='none':
        eligible=OLD if center=='legacy' else np.ones(len(QA),bool)
        for q in range(6):
            use=eligible&(QA==q)
            out[use]-=np.nanmedian(out[use&mask],axis=0)
    return out

def prep(tr,a=AA,n=NN,center='legacy',extra=None):
    x=np.column_stack((TEXT,correction(tr,a,n,center))) if extra is None else extra
    ix=(np.array(tr)[:,None]*6+np.arange(6)).ravel()
    imp=SimpleImputer(strategy='median',keep_empty_features=True).fit(x[ix])
    xi=imp.transform(x)
    scl=RobustScaler().fit(xi[ix])
    return scl.transform(xi).reshape(N,6,x.shape[1]),imp.statistics_,scl.scale_

def lr():
    return LogisticRegression(C=.1,penalty='l2',class_weight='balanced',max_iter=3000,random_state=42)

def fit(x,tr,cols,y=Y):
    return lr().fit(x[tr][:,:,cols].reshape(-1,len(cols)),np.repeat(y[tr],6))

def predict(model,x,i,cols):
    p=model.predict_proba(x[i][:,cols]); pooled,w=aggregate(p)
    return pooled,p,w

def bh(p):
    p=np.asarray(p,float); q=np.empty(len(p)); ix=np.argsort(p); v=p[ix]*len(p)/np.arange(1,len(p)+1)
    q[ix]=np.minimum(1,np.minimum.accumulate(v[::-1])[::-1])
    return q

def exact_shapley(model,x,w,y,rival):
    m=x.shape[1]
    masks=[np.array([(b>>j)&1 for j in range(m)]) for b in range(2**m)]
    ps=model.predict_proba((np.array(masks)[:,None,:]*x[None,:,:]).reshape(-1,m)).reshape(-1,6,3)
    v=(ps[:,:,y]-ps[:,:,rival])*w
    phi=np.zeros_like(x)
    for j in range(m):
        for b,mask in enumerate(masks):
            if mask[j]: continue
            k=mask.sum(); phi[:,j]+=factorial(k)*factorial(m-1-k)/factorial(m)*(v[b|1<<j]-v[b])
    np.testing.assert_allclose(v[-1],v[0]+phi.sum(1),rtol=0,atol=1e-12)
    return phi,v[0]

def distance(model,x,w,top):
    """Nearest pairwise aggregate decision boundary under uniform standardized shift."""
    def pred(z):return w@model.predict_proba(x+z)
    sols=[]
    for r in range(3):
        if r==top:continue
        direction=model.coef_[r]-model.coef_[top]
        norm=np.linalg.norm(direction)
        if norm<1e-10:continue
        direction/=norm
        def gap(z):
            p=pred(z);return p[top]-p[r]
        starts=[np.zeros(x.shape[1]),direction]
        for start in starts:
            o=minimize(lambda z: float(z@z)/2,start,method='SLSQP',
                       jac=lambda z:z,constraints=[dict(type='eq',fun=gap)],options={'ftol':1e-12,'maxiter':150})
            if o.success and abs(gap(o.x))<1e-7:
                sols.append((float(np.linalg.norm(o.x)),r))
    return min(sols,default=(np.nan,-1))

def mid(y,p):
    return (int(sum((y==1)&(p==1))),int(sum(y==1)),int(sum(p==1)))

def assess(name,p,truth=Y):
    m,k,j=mid(truth,p)
    return dict(model=name,correct=int(sum(p==truth)),n=len(truth),mid_correct=m,mid_n=k,mid_predicted=j,
                mid_recall=m/k if k else np.nan,mid_precision=m/j if j else np.nan,
                class_mae=float(abs(p-truth).mean()),macro_f1=f1_score(truth,p,labels=[0,1,2],average='macro',zero_division=0))

def run_base():
    assert 'verified 992' in BEST_LOG.read_text()
    dsave=pd.read_csv(SRC/'all_feature_subsets/participant_probabilities.csv').query('n_people==32').set_index(['participant_id','features'])
    asave=pd.read_csv(SRC/'results/answer_probabilities.csv').query('scope=="fixed32" and mode in ["audio","early"]').set_index(['participant_id','mode','question_id'])
    people=[]; answers=[]; coefs=[]; shap=[]; audit=[]; oof=[]; distances=[]
    max_diff=0.
    for i,pid in enumerate(IDS):
        tr=PS[PS!=i]
        x,med,scale=prep(tr)
        av=correction(tr).reshape(N,6,3)[i]
        for j in range(6):
            oof.append(dict(participant_id=pid,question_id=f'q{j+1}',cohort=D.iloc[i*6].cohort,truth=LABEL[Y[i]],score=S[i],
                            **{f'raw_{k}':AA[i*6+j,h] for h,k in enumerate(FEATURES[2:])},
                            **{k:av[j,h] for h,k in enumerate(FEATURES[2:])}))
        zz={}
        for name,cols in MODELS.items():
            m=fit(x,tr,cols); p,pa,w=predict(m,x,i,cols); z=x[i][:,cols]; pr=p.argmax()
            z0=dsave.loc[(pid,'+'.join(FEATURES[c] for c in cols)),PROB].to_numpy(float)
            max_diff=max(max_diff,float(abs(z0-p).max()))
            np.testing.assert_allclose(p,z0,atol=1e-10,rtol=0)
            if name in ('audio3','joint5'):
                qsave=asave.loc[(pid,'audio' if name=='audio3' else 'early')].reindex([f'q{j+1}' for j in range(6)])
                np.testing.assert_allclose(np.c_[pa,w],qsave[PROB+['weight']].to_numpy(float),atol=1e-10,rtol=0)
            people.append(dict(participant_id=pid,model=name,score=S[i],cohort=D.iloc[i*6].cohort,truth=LABEL[Y[i]],
                               predicted=LABEL[pr],correct=pr==Y[i],**dict(zip(PROB,p))))
            for j in range(6):
                answers.append(dict(participant_id=pid,model=name,question_id=f'q{j+1}',weight=w[j],
                                    **dict(zip(PROB,pa[j])),**{f'z_{FEATURES[c]}':z[j,h] for h,c in enumerate(cols)}))
            for k in range(3):
                for j,c in enumerate(cols):
                    coefs.append(dict(participant_id=pid,model=name,cls=LABEL[k],feature=FEATURES[c],coef=m.coef_[k,j],intercept=m.intercept_[k],
                                      training_median=med[c],training_iqr_scale=scale[c]))
            zz[name]=(m,p,pa,w,z)
            if name=='A' and pr!=Y[i]:
                bdist,bc=distance(m,z,w,pr); ss=np.sort(p)
                distances.append(dict(participant_id=pid,score=S[i],cohort=D.iloc[i*6].cohort,truth=LABEL[Y[i]],predicted=LABEL[pr],
                                      distance_36=abs(S[i]-36),distance_56=abs(S[i]-56),boundary_l2=bdist,
                                      competing_boundary=LABEL[bc] if bc>=0 else None,top2_gap=ss[-1]-ss[-2],**dict(zip(PROB,p))))
        for pair,(ref,name) in PAIRS.items():
            p0,p1=zz[ref][1],zz[name][1]; true=Y[i]
            rival=p0.argmax() if p0.argmax()!=true else (p1.argmax() if p1.argmax()!=true else np.argsort(p0)[-2])
            for mode in [ref,name]:
                model,p,pa,w,z=zz[mode]
                phi,b=exact_shapley(model,z,w,true,rival)
                for j in range(6):
                    for h,c in enumerate(MODELS[mode]):
                        shap.append(dict(participant_id=pid,pair=pair,model=mode,question_id=f'q{j+1}',feature=FEATURES[c],
                                         truth=LABEL[true],rival=LABEL[rival],weight=w[j],shapley=phi[j,h],
                                         baseline_per_answer=b[j],observed_margin=p[true]-p[rival]))
                pr=p.argmax()
                for criterion,idx in [('largest_absolute',np.argmax(abs(phi))),('largest_support',np.argmax(phi)),('largest_harm',np.argmin(phi))]:
                    j,h=np.unravel_index(idx,phi.shape)
                    xx=z.copy();xx[j,h]=0; pp=model.predict_proba(xx)
                    fixed=w@pp; rw,_=aggregate(pp); eq=pa.mean(axis=0)
                    audit.append(dict(participant_id=pid,model=mode,pair=pair,truth=LABEL[true],rival=LABEL[rival],
                                      criterion=criterion,question_id=f'q{j+1}',feature=FEATURES[MODELS[mode][h]],contribution=phi[j,h],weight=w[j],
                                      original=LABEL[pr],original_margin=p[true]-p[rival],replace_fixed=LABEL[fixed.argmax()],replace_fixed_margin=fixed[true]-fixed[rival],
                                      replace_new_weight=LABEL[rw.argmax()],replace_new_weight_margin=rw[true]-rw[rival],
                                      equal_weight=LABEL[eq.argmax()],equal_weight_margin=eq[true]-eq[rival]))
    df=pd.DataFrame(people)
    ans=pd.DataFrame(answers); x=pd.DataFrame(oof)
    for filename,rows in [('fold_predictions.csv',df),('answer_predictions_weights.csv',ans),('fold_coefficients.csv',coefs),
                          ('shapley_exact.csv',shap),('shapley_case_diagnostics.csv',audit),('oof_corrected_features.csv',x),('A_errors.csv',distances)]:
        to_csv(filename,rows)
    err=pd.DataFrame(distances)
    to_csv('A_errors_answers.csv',x.merge(ans.query('model=="A"'),on=['participant_id','question_id']).merge(err[['participant_id','predicted','boundary_l2','top2_gap']],on='participant_id'))
    to_json('replay_check.json',dict(max_abs_subset_probability_diff=max_diff,n_participant_models=len(df),n_reference_answer_rows=32*6*2,
                                    max_allowed_abs_diff=1e-10))
    mids=[]; cross=[]; deltas=[]; uncertainty=[]
    rng=np.random.default_rng(SEED); boot=rng.integers(0,N,(10000,N))
    for pair,(ref,mod) in PAIRS.items():
        a=df[df.model==ref].reset_index(drop=True); b=df[df.model==mod].reset_index(drop=True)
        delta=b[PROB]-a[PROB]; maxd=abs(delta).max(axis=1)
        code=np.select([a.correct&b.correct,~a.correct&b.correct,a.correct&~b.correct],['both_correct','improved','worsened'],default='both_wrong')
        comp=pd.concat([a[['participant_id','cohort','score','truth','correct','predicted']+PROB].rename(columns={k:'ref_'+k for k in ['correct','predicted']+PROB}),
                        b[['correct','predicted']+PROB].add_prefix('new_'),delta.add_prefix('delta_')],axis=1)
        comp.insert(0,'pair',pair);comp['outcome']=code;comp['max_abs_delta']=maxd
        comp['prediction_changed']=a.predicted!=b.predicted;comp['large_change_10pp']=maxd>=.10
        deltas.append(comp)
        d=b.correct.astype(int).to_numpy()-a.correct.astype(int).to_numpy()
        plus=int(sum(d==1));minus=int(sum(d==-1))
        ci=np.quantile(d[boot].mean(1),[.025,.975])
        cross.append(dict(pair=pair,both_correct=int(sum(code=='both_correct')),candidate_only=plus,reference_only=minus,
                          both_wrong=int(sum(code=='both_wrong')),accuracy_diff=d.mean(),ci_low=ci[0],ci_high=ci[1],
                          mcnemar_p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.))
        for z in [a,b]:
            pp=pd.Categorical(z.predicted,categories=LABEL).codes
            mids.append(dict(pair=pair,**assess(z.model.iloc[0],pp)))
    cross=pd.DataFrame(cross); cross['mcnemar_q']=bh(cross.mcnemar_p)
    mi=pd.DataFrame(mids)
    for pair,(ref,name) in PAIRS.items():
        s=mi[mi.pair==pair].set_index('model')
        uncertainty.append(dict(pair=pair,mid_recall_delta=s.loc[name,'mid_recall']-s.loc[ref,'mid_recall'],
                                mid_precision_delta=s.loc[name,'mid_precision']-s.loc[ref,'mid_precision']))
    to_csv('paired_tests.csv',cross.merge(pd.DataFrame(uncertainty),on='pair'))
    to_csv('middle_metrics.csv',mi)
    to_csv('prediction_changes.csv',pd.concat(deltas))
    cc=pd.DataFrame(coefs)
    for pair,(ref,name) in PAIRS.items():
        a=cc.query('model==@ref'); b=cc.query('model==@name')
        j=a.merge(b,on=['participant_id','cls','feature'],suffixes=('_reference','_candidate'))
        j['delta']=j.coef_candidate-j.coef_reference
        to_csv(f'{pair}_common_coefficient_deltas.csv',j)

def two_out(task):
    i,j=task
    tr=PS[(PS!=i)&(PS!=j)]; x,_,_=prep(tr)
    res=np.zeros((2,len(IXS)),dtype=np.int8)
    for k,cols in enumerate(IXS):
        m=fit(x,tr,cols)
        for t,pid in enumerate([i,j]): res[t,k]=predict(m,x,pid,cols)[0].argmax()
    return i,j,res

def run_nested(pool):
    inner=np.full((N,N,len(IXS)),-1,np.int8)
    for i,j,z in pool.map(two_out,combinations(PS,2),chunksize=3):
        inner[j,i]=z[0];inner[i,j]=z[1]
    results=[]; choices=[]
    for i in PS:
        tr=PS[PS!=i]; p=inner[i,tr]; assert (p>=0).all()
        accuracy=(p==Y[tr,None]).sum(0)
        f1=[f1_score(Y[tr],p[:,k],average='macro',labels=[0,1,2],zero_division=0) for k in range(len(IXS))]
        pick=max(range(len(IXS)),key=lambda k:(accuracy[k],f1[k],-len(IXS[k]),-k))
        x,_,_=prep(tr)
        pp=predict(fit(x,tr,IXS[pick]),x,i,IXS[pick])[0]
        results.append(dict(participant_id=IDS[i],chosen='+'.join(SUBSETS[pick]),inner_correct=accuracy[pick],
                            inner_macro_f1=f1[pick],truth=LABEL[Y[i]],predicted=LABEL[pp.argmax()],correct=pp.argmax()==Y[i],**dict(zip(PROB,pp))))
        for k,ss in enumerate(SUBSETS):
            choices.append(dict(heldout=IDS[i],features='+'.join(ss),inner_correct=accuracy[k],inner_macro_f1=f1[k],chosen=pick==k))
    z=pd.DataFrame(results);to_csv('nested_outer.csv',z)
    to_csv('nested_inner_scores.csv',choices)
    to_csv('nested_selection_counts.csv',z.chosen.value_counts().rename_axis('features').reset_index(name='folds'))
    to_csv('nested_summary.csv',[assess('nested',pd.Categorical(z.predicted,categories=LABEL).codes)])

LOPO_TR=[PS[PS!=i] for i in PS]
XP=None

def perm_one(y):
    out=np.zeros(2,dtype=int)
    for i,tr in enumerate(LOPO_TR):
        for j,name in enumerate(['A','B']):
            cols=MODELS[name]
            out[j]+=predict(fit(XP[i],tr,cols,y),XP[i],i,cols)[0].argmax()==y[i]
    return out

def run_perm(pool):
    rng=np.random.default_rng(SEED+1);perms=[rng.permutation(Y) for _ in range(1000)]
    obs=pd.read_csv(HERE/'tables/fold_predictions.csv').groupby('model').correct.sum()
    rs=np.array(list(pool.map(perm_one,perms,chunksize=4)))
    to_csv('permutation_null.csv',pd.DataFrame(rs,columns=['A','B']).assign(trial=np.arange(1,1001)))
    summary=[]
    for i,name in enumerate(['A','B']):
        ns=rs[:,i]; ge=int(sum(ns>=obs[name]))
        summary.append(dict(model=name,observed=obs[name],null_mean=ns.mean(),null_sd=ns.std(ddof=1),null_min=ns.min(),null_max=ns.max(),
                            null_percentile_95=np.quantile(ns,.95),at_least_observed=ge,p=(1+ge)/1001,seed=SEED+1))
    s=pd.DataFrame(summary);s['q']=bh(s.p);to_csv('permutation_summary.csv',s)

def replay():
    from lopo_feature_subsets_all import evaluate,REFERENCE
    src=SRC/'results'
    ref=pd.read_csv(src/'participant_probabilities.csv').query('scope=="fixed32" and mode in @REFERENCE').set_index(['participant_id','mode'],verify_integrity=True)
    got=evaluate(D,S,ref).set_index(['participant_id','features']).sort_index()
    want=pd.read_csv(SRC/'all_feature_subsets/participant_probabilities.csv').query('n_people==32').set_index(['participant_id','features']).sort_index()
    assert got.index.equals(want.index) and got.truth.equals(want.truth) and got.prediction.equals(want.prediction)
    np.testing.assert_allclose(got[PROB],want[PROB],atol=1e-10,rtol=0)
    with BEST_LOG.open('x') as f:
        print('verified',len(got),'max_abs_diff',abs(got[PROB]-want[PROB]).to_numpy().max(),file=f)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['replay','base','nested','perm']);p.add_argument('--jobs',type=int,default=8)
    a=p.parse_args(); tic=time.monotonic()
    if a.stage=='replay':replay()
    elif a.stage=='base':run_base()
    else:
        assert 'verified 992' in BEST_LOG.read_text()
        assert json.loads((HERE/'tables/replay_check.json').read_text())['max_abs_subset_probability_diff']<=1e-10
        if a.stage=='perm':XP=[prep(tr)[0] for tr in LOPO_TR]
        with ProcessPoolExecutor(a.jobs,mp_context=mp.get_context('fork')) as pool:
            (run_nested if a.stage=='nested' else run_perm)(pool)
    print(a.stage,'seconds',round(time.monotonic()-tic,3),flush=True)
