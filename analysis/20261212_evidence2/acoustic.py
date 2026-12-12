"""Reference-only, dispersion, formula, tail, and question-centering tests."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time, argparse
import numpy as np
import pandas as pd
from common import *

MASKS=[PS!=i for i in PS]
BASE_CACHE=None

def _base_pred(feature_cache,lab):
    return np.array([lr().fit(x[tr],lab[tr]).predict(x[[i]])[0] for i,(tr,x) in enumerate(zip(MASKS,feature_cache))])

def perm_base(lab):
    return int(sum(_base_pred(BASE_CACHE,lab)==lab))

def baseline():
    global BASE_CACHE
    mat=NN[::6];assert np.array_equal(np.repeat(mat,6,axis=0),NN)
    BASE_CACHE=[transform(mat,tr)[0] for tr in MASKS]
    real=_base_pred(BASE_CACHE,Y)
    rg=np.random.default_rng(SEED+1)
    shuffled=[rg.permutation(Y) for _ in range(1000)]
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        n=np.array(list(pool.map(perm_base,shuffled,chunksize=4)))
    ge=int(sum(n>=sum(real==Y)))
    dump('baseline_only_permutation.json',dict(observed_correct=int(sum(real==Y)),null_mean=n.mean(),null_min=int(n.min()),null_max=int(n.max()),
                                              null_p95=float(np.quantile(n,.95)),trials=1000,above_or_equal=ge,p=(1+ge)/1001,seed=SEED+1))
    save('baseline_only_permutation.csv',dict(iter=np.arange(1,1001),correct=n))
    z=read('fixed32_predictions.csv')
    b=[];maj=[]
    for i,tr in enumerate(MASKS):
        x=BASE_CACHE[i]
        p=lr().fit(x[tr],Y[tr]).predict_proba(x[[i]])[0]
        np.testing.assert_equal(p.argmax(),real[i])
        b.append(rec('normal3',i,p,**{f'normal_{k}':v for k,v in zip(FEATURES[2:],mat[i])}))
        m=np.eye(3)[np.bincount(Y[tr],minlength=3).argmax()]
        maj.append(rec('majority',i,m))
    g=pd.concat([z,pd.DataFrame(b+maj)],ignore_index=True)
    save('baseline_only_predictions.csv',b)
    save('baseline_only_metrics.csv',[result(m,h) for m,h in g.groupby('model',sort=False)])
    pv=paired_many(g,[('baseline_only',m,'normal3') for m in ['majority','text2','audio3']],SEED+2)
    save('baseline_only_paired.csv',pv)
    r=np.random.default_rng(SEED+3); boot=r.integers(N,size=(10000,N))
    perm=np.array([r.permutation(S) for _ in range(10000)])
    rows=[]
    for k,x in zip(FEATURES[2:],mat.T):
        obs=float(rho(x,S))
        lo,hi=pc_interval(rho(x[boot],S[boot]))
        p=rand_p(rho(x,perm),obs)
        rows.append(dict(feature=k,rho=obs,ci_low=lo,ci_high=hi,p=p,n=N,unique_values=len(np.unique(x))))
    a=pd.DataFrame(rows);a['q']=bh(a.p)
    save('baseline_score_spearman.csv',a)

def icc_parts(a):
    k=a.shape[-1]; n=a.shape[-2]
    g=a.mean(axis=-1,keepdims=True); tt=g.mean(axis=-2,keepdims=True)
    b=k*np.sum((g-tt)**2,axis=(-1,-2))
    w=np.sum((a-g)**2,axis=(-1,-2))
    msb=b/(n-1);msw=w/(n*(k-1))
    u=(msb-msw)/k
    return u,msw,np.divide(u,u+msw),np.divide(np.maximum(u,0),np.maximum(u,0)+msw),b/(b+w)

def dispersion():
    modes={}
    modes['raw']=AA.reshape(N,6,3)
    modes['relative_only']=np.stack([calc_audio(tr,center='none').reshape(N,6,3)[i] for i,tr in enumerate(LOPO_TR)])
    modes['relative_current']=np.stack([calc_audio(tr).reshape(N,6,3)[i] for i,tr in enumerate(LOPO_TR)])
    rng=np.random.default_rng(SEED+4); bo=rng.integers(N,size=(10000,N))
    b=[];r=[];boot={}
    for name,array in modes.items():
        g=array.mean(1)
        for j,k in enumerate(FEATURES[2:]):
            x=array[:,:,j]
            v=icc_parts(x); hv=icc_parts(x[bo])
            boot[name,k]=hv[2];lo,hi=pc_interval(hv[2])
            b.append(dict(mode=name,feature=k,icc=v[2],between_variance=v[0],within_variance=v[1],
                          nonnegative_between_share=v[3],descriptive_between_ss_share=v[4],icc_ci_low=lo,icc_ci_high=hi))
        for i,pid in enumerate(IDS):
            r.append(dict(mode=name,participant_id=pid,cohort=COHORT[i],truth=LABEL[Y[i]],**dict(zip(FEATURES[2:],g[i]))))
    save('speaker_variance.csv',b); save('dispersion_person_means.csv',r)
    w=pd.DataFrame(b).set_index(['mode','feature'])
    out=[]
    for m in ['relative_only','relative_current']:
        for k in FEATURES[2:]:
            raw=w.loc['raw',k].icc; v=w.loc[m,k].icc; d=v-raw
            rep=boot[m,k]-boot['raw',k]
            lo,hi=pc_interval(rep)
            p=rand_p(rep-d,d)
            out.append(dict(mode=m,feature=k,raw_icc=raw,corrected_icc=v,delta_icc=d,ci_low=lo,ci_high=hi,p_approx=p))
    vv=pd.DataFrame(out);vv['q']=bh(vv.p_approx);save('paired_icc_changes.csv',vv)
    # No procedure in this group-prediction diagnostic uses the true group in the transform.
    lab=pd.Categorical(COHORT,categories=['old20','new8','added4']).codes
    recs=[];perf=[]
    for kind in ['raw','relative_only','majority']:
        pred=[]
        for i,tr in enumerate(LOPO_TR):
            vals=calc_audio(tr,form='raw' if kind=='raw' else 'relative',center='none').reshape(N,6,3).mean(1)
            x=transform(vals,MASKS[i])[0]
            pp=lr().fit(x[tr],lab[tr]).predict_proba(x[[i]])[0] if kind!='majority' else np.eye(3)[np.bincount(lab[tr],minlength=3).argmax()]
            pred.append(pp.argmax())
            recs.append(dict(participant_id=IDS[i],model=kind,truth=int(lab[i]),pred=pp.argmax(),**dict(zip(['p_old20','p_new8','p_added4'],pp))))
        perf.append(dict(model=kind,**metric(lab,np.array(pred))[0]))
    df=pd.DataFrame(recs);save('cohort_probe_predictions.csv',df);save('cohort_probe_metrics.csv',perf)
    save('cohort_probe_paired.csv',paired_many(df,[('groups','raw','relative_only'),('groups','majority','raw'),('groups','majority','relative_only')],SEED+5))

FORMS=['relative','delta','log_ratio','half_eps','double_eps','five_eps','winsor']

def work():
    fixed=read('fixed32_predictions.csv'); out=[]; center=[]; tail=[]; changes=[]; thresholds=[]
    for i,tr in enumerate(LOPO_TR):
        flag=trainmask(tr); held=~MASKS[i]
        orig=xmat(tr); qs=xmat(tr,center='all')
        eps=normal(tr)
        qlo,med,qhi=np.quantile(orig[flag,2:],[.01,.5,.99],axis=0)
        x0=orig[i*6:i*6+6].copy()
        moved=x0.copy()
        for j,q in enumerate(range(6)):
            thresholds.append(dict(participant_id=IDS[i],question_id=f'q{q+1}',**{f'normal_{k}':NN[i*6+j,g] for g,k in enumerate(FEATURES[2:])}))
            for g,k in enumerate(FEATURES[2:]):
                a,b,c=AA[i*6+j,g],NN[i*6+j,g],x0[j,g+2]
                extreme=c<qlo[g] or c>qhi[g]
                if extreme:
                    near=b<=eps[g]+1e-12
                    tail.append(dict(participant_id=IDS[i],cohort=COHORT[i],question_id=f'q{j+1}',feature=k,answer_raw=a,
                                     normal=b,epsilon=eps[g],transformed=c,lower1=qlo[g],upper99=qhi[g],median=med[g],
                                     direction='low' if c<qlo[g] else 'high',near_zero=near))
                    if near:moved[j,g+2]=med[g]
        for v in FORMS:
            raw=orig if v=='relative' else xmat(tr,form=v)
            for m in ('audio3','joint5'):
                p,*_=eval_fold(raw,tr,i,COL[m]);tag=f'{m}_{v}'
                if v=='relative':
                    z=fixed[(fixed.model==m)&(fixed.participant_id==IDS[i])]
                    np.testing.assert_allclose(p,z[PROB].iloc[0].to_numpy(),atol=1e-10,rtol=0)
                out.append(rec(tag,i,p,method=m,formula=v))
        for m in COL:
            p,*_=eval_fold(qs,tr,i,COL[m])
            z=fixed[(fixed.model==m)&(fixed.participant_id==IDS[i])].iloc[0]
            if m=='text2':np.testing.assert_allclose(p,z[PROB].to_numpy(float),rtol=0,atol=1e-10)
            center.append(rec(m+'_center_all',i,p,method=m,previous=int(z.pred),same_prediction=p.argmax()==z.pred,
                             **{f'previous_{k}':float(z[k]) for k in PROB}))
            if m in ('audio3','joint5'):
                c=orig[i*6:i*6+6]; num=np.count_nonzero((moved[:,COL[m]]-c[:,COL[m]])!=0)
                pp,*_=eval_fold(orig,tr,i,COL[m],heldout_raw=moved)
                changes.append(rec(m+'_countertail',i,pp,method=m,n_replacements=num,previous=int(z.pred),same_prediction=int(pp.argmax())==int(z.pred),
                                   **{f'previous_{k}':float(z[k]) for k in PROB}))
    tab=pd.DataFrame(out);ce=pd.DataFrame(center);ch=pd.DataFrame(changes)
    refs=pd.read_csv(CODE.parent/'20261211_text_vs_audio/tables/preprocessing_predictions.csv').query('condition=="no_baseline"')
    refs['model']=refs.model+'_no_baseline'; refs['formula']='no_baseline_reference';refs['method']=refs.model.str.removesuffix('_no_baseline')
    dump('archived_raw_reference_source.json',dict(path='analysis/20261211_text_vs_audio/tables/preprocessing_predictions.csv',condition='no_baseline',
                question_center_kept='legacy old28 only'))
    a=pd.concat([tab,refs],ignore_index=True)
    save('formula_predictions.csv',a); save('formula_metrics.csv',[dict(method=g.method.iloc[0],formula=g.formula.iloc[0],**result(m,g)) for m,g in a.groupby('model',sort=False)])
    pairs=[('relative_to_archived_no_baseline',m+'_no_baseline',f'{m}_{k}') for k in FORMS for m in ('audio3','joint5')]
    pairs +=[('relative_to_current_formula',m+'_relative',f'{m}_{k}') for k in FORMS[1:] for m in ('audio3','joint5')]
    save('formula_paired_tests.csv',paired_many(a,pairs,SEED+6))
    vv=pd.DataFrame(tail);save('heldout_tail_all_cells.csv',vv)
    save('near_zero_tail_cells.csv',vv[vv.near_zero])
    save('tail_counterfactual_predictions.csv',ch)
    save('tail_counterfactual_paired.csv',paired_many(pd.concat([fixed,ch]),[('tail',m,m+'_countertail') for m in ('audio3','joint5')],SEED+7))
    oldpath=CODE.parent/'20261211_evidence/tables/centering_predictions.csv'
    s=pd.read_csv(oldpath).query('center=="all" and model=="audio3"').sort_values('participant_id')
    v=aligned(ce,'audio3_center_all')
    np.testing.assert_allclose(v[PROB],s[PROB],rtol=0,atol=1e-10)
    save('centering_all_predictions.csv',ce)
    save('centering_all_paired.csv',paired_many(pd.concat([fixed,ce]),[('centering',m,m+'_center_all') for m in COL],SEED+8))
    zz=pd.concat([fixed,ce])
    p=[]
    for subset,sub in [('all32',zz),('legacy28_subset',zz[zz.cohort!='added4']),('added4_subset',zz[zz.cohort=='added4'])]:
        p.extend(dict(subset=subset,**result(m,h)) for m,h in sub.groupby('model',sort=False))
    save('centering_all_metrics.csv',p)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=['baseline','dispersion','work']); a=p.parse_args()
    require()
    for k in a.stages:
        t0=time.monotonic();globals()[k]();print(k,'seconds',round(time.monotonic()-t0,3),flush=True)
