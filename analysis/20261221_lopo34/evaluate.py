"""32→2 holdout, matched LOPO, feature/setting sensitivity and paired diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from sklearn.linear_model import Ridge

from prepare import HERE, ROOT, PEOPLE, KEY, sources, dump
sys.path[:0]=[str(HERE.parent/'20261216_fusion_robustness'),str(ROOT/'compare_reslut/analysis_output')]
import core as c
from common import paired
from run_models import exact_shapley

T=HERE/'tables'
STEM='TLRMP'
NAMES=['onset','run_mean','ratio','pause_median','long_pause_fraction']
SUBS={''.join(STEM[i] for i in sub):sub for k in range(1,6) for sub in combinations(range(5),k)}
SEED=20261221
FORMS=['relative','delta','log_ratio','half_eps','double_eps','five_eps','winsor']
RATES=np.arange(11)/10
CFG=pd.read_csv(HERE.parent/'20261216_fusion_robustness/tables/vad_condition_validity.csv')
PARS=['alpha','cap_db','shift_db','gap_seconds','min_speech_seconds']


def save(rows,name):
    pd.DataFrame(rows).to_csv(T/f'{name}.csv',mode='x',index=False,encoding='utf-8-sig')


def acoustics():
    import librosa
    import soundfile as sf
    from analyze import MAIN,vad,change_runs
    from extra_correlations import fixed_mask
    rows=sources()
    power=[]
    wav=[]
    for r in rows:
        f=sf.info(r['path'])
        y,sr=librosa.load(r['path'],sr=16000,mono=True)
        assert sr==16000 and np.isfinite(y).all()
        x=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
        wav.append(dict(duration=f.duration,source_sr=f.samplerate,channels=f.channels,
                        subtype=f.subtype,peak=float(np.max(abs(y)))))
        power.append(x)
    new=[]
    for r,w,x in zip(rows,wav,power):
        state=vad(x,MAIN,w['duration']); mask=fixed_mask(x); runs=change_runs(mask); assert runs
        assert np.isclose(state['active_seconds'],mask.sum()*.01)
        gaps=np.asarray([e-s for s,e in change_runs(~mask) if s>runs[0][0] and e<runs[-1][1]])
        new.append(dict(**{k:r[k] for k in KEY},**w,**{k:v for k,v in state.items() if k!='duration'},
                        pause_median=float(np.median(gaps)*.01) if len(gaps) else 0.,
                        long_pause_fraction=float(np.mean(gaps>=50)) if len(gaps) else 0.))
    save(new,'new_recording_features')
    ans=np.array([i for i,r in enumerate(rows) if r['question_id']!='normal'])
    normal=(ans//7)*7+6
    vals=np.full((len(CFG),14,3),np.nan)
    for i,setting in enumerate(CFG[PARS].to_dict('records')):
        for j,(w,x) in enumerate(zip(wav,power)):
            z=vad(x,setting,w['duration'])
            vals[i,j]=[z.get(k,np.nan) for k in NAMES[:3]]
    ii=np.flatnonzero(np.isclose(CFG[PARS],list(MAIN.values())).all(1))
    assert len(ii)==1
    np.testing.assert_allclose(vals[ii[0]],pd.DataFrame(new)[NAMES[:3]],rtol=0,atol=1e-12)
    with (HERE/'cache/new_vad.npz').open('xb') as f:np.savez_compressed(f,a=vals[:,ans],n=vals[:,normal])


class Batch:
    def __init__(self,n=34):
        old=pd.read_csv(HERE.parent/'20261217_five_feature_search/results/ペロブスカイト_回答別特徴.csv')
        normals=['normal_'+k for k in NAMES]
        z=pd.read_csv(T/'new_recording_features.csv')
        new=z.query("question_id!='normal'")[KEY+NAMES].join(
            z.query("question_id=='normal'").set_index('participant_id')[NAMES].add_prefix('normal_'),on='participant_id')
        df=pd.concat([old,new.assign(cohort='added2')],ignore_index=True).iloc[:n*6]
        self.ids=df.participant_id.unique()
        self.group=df.cohort.to_numpy()[::6]
        self.score=np.r_[c.S,[v[1] for v in PEOPLE.values()]][:n]
        self.y=np.searchsorted([36,56],self.score,side='right')
        self.qa=np.tile(np.arange(6),n)
        self.legacy=np.repeat(np.arange(n)<28,6)
        self.a=df[NAMES].to_numpy()
        self.n=df[normals].to_numpy()
        mask=np.arange(n*6)<192
        np.testing.assert_allclose(self.a[mask,:3],c.AA,rtol=0,atol=1e-12)
        np.testing.assert_allclose(self.n[mask,:3],c.NN,rtol=0,atol=1e-12)
        tx=pd.read_csv(T/'new_text_features.csv')
        newllm=pd.read_csv(T/'new_llm_answers.csv')
        k=pd.MultiIndex.from_frame(new[KEY])
        for fr in (tx,newllm):
            v=fr.set_index(KEY,verify_integrity=True).loc[k]
            assert pd.MultiIndex.from_frame(fr[KEY]).equals(v.index)
        tnew=tx[['sentence_score','vocabulary_score']].to_numpy(float)
        self.text=np.vstack([c.D[['sentence_score','vocabulary_score']],tnew])[:6*n]
        self.votes=np.r_[c.original_labels(),newllm.pred.to_numpy(int)][:6*n].reshape(n,6)
        self.q=np.eye(3)[self.votes].mean(1)
        self.idx=np.arange(n)
        self.folds=[(self.idx[self.idx!=i],np.array([i])) for i in self.idx]
        self.size=n

    def corr(self,tr,a=None,b=None,form='relative',center='legacy'):
        a=self.a if a is None else a; b=self.n if b is None else b
        flag=np.repeat(np.isin(self.idx,tr),6)
        eps=np.maximum(.1*np.median(abs(b[flag]),axis=0),.001)
        if form=='raw': x=a.copy()
        elif form=='delta': x=a-b
        elif form=='log_ratio': x=np.log((a+eps)/(b+eps))
        else: x=(a-b)/(abs(b)+eps*dict(half_eps=.5,double_eps=2,five_eps=5).get(form,1))
        if center!='none':
            old=self.legacy if center=='legacy' else np.ones_like(self.legacy)
            for q in range(6):
                m=old&(self.qa==q)
                x[m]-=np.median(x[m&flag],axis=0)
        if form=='winsor':x=np.clip(x,*np.quantile(x[flag],[.01,.99],axis=0))
        return x,flag

    def fold(self,tr,te,subs,*,a=None,b=None,form='relative',center='legacy'):
        raw,flag=self.corr(tr,a,b,form,center)
        x=c.transform(np.c_[raw,self.text],flag)[0]
        label=np.repeat(self.y[tr],6)
        mats=[]; detail=[]
        for sub in subs:
            v=x[:,sub]
            model=c.lr().fit(v[flag],label)
            assert tuple(model.classes_)==(0,1,2)
            p=model.predict_proba(v.reshape(self.size,6,-1)[te].reshape(len(te)*6,-1)).reshape(len(te),6,3)
            rows=[c.aggregate(pp) for pp in p]
            mats.append([r[0] for r in rows]); detail.append((p,[r[1] for r in rows],model,v.reshape(self.size,6,-1)[te]))
        return np.asarray(mats),detail

    def lopo(self,subs, **kwargs):
        return np.concatenate([self.fold(tr,te,subs,**kwargs)[0] for tr,te in self.folds],axis=1)


BASE={'audio3':(0,1,2),'audio2':(0,1),'text_lr':(5,6),'early5':(5,6,0,1,2)}


def modes(pp,q):
    a,tl,t,e=pp
    return dict(text=q,audio3=a,fusion80=.8*a+.2*q,audio2=tl,fusion80_tl=.8*tl+.2*q,
                fusion50=.5*(a+q),text_lr=t,early5=e)


def pred(p,mode):
    return p.argmax(-1) if mode.startswith('audio') or mode in ('text_lr','early5') else c.pick(p)


def pack(batch,sets,metrics,persons,confusions,scope,ix):
    y=batch.y[ix]
    for mode,p in sets.items():
        pp=pred(p,mode)
        m,v=c.vals(y,pp)
        tag=dict(scope=scope,model=mode)
        if len(y)==2: m['macro_f1']=np.nan
        metrics.append(dict(**tag,**m))
        for j,i in enumerate(ix):
            persons.append(dict(**tag,participant_id=batch.ids[i],cohort=batch.group[i],
                                score=batch.score[i],truth=c.LABEL[y[j]],pred=c.LABEL[pp[j]],**dict(zip(c.PROB,p[j]))))
        confusions.extend(dict(**tag,truth=c.LABEL[i],pred=c.LABEL[j],count=v[i,j]) for i,j in np.ndindex(3,3))


def compare(batch,sets):
    rng=np.random.default_rng(SEED)
    boot=rng.integers(batch.size,size=(10000,batch.size))
    res=[]
    for ref,new in [('text','audio3'),('text','fusion80'),('audio3','fusion80')]:
        res.append(dict(reference=ref,comparison=new,
                        **paired(pred(sets[ref],ref),pred(sets[new],new),batch.y,boot)))
    z=pd.DataFrame(res)
    z['q_bh']=c.bh(z.p)
    save(z,'paired_primary_34')


def explain(batch,sets):
    results=[]; detailed=[]; coeff=[]
    jobs=[('LOPO34',tr,te,sets) for tr,te in batch.folds]
    i2=np.arange(32,34)
    train2=np.arange(32)
    sets2=modes(batch.fold(train2,i2,list(BASE.values()))[0],batch.q[i2])
    jobs.append(('32_to_2',train2,i2,sets2))
    for route,tr,te,ss in jobs:
        p,[(probs,weights,model,x)]=batch.fold(tr,te,[BASE['audio3']])
        center0,flag=batch.corr(tr)
        med=np.median(center0[flag,:3],axis=0)
        for j,i in enumerate(te):
            ii=i if route=='LOPO34' else j
            for cls,k in np.ndindex(3,3):
                coeff.append(dict(scope=route,participant_id=batch.ids[i],class_label=c.LABEL[cls],
                                  feature=STEM[k],coefficient=model.coef_[cls,k]))
            for mode in ('audio3','fusion80'):
                v=ss[mode][ii]
                y=batch.y[i]; rival=max([k for k in range(3) if k!=y],key=lambda k:v[k])
                w=weights[j]
                f,ref=exact_shapley(model,x[j],w,y,rival)
                aud_factor=1. if mode=='audio3' else .8
                f=f*aud_factor
                shift=sum(ref)*aud_factor
                textshift=0. if mode=='audio3' else .2*(batch.q[i,y]-batch.q[i,rival])
                np.testing.assert_allclose(f.sum()+shift+textshift,v[y]-v[rival],atol=1e-12)
                k,l=np.unravel_index(np.argmax(abs(f)),f.shape)
                results.append(dict(scope=route,model=mode,participant_id=batch.ids[i],truth=c.LABEL[y],
                    rival=c.LABEL[rival],pred=c.LABEL[pred(v[None,:],mode)[0]],text_pred=c.LABEL[c.pick(batch.q[i:i+1])[0]],
                    margin=v[y]-v[rival],audio_ref=shift,text_contribution=textshift,dominant_q=k+1,
                    dominant_feature=STEM[l],dominant_contribution=f[k,l],
                    **{f'shap_{name}':f[:,k].sum() for k,name in enumerate(STEM[:3])}))
                for k in range(6):
                    detailed.append(dict(scope=route,model=mode,participant_id=batch.ids[i],question_id=f'q{k+1}',
                        weight=w[k],text_vote=c.LABEL[batch.votes[i,k]],**dict(zip(c.PROB,probs[j,k])),
                        **{f'shap_{name}':f[k,h] for h,name in enumerate(STEM[:3])}))
    save(results,'case_attribution')
    save(detailed,'answer_attribution')
    save(coeff,'coefficients')


def basic():
    o,b=Batch(32),Batch()
    archived=pd.read_csv(HERE.parent/'20261216_fusion_robustness/tables/baseline_predictions.csv').set_index(['mode','participant_id'])
    old=modes(o.lopo(list(BASE.values())),o.q)
    errs={}
    for k,m in [('text','text'),('audio3','audio'),('fusion80','fusion80'),('fusion50','fusion50')]:
        expected=archived.loc[m].loc[o.ids]
        errs[k]=float(np.max(abs(expected[c.PROB].to_numpy()-old[k])))
        assert errs[k]<1e-10 and np.array_equal(expected.pred,pred(old[k],k))
    arch=pd.read_csv(HERE.parent/'20261211_text_vs_audio/tables/fixed32_predictions.csv')
    for k,m in [('text_lr','text2'),('early5','joint5')]:
        expected=arch[arch.model.eq(m)].set_index('participant_id').loc[o.ids]
        errs[k]=float(np.max(abs(expected[c.PROB].to_numpy()-old[k])))
        assert errs[k]<1e-10
    dump(errs,T/'replay.json')
    new=modes(b.lopo(list(BASE.values())),b.q)
    i2=np.arange(32,34)
    hold=modes(b.fold(np.arange(32),i2,list(BASE.values()))[0],b.q[i2])
    m=[];p=[];cc=[]
    pack(o,old,m,p,cc,'LOPO32',o.idx)
    pack(b,hold,m,p,cc,'32_to_2',i2)
    pack(b,new,m,p,cc,'LOPO34',b.idx)
    for scope,idx in [('same32_in_LOPO34',np.arange(32)),('added2_in_LOPO34',i2)]:
        pack(b,{k:v[idx] for k,v in new.items()},m,p,cc,scope,idx)
    for table,key in [(m,'metrics'),(p,'predictions'),(cc,'confusion')]: save(table,key)
    print(pd.DataFrame(m)[['scope','model','correct','n','macro_f1']].round(3).to_string(index=False),flush=True)
    compare(b,new)
    explain(b,new)
    new_diag(b)


def new_diag(b):
    vals=[]; rows=[]
    for tr,te in b.folds:
        x,_=b.corr(tr)
        vals.append(np.r_[b.a.reshape(b.size,6,5)[te[0]].mean(0),x.reshape(b.size,6,5)[te[0]].mean(0)])
        tm,flag=b.corr(tr)
        tx=c.transform(np.c_[b.text,tm[:,:3]],flag)[0]
        for k,sub in [('text_lr',[0,1]),('audio3',[2,3,4]),('early5',list(range(5))),('audio2',[2,3])]:
            p=Ridge(alpha=1).fit(tx[flag][:,sub],np.repeat(b.score[tr],6)).predict(tx.reshape(b.size,6,-1)[te[0]][:,sub])
            rows.append(dict(model=k,id=b.ids[te[0]],actual=b.score[te[0]],estimate=p.mean()))
    cols=[f'{k}_{f}' for k in ('raw','corrected') for f in STEM]
    z=pd.DataFrame(vals,columns=cols).assign(id=b.ids,score=b.score,cohort=b.group,truth=c.LABEL[b.y])
    save(z,'features_by_person')
    rowsc=[]
    for route,g in [('32_of_34',z.iloc[:32]),('LOPO34',z)]:
        for col in cols:
            rowsc.append(dict(scope=route,feature=col,n=len(g),rho=spearmanr(g.score,g[col]).statistic))
    save(rowsc,'score_feature_correlation')
    zz=pd.DataFrame(rows)
    save(zz,'ridge_scores')
    save([dict(model=k,MAE=np.mean(abs(g.actual-g.estimate)),rho=spearmanr(g.actual,g.estimate).statistic)
          for k,g in zz.groupby('model')],'ridge_metrics')


B=None
def inner_one(pair):
    i,j=pair
    tr=B.idx[(B.idx!=i)&(B.idx!=j)]
    return i,j,B.fold(tr,np.array([i,j]),list(SUBS.values()))[0]


def search(workers):
    global B
    B=Batch()
    outer=B.lopo(list(SUBS.values()))
    n=B.size
    inner=np.full((n,n,len(SUBS),3),np.nan)
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for k,(i,j,z) in enumerate(pool.map(inner_one,combinations(B.idx,2),chunksize=4),1):
            inner[i,j]=z[:,1]; inner[j,i]=z[:,0]
            if k%150==0: print('Inner LOPO pairs:',k,flush=True)
    p=[];m=[];cc=[];picked=[]
    ix=list(SUBS).index('TLR')
    sets={}
    for mode,wt in [('audio3',1),('fusion80',.8)]:
        op=wt*outer+(1-wt)*B.q
        for key,pr in zip(SUBS,op):
            pack(B,{mode:pr},m,p,cc,key,B.idx)
        pp=[]
        for tr,te in B.folds:
            i=te[0]
            z=(wt*inner[i,tr]+(1-wt)*B.q[tr,None]).transpose(1,0,2)
            met=[c.vals(B.y[tr],pred(zz,mode))[0] for zz in z]
            ix0=max(range(len(met)),key=lambda j:(met[j]['correct'],met[j]['macro_f1'],-len(list(SUBS)[j]),-j))
            pp.append(op[ix0,i]); picked.append(dict(kind=mode,participant_id=B.ids[i],selected=list(SUBS)[ix0]))
        pack(B,{mode:np.asarray(pp)},m,p,cc,'nested_subset',B.idx)
    for rate in RATES:
        sets[f'rate_{int(round(rate*100)):03}']=rate*outer[ix]+(1-rate)*B.q
    nv=[]
    for tr,te in B.folds:
        i=te[0]
        z=inner[i,tr,ix]
        rates=RATES[:,None,None]*z+(1-RATES[:,None,None])*B.q[None,tr]
        mt=[c.vals(B.y[tr],c.pick(f))[0] for f in rates]
        k=max(range(11),key=lambda j:(mt[j]['correct'],mt[j]['macro_f1'],-abs(j-5),j))
        r=RATES[k]
        nv.append(r*outer[ix,i]+(1-r)*B.q[i])
        picked.append(dict(kind='nested_ratio',participant_id=B.ids[i],selected=r))
    sets['nested_ratio']=np.array(nv)
    pack(B,sets,m,p,cc,'ratio_TLR',B.idx)
    for z,k in [(m,'search_metrics'),(p,'search_predictions'),(cc,'search_confusion'),(picked,'nested_selection')]:save(z,k)


def sens_one(job):
    k,a,b,form,center=job
    p=B.lopo([(0,1,2),(0,1)],a=a,b=b,form=form,center=center)
    m=[];pp=[];cc=[]
    f=dict(audio3=p[0],fusion80=.8*p[0]+.2*B.q,audio2=p[1],fusion80_tl=.8*p[1]+.2*B.q,
           fusion50=.5*(p[0]+B.q))
    pack(B,f,m,pp,cc,k,B.idx)
    return m,pp,cc


def sensitivity(workers):
    global B
    B=Batch()
    old=HERE.parent/'20261216_fusion_robustness/cache/vad_features.npz'
    with np.load(old) as z,np.load(HERE/'cache/new_vad.npz') as nn:
        assert np.array_equal(z['names'],CFG.vad)
        a,b=(np.concatenate([z[k],nn[k]],axis=1) for k in ('a','n'))
    invalid=[]; jobs=[]
    for i,(x,y) in enumerate(zip(a,b)):
        if np.isfinite(x).all() and np.isfinite(y).all():jobs.append((CFG.vad[i],x,y,'relative','legacy'))
        else:invalid.append(dict(setting=CFG.vad[i],valid=False))
    jobs.extend([(f'formula_{k}',None,None,k,'legacy') for k in FORMS])
    for k,x in [('raw_legacy',('raw','legacy')),('raw_none',('raw','none')),
                ('relative_none',('relative','none')),('relative_all',('relative','all'))]:
        jobs.append((k,None,None,*x))
    m=[];p=[];cc=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        for j,(a,b,d) in enumerate(pool.map(sens_one,jobs,chunksize=2),1):
            m+=a;p+=b;cc+=d
            if j%60==0: print('Acoustic sensitivity settings:',j,flush=True)
    for z,k in [(m,'sensitivity_metrics'),(p,'sensitivity_predictions'),(cc,'sensitivity_confusion')]:save(z,k)
    dump(dict(valid_grid=len(jobs)-len(FORMS)-4,invalid_grid=invalid),T/'vad_validity.json')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',choices=['audio','basic','search','sensitivity'])
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    {'audio':acoustics,'basic':basic,'search':lambda:search(a.workers),
     'sensitivity':lambda:sensitivity(a.workers)}[a.step]()
