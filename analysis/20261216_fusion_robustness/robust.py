"""Fixed-Q acoustic sensitivity for all archived VAD and correction conditions."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
import hashlib
import time

import numpy as np
import pandas as pd
from core import (HERE, OUT, OLD, T, N, IDS, Y, AA, NN, PROB, LOPO_TR, TR_MASK, trainmask,
                  calc_audio, correction, calculate, pack, original_labels, votes, pick, csv, js, require)

FORMS=['relative','delta','log_ratio','half_eps','double_eps','five_eps','winsor']
VAD_CONFIG=HERE.parent/'20261211_evidence/tables/vad243_a_vs_audio3.csv'
FORM_ARCH=HERE.parent/'20261212_evidence2/tables/formula_predictions.csv'
WIN=[.425,25.,1.,.2,.08]
PARAMS=['alpha','cap_db','shift_db','gap_seconds','min_speech_seconds']
PS=np.arange(N)
BOTH=[(i,j,PS[(PS!=i)&(PS!=j)],trainmask(PS[(PS!=i)&(PS!=j)])) for i,j in combinations(PS,2)]
RATES=np.arange(11)/10

def one_vad(c):
    import run_audio as ext
    v,qc=ext.R.features(c)
    if v is None:return c,None,None,int(qc['invalid_recording'])
    ix=np.vstack([ext.OLD_INDEX,ext.NEW_INDEX])
    return c,v[ix[:,0]],v[ix[:,1]],-1

def extract(workers):
    require()
    from run_audio import vad_input
    win,_=vad_input()
    assert list(win.values())==WIN
    cfg=pd.read_csv(VAD_CONFIG)
    assert len(cfg)==243 and cfg.setting.is_unique
    a=np.full((243,192,3),np.nan); norm=a.copy(); valid=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as ex:
        for i,(c,x,n,k) in enumerate(ex.map(one_vad,cfg.to_dict('records'),chunksize=3)):
            ok=(k<0)
            assert c['setting']==cfg.setting.iloc[i] and ok==bool(c['valid'])
            valid.append(dict(vad=c['setting'],valid=ok,invalid_recording=k,**{p:c[p] for p in PARAMS}))
            if ok:a[i]=x;norm[i]=n
            if (i+1)%45==0:print('VAD extraction',i+1,'/243',flush=True)
    k=cfg.index[np.isclose(cfg[PARAMS].to_numpy(),WIN).all(1)]
    assert len(k)==1
    np.testing.assert_allclose(a[k[0]],AA,atol=1e-12,rtol=0)
    np.testing.assert_allclose(norm[k[0]],NN,atol=1e-12,rtol=0)
    with (OUT/'cache/vad_features.npz').open('xb') as f:np.savez_compressed(f,a=a,n=norm,names=cfg.setting.to_numpy(str))
    csv('vad_condition_validity.csv',valid)

def outer_and_inner(a=None,n=None,form=None):
    def raw(tr):
        return calc_audio(tr,form=form) if form is not None else correction(tr,a,n)
    ap=np.empty((N,3));inner=np.full((N,N,3),np.nan)
    for i,tr in enumerate(LOPO_TR):
        ap[i]=calculate(raw(tr),TR_MASK[i],[i])[0]
    for i,j,tr,flag in BOTH:
        z=calculate(raw(tr),flag,[j,i])
        inner[i,j]=z[0]
        inner[j,i]=z[1]
    return ap,inner

def remote(job):
    name,a,n,form=job; t=time.monotonic()
    return name,*outer_and_inner(a,n,form),time.monotonic()-t

def select(inner,q):
    selected=[]; table=[]
    for i,tr in enumerate(LOPO_TR):
        t=q[tr]; a=inner[i,tr]; y=Y[tr]
        plot=pick(RATES[:,None,None]*a[None,:,:]+(1-RATES[:,None,None])*t[None,:,:])
        pts=[]
        for k,v in enumerate(plot):
            cm=np.bincount(3*y+v,minlength=9).reshape(3,3)
            correct=int(np.trace(cm))
            f1=float((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean())
            pts.append((correct,f1,-abs(k-5),k))
            table.append((IDS[i],RATES[k],correct,f1))
        selected.append(RATES[max(pts)[-1]])
    return np.array(selected),table

def gather(family,workers):
    require()
    q=votes(original_labels())
    config=pd.read_csv(VAD_CONFIG).set_index('setting')
    fc=pd.read_csv(FORM_ARCH).query('method=="audio3"').set_index(['formula','participant_id'],verify_integrity=True)
    archived=pd.read_csv(OLD/'original_predictions.csv').query('n_people==32 and text_variant=="model_original"')
    ref=archived[archived.model.eq('late_learned')].set_index('participant_id',verify_integrity=True).loc[IDS]
    refg=pd.read_csv(OLD/'original_inner_grid.csv').query('n_people==32 and text_variant=="model_original"')
    if family=='vad':
        with np.load(OUT/'cache/vad_features.npz') as zz: a,n,keys=[zz[k] for k in ('a','n','names')]
        grid=[(str(k),av,nv,None) for k,av,nv in zip(keys,a,n) if np.isfinite(av).all()]
        expected=int(config.valid.sum())
    else:
        grid=[(form,None,None,form) for form in FORMS];expected=7
    assert len(grid)==expected
    # Identical E-VAD arrays are possible for different settings; reuse only byte-identical pairs.
    if family=='vad':
        master={}; jobgroup={}
        for k,a,n,r in grid:
            h=hashlib.sha256(a.tobytes()+n.tobytes()).hexdigest()
            if h not in master:master[h]=(k,a,n,r)
            jobgroup.setdefault(master[h][0],[]).append(k)
        jobs=list(master.values())
    else:
        jobs=grid;jobgroup={k:[k] for k,*_ in jobs}
    print(family,'valid',expected,'distinct fit groups',len(jobs),flush=True)
    m=[];pr=[];cm=[];innergrid=[];validation=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as ex:
        for j,(original,p,inn,sec) in enumerate(ex.map(remote,jobs,chunksize=1),1):
            w,tab=select(inn,q)
            late=.8*p+.2*q
            fixed={'audio':(p,np.ones(N)),'fusion80':(late,np.full(N,.8)),
                   'fusion50':(.5*(p+q),np.full(N,.5)),'nested':(w[:,None]*p+(1-w[:,None])*q,w)}
            correct=p.argmax(1)==Y; audn=int(correct.sum()); mid=int((correct&(Y==1)).sum())
            for k in jobgroup[original]:
                isbase=(k=='relative') if family=='formula' else bool(np.isclose(config.loc[k,PARAMS].to_numpy(float),WIN).all())
                if family=='formula':
                    z=fc.loc[(k,list(IDS)),PROB].to_numpy(float)
                    np.testing.assert_allclose(p,z,atol=1e-10,rtol=0)
                    validation.append(dict(condition=k,check='archived_audio_probabilities',error=float(np.max(abs(p-z)))))
                else:
                    assert audn==int(config.loc[k,'ref_correct']) and mid==int(config.loc[k,'ref_mid_correct']),(k,audn,mid)
                    validation.append(dict(condition=k,check='archived_audio_correct_and_mid',error=0.))
                if isbase:
                    np.testing.assert_allclose(w,ref.audio_share,atol=1e-12,rtol=0)
                    np.testing.assert_allclose(fixed['nested'][0],ref[PROB].to_numpy(),atol=1e-10,rtol=0)
                    tg=pd.DataFrame(tab,columns=['participant_id','audio_share','inner_correct','inner_macro_f1'])
                    assert tg.participant_id.equals(refg.participant_id.reset_index(drop=True))
                    np.testing.assert_allclose(tg.iloc[:,1:],refg.iloc[:,3:].to_numpy(),atol=1e-12,rtol=0)
                tags=dict(family=family,condition=k,main=isbase)
                for name,(v,rate) in fixed.items():
                    entry,pred,mat=pack(tags,v,name,alpha=rate);m.append(entry);pr.extend(pred);cm.extend(mat)
                innergrid.extend(dict(**tags,participant_id=i,audio_share=alpha,inner_correct=nr,inner_macro_f1=f)
                                 for i,alpha,nr,f in tab)
            if j%15==0 or j==len(jobs):print(family,'fits complete',j,'/',len(jobs),'last sec',round(sec,2),flush=True)
    assert len(m)==expected*4 and sum(x['main'] for x in m)==4
    m=pd.DataFrame(m);base=m[m['mode'].eq('audio')].set_index('condition')
    for key in ('correct','macro_f1'):m['delta_'+key]=m[key]-m.condition.map(base[key])
    sums=[]
    for mode in ('fusion80','fusion50','nested'):
        h=m[m['mode'].eq(mode)]
        for key in ('correct','macro_f1'):
            u=h['delta_'+key];eps=1e-12 if key=='macro_f1' else 0
            qq=np.quantile(u,[0,.25,.5,.75,1])
            sums.append(dict(family=family,mode=mode,measure=key,n=len(u),
                        **dict(zip(('minimum','q1','median','q3','maximum'),qq)),
                        above=int((u>eps).sum()),ties=int((abs(u)<=eps).sum()),below=int((u<-eps).sum()),
                        at_least_fraction=float((u>=-eps).mean())))
    for x,name in [(m,'metrics'),(pr,'predictions'),(cm,'confusion'),(innergrid,'inner_grid'),(sums,'deltas'),(validation,'validation')]:
        csv(f'{family}_{name}.csv',x)
    js(f'{family}_audit.json',dict(conditions=expected,distinct_fit_groups=len(jobs),inner_and_outer_fits=(32+496)*len(jobs)))

if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('phase',choices=['extract','vad','formula'])
    ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    extract(a.workers) if a.phase=='extract' else gather(a.phase,a.workers)
