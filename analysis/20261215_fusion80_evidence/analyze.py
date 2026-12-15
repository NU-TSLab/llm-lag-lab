"""Inspect the fixed late-fusion predictions; no threshold/weight search."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=Path(os.getenv('FUSION80_OUT',str(HERE))).resolve()
assert OUT==HERE or HERE in OUT.parents
T=OUT/'tables'
sys.path.insert(0,str(HERE.parent/'20261212_evidence2'))
from common import IDS,Y,S,COHORT,PROB,trainmask,xmat,transform,lr,aggregate,metric,paired,bh
from run_models import exact_shapley

NAMES={0:'低',1:'中',2:'高'}
SPECS={'old28_LOPO':np.arange(28),'full32_LOPO':np.arange(32),'old20_to_added8':np.flatnonzero(np.asarray(COHORT)=='new8')}
PROXY=HERE.parent/'20261215_fusion_main_level_2/tables'
REPLAY=HERE.parent/'20261214_person_level/tables'

def pick(p):
    m=p.max(-1,keepdims=True)
    return np.where((np.abs(p-m)<=1e-13).sum(-1)>1,1,p.argmax(-1))

def winrival(p,y):
    v=p.copy();v[y]=-float('inf')
    return int(v.argmax())

def save(frame,name):
    pd.DataFrame(frame).to_csv(T/name,index=False,mode='x',encoding='utf-8-sig')

def lookup(frame,p):
    return frame.loc[p,PROB].to_numpy(float)

def checks(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))

def run():
    f=pd.read_csv(PROXY/'llm_answers.csv').set_index(['participant_id','question_id'],verify_integrity=True)
    assert len(f)==192 and f.parsed.all()
    fg=pd.read_csv(PROXY/'original_predictions.csv').query('text_variant=="model_original"')
    ar=pd.read_csv(REPLAY/'replay_answers.csv').query('model=="audio3"')
    bg=pd.read_csv(HERE.parent/'20261211_text_vs_audio/tables/old20_train_new8_predictions.csv').set_index(['model','participant_id'],verify_integrity=True)
    g=pd.read_csv(REPLAY/'replay_people.csv').set_index(['cohort_size','condition','model','participant_id'],verify_integrity=True)
    scores=[];preds=[];cms=[];pairs=[];effects=[];ad=[];audits=[];pt=[]
    for j,(scope,ix) in enumerate(SPECS.items()):
        n=len(ix); lo=scope.endswith('LOPO')
        au=np.empty((n,3));te=np.empty_like(au);ea=np.empty_like(au)
        scout=[]; cohorts=np.asarray(COHORT)[ix]
        for row,i in enumerate(ix):
            pid=IDS[i]; y=int(Y[i]); q=[f'q{k}' for k in range(1,7)]
            tr=ix[ix!=i] if lo else np.flatnonzero(np.asarray(COHORT)=='old20')
            assert i not in tr
            if not lo:assert len(tr)==20
            mask=trainmask(tr); xi=xmat(tr)
            z=transform(xi[:,2:],mask)[0]; am=lr().fit(z[mask],np.repeat(Y,6)[mask])
            x=z[6*i:6*i+6]
            p=am.predict_proba(x); a,w=aggregate(p)
            t=np.eye(3)[f.loc[[(pid,k) for k in q],'pred'].to_numpy(int)]; tt=t.mean(0)
            if lo:
                rr=ar[(ar.cohort_size==n)&(ar.participant_id==pid)].set_index('question_id').loc[q]
                obs=[checks(p,rr[PROB]),checks(w,rr.weight),checks(a,lookup(g,(n,'current','audio3',pid)))]
                ee=lookup(g,(n,'current','joint5',pid))
            else:
                obs=[checks(a,lookup(bg,('audio3',pid)))]
                z5=transform(xi,mask)[0]
                mod=lr().fit(z5[mask],np.repeat(Y,6)[mask])
                ee=aggregate(mod.predict_proba(z5[6*i:6*i+6]))[0]
                obs.append(checks(ee,lookup(bg,('joint5',pid))))
            s=.2*tt+.8*a
            if lo:
                uu=fg[(fg.n_people==n)&(fg.participant_id==pid)].set_index('model',verify_integrity=True)
                for k, vv in [('late_080',s),('late_050',.5*(tt+a)),('reference_text',tt)]:
                    obs.append(checks(vv,lookup(uu,k)))
                    assert int(pick(vv))==int(uu.loc[k,'pred'])
                assert max(obs)<1e-10
            au[row]=a;te[row]=tt;ea[row]=ee;scout.append(max(obs))
            for rname,base in [('audio',a),('text',tt)]:
                before,after=int(pick(base)),int(pick(s))
                if after==before and rname=='text':continue
                r=(before if (after==y and before!=y) else (after if after!=y else winrival(s,y)))
                tm=tt[y]-tt[r]; aa=a[y]-a[r]; fm=s[y]-s[r]
                phi,b=exact_shapley(am,x,w,y,r)
                tv=.2*(t[:,y]-t[:,r])/6
                av=.8*w*(p[:,y]-p[:,r])
                np.testing.assert_allclose(tv+av,tv+.8*(b+phi.sum(1)),atol=1e-12,rtol=0)
                np.testing.assert_allclose(fm,np.sum(tv+av),atol=1e-12,rtol=0)
                score_shift=fm-(aa if rname=='audio' else tm)
                outcome=('improved' if before!=y and after==y else 'worsened' if before==y and after!=y
                          else 'still_correct' if after==y else 'still_wrong')
                common=dict(scope=scope,reference=rname,participant_id=pid,truth=NAMES[y],reference_pred=NAMES[before],
                            fusion_pred=NAMES[after],rival=NAMES[r],outcome=outcome)
                top=np.argmax(np.abs(phi.sum(0)))
                effects.append(dict(**common,changed=before!=after,text_margin=tm,audio_margin=aa,fusion_margin=fm,shift=score_shift,
                                  audio_baseline=.8*b.sum(),onset=.8*phi[:,0].sum(),run_mean=.8*phi[:,1].sum(),
                                  ratio=.8*phi[:,2].sum(),text_part=tv.sum(),
                                  largest_audio_term=['onset','run_mean','ratio'][top],
                                  largest_net_question=q[np.argmax(abs(tv+av))]))
                for k,qu in enumerate(q):
                    ad.append(dict(**common,question=qu,audio_answer_weight=w[k],text_vote=NAMES[int(t[k].argmax())],
                            text_part=tv[k],audio_part=av[k],audio_baseline=.8*b[k],onset=.8*phi[k,0],run_mean=.8*phi[k,1],ratio=.8*phi[k,2]))
        yy=Y[ix]; ff=.2*te+.8*au
        ok=max(scout)<1e-10
        audits.append(dict(scope=scope,n=n,max_abs_difference=max(scout),passed=bool(ok)))
        if not ok:print('Transfer benchmark mismatch',max(scout),flush=True)
        mods={'text':te,'audio':au,'early':ea,'late50':.5*(te+au),'late80':ff}
        for k,pp in mods.items():
            pr=pick(pp); vs,cm=metric(yy,pr)
            scores.append(dict(scope=scope,method=k,**vs))
            for a in range(3):
                for b in range(3):cms.append(dict(scope=scope,method=k,actual=NAMES[a],prediction=NAMES[b],count=cm[a,b]))
            for pos,i in enumerate(ix):
                preds.append(dict(scope=scope,method=k,participant_id=IDS[i],cohort=COHORT[i],paper_score=S[i],
                               actual=NAMES[int(Y[i])],prediction=NAMES[int(pr[pos])],**dict(zip(PROB,pp[pos]))))
        rng=np.random.default_rng(20261215+j)
        boot=rng.integers(n,size=(10000,n))
        for k in ['text','audio','early','late50']:
            pr=paired(pick(mods[k]),pick(ff),yy,boot)
            pairs.append(dict(scope=scope,reference=k,**pr))
        remixed=np.broadcast_to(te,(10000,n,3)).copy()
        for ch in sorted(set(cohorts)):
            pos=np.flatnonzero(cohorts==ch)
            rr=rng.random((10000,len(pos))).argsort(axis=1)
            remixed[:,pos,:]=te[pos[rr]]
        perm_n=(pick(.8*au+.2*remixed)==yy).sum(1)
        observed=int((pick(ff)==yy).sum())
        pt.append(dict(scope=scope,observed=observed,mean_under_shuffle=perm_n.mean(),
                   percentile_2_5=np.quantile(perm_n,.025),percentile_97_5=np.quantile(perm_n,.975),
                   perm_p=(1+np.count_nonzero(perm_n>=observed))/10001))
        print(scope,'completed; max replay diff',max(scout),flush=True)
    pairs=pd.DataFrame(pairs);pairs['bh_q']=pairs.groupby('scope').p.transform(bh)
    for item,name in [(scores,'metrics.csv'),(preds,'predictions.csv'),(cms,'confusion.csv'),(pairs,'paired.csv'),
                      (effects,'person_attribution.csv'),(ad,'answer_attribution.csv'),(pt,'shuffle_text_votes.csv')]:save(item,name)
    with (T/'replay.json').open('x',encoding='utf-8') as f:json.dump(audits,f,indent=2)

if __name__=='__main__':run()
