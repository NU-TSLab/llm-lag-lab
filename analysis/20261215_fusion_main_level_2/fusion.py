"""Compare a fixed early fusion with original-artifact late fusion."""
from itertools import combinations
from pathlib import Path
import argparse
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'20261212_evidence2'))
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from common import IDS,Y,PROB,calc_audio,eval_fold,metric,paired,bh

T=HERE/'tables';SEED=20261215
COL=np.array([0,1,2])
OLD=HERE.parent/'20261214_main_level_2/tables'

def readst(st):
    return pd.read_csv(HERE.parent/'20261214_person_level/tables'/st)

def save(frame,name):
    pd.DataFrame(frame).to_csv(T/name,mode='x',index=False,encoding='utf-8-sig')

def pick(p):
    m=p.max(-1,keepdims=True); assert np.isfinite(m).all()
    tie=(np.abs(p-m)<=1e-13).sum(-1)>1
    return np.where(tie,1,p.argmax(-1))

def read_inputs(n,dev):
    a=readst('replay_people.csv').query('cohort_size==@n').set_index(['model','participant_id'])
    base={k:a.loc[(k,list(IDS[:n])),PROB].to_numpy(float) for k in ('text2','audio3','joint5')}
    rule=pd.read_csv(OLD/'predictions.csv').query('cohort_size==@n').set_index(['model','participant_id'])
    z={}
    if dev:
        for k in ('threshold','60_40'):
            v=rule.loc[('original_features_'+k,list(IDS[:n])),['votes_low','votes_mid','votes_high']].to_numpy(int)
            assert (v.sum(1)==6).all()
            z[k]=v/6
    else:
        f=pd.read_csv(T/'llm_answers.csv').set_index(['participant_id','question_id'],verify_integrity=True)
        idx=pd.MultiIndex.from_product([IDS[:n],[f'q{q}' for q in range(1,7)]])
        v=f.loc[idx,'pred'].to_numpy(int).reshape(-1,6)
        z['model_original']=np.eye(3)[v].mean(1)
    return z,base

def audio_inner(n):
    held=np.arange(n)
    inner=np.full((n,n,3),np.nan)
    for i,j in combinations(held,2):
        tr=held[(held!=i)&(held!=j)]
        x=calc_audio(tr)
        # Each inner model only sees n-2 training participants; the two targets use the same model.
        for outer,test in ((i,j),(j,i)):
            inner[outer,test]=eval_fold(x,tr,test,COL)[0]
    return inner

def result(n,variant,model,v,y,rows,cmhist,people,rate=None):
    p=pick(v); m,cm=metric(y,p)
    rows.append(dict(n_people=n,text_variant=variant,model=model,**m))
    for j in range(3):
        for l in range(3):cmhist.append(dict(n_people=n,text_variant=variant,model=model,truth=j,pred=l,count=cm[j,l]))
    for i,pid in enumerate(IDS[:n]):
        people.append(dict(n_people=n,text_variant=variant,model=model,participant_id=pid,truth=y[i],pred=p[i],
                           audio_share=rate[i] if rate is not None else np.nan,**dict(zip(PROB,v[i]))))
    return p

def run(proxies):
    allm=[]; conf=[]; people=[]; out=[]; pairedrows=[]; applied=[]; cases=[]
    for n in (28,32):
        y=Y[:n];rg=np.random.default_rng(SEED+n); bs=rg.integers(n,size=(10000,n))
        vv,base=read_inputs(n,proxies)
        inn=audio_inner(n)
        for variant,txt in vv.items():
            mods={}
            for tag,v in list(base.items())+[('reference_text',txt),('existing_LR50',.5*(base['text2']+base['audio3']))]:
                mods[tag]=result(n,variant,tag,v,y,allm,conf,people)
            w_all=[]
            for i in range(n):
                tr=np.arange(n)!=i
                trial=[]
                for k in range(11):
                    w=k/10
                    u=pick((1-w)*txt[tr]+w*inn[i,tr])
                    num=int(sum(u==y[tr]));f=f1_score(y[tr],u,labels=[0,1,2],average='macro',zero_division=0.)
                    trial.append((num,f,-abs(k-5),k))
                    out.append(dict(n_people=n,text_variant=variant,participant_id=IDS[i],audio_share=w,inner_correct=num,inner_macro_f1=f))
                w_all.append(max(trial)[-1]/10)
            for k in range(11):
                w=k/10
                tag=f'late_{k*10:03}'
                mods[tag]=result(n,variant,tag,(1-w)*txt+w*base['audio3'],y,allm,conf,people,np.full(n,w))
            w=np.array(w_all)
            mods['late_learned']=result(n,variant,'late_learned',(1-w[:,None])*txt+w[:,None]*base['audio3'],y,allm,conf,people,w)
            for i in range(n):
                applied.append(dict(n_people=n,text_variant=variant,participant_id=IDS[i],audio_share=w[i]))
            for old in ('joint5','audio3','reference_text'):
                for new in ('late_050','late_learned'):
                    pairedrows.append(dict(n_people=n,text_variant=variant,reference=old,comparison=new,
                                       **paired(mods[old],mods[new],y,bs)))
                    for i in np.flatnonzero((mods[old]==y)!=(mods[new]==y)):
                        cases.append(dict(n_people=n,text_variant=variant,reference=old,comparison=new,pid=IDS[i],
                                          truth=y[i],reference_pred=mods[old][i],compared_pred=mods[new][i],improved=mods[new][i]==y[i]))
        print(n,'participants complete',flush=True)
    pref='proxy_' if proxies else 'original_'
    p=pd.DataFrame(pairedrows);p['q']=p.groupby('n_people').p.transform(bh)
    for x,k in [(allm,'metrics.csv'),(conf,'confusion.csv'),(people,'predictions.csv'),(out,'inner_grid.csv'),
                (p,'paired.csv'),(applied,'selected_weights.csv'),(cases,'changed_cases.csv')]:save(x,pref+k)

if __name__=='__main__':
    t=argparse.ArgumentParser();t.add_argument('--proxies',action='store_true');a=t.parse_args()
    run(a.proxies)
