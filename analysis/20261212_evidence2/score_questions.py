"""Continuous-score and question analyses with the frozen LOPO inputs."""
import argparse, time
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from common import *

def scores():
    old_p=read('fixed32_predictions.csv')
    old_a=read('fixed32_answer_predictions.csv')
    rows=[]; answers=[]
    for i,tr in enumerate(LOPO_TR):
        med=np.array([np.median(S[tr][Y[tr]==k]) for k in range(3)])
        x=xmat(tr); tt=trainmask(tr)
        for m,cols in COL.items():
            a=old_p[(old_p.model==m)&(old_p.participant_id==IDS[i])].iloc[0]
            u=old_a[(old_a.model==m)&(old_a.participant_id==IDS[i])].sort_values('question_id')
            assert len(u)==6 and np.isclose(u.weight.sum(),1)
            z,_,_=transform(x[:,cols],tt)
            reg=Ridge(alpha=10.,fit_intercept=True).fit(z[tt],np.repeat(S,6)[tt])
            pred=reg.predict(z[~tt & trainmask([i])])
            w=u.weight.to_numpy()
            common=dict(participant_id=IDS[i],truth=LABEL[Y[i]],score=S[i],cohort=COHORT[i],model=m,
                        median_low=med[0],median_mid=med[1],median_high=med[2])
            for rule,y in [('expected',a[PROB].to_numpy(float)@med),('ridge_weighted',w@pred),('ridge_equal',pred.mean())]:
                rows.append(dict(**common,rule=rule,score_pred=y,abs_error=abs(S[i]-y),
                                 score_band=LABEL[np.searchsorted([36,56],y,side='right')]))
            for j in range(6):
                answers.append(dict(**common,question_id=f'q{j+1}',lr_weight=w[j],ridge_answer_score=pred[j]))
    z=pd.DataFrame(rows);save('continuous_score_predictions.csv',z);save('ridge_answer_predictions.csv',answers)
    r=np.random.default_rng(SEED+31)
    boot=r.integers(N,size=(10000,N));sw=r.integers(2,size=(10000,N)).astype(bool)
    metrics=[];changes=[]
    for rule,t in z.groupby('rule',sort=False):
        lookup={}
        for m,g in t.groupby('model',sort=False):
            g=g.sort_values('participant_id'); p=g.score_pred.to_numpy()
            assert g.score.tolist()==S.tolist()
            rr=float(rho(p,S));mae=np.abs(p-S).mean()
            br=rho(p[boot],S[boot]); bm=np.abs(p[boot]-S[boot]).mean(1)
            metrics.append(dict(rule=rule,model=m,rho=rr,rho_low=pc_interval(br)[0],rho_high=pc_interval(br)[1],
                                mae=mae,mae_low=pc_interval(bm)[0],mae_high=pc_interval(bm)[1],
                                score_bias=(p-S).mean(),mid_below36=int(sum((Y==1)&(p<36))),
                                mid_36_to56=int(sum((Y==1)&(p>=36)&(p<56))),mid_atleast56=int(sum((Y==1)&(p>=56)))))
            lookup[m]=(p,rr,mae,br,bm)
        for ref,m in combinations(COL,2):
            a,r0,m0,r0b,m0b=lookup[ref]; b,r1,m1,r1b,m1b=lookup[m]
            d0=np.where(sw,b,a); d1=np.where(sw,a,b)
            for what,diff,delta,null in [('rho',r1-r0,r1b-r0b,rho(d1,S)-rho(d0,S)),
                                         ('mae',m1-m0,m1b-m0b,np.abs(d1-S).mean(1)-np.abs(d0-S).mean(1))]:
                lo,hi=pc_interval(delta)
                changes.append(dict(rule=rule,reference=ref,compare=m,metric=what,delta=diff,ci_low=lo,ci_high=hi,p=rand_p(null,diff)))
    save('continuous_score_metrics.csv',metrics)
    zz=pd.DataFrame(changes);zz['q']=zz.groupby('rule').p.transform(bh);save('continuous_score_paired.csv',zz)

def questions():
    z=read('fixed32_answer_predictions.csv')
    people=read('fixed32_predictions.csv')
    rows=[]; test=[];
    for q in range(6):
        f=z[z.question_id==f'q{q+1}'].copy()
        f['family']='single'
        f['question_id']=f'q{q+1}'
        f['method']=f.model
        f['model']=f.model+f'_single_q{q+1}'
        rows.extend(f.to_dict('records'))
        keep=[k for k in range(6) if k!=q]
        for i,tr in enumerate(LOPO_TR):
            x=xmat(tr,qs=keep)
            for m,cols in COL.items():
                p,*_=eval_fold(x,tr,i,cols,qs=keep)
                rows.append(rec(m+f'_omit_q{q+1}',i,p,family='omit',question_id=f'q{q+1}',method=m))
        for m in COL:
            for v in ['single','omit']:
                test.append((f'{v}_{m}',m,f'{m}_{v}_q{q+1}'))
    t=pd.DataFrame(rows)
    save('question_predictions.csv',t)
    rr=[]
    for subset,g in [('all32',t),('prior28_subset',t[t.cohort!='added4']),('added4_subset',t[t.cohort=='added4'])]:
        for k,a in g.groupby(['family','question_id','method'],sort=False):
            rr.append(dict(subset=subset,analysis=k[0],question_id=k[1],method=k[2],**result(a.model.iloc[0],a)))
    save('question_metrics.csv',rr)
    save('question_paired.csv',paired_many(pd.concat([people,t],ignore_index=True),test,SEED+41))
    u=pd.read_csv(CODE.parent/'20261211_text_vs_audio/tables/audio_text_discordant_cases.csv').query('comparison_outcome=="audio_only_correct"')
    d=pd.read_csv(CODE.parent/'20261211_text_vs_audio/tables/shapley_discordant_answers.csv').query('comparison=="text_vs_audio"')
    d=d[d.participant_id.isin(u.participant_id)]
    s=d.groupby(['participant_id','question_id']).agg(net_shapley=('shapley','sum'),weight=('weight','first')).reset_index()
    assert s.participant_id.nunique()==10 and len(d)==10*6*3 and len(s)==60
    ids=s.sort_values(['participant_id','net_shapley','question_id'],ascending=[True,False,True]).drop_duplicates('participant_id')
    s=s.merge(ids[['participant_id','question_id']].assign(top=True),on=['participant_id','question_id'],how='left')
    s['top']=s.top.eq(True)
    save('question_audio_rescue_shapley.csv',s)
    v=s.groupby('question_id').agg(n_selected=('top','sum'),mean_net_shapley=('net_shapley','mean')).reset_index()
    save('question_audio_rescue_top_counts.csv',v)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stages',nargs='+',choices=['scores','questions']);args=p.parse_args();require()
    for s in args.stages:
        t0=time.monotonic();globals()[s]();print(s,'seconds',round(time.monotonic()-t0,3),flush=True)
