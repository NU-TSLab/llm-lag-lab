"""Fixed mapping; nested participant clusters, no refitting of classifiers."""
from pathlib import Path
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

CODE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('ITEM_LINK_OUT',str(CODE))).resolve()
assert OUT==CODE or CODE in OUT.parents
HERE=OUT/'tables'
ROOT=CODE.parents[1]
sys.path.insert(0,str(CODE.parent/'20261212_evidence2'))
from common import D,S,SRC,IDS,Y,PS,AA,NN,FEATURES,LABEL,PROB,calc_audio,bh,pear,pc_interval,rand_p

SEED=20261212
B=10000
FAMILIES={'raw':['raw_'+k for k in FEATURES[2:]],'corrected':list(FEATURES[2:]),'text':list(FEATURES[:2])}
MODES={'text':'テキスト2','audio':'音声3','early':'統合5'}
MAP=CODE/'mapping_draft.csv'
HASH='64e1c4d0b3ddd54002cf16749abd860c1eadac86a53a6c15d696cc3bc604dae9'

def save(name,frame):
    pd.DataFrame(frame).to_csv(HERE/name,index=False,encoding='utf-8-sig',mode='x')

def read(name):
    return pd.read_csv(HERE/name)

def dump(name,v):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False)

def identifiers(z):
    return pd.MultiIndex.from_frame(z[['participant_id','question_id']])

def inputs(size):
    official=pd.read_csv(SRC/'results/paper_item_matrix_anonymous.csv').set_index('participant_id',verify_integrity=True)
    assert list(official.index)==list(IDS)
    official=official.loc[IDS[:size],[f'Q{i}' for i in range(1,26)]]
    assert np.isin(official.to_numpy(),[0,1]).all() and np.array_equal(official.sum(1).to_numpy()*4,S[:size])
    fs=D.iloc[:size*6][['participant_id','question_id','cohort',*FEATURES[:2]]].copy()
    fs['truth']=np.repeat(LABEL[Y[:size]],6);fs['paper_total']=np.repeat(S[:size],6)
    raw=AA[:size*6]
    for j,k in enumerate(FEATURES[2:]):fs['raw_'+k]=raw[:,j]
    rows=[]
    for i in range(size):
        tr=np.arange(size); tr=tr[tr!=i]
        x=calc_audio(tr)
        rows.append(x[i*6:i*6+6])
    fs[list(FEATURES[2:])]=np.vstack(rows)
    assert np.isfinite(fs[sum(FAMILIES.values(),[])].to_numpy()).all()
    tag='legacy28' if size==28 else 'fixed32'
    pp=pd.read_csv(SRC/'results/participant_probabilities.csv').query('scope==@tag and mode in @MODES').sort_values(['mode','participant_id'])
    ap=pd.read_csv(SRC/'results/answer_probabilities.csv').query('scope==@tag and mode in @MODES').sort_values(['mode','participant_id','question_id'])
    assert len(pp)==size*3 and len(ap)==size*6*3
    prob_diffs=[];per=[]
    for mode in MODES:
        pr=pp[pp['mode']==mode].reset_index(drop=True);ans=ap[ap['mode']==mode].reset_index(drop=True)
        assert list(pr.participant_id)==list(IDS[:size]) and list(pr.truth)==list(LABEL[Y[:size]])
        assert np.array_equal(pr.score.to_numpy(),S[:size])
        assert identifiers(ans).equals(identifiers(fs)) and list(ans.truth)==list(fs.truth)
        a=ans[PROB].to_numpy().reshape(size,6,3);w=ans.weight.to_numpy().reshape(size,6)
        np.testing.assert_allclose(a.sum(2),1,atol=1e-10,rtol=0)
        np.testing.assert_allclose(w.sum(1),1,atol=1e-10,rtol=0)
        ar=np.sum(w[:,:,None]*a,axis=1)
        prob_diffs.append(float(np.max(abs(ar-pr[PROB].to_numpy()))))
        assert np.array_equal(LABEL[ar.argmax(1)],pr.prediction)
        np.testing.assert_allclose(ar,pr[PROB].to_numpy(),atol=1e-10,rtol=0)
        if size==32:
            pre=pd.read_csv(CODE.parent/'20261211_evidence/tables/oof_corrected_features.csv')
            assert identifiers(pre).equals(identifiers(fs))
            np.testing.assert_allclose(fs[list(FEATURES[2:])],pre[list(FEATURES[2:])],atol=1e-10,rtol=0)
    ap['answer_predicted']=LABEL[ap[PROB].to_numpy().argmax(1)];ap['margin']=ap.p_high-ap.p_low
    return official,fs,pp,ap,max(prob_diffs)

def rates(items,fs,mapping,levels):
    paths={}
    for q,p in mapping[mapping.confidence.isin(levels)].groupby('oral_question'):
        paths[q]=p.paper_item.tolist()
    t=fs.copy()
    t['theme_rate']=np.nan;t['n_items']=0;t['n_correct']=np.nan;t['paper_items']=''
    for q,ps in paths.items():
        pick=t.question_id==q
        y=items.loc[t.loc[pick,'participant_id'],ps].to_numpy(int)
        t.loc[pick,'n_items']=len(ps);t.loc[pick,'n_correct']=y.sum(1)
        t.loc[pick,'theme_rate']=y.mean(1);t.loc[pick,'paper_items']='+'.join(ps)
    t['theme_mean']=t.groupby('participant_id',sort=False).theme_rate.transform('mean')
    t['theme_within']=t.theme_rate-t.theme_mean
    return t

def double_demean(a):
    return a-a.mean(-1,keepdims=True)-a.mean(-2,keepdims=True)+a.mean((-1,-2),keepdims=True)

def subject_dev(a):
    return a-a.mean(-1,keepdims=True)

def slopes(a,b):
    den=(a*a).sum(axis=-1)
    return np.divide((a*b).sum(axis=-1),den,out=np.full(den.shape,np.nan),where=den>1e-15)

def balanced_mixed(x,y,components=False):
    """Exact REML/GLS slopes for this balanced random-intercept Mundlak model.

    The centered fixed effects lie wholly in one of two orthogonal eigenspaces
    of the participant-block covariance. This makes the two OLS projections
    equal to GLS independently of the two variance eigenvalues.
    """
    n,k=x.shape[-2:]
    xw=double_demean(x);yw=double_demean(y)
    b1=slopes(xw.reshape(*x.shape[:-2],-1),yw.reshape(*y.shape[:-2],-1))
    xb=x.mean(-1);yb=y.mean(-1)
    xbc=xb-xb.mean(-1,keepdims=True); ybc=yb-yb.mean(-1,keepdims=True)
    b2=slopes(xbc,ybc)
    sd=np.std(y,axis=(-1,-2),ddof=1)
    if not components:return np.stack([b1,b2,b1/sd,b2/sd],axis=-1)
    aw=yw-b1*xw; ab=ybc-b2*xbc
    dfw=(n-1)*(k-1)-1; dfb=n-2
    rssw=np.sum(aw**2);rssb=k*np.sum(ab**2)
    within=rssw/dfw; all_between=rssb/dfb
    if all_between<within:within=all_between=(rssw+rssb)/(dfw+dfb)
    return np.array([b1,b2,b1/sd,b2/sd]), dict(residual_var=float(within),random_intercept_var=float((all_between-within)/k),
                                                      feature_sd=float(sd),within_df=dfw,between_df=dfb,
                                                      boundary_solution=bool(all_between==within))

def mixed(part,boot):
    n=part.participant_id.nunique()
    x=part.theme_rate.to_numpy().reshape(n,-1)
    out=[];delta=[];now={}
    for fam,cols in FAMILIES.items():
        for k in cols:
            y=part[k].to_numpy().reshape(x.shape)
            z,diag=balanced_mixed(x,y,True)
            draws=balanced_mixed(x[boot],y[boot])
            if not np.isfinite(draws).all():raise ValueError('Resampled mixed model has no thematic or between-person variation')
            now[k]=(float(z[2]),draws[:,2])
            for i,e in enumerate(['within','between']):
                lo,hi=pc_interval(draws[:,i]); slo,shi=pc_interval(draws[:,i+2])
                out.append(dict(family=fam,feature=k,effect=e,estimate=z[i],ci_low=lo,ci_high=hi,p=rand_p(draws[:,i]-z[i],z[i]),
                                standardized=z[i+2],std_ci_low=slo,std_ci_high=shi,n_people=n,n_questions=x.shape[1],**diag))
    z=pd.DataFrame(out);z['q']=z.groupby(['family','effect']).p.transform(bh)
    for k in FEATURES[2:]:
        b,draw1=now['raw_'+k];c,draw2=now[k];d=c-b;draw=draw2-draw1
        lo,hi=pc_interval(draw)
        delta.append(dict(feature=k,raw_within_std=b,corrected_within_std=c,delta=c-b,ci_low=lo,ci_high=hi,p=rand_p(draw-d,d)))
    g=pd.DataFrame(delta);g['q']=bh(g.p)
    return z,g

def margins(part,ap,boot):
    n=part.participant_id.nunique(); x=part.theme_rate.to_numpy().reshape(n,-1)
    a=[];indiv=[]
    for m in MODES:
        g=part.merge(ap[ap['mode']==m][['participant_id','question_id','margin']],on=['participant_id','question_id'],validate='one_to_one')
        y=g.margin.to_numpy().reshape(x.shape)
        for tag,fn in [('person_only',subject_dev),('person_and_question',double_demean)]:
            calc=lambda a,b:pear(fn(a).reshape(*a.shape[:-2],-1),fn(b).reshape(*b.shape[:-2],-1))
            val=float(calc(x,y)); r=calc(x[boot],y[boot])
            lo,hi=pc_interval(r)
            a.append(dict(mode=m,adjustment=tag,r=val,ci_low=lo,ci_high=hi,p=rand_p(r-val,val),n_people=n,n_questions=x.shape[1]))
        ip=pear(x,y)
        for p,v,k,l in zip(g.participant_id.unique(),ip,x,y):
            indiv.append(dict(mode=m,participant_id=p,r=v,n_questions=len(k),rate_constant=np.ptp(k)==0,margin_constant=np.ptp(l)==0))
    z=pd.DataFrame(a);z['q']=z.groupby('adjustment').p.transform(bh)
    return z,pd.DataFrame(indiv)

def sd_test(p,rng):
    w=p.groupby('participant_id',sort=False).agg(truth=('truth','first'),mean=('theme_rate','mean'),
             sd=('theme_rate',lambda v:v.std(ddof=0)),min=('theme_rate','min'),max=('theme_rate','max')).reset_index()
    w['both_zero_and_one']=w['min'].eq(0)&w['max'].eq(1)
    agg=w.groupby('truth',sort=False).agg(people=('sd','size'),mean_sd=('sd','mean'),median_sd=('sd','median'),
                                        zero_and_one=('both_zero_and_one','sum')).reset_index()
    a=[]
    m=w.loc[w.truth.eq('中'),'sd'].to_numpy()
    for k in ['低','高']:
        y=w.loc[w.truth.eq(k),'sd'].to_numpy()
        d=m.mean()-y.mean(); n=len(m); k0=len(y)
        boot=m[rng.integers(n,size=(B,n))].mean(1)-y[rng.integers(k0,size=(B,k0))].mean(1)
        zz=np.r_[m,y];sh=np.array([rng.permutation(zz) for _ in range(B)])
        lo,hi=pc_interval(boot);p=rand_p(sh[:,:n].mean(1)-sh[:,n:].mean(1),d)
        a.append(dict(mid='中',compared_to=k,n_mid=n,n_comparison=k0,mean_difference=d,ci_low=lo,ci_high=hi,p=p))
    t=pd.DataFrame(a);t['q']=bh(t.p)
    return w,agg,t

def diagnostic(part,pp,ap):
    err=pp[(pp['mode']=='audio')&pp.truth.eq('中')&~pp.prediction.eq('中')]
    detail=part.merge(ap[ap['mode']=='audio'][['participant_id','question_id','answer_predicted','weight','margin',*PROB]],
                      on=['participant_id','question_id'],validate='one_to_one')
    detail=detail[detail.participant_id.isin(err.participant_id)].copy()
    rows=[]
    for r in err.itertuples(index=False):
        t=detail[detail.participant_id==r.participant_id]
        maxwt=t.sort_values(['weight','question_id'],ascending=[False,True]).iloc[0]
        j=t.has_rate if 'has_rate' in t else t.theme_rate.notna()
        z=t[j]
        rate=z.theme_rate.to_numpy();w=z.weight.to_numpy()
        weighted=float(rate@w/w.sum())
        unweighted=rate.mean();d=weighted-unweighted
        same = '差は±1ポイント以内' if abs(d)<=.01 else ('一致' if (d>0)==(r.prediction=='高') else '不一致')
        rows.append(dict(participant_id=r.participant_id,cohort=r.cohort,score=r.score,actual='中',predicted=r.prediction,
                         max_weight_question=maxwt.question_id,max_weight=maxwt.weight,max_weight_answer_prediction=maxwt.answer_predicted,
                         max_weight_theme=maxwt.theme_rate,max_weight_paper_items=maxwt.paper_items,matched_weight_mass=w.sum(),
                         weighted_theme_rate=weighted,base_theme_rate=unweighted,difference=d,direction_match=same,
                         weighted_margin=float(t.weight@t.margin),unmatched_weight=1.-w.sum(),p_low=r.p_low,p_mid=r.p_mid,p_high=r.p_high))
    return pd.DataFrame(rows),detail

def main():
    actual=hashlib.sha256(MAP.read_bytes()).hexdigest()
    assert actual==HASH
    mp=pd.read_csv(MAP,keep_default_na=False)
    assert mp.paper_item.tolist()==[f'Q{i}' for i in range(1,26)] and mp.status.eq('案').all()
    all_tables={}
    def add(name,frame,**kw):
        all_tables.setdefault(name,[]).append(frame.assign(**kw))
    inv=[]
    count=0
    for size in [28,32]:
        items,fs,pp,ap,diff=inputs(size)
        for scope,levels in [('high',['高']),('high_mid',['高','中'])]:
            tags=dict(cohort_size=size,mapping=scope)
            df=rates(items,fs,mp,levels)
            d=df[df.n_items.gt(0)].copy()
            qs=list(d.question_id.unique())
            assert d.groupby('participant_id').question_id.apply(list).map(lambda j:j==qs).all()
            rng=np.random.default_rng(SEED+count)
            boot=rng.integers(size,size=(B,size))
            f,g=mixed(d,boot)
            a,p=margins(d,ap,boot)
            w,agg,stats=sd_test(d,rng)
            diag,dd=diagnostic(df,pp,ap)
            q=d.groupby('question_id').agg(n_people=('participant_id','size'),mean_theme_rate=('theme_rate','mean'),
                                          n_items=('n_items','first'),paper_items=('paper_items','first'),
                                          **{k:(k,'mean') for k in FEATURES[2:]}).reset_index()
            mpanel=df[['participant_id','question_id','truth','paper_total','theme_rate','n_items','paper_items']]
            mpanel=mpanel[mpanel.truth.eq('中')].merge(ap[['participant_id','question_id','mode','answer_predicted','margin','weight']],
                    on=['participant_id','question_id'],validate='one_to_many')
            for name,z in [('theme_rates',df),('mixed_effects',f),('mixed_raw_corrected_differences',g),('margin_correlations',a),
                           ('margin_by_person',p),('person_theme_dispersion',w),('class_theme_dispersion',agg),
                           ('class_dispersion_tests',stats),('middle_audio_error_summary',diag),('middle_audio_error_answers',dd),
                           ('question_means',q),('middle_all_predictions',mpanel)]:
                add(name+'.csv',z,**tags)
            inv.append(dict(**tags,n_people=size,n_answers=len(d),included_questions=qs,excluded_questions=sorted(set(f'q{j}' for j in range(1,7))-set(qs)),
                            aggregate_replay_max_abs_diff=diff,seed=SEED+count))
            count+=1
    for name,arr in all_tables.items():save(name,pd.concat(arr,ignore_index=True))
    dump('validation.json',dict(mapping_sha256=actual,mapping_rows=25,n_resamples=B,scopes=inv))
    print('All four cohorts/mapping scopes completed; fixed mapping remains:',actual,flush=True)

if __name__=='__main__':
    main()
