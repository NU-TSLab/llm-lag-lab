"""Observational association and identifiability audit, not a causal-effect estimator."""
import os,sys,json,time,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
os.environ['AUDIT_OUTPUT_DIR']=str(OUT);os.environ['FOLLOWUP_OUTPUT_DIR']=str(OUT)
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.path.insert(0,str(ROOT/'20261109/two_hour_research_audit'))
from common import Data,csv_new,json_new,md_new,sha
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,t


def ols(y,X,groups=None):
    y=np.asarray(y,float);X=np.asarray(X,float);n,p=X.shape
    assert np.linalg.matrix_rank(X)==p
    inv=np.linalg.inv(X.T@X);beta=inv@X.T@y;res=y-X@beta
    if groups is None:
        h=np.sum((X@inv)*X,axis=1);u=X*(res/(1-h))[:,None]
        cov=inv@u.T@u@inv;df=n-p
    else:
        unique=np.unique(groups);g=len(unique)
        score=np.array([X[np.array(groups)==s].T@res[np.array(groups)==s] for s in unique])
        # Person intercepts were absorbed by within-person demeaning; count all G
        # absorbed parameters in the finite-sample correction, not only X columns.
        cov=inv@score.T@score@inv*(g/(g-1))*((n-1)/(n-p-g));df=g-1
    se=np.sqrt(np.maximum(np.diag(cov),0));z=beta/se
    return beta,se,2*t.sf(abs(z),df),df


def bootstrap(y,X,groups,rng,B=3000):
    ids=np.unique(groups);ix=[np.flatnonzero(groups==i) for i in ids];bs=[]
    for _ in range(B):
        rows=np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))]);xx=X[rows]
        if np.linalg.matrix_rank(xx)!=X.shape[1]:continue
        bs.append(np.linalg.lstsq(xx,y[rows],rcond=None)[0][0 if X[:,0].std()>0 else 1])
    return np.percentile(bs,[2.5,97.5]).tolist(),len(bs)


def main():
    started=time.monotonic();rng=np.random.default_rng(2026111217)
    protected=pd.read_csv(ROOT/'20261112/hierarchical_class_granularity/protected_before.csv')
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    json_new('protocol.json',dict(purpose='Does the observed association survive measured covariate adjustment? Causal identification assessment, no causal proof',
        primary_direction='latent knowledge/understanding -> speech; paper score is proxy, not assigned treatment',
        participant_models=['score only','score+cohort','score+cohort+normal speech','score+cohort+normal speech+answer length'],
        answer_models=['AI content score + person FE + question FE','same + log characters'],
        uncertainty='HC3 or person-cluster robust t; person bootstrap3000; exploratory no prior-search adjustment',
        restriction='post-outcome variables/mediators not guaranteed confounders; length adjustment is sensitivity not identified direct effect'))
    d=Data();frame=d.frame.copy();fi=d.g['aidx'];ni=d.g['nidx'];j=list(d.a.r.F).index('continuous_speech_mean_seconds') if hasattr(d,'a') else 2
    # Frozen legacy column order is read from the imported implementation, not guessed.
    from common import a
    j=list(a.r.F).index('continuous_speech_mean_seconds')
    frame['speech_mean']=d.v[fi,j];frame['baseline_mean']=d.v[ni,j]
    assert (frame.speech_mean>0).all() and (frame.baseline_mean>0).all()
    frame['chars']=frame.transcript_original.str.replace(r'\s','',regex=True).str.len()
    scores=pd.read_csv(ROOT/'20261109/two_hour_research_audit/score_regression/official_scores.csv').set_index('participant_id').official_score
    frame['paper_score']=frame.participant_id.map(scores);frame['oral_score']=frame.answer_label.map({'低':0,'中':1,'高':2})
    person=frame.groupby(['participant_id','cohort'],as_index=False).agg(speech_mean=('speech_mean','mean'),baseline_mean=('baseline_mean','first'),chars=('chars','mean'),paper_score=('paper_score','first'))
    csv_new('participant_values.csv',person)
    csv_new('answer_values_anonymous.csv',frame[['participant_id','question_id','cohort','speech_mean','baseline_mean','chars','paper_score','oral_score']])
    correlations=[];results=[]
    for scope,z in [('all28',person),('old20',person[person.cohort=='old20']),('new8',person[person.cohort=='new8'])]:
        r=spearmanr(z.paper_score,z.speech_mean);correlations.append(dict(scope=scope,n=len(z),rho=r.statistic,p=r.pvalue))
        for model in ['score_only','plus_cohort','plus_baseline','plus_length_sensitivity']:
            if scope!='all28' and model!='score_only':continue
            x=[np.ones(len(z)),z.paper_score.to_numpy()/10]
            if model!='score_only':x.append((z.cohort=='new8').to_numpy(float))
            if model in ['plus_baseline','plus_length_sensitivity']:x.append(np.log(z.baseline_mean.to_numpy()))
            if model=='plus_length_sensitivity':x.append(np.log1p(z.chars.to_numpy()))
            X=np.column_stack(x);y=np.log(z.speech_mean.to_numpy());beta,se,pv,df=ols(y,X)
            ci,bn=bootstrap(y,X,np.arange(len(z)),rng)
            results.append(dict(scope=scope,model=model,n_people=len(z),coefficient_log_per10points=beta[1],
                predicted_percent_change_per10points=100*np.expm1(beta[1]),robust_se=se[1],p=pv[1],
                bootstrap_low=ci[0],bootstrap_high=ci[1],valid_bootstraps=bn,
                causal_effect_identified=False))
    csv_new('score_correlations.csv',correlations);csv_new('participant_adjusted_associations.csv',results)
    # Within-person fixed-effect contrasts avoid pretending 168 independent people exist.
    groups=frame.participant_id.to_numpy();answer=[]
    q=pd.get_dummies(frame.question_id,drop_first=True,dtype=float).to_numpy()
    def demean(v):
        v=np.asarray(v,float).copy()
        for g in np.unique(groups):v[groups==g]-=v[groups==g].mean(axis=0)
        return v
    y=demean(np.log(frame.speech_mean.to_numpy()))
    assert np.max(abs(demean(frame.paper_score.to_numpy())))<1e-12
    for model in ['person_question_FE','plus_length_sensitivity']:
        x=[frame.oral_score.to_numpy()[:,None],q]
        if model=='plus_length_sensitivity':x.append(np.log1p(frame.chars.to_numpy())[:,None])
        X=demean(np.column_stack(x));beta,se,pv,df=ols(y,X,groups)
        ci,bn=bootstrap(y,X,groups,rng)
        answer.append(dict(model=model,n_answers=len(frame),n_people=len(person),coefficient_log_per_oral_level=beta[0],
            predicted_percent_change_per_oral_level=100*np.expm1(beta[0]),cluster_robust_se=se[0],p=pv[0],
            bootstrap_low=ci[0],bootstrap_high=ci[1],valid_bootstraps=bn,causal_effect_identified=False))
    csv_new('within_person_answer_associations_corrected.csv',answer)
    # Cross-domain paired data: descriptive triangulation only, knowledge is confounded with topic.
    known=pd.read_csv(ROOT/'20261013/continuous_speech_verification/condition_contrasts.csv')
    known=known[known.feature=='continuous_mean'].copy()
    names={v:f'被験者{chr(65+i)}' for i,v in enumerate(sorted(known.participant_id.unique()))}
    known['participant_id']=known.participant_id.map(names);csv_new('knowledge_condition_descriptive.csv',known)
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    json_new('validation.json',dict(protected_files_unchanged=len(protected),n_participants=len(person),n_answers=len(frame),
        participant_score_within_person_variance_zero=True,models_full_rank=True,seed=2026111217,
        bootstrap_repetitions=3000,causal_identification=False,seconds=time.monotonic()-started))
    print(pd.DataFrame(results).to_string(index=False));print(pd.DataFrame(answer).to_string(index=False));print(known.to_string(index=False))


if __name__=='__main__':main()
