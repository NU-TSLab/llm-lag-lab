"""Retrospective patterns, not a learned audio-use gate. Uses saved predictions only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
O=Path(__file__).resolve().parent;R=O.parents[1]
A=R/'20261105/text_error_diagnosis';B=R/'20261105/question_mixed_holdout'
P=['p_low','p_mid','p_high'];GROUPS=['text_correct_kept','rescued','harmed','both_wrong']
NAMES=dict(zip(GROUPS,['テキスト正解を維持','音声統合で改善','音声統合で悪化','両方不正解']))
def save(d,n):pd.DataFrame(d).to_csv(O/(n+'.csv'),index=False,encoding='utf-8-sig')
def category(t,f,y):return np.select([(t==y)&(f==y),(t!=y)&(f==y),(t==y)&(f!=y)],GROUPS[:3],default=GROUPS[3])
def probfeatures(z):
    p=z[P].to_numpy();ss=np.sort(p,axis=1);z['text_confidence']=p.max(1);z['text_margin']=ss[:,-1]-ss[:,-2];z['text_entropy']=-(p*np.log(np.clip(p,1e-12,1))).sum(1)/np.log(3)
    return z
def medtable(d,features,groups,keys):
    out=[]
    for key,z in d.groupby(keys,sort=False):
        key=(key,) if not isinstance(key,tuple) else key
        for group in groups:
            zz=z[z.category==group]
            for f in features:
                v=zz[f].dropna().astype(float);out.append(dict(**dict(zip(keys,key)),category=group,n=len(zz),feature=f,median=v.median() if len(v) else np.nan,q25=v.quantile(.25) if len(v) else np.nan,q75=v.quantile(.75) if len(v) else np.nan))
    return pd.DataFrame(out)
def main():
    answer=probfeatures(pd.read_csv(A/'answer_case_table.csv'));pt=pd.read_csv(B/'participant_predictions.csv');pt=probfeatures(pt[(pt.aggregation=='weighted')&(pt.model=='text')&pt.scheme.isin(['participant_LOPO','mixed_pooled'])].copy())
    other=pd.read_csv(B/'participant_predictions.csv');other=other[(other.aggregation=='weighted')&(other.model.isin(['audio3_relative','fusion3_relative']))]
    for model,col in [('audio3_relative','audio_prediction'),('fusion3_relative','fusion_prediction')]:
        z=other[other.model==model][['scope','scheme','participant_id','predicted']].rename(columns={'predicted':col});pt=pt.merge(z,on=['scope','scheme','participant_id'],validate='one_to_one')
    pt['category']=category(pt.predicted,pt.fusion_prediction,pt.truth);pt['text_audio_disagree']=pt.predicted!=pt.audio_prediction
    aux=[]
    for (scope,scheme,pid),z in answer.groupby(['scope','scheme','participant_id']):
        probs=z[P].to_numpy();counts=z.predicted.value_counts();s=np.sort(probs,axis=1);w=np.maximum(s[:,-1]-s[:,-2],.05);w/=w.sum()
        row=dict(scope=scope,scheme=scheme,participant_id=pid,answer_prediction_disagreement=1-counts.max()/6,probability_sd=probs.std(axis=0).mean(),maximum_answer_weight=w.max(),mean_sentence=z.sentence_score.mean(),mean_vocabulary=z.vocabulary_score.mean(),content_low_count=(z.content_label=='低').sum())
        for f in ['response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio']:
            row[f]=z[f].mean();row['normal_'+f]=z['normal_'+f].mean()
        aux.append(row)
    pt=pt.merge(pd.DataFrame(aux),on=['scope','scheme','participant_id'],validate='one_to_one');save(pt,'participant_patterns')
    # Do not treat AI content labels as available pre-inference gating features.
    pf=['text_confidence','text_margin','text_entropy','answer_prediction_disagreement','probability_sd','maximum_answer_weight','text_audio_disagree','mean_sentence','mean_vocabulary','response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio']
    pm=medtable(pt,pf,GROUPS,['scope','scheme']);save(pm,'participant_group_statistics')
    counts=pt.groupby(['scope','scheme','category']).size().reset_index(name='n');save(counts,'participant_counts')
    labels=pt.groupby(['scope','scheme','category','truth']).size().reset_index(name='n');save(labels,'participant_class_counts')
    # Participant-only independent-unit exploratory U test; no answer-row U tests.
    tests=[]
    for (scope,scheme),z in pt.groupby(['scope','scheme']):
        for f in pf:
            x=z[z.category=='rescued'][f].astype(float).dropna();y=z[z.category=='both_wrong'][f].astype(float).dropna()
            if not len(x) or not len(y):continue
            u,p=mannwhitneyu(x,y,alternative='two-sided');tests.append(dict(scope=scope,scheme=scheme,feature=f,n_rescued=len(x),n_unresolved=len(y),median_rescued=x.median(),median_unresolved=y.median(),cliffs_delta=2*u/(len(x)*len(y))-1,p=p))
    tests=pd.DataFrame(tests);tests['bh_q']=np.nan
    for (scope,scheme),ix in tests.groupby(['scope','scheme']).groups.items():
        order=np.array(list(ix))[np.argsort(tests.loc[ix,'p'].to_numpy())];n=len(order);tests.loc[order,'bh_q']=np.minimum.accumulate((tests.loc[order,'p'].to_numpy()*n/np.arange(1,n+1))[::-1])[::-1].clip(0,1)
    save(tests,'participant_rescue_vs_unresolved_exploratory')
    ad=[]
    for target in ['truth','content_label']:
        z=answer.copy();z['target']=target;z['category']=category(z.predicted,z.fusion3_relative,z[target]);z['text_audio_disagree']=z.predicted!=z.audio3_relative;ad.append(z)
    ad=pd.concat(ad,ignore_index=True);save(ad,'answer_patterns')
    af=['text_confidence','text_margin','text_entropy','sentence_score','vocabulary_score','response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio','text_audio_disagree']
    am=medtable(ad,af,GROUPS,['scope','scheme','target']);save(am,'answer_group_statistics')
    save(ad.groupby(['scope','scheme','target','category','question_id']).size().reset_index(name='n'),'answer_question_counts')
    save(ad.groupby(['scope','scheme','target','category','content_label']).size().reset_index(name='n'),'answer_content_counts')
    # Cluster bootstrap by participant; do not pretend six answers are independent.
    boot=[];rng=np.random.default_rng(20261105)
    for scheme in ['participant_LOPO','mixed_pooled']:
        z=ad[(ad.scope=='all28')&(ad.scheme==scheme)&(ad.target=='content_label')];ids=sorted(z.participant_id.unique());blocks=[z[z.participant_id==pid] for pid in ids]
        draws={f:[] for f in af}
        for b in range(2000):
            zz=pd.concat([blocks[i] for i in rng.integers(0,len(ids),len(ids))],ignore_index=True)
            x=zz[zz.category=='rescued'];y=zz[zz.category=='harmed']
            if not len(x) or not len(y):continue
            for f in af:draws[f].append(float(x[f].median()-y[f].median()))
        for f in af:
            x=z[z.category=='rescued'][f];y=z[z.category=='harmed'][f];lo,hi=np.quantile(draws[f],[.025,.975]);boot.append(dict(scope='all28',scheme=scheme,target='content_label',comparison='rescued minus harmed',feature=f,median_rescued=x.median(),median_harmed=y.median(),difference=x.median()-y.median(),ci_low=lo,ci_high=hi,draws=len(draws[f])))
    save(boot,'answer_cluster_bootstrap_descriptive')
    # Availability of observable risk signals, without optimizing a threshold.
    rates=[]
    for (scope,scheme),z in pt.groupby(['scope','scheme']):
        for flag,zz in z.groupby('text_audio_disagree'):
            rates.append(dict(unit='participant',scope=scope,scheme=scheme,target='truth',disagree=flag,n=len(zz),text_errors=int((zz.predicted!=zz.truth).sum()),rescued=int((zz.category=='rescued').sum()),harmed=int((zz.category=='harmed').sum()),both_wrong=int((zz.category=='both_wrong').sum())))
    for (scope,scheme,target),z in ad.groupby(['scope','scheme','target']):
        for flag,zz in z.groupby('text_audio_disagree'):rates.append(dict(unit='answer',scope=scope,scheme=scheme,target=target,disagree=flag,n=len(zz),text_errors=int((zz.predicted!=zz[target]).sum()),rescued=int((zz.category=='rescued').sum()),harmed=int((zz.category=='harmed').sum()),both_wrong=int((zz.category=='both_wrong').sum())))
    save(rates,'disagreement_groups')
    external=pd.read_csv(R/'20261029/six_step_diagnostics/02_predictions.csv')
    external=external[(external.condition=='winner')&(external.evaluation=='old20_to_new8')]
    ew=external.pivot(index='participant_id',columns='mode',values='predicted');ew['truth']=external.groupby('participant_id').truth.first();ew['disagree']=ew.text!=ew.audio;ew['text_correct']=ew.text==ew.truth;ew['fusion_correct']=ew.fusion==ew.truth;ew['rescued']=(~ew.text_correct)&ew.fusion_correct;ew['harmed']=ew.text_correct&(~ew.fusion_correct)
    save(ew.reset_index(),'old20_to_new8_reference')
    save(ew.groupby('disagree').agg(n=('truth','size'),text_correct=('text_correct','sum'),fusion_correct=('fusion_correct','sum'),rescued=('rescued','sum'),harmed=('harmed','sum')).reset_index(),'old20_to_new8_disagreement')
    print('participant categories',pt[(pt.scope=='all28')&(pt.scheme=='mixed_pooled')].groupby('category').size().to_dict())
    print(pm[(pm.scope=='all28')&(pm.scheme=='mixed_pooled')&pm.feature.isin(['text_margin','answer_prediction_disagreement','response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio'])].to_string(index=False))
    print('participant exploratory tests',tests[(tests.scope=='all28')&(tests.scheme=='mixed_pooled')].to_string(index=False))
    print(pd.DataFrame(boot).to_string(index=False));print(pd.DataFrame(rates)[(pd.DataFrame(rates).scope=='all28')&(pd.DataFrame(rates).scheme=='mixed_pooled')].to_string(index=False))
if __name__=='__main__':main()
