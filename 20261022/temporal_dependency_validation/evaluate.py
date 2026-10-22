"""少数の事前固定比較とVAD感度の被験者分離評価。"""
from pathlib import Path
import sys,json,itertools,warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,binomtest
from sklearn.metrics import confusion_matrix,accuracy_score,f1_score
from sklearn.exceptions import ConvergenceWarning
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;SOURCE=ROOT/'20261022/onset_fluency_validation'
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'));import model_utils as m
sys.path.insert(0,str(OUT));from extract import values
warnings.simplefilter('error',ConvergenceWarning)
TRIO=['continuous_speech_mean_seconds','internal_speech_ratio','pause_mean'];ON='response_onset_latency_seconds'
MODELS={
 'A_time3':TRIO,
 'A_plus_onset':[ON,*TRIO],
 'A_original3':[ON,*TRIO[:2]],
 'B_artic_repeat':[ *TRIO,'articulation_rate','repeat_rate'],
 'B_artic_only':[*TRIO,'articulation_rate'],
 'C_location':[*TRIO,'early_pause_fraction'],
 'D_distribution':[*TRIO,'run_sd','run_max','pause_median','pause_max','pause_ge_1_fraction'],
 'D_dispersion':[*TRIO,'run_cv','pause_cv'],
 'E_postpause':[*TRIO,'post2_speech_ratio','post_run_median','post_vs_pre_run'],
 'F_combined':list(dict.fromkeys([*TRIO,'articulation_rate','repeat_rate','early_pause_fraction','run_sd','run_max','pause_median','pause_max','pause_ge_1_fraction','post2_speech_ratio','post_run_median','post_vs_pre_run'])),
 'G_SPN':['S','P','N'], 'G_SPN_onset':[ON,'S','P','N'],
 'drop_run':TRIO[1:],'drop_ratio':[TRIO[0],TRIO[2]],'drop_pause':TRIO[:2],
 'A_plus_span':[*TRIO,'span'],'D_plus_span':[*TRIO,'run_sd','run_max','pause_median','pause_max','pause_ge_1_fraction','span'],
 'A_strong_L2':TRIO,'A_onset_strong_L2':[ON,*TRIO], 'F_strong_L2':list(dict.fromkeys([*TRIO,'articulation_rate','repeat_rate','early_pause_fraction','run_sd','run_max','pause_median','pause_max','pause_ge_1_fraction','post2_speech_ratio','post_run_median','post_vs_pre_run']))}
for _name in ['B_artic_repeat','C_location','D_distribution','E_postpause','F_combined']:
    MODELS[_name+'_onset']=[ON,*MODELS[_name]]
def normal_lookup(df):
    meta=pd.read_csv(SOURCE/'private/source_manifest.csv');ids=json.loads((SOURCE/'private/id_map.json').read_text());meta.participant_id=meta.participant_id.map(ids)
    rec=pd.read_csv(SOURCE/'recording_features_196.csv').set_index('recording_id')
    paths=list(dict.fromkeys([*pd.read_csv(SOURCE/'private/source_manifest.csv').answer_audio,*pd.read_csv(SOURCE/'private/source_manifest.csv').normal_audio]))
    pathid={path:f'R{i+1:03d}' for i,path in enumerate(paths)}
    byid={rid:json.loads((SOURCE/'private'/f'{rid}.json').read_text()) for rid in rec.index if (SOURCE/'private'/f'{rid}.json').exists()}
    normals=[]
    for _,r in meta.iterrows():
        rid=pathid[r.normal_audio];ref=rec.loc[rid];cache=byid[rid]
        pa=pd.DataFrame(cache['pauses'],columns=['start','end','duration'])
        v=values(float(ref.response_onset_latency_seconds),float(ref.span),pa)
        v.update({f:float(ref[f]) for f in m.AUDIO})
        normals.append(dict(participant_id=r.participant_id,question_id=r.question_id,**{'normal_'+k:val for k,val in v.items()}))
    z=pd.DataFrame(normals)
    assert z[['participant_id','question_id']].duplicated().sum()==0
    return df.merge(z,on=['participant_id','question_id'],how='left',validate='one_to_one')
def transform(train,test,features):
    x=train[features].to_numpy(float);z=test[features].to_numpy(float)
    for j,f in enumerate(features):
        col='normal_'+f
        if col in train:
            a=train[col].to_numpy(float);b=test[col].to_numpy(float)
            if np.isfinite(a).any():
                floor=max(np.nanmedian(abs(a))*.1,.001)
                x[:,j]=(x[:,j]-a)/(abs(a)+floor);z[:,j]=(z[:,j]-b)/(abs(b)+floor)
        for q in train.question_id.unique():
            ix=train.question_id.eq(q).to_numpy();it=test.question_id.eq(q).to_numpy();vals=x[ix,j]
            med=np.nanmedian(vals) if np.isfinite(vals).any() else np.nan
            x[ix,j]-=med;z[it,j]-=med
    return x,z
def fit(train,test,features,C=.1):
    x,z=transform(train,test,features)
    clf=m.classifier();clf[-1].set_params(C=C)
    clf.fit(x,train.true_label);return m.probabilities(clf,z)
def cm_metrics(y,p):
    cm=confusion_matrix(y,p,labels=m.LABELS)
    return dict(n=len(y),correct=int(np.trace(cm)),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=m.LABELS,average='macro',zero_division=0),
                middle_recall=cm[1,1]/max(1,cm[1].sum()),high_as_low=int(cm[2,0]),low_as_high=int(cm[0,2]),confusion_matrix=cm.tolist())
def standard_eval(d,models,experiment,preds,answers):
    for ev,whole in [('old20_LOPO',d[d.cohort=='old20']),('all28_LOPO',d),('old20_to_new8',d)]:
        ids=sorted(whole.participant_id.unique()) if ev!='old20_to_new8' else ['new8']
        for k,pid in enumerate(ids,1):
            tr=whole[whole.participant_id.ne(pid)] if pid!='new8' else whole[whole.cohort=='old20']
            te=whole[whole.participant_id.eq(pid)] if pid!='new8' else whole[whole.cohort=='new8']
            assert not set(tr.participant_id)&set(te.participant_id)
            for name,features in models.items():
                prob=fit(tr,te,features,C=.01 if 'strong_L2' in name else .1)
                for i,(_,r) in enumerate(te.iterrows()):
                    answers.append(dict(experiment=experiment,evaluation=ev,model=name,participant_id=r.participant_id,question_id=r.question_id,true_label=r.true_label,predicted=m.LABELS[prob[i].argmax()],**{f'p_{label}':prob[i,j] for j,label in enumerate(m.LABELS)}))
                for p in te.participant_id.unique():
                    pp=m.aggregate(prob[te.participant_id.eq(p).to_numpy()]);row=te[te.participant_id.eq(p)].iloc[0]
                    preds.append(dict(experiment=experiment,evaluation=ev,model=name,participant_id=p,true_label=row.true_label,predicted=m.LABELS[pp.argmax()],**{f'p_{label}':pp[j] for j,label in enumerate(m.LABELS)}))
            if k%5==0 or k==len(ids):print(f'[{experiment} {ev}] {k}/{len(ids)}',flush=True)
def stats(d):
    rng=np.random.default_rng(20261022);cols=list(dict.fromkeys([*TRIO,'S','P','N','run_median','run_max','run_sd','run_cv','pause_median','pause_max','pause_sd','pause_cv','pause_ge_1_fraction','early_pause_fraction','post2_speech_ratio','post_run_median','articulation_rate','filler_rate','span']))
    means=d.groupby(['participant_id','cohort','true_label','test_score'])[cols].mean().reset_index();means.to_csv(OUT/'participant_means.csv',index=False,encoding='utf-8-sig')
    cor=[]
    for cohort,g in [('old20',means[means.cohort=='old20']),('new8',means[means.cohort=='new8']),('all28',means)]:
        for feature in cols:
            z=g[[feature,'test_score']].dropna();rho=spearmanr(z[feature],z.test_score).statistic if z[feature].nunique()>1 else np.nan
            if np.isfinite(rho):
                x=pd.Series(z[feature]).rank().to_numpy();y=pd.Series(z.test_score).rank().to_numpy();x-=x.mean();y-=y.mean();den=np.linalg.norm(x)*np.linalg.norm(y)
                pv=(1+sum(abs(x@rng.permutation(y)/den)>=abs(rho)-1e-12 for _ in range(9999)))/10000
            else:pv=np.nan
            cor.append(dict(cohort=cohort,feature=feature,n=len(z),rho=rho,permutation_p=pv))
        for feature,y in itertools.combinations([*TRIO,'span','N','articulation_rate','filler_rate'],2):
            z=g[[feature,y]].dropna();rho=spearmanr(z[feature],z[y]).statistic if z[feature].nunique()>1 and z[y].nunique()>1 else np.nan
            cor.append(dict(cohort=cohort,feature=feature+' ~ '+y,n=len(z),rho=rho,permutation_p=np.nan))
    c=pd.DataFrame(cor);ix=c.permutation_p.notna();raw=c.loc[ix,'permutation_p'].to_numpy();order=np.argsort(raw)
    adj=np.minimum.accumulate((raw[order]*len(raw)/np.arange(1,len(raw)+1))[::-1])[::-1].clip(0,1);reverse=np.empty_like(adj);reverse[order]=adj;c.loc[ix,'bh_q_all_score_tests']=reverse
    c.to_csv(OUT/'correlations.csv',index=False,encoding='utf-8-sig')
    trio=means[TRIO];trio.corr(method='spearman').to_csv(OUT/'three_feature_correlation_matrix.csv',encoding='utf-8-sig')
    vif=[]
    for feature in TRIO:
        z=trio.dropna();y=z[feature].to_numpy();x=np.c_[np.ones(len(z)),z[[c for c in TRIO if c!=feature]].to_numpy()];err=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
        vif.append(dict(feature=feature,vif=float(((y-y.mean())**2).sum()/(err@err))))
    pd.DataFrame(vif).to_csv(OUT/'vif.csv',index=False,encoding='utf-8-sig')
    # 評価者の回答内容ラベルではないため、群に属する回答という記述に限定する。
    examples=[]
    for name,g in [('high_short',d[(d.true_label=='高')&(d.continuous_speech_mean_seconds<=d.continuous_speech_mean_seconds.quantile(.25))]),
                   ('low_long',d[(d.true_label=='低')&(d.continuous_speech_mean_seconds>=d.continuous_speech_mean_seconds.quantile(.75))]),
                   ('high_low_ratio',d[(d.true_label=='高')&(d.internal_speech_ratio<=d.internal_speech_ratio.quantile(.25))]),
                   ('low_high_ratio',d[(d.true_label=='低')&(d.internal_speech_ratio>=d.internal_speech_ratio.quantile(.75))])]:
        examples.append(dict(case=name,answers=len(g),participants=g.participant_id.nunique(),**{c:g[c].median() for c in [*TRIO,'run_cv','pause_max','articulation_rate','span']}))
    pd.DataFrame(examples).to_csv(OUT/'discordant_case_descriptions.csv',index=False,encoding='utf-8-sig')
def main():
    d=normal_lookup(pd.read_csv(OUT/'answer_features_168.csv'))
    source=pd.read_csv(SOURCE/'answer_features_168.csv')
    assert np.allclose(d[TRIO[:2]].to_numpy(),source[TRIO[:2]].to_numpy())
    stats(d)
    predictions=[];answers=[]
    standard_eval(d,MODELS,'main',predictions,answers)
    s=pd.read_csv(OUT/'vad_sensitivity_features.csv');setting_models={'A_time3':TRIO,'A_plus_onset':[ON,*TRIO]}
    sensitivity_corr=[]
    for setting,g in s.groupby('setting',sort=False):
        g=g.reset_index(drop=True)
        for cohort,subset in [('old20',g[g.cohort=='old20']),('new8',g[g.cohort=='new8']),('all28',g)]:
            means=subset.groupby(['participant_id','test_score'])[TRIO].mean().reset_index()
            for feature in TRIO:
                z=means[[feature,'test_score']].dropna()
                rho=spearmanr(z[feature],z.test_score).statistic if z[feature].nunique()>1 else np.nan
                sensitivity_corr.append(dict(setting=setting,cohort=cohort,feature=feature,n=len(z),spearman_rho=rho))
        standard_eval(g,setting_models,setting,predictions,answers)
    pd.DataFrame(sensitivity_corr).to_csv(OUT/'vad_sensitivity_correlations.csv',index=False,encoding='utf-8-sig')
    p=pd.DataFrame(predictions);a=pd.DataFrame(answers)
    previous=pd.read_csv(SOURCE/'participant_predictions.csv')
    previous=previous[(previous.model=='H_legacy3')&(previous.correction=='baseline_question')&(previous['mode']=='audio_features')]
    current=p[(p.experiment=='main')&(p.model=='A_original3')]
    check=previous.merge(current,on=['evaluation','participant_id'],suffixes=('_previous','_current'),validate='one_to_one')
    assert len(check)==56 and (check.predicted_previous==check.predicted_current).all()
    p.to_csv(OUT/'participant_predictions.csv',index=False,encoding='utf-8-sig');a.to_csv(OUT/'answer_predictions.csv',index=False,encoding='utf-8-sig')
    rng=np.random.default_rng(20261022);rows=[];comparisons=[]
    for key,g in p.groupby(['experiment','evaluation','model'],sort=False):
        g=g.sort_values('participant_id');y=g.true_label.to_numpy();yp=g.predicted.to_numpy();t=(y==yp).astype(float);n=len(g);boot=rng.integers(0,n,(5000,n));ci=np.quantile(t[boot].mean(axis=1),[.025,.975])
        rows.append(dict(experiment=key[0],evaluation=key[1],model=key[2],**cm_metrics(y,yp),ci_low=ci[0],ci_high=ci[1]))
        ref=p[(p.experiment==key[0])&(p.evaluation==key[1])&(p.model=='A_time3')].sort_values('participant_id')
        if len(ref)!=n:continue
        delta=t-(ref.true_label==ref.predicted).to_numpy().astype(float);bd=np.quantile(delta[boot].mean(axis=1),[.025,.975]);up=int((delta==1).sum());down=int((delta==-1).sum())
        comparisons.append(dict(experiment=key[0],evaluation=key[1],model=key[2],improved=up,worsened=down,accuracy_delta=delta.mean(),ci_low=bd[0],ci_high=bd[1],mcnemar_p=binomtest(up,up+down,.5).pvalue if up+down else 1.))
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(comparisons).to_csv(OUT/'paired_comparisons.csv',index=False,encoding='utf-8-sig')
    # 真の回答ラベルと混同しない。参加者ラベルの転記に対する回答診断。
    err=[]
    for ev in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        x=a[(a.experiment=='main')&(a.evaluation==ev)&(a.model=='A_time3')]
        y=p[(p.experiment=='main')&(p.evaluation==ev)&(p.model=='A_time3')]
        ids=y[((y.true_label=='高')&(y.predicted=='低'))|((y.true_label=='低')&(y.predicted=='高'))].participant_id
        for name in MODELS:
            z=a[(a.experiment=='main')&(a.evaluation==ev)&(a.model==name)&a.participant_id.isin(ids)]
            err.extend(z.to_dict('records'))
    pd.DataFrame(err).to_csv(OUT/'extreme_error_answer_diagnostics.csv',index=False,encoding='utf-8-sig')
    (OUT/'settings.json').write_text(json.dumps(dict(models=MODELS,classification='multiclass LogisticRegression class_weight=balanced L2 C=.1 or .01 fixed',
        preprocessing='training only baseline stabilized relative and question median; median imputation and RobustScaler inside training pipeline',
        unit='participant label after aggregation of six answer probabilities',seed=20261022,bootstrap=5000,
        limitations=['all28 explored previously; model families informed by same data','labels are participant-level postreading test','new8 high class absent','ASR transcript-derived features not verified','postpause metrics absent when no >=1s pause with 2s following']),ensure_ascii=False,indent=2))
    print(pd.DataFrame(rows)[['experiment','evaluation','model','correct','n','accuracy']].to_string(index=False))
if __name__=='__main__':main()
