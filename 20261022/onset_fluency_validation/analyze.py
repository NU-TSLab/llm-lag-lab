"""固定・少数特徴の被験者分離評価。全条件を保存し最高値だけ選別しない。"""
from pathlib import Path
import sys,json,warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata,binomtest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from sklearn.exceptions import ConvergenceWarning
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
import model_utils as m
warnings.simplefilter('error',ConvergenceWarning)
ON='response_onset_latency_seconds'
SETS={'A_onset':[ON], 'B_speed':[ON,'speech_rate'],
 'C_pause_filler':[ON,'pause_ratio','pause_mean','filler_rate'],
 'D_prosody':[ON,'f0_cv','active_db_sd'],
 'E_combined':[ON,'speech_rate','pause_ratio','filler_rate','f0_cv','active_db_sd'],
 'F_interactions':[ON,'speech_rate','pause_ratio','filler_rate','f0_cv','active_db_sd'],
 'G_no_onset':['speech_rate','pause_ratio','filler_rate','f0_cv','active_db_sd'],
 'H_legacy3':m.AUDIO,
 'B_articulation':[ON,'articulation_rate'],
 'C_pause_only':[ON,'pause_ratio','pause_mean']}
# Eの各要素を1つずつ除き、組合せの寄与を確認する固定アブレーション。
for omitted in ['speech_rate','pause_ratio','filler_rate','f0_cv','active_db_sd']:
    SETS['I_without_'+omitted]=[f for f in SETS['E_combined'] if f!=omitted]
def metrics(y,p):
    c=confusion_matrix(y,p,labels=m.LABELS)
    return dict(n=len(y),correct=int(np.trace(c)),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=m.LABELS,average='macro',zero_division=0),middle_recall=c[1,1]/max(1,c[1].sum()),high_to_low=int(c[2,0]),low_to_high=int(c[0,2]),cm=c.tolist())
def bh(p):
    p=np.asarray(p);order=np.argsort(p);v=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1);out=np.empty_like(v);out[order]=v;return out
def main():
    d=pd.read_csv(OUT/'answer_features_168.csv')
    mapping=json.loads((OUT/'private/id_map.json').read_text())
    text=pd.read_csv(ROOT/'20261022/vocabulary_stability_repair/recomputed_text_features_168.csv');text.participant_id=text.participant_id.map(mapping)
    d=d.merge(text[['participant_id','question_id','sentence_score','vocabulary_v1']],on=['participant_id','question_id'],validate='one_to_one').rename(columns={'vocabulary_v1':'vocabulary_score'})
    pred=[];ans=[];coeff=[];folds=[]
    def fit(train,test,name,correction,mode,evaluation):
        assert not set(train.participant_id)&set(test.participant_id)
        features=SETS[name] if name!='T_text' else []
        x=train[features].to_numpy(float);z=test[features].to_numpy(float)
        for j,f in enumerate(features):
            if correction=='baseline_question' and 'normal_'+f in d and d['normal_'+f].notna().any():
                n=train['normal_'+f].to_numpy(float);nt=test['normal_'+f].to_numpy(float)
                floor=max(float(np.nanmedian(abs(n)))*.1,.001)
                x[:,j]=(x[:,j]-n)/(abs(n)+floor);z[:,j]=(z[:,j]-nt)/(abs(nt)+floor)
        if correction in ('question','baseline_question'):
            for q in train.question_id.unique():
                ix=train.question_id.eq(q);med=np.nanmedian(x[ix],axis=0) if features else np.array([])
                x[ix]-=med;z[test.question_id.eq(q)]-=med
        colnames=list(features)
        if name=='F_interactions':
            im=SimpleImputer(strategy='median',keep_empty_features=True).fit(x);scale=RobustScaler().fit(im.transform(x))
            xx=scale.transform(im.transform(x));zz=scale.transform(im.transform(z))
            x=np.c_[xx,xx[:,0]*xx[:,1],xx[:,0]*xx[:,2]];z=np.c_[zz,zz[:,0]*zz[:,1],zz[:,0]*zz[:,2]]
            colnames+=['onset_x_speed','onset_x_pause_ratio']
        if mode=='text_audio' or name=='T_text':
            x=np.c_[train[m.TEXT],x];z=np.c_[test[m.TEXT],z];colnames=m.TEXT+colnames
        clf=m.classifier().fit(x,train.true_label);p=m.probabilities(clf,z)
        threshold=float(train[ON].quantile(.75))
        for k,label in enumerate(clf.classes_):
            for j,f in enumerate(colnames):coeff.append(dict(evaluation=evaluation,model=name,correction=correction,mode=mode,held_out='|'.join(test.participant_id.unique()),label=label,feature=f,coefficient=float(clf[-1].coef_[k,j])))
        for i,(_,r) in enumerate(test.iterrows()):
            ans.append(dict(evaluation=evaluation,model=name,correction=correction,mode=mode,participant_id=r.participant_id,question_id=r.question_id,true_label=r.true_label,predicted=m.LABELS[p[i].argmax()],long_onset=bool(r[ON]>threshold),long_threshold=threshold,**{f'p_{label}':p[i,k] for k,label in enumerate(m.LABELS)}))
        for pid in test.participant_id.unique():
            mask=test.participant_id.eq(pid).to_numpy();pp=m.aggregate(p[mask]);r=test.loc[mask].iloc[0]
            pred.append(dict(evaluation=evaluation,model=name,correction=correction,mode=mode,participant_id=pid,true_label=r.true_label,predicted=m.LABELS[pp.argmax()],**{f'p_{label}':pp[k] for k,label in enumerate(m.LABELS)}))
    for evaluation,frame in [('old20_LOPO',d[d.cohort=='old20']),('all28_LOPO',d),('old20_to_new8',d)]:
        ids=sorted(frame.participant_id.unique()) if evaluation!='old20_to_new8' else ['new8']
        for ix,pid in enumerate(ids):
            train=frame[frame.participant_id.ne(pid)] if pid!='new8' else frame[frame.cohort=='old20']
            test=frame[frame.participant_id.eq(pid)] if pid!='new8' else frame[frame.cohort=='new8']
            folds.append(dict(evaluation=evaluation,held_out=pid,train_ids=sorted(train.participant_id.unique()),test_ids=sorted(test.participant_id.unique())))
            for correction in ['none','question','baseline_question']:
                for name in SETS:fit(train,test,name,correction,'audio_features',evaluation)
            for name in ['A_onset','B_speed','C_pause_filler','D_prosody','E_combined','F_interactions','H_legacy3']:
                fit(train,test,name,'baseline_question','text_audio',evaluation)
            fit(train,test,'T_text','none','text_only',evaluation)
            print(f'[{evaluation}] {ix+1}/{len(ids)}',flush=True)
    p=pd.DataFrame(pred);a=pd.DataFrame(ans)
    p.to_csv(OUT/'participant_predictions.csv',index=False,encoding='utf-8-sig');a.to_csv(OUT/'answer_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(coeff).to_csv(OUT/'coefficients.csv',index=False,encoding='utf-8-sig')
    (OUT/'fold_audit.json').write_text(json.dumps(folds,ensure_ascii=False,indent=2))
    rng=np.random.default_rng(20261022);met=[];comparisons=[]
    for keys,g in p.groupby(['evaluation','model','correction','mode'],sort=False):
        evaluation,name,corr,mode=keys;g=g.sort_values('participant_id');y=g.true_label.to_numpy();pr=g.predicted.to_numpy();n=len(g)
        bootstrap=rng.integers(0,n,(5000,n));acc=(y==pr);ci=np.quantile(acc[bootstrap].mean(axis=1),[.025,.975])
        met.append(dict(evaluation=evaluation,model=name,correction=corr,mode=mode,**metrics(y,pr),accuracy_ci_low=ci[0],accuracy_ci_high=ci[1]))
        if name=='T_text':continue
        base=p[(p.evaluation==evaluation)&(p.model=='A_onset')&(p.correction==corr)&(p['mode']==mode)].sort_values('participant_id')
        if len(base)!=n:continue
        ba=(base.true_label==base.predicted).to_numpy();diff=acc.astype(int)-ba.astype(int);dc=np.quantile(diff[bootstrap].mean(axis=1),[.025,.975]);improved=int((diff==1).sum());worsened=int((diff==-1).sum())
        comparisons.append(dict(evaluation=evaluation,model=name,correction=corr,mode=mode,improved=improved,worsened=worsened,accuracy_delta=diff.mean(),ci_low=dc[0],ci_high=dc[1],mcnemar_p=binomtest(improved,improved+worsened,.5).pvalue if improved+worsened else 1.))
    pd.DataFrame(met).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
    comparisons=pd.DataFrame(comparisons);comparisons['q_all_model_comparisons']=bh(comparisons.mcnemar_p);comparisons.to_csv(OUT/'model_comparisons.csv',index=False,encoding='utf-8-sig')
    # 回答ラベルは参加者のテスト由来で、回答単位の正誤ではない。
    base=a[(a.model=='A_onset')&(a.correction=='baseline_question')&(a['mode']=='audio_features')]
    details=[];longsummary=[]
    for name in SETS:
        z=a[(a.model==name)&(a.correction=='baseline_question')&(a['mode']=='audio_features')]
        joined=base.merge(z,on=['evaluation','participant_id','question_id','true_label'],suffixes=('_base','_new'))
        joined=joined.merge(d[['participant_id','question_id',ON,'speech_rate','articulation_rate','pause_ratio','filler_rate','f0_cv','active_db_sd']],on=['participant_id','question_id'])
        joined['case']=np.where((joined.true_label=='高')&(joined.predicted_base=='低'),'high_as_low',np.where((joined.true_label=='低')&(joined.predicted_base=='高'),'low_as_high','other'))
        joined['new_correct']=joined.predicted_new==joined.true_label;joined['model']=name
        details.append(joined[joined['case']!='other'])
        for ev,g in joined[joined.long_onset_base].groupby('evaluation'):
            c=(g.predicted_new==g.true_label).astype(int)-(g.predicted_base==g.true_label).astype(int)
            units=g.assign(delta=c).groupby('participant_id').delta.agg(['sum','count']);idx=rng.integers(0,len(units),(5000,len(units)))
            delta_samples=units['sum'].to_numpy()[idx].sum(axis=1)/units['count'].to_numpy()[idx].sum(axis=1)
            ci=np.quantile(delta_samples,[.025,.975])
            longsummary.append(dict(evaluation=ev,model=name,answers=len(g),participants=g.participant_id.nunique(),baseline_accuracy=(g.predicted_base==g.true_label).mean(),new_accuracy=g.new_correct.mean(),improved=int((c==1).sum()),worsened=int((c==-1).sum()),delta_ci_low=ci[0],delta_ci_high=ci[1]))
    pd.concat(details).to_csv(OUT/'extreme_error_cases.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(longsummary).to_csv(OUT/'long_onset_comparisons.csv',index=False,encoding='utf-8-sig')
    descriptive(d,rng)
    (OUT/'analysis_settings.json').write_text(json.dumps(dict(models=SETS,labels=list(m.LABELS),C=.1,selection='none; all fixed candidates reported',seed=20261022,bootstrap=5000,main_evaluation='participant; all six answers held out',
        long_definition='raw onset > training answer 75th percentile',features_input_hash=m.sha256(OUT/'answer_features_168.csv'),limitations=['all existing participants previously explored','answer labels inherited from participant','no causal identification']),ensure_ascii=False,indent=2))
def descriptive(d,rng):
    cols=list(dict.fromkeys([*SETS['E_combined'],'articulation_rate','pause_mean','pause_max','pause_total','pause_count','repeat_rate','f0_hz_mean','f0_hz_std','duration','span','normal_'+ON]))
    means=d.groupby(['participant_id','cohort','true_label','test_score'])[cols].mean().reset_index();means.to_csv(OUT/'participant_means.csv',index=False,encoding='utf-8-sig')
    cor=[];partial=[]
    for cohort,g in [('old20',means[means.cohort=='old20']),('new8',means[means.cohort=='new8']),('all28',means)]:
        for x,y in [(f,'test_score') for f in cols if not f.startswith('normal_')]+[(ON,f) for f in ['speech_rate','pause_ratio','filler_rate']]:
            z=g[[x,y]].dropna();xx=rankdata(z[x]);yy=rankdata(z[y]);xx-=xx.mean();yy-=yy.mean();den=np.linalg.norm(xx)*np.linalg.norm(yy)
            if den==0:continue
            rho=xx@yy/den;perms=np.array([rng.permutation(yy) for _ in range(9999)]);pv=(1+(np.abs(perms@xx/den)>=abs(rho)-1e-12).sum())/10000
            bs=[]
            for _ in range(2000):
                ids=rng.integers(0,len(z),len(z));a=z[x].to_numpy()[ids];b=z[y].to_numpy()[ids]
                if len(np.unique(a))>1 and len(np.unique(b))>1:bs.append(spearmanr(a,b).statistic)
            lo,hi=np.quantile(bs,[.025,.975]);cor.append(dict(cohort=cohort,x=x,y=y,n=len(z),rho=rho,p=pv,ci_low=lo,ci_high=hi))
        for adjustment in ['duration','duration_baseline_cohort']:
            zz=g.dropna(subset=[ON,'duration','normal_'+ON]);x=rankdata(zz[ON]);y=rankdata(zz.test_score)
            cs=[np.ones(len(zz)),rankdata(zz.duration)]
            if adjustment=='duration_baseline_cohort':
                cs.append(rankdata(zz['normal_'+ON]));
                if zz.cohort.nunique()>1:cs.append(zz.cohort.eq('new8').to_numpy(float))
            c=np.array(cs).T;res=lambda v:v-c@np.linalg.lstsq(c,v,rcond=None)[0]
            rx=res(x);ry=res(y);rho=np.corrcoef(rx,ry)[0,1];fit=y-ry;exceed=0
            for _ in range(9999):
                rr=res(fit+rng.permutation(ry));exceed+=abs(np.corrcoef(rx,rr)[0,1])>=abs(rho)
            partial.append(dict(cohort=cohort,controls=adjustment,n=len(zz),partial_rank_rho=rho,freedman_lane_p=(exceed+1)/10000))
    cor=pd.DataFrame(cor);cor['q_all']=bh(cor.p);cor.to_csv(OUT/'correlations.csv',index=False,encoding='utf-8-sig');pd.DataFrame(partial).to_csv(OUT/'partial_correlations.csv',index=False,encoding='utf-8-sig')
    f=SETS['E_combined'];matrix=means[f].corr(method='spearman');matrix.to_csv(OUT/'feature_intercorrelations.csv',encoding='utf-8-sig')
    arr=means[f].fillna(means[f].median()).to_numpy();vif=[]
    for j,col in enumerate(f):
        x=np.c_[np.ones(len(arr)),np.delete(arr,j,axis=1)];y=arr[:,j];res=y-x@np.linalg.lstsq(x,y,rcond=None)[0];vif.append(dict(feature=col,VIF=((y-y.mean())**2).sum()/max((res**2).sum(),1e-12)))
    pd.DataFrame(vif).to_csv(OUT/'vif.csv',index=False)
    # 長潜時群は学習用の診断ではない記述解析。群の定義を固定し、参加者数も示す。
    q=d.groupby('question_id')[ON].transform(lambda x:x.quantile(.75));long=d[d[ON]>q]
    rows=[]
    for label,g in long.groupby('true_label'):
        pm=g.groupby('participant_id')[f].mean()
        rows.append(dict(label=label,n_answers=len(g),n_participants=len(pm),**{col:float(pm[col].median()) for col in f}))
    pd.DataFrame(rows).to_csv(OUT/'long_onset_group_descriptions.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':main()
