#!/usr/bin/env python3
"""Evaluate a compact, theory-grounded acoustic set without outcome-driven selection."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT/'20260911/audio_inputs_feature_analysis/all_audio_features.csv'
OUT=ROOT/'20260911/theory_grounded_audio_features'
LABELS=['低','中','高']
FEATURES=['pause_over_0_5_per_minute','speech_ratio','speech_segment_seconds_mean',
          'voiced_frame_ratio','f0_robust_cv','f0_relative_change',
          'rms_cv','spectral_flux_mean','onset_per_minute']
GROUPS={
 'fluency_3':['pause_over_0_5_per_minute','speech_ratio','speech_segment_seconds_mean'],
 'prosody_3':['voiced_frame_ratio','f0_robust_cv','f0_relative_change'],
 'dynamics_3':['rms_cv','spectral_flux_mean','onset_per_minute'],
 'combined_9':FEATURES,
}

def derive(d):
 d=d.copy();eps=1e-8
 d['f0_robust_cv']=d.f0_percentile_range_hz/(d.f0_hz_median.abs()+eps)
 d['f0_relative_change']=d.f0_mean_absolute_change_hz/(d.f0_hz_median.abs()+eps)
 d['rms_cv']=d.rms_std/(d.rms_mean.abs()+eps)
 return d.replace([np.inf,-np.inf],np.nan)

def model(): return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=2000,solver='lbfgs'))
def metrics(y,p): return {'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}

def predict_lopo(data,features,participant_level=False,baseline=False,question_center=False):
 rows=[]
 for pid in sorted(data.participant_id.unique()):
  tr=data[data.participant_id!=pid].copy();te=data[data.participant_id==pid].copy()
  if baseline:
   cols=[]
   for f in features:
    c=f+'_delta_normal';tr[c]=tr[f]-tr[f+'_normal'];te[c]=te[f]-te[f+'_normal'];cols.append(c)
  else: cols=features
  if question_center and not participant_level:
   means=tr.groupby('question_id')[cols].mean()
   for c in cols:
    tr[c]=tr[c]-tr.question_id.map(means[c]);te[c]=te[c]-te.question_id.map(means[c])
  if participant_level:
   tr=tr.groupby('participant_id').agg({**{c:'mean' for c in cols},'label':'first'}).reset_index()
   te=te.groupby('participant_id').agg({**{c:'mean' for c in cols},'label':'first'}).reset_index()
  m=model();m.fit(tr[cols],tr.label);prob=m.predict_proba(te[cols]);pred=m.classes_[prob.argmax(axis=1)]
  for i,(_,r) in enumerate(te.iterrows()): rows.append({'participant_id':pid,'response_id':r.get('response_id',pid),'true_label':r.label,'predicted_label':pred[i],**{f'prob_{c}':prob[i,list(m.classes_).index(c)] for c in LABELS}})
 return pd.DataFrame(rows)

def main():
 OUT.mkdir(exist_ok=True)
 d=derive(pd.read_csv(SOURCE));a=d[d.recording_kind=='answer'].copy();n=d[d.recording_kind=='normal'].set_index('participant_id')
 score=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'score','クラスタ':'label'})
 a=a.merge(score,on='participant_id',validate='many_to_one')
 for f in FEATURES:a[f+'_normal']=a.participant_id.map(n[f])
 corr=[]
 g=a.groupby('participant_id').agg({**{f:'mean' for f in FEATURES},'score':'first'})
 for f in FEATURES:
  z=g[[f,'score']].dropna();r,p=spearmanr(z[f],z.score);corr.append({'feature':f,'spearman_rho':r,'p_unadjusted':p,'n':len(z)})
 pd.DataFrame(corr).to_csv(OUT/'grounded_feature_correlations.csv',index=False,encoding='utf-8-sig')
 all_results=[];prediction_frames=[]
 designs=[]
 for group,fs in GROUPS.items():
  designs += [(group,'answer_raw',fs,False,False,False),(group,'participant_mean',fs,True,False,False)]
 designs += [('combined_9','answer_question_centered',FEATURES,False,False,True),('combined_9','answer_normal_delta',FEATURES,False,True,False),('combined_9','participant_normal_delta',FEATURES,True,True,False)]
 for group,design,fs,part,baseline,qcenter in designs:
  pred=predict_lopo(a,fs,part,baseline,qcenter);result=metrics(pred.true_label,pred.predicted_label)
  all_results.append({'feature_group':group,'design':design,'n_features':len(fs),**{k:v for k,v in result.items() if k!='confusion_matrix'},'confusion_matrix':json.dumps(result['confusion_matrix'],ensure_ascii=False)})
  pred.insert(0,'design',design);pred.insert(0,'feature_group',group);prediction_frames.append(pred)
 pd.DataFrame(all_results).to_csv(OUT/'evaluation_results.csv',index=False,encoding='utf-8-sig')
 pd.concat(prediction_frames).to_csv(OUT/'all_predictions.csv',index=False,encoding='utf-8-sig')
 # Save the compact fluency models after held-out evaluation has been fixed.
 fluency=GROUPS['fluency_3']
 answer_model=model();answer_model.fit(a[fluency],a.label)
 participant_data=a.groupby('participant_id').agg({**{f:'mean' for f in fluency},'label':'first'}).reset_index()
 participant_model=model();participant_model.fit(participant_data[fluency],participant_data.label)
 joblib.dump({'model':answer_model,'features':fluency,'input_unit':'one_answer','labels':LABELS},OUT/'fluency3_single_answer_model.joblib')
 joblib.dump({'model':participant_model,'features':fluency,'input_unit':'mean_of_six_answers','labels':LABELS},OUT/'fluency3_six_answer_mean_model.joblib')
 coef=[]
 for unit,fitted in [('one_answer',answer_model),('six_answer_mean',participant_model)]:
  lr=fitted.named_steps['logisticregression']
  for label,values in zip(lr.classes_,lr.coef_):
   for feature,value in zip(fluency,values):coef.append({'input_unit':unit,'class':label,'feature':feature,'standardized_coefficient':value})
 pd.DataFrame(coef).to_csv(OUT/'fluency3_full_data_coefficients.csv',index=False,encoding='utf-8-sig')
 (OUT/'feature_definitions.json').write_text(json.dumps({
  'pause_over_0_5_per_minute':'0.5秒超のRMS無音区間数÷回答分数',
  'speech_ratio':'RMS閾値以上のフレームからなる発話時間÷回答時間',
  'speech_segment_seconds_mean':'連続発話区間長の平均',
  'voiced_frame_ratio':'pYIN有声判定フレーム割合',
  'f0_robust_cv':'F0の80–20百分位幅÷F0中央値',
  'f0_relative_change':'隣接する推定F0の絶対変化平均÷F0中央値',
  'rms_cv':'フレームRMS標準偏差÷RMS平均',
  'spectral_flux_mean':'隣接フレームの正規化振幅スペクトル差の平均',
  'onset_per_minute':'librosaの音響Onset検出数÷回答分数'},ensure_ascii=False,indent=2))
 print(pd.DataFrame(all_results).to_string(index=False))

if __name__=='__main__':main()
