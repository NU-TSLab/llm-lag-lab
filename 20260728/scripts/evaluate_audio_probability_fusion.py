#!/usr/bin/env python3
"""音声の確定ラベル統合と予測確率統合をNested LOPOで比較する。"""
from pathlib import Path
import itertools, sys
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import confusion_matrix
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from train_audio_classifier import RAW_FEATURE_COLUMNS,FEATURE_COLUMNS,participant_id_from_filename,read_score_csv
OUT=ROOT/'20260728/results/audio_probability_fusion';OUT.mkdir(parents=True,exist_ok=True)
LABELS=['低','中','高'];L2S={'低':1.0,'中':2.0,'高':3.0}
def classifier(C):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=C,max_iter=5000,class_weight='balanced',solver='lbfgs',random_state=42))
def proba_aligned(model,X):
 raw=model.predict_proba(X);classes=model.classes_;out=np.zeros((len(X),3))
 for j,label in enumerate(LABELS):
  if label in classes:out[:,j]=raw[:,list(classes).index(label)]
 return out
def label(score):return np.where(score<=1.3,'低',np.where(score<=2.2,'中','高'))
raw=pd.read_csv(ROOT/'0618_features.csv',encoding='utf-8-sig');num=raw[RAW_FEATURE_COLUMNS].apply(pd.to_numeric,errors='coerce');num.insert(0,'participant_id',raw['ファイル名'].map(participant_id_from_filename));data=num.groupby('participant_id',as_index=False)[RAW_FEATURE_COLUMNS].mean().rename(columns=dict(zip(RAW_FEATURE_COLUMNS,FEATURE_COLUMNS))).merge(read_score_csv(ROOT/'score.csv'),on='participant_id');y=data.score_cluster.to_numpy();groups=data.participant_id.to_numpy();configs=[(cols,C) for size in (1,2) for cols in itertools.combinations(FEATURE_COLUMNS,size) for C in (.01,.1,1.0)]
lang={db:pd.read_csv(ROOT/f'20260728/results/comprehension_lopo_results_{db}.csv',encoding='utf-8-sig').set_index('participant_id').loc[groups,'language_score'].to_numpy() for db in ('Perovskite_db','Perovskite_db_ja')}
records=[]
for fold,(otr,ote) in enumerate(LeaveOneGroupOut().split(data,y,groups),1):
 inner_data=data.iloc[otr];iy=y[otr];ig=groups[otr];best=None
 for cols,C in configs:
  ip=np.empty(len(iy),dtype=object)
  for itr,ite in LeaveOneGroupOut().split(inner_data,iy,ig):
   m=classifier(C);m.fit(inner_data.iloc[itr][list(cols)],iy[itr]);ip[ite]=m.predict(inner_data.iloc[ite][list(cols)])
  correct=int((ip==iy).sum());key=(correct,-len(cols),-abs(np.log10(C)+1))
  if best is None or key>best[0]:best=(key,cols,C)
 _,cols,C=best
 # inner OOF probabilities for fusion-weight selection without outer-test information
 inner_prob=np.zeros((len(iy),3));inner_hard=np.empty(len(iy),dtype=object)
 for itr,ite in LeaveOneGroupOut().split(inner_data,iy,ig):
  m=classifier(C);m.fit(inner_data.iloc[itr][list(cols)],iy[itr]);inner_prob[ite]=proba_aligned(m,inner_data.iloc[ite][list(cols)]);inner_hard[ite]=m.predict(inner_data.iloc[ite][list(cols)])
 m=classifier(C);m.fit(data.iloc[otr][list(cols)],y[otr]);outer_prob=proba_aligned(m,data.iloc[ote][list(cols)])[0];outer_hard=m.predict(data.iloc[ote][list(cols)])[0]
 prob_score=float(outer_prob@np.array([1.,2.,3.]));hard_score=L2S[outer_hard]
 for db in lang:
  # fixed current 5:5
  fixed_hard=float(lang[db][ote][0]*.5+hard_score*.5);fixed_prob=float(lang[db][ote][0]*.5+prob_score*.5)
  # choose text weight on outer-training participants only
  inner_prob_score=inner_prob@np.array([1.,2.,3.]);inner_hard_score=np.array([L2S[x] for x in inner_hard]);best_h=None;best_p=None
  for tw in np.arange(.1,1,.1):
   ph=label(lang[db][otr]*tw+inner_hard_score*(1-tw));pp=label(lang[db][otr]*tw+inner_prob_score*(1-tw))
   kh=(int((ph==iy).sum()),-abs(tw-.5));kp=(int((pp==iy).sum()),-abs(tw-.5))
   if best_h is None or kh>best_h[0]:best_h=(kh,tw)
   if best_p is None or kp>best_p[0]:best_p=(kp,tw)
  nested_h=float(lang[db][ote][0]*best_h[1]+hard_score*(1-best_h[1]));nested_p=float(lang[db][ote][0]*best_p[1]+prob_score*(1-best_p[1]))
  # weight and thresholds selected entirely within outer-training participants
  best_h_full=None;best_p_full=None
  for tw in np.arange(.1,1,.1):
   hs=lang[db][otr]*tw+inner_hard_score*(1-tw);ps=lang[db][otr]*tw+inner_prob_score*(1-tw)
   for lo in np.arange(1.0,2.01,.1):
    for hi in np.arange(round(lo+.1,1),2.61,.1):
     hpred=np.where(hs<=lo,'低',np.where(hs<=hi,'中','高'));ppred=np.where(ps<=lo,'低',np.where(ps<=hi,'中','高'))
     kh=(int((hpred==iy).sum()),-abs(tw-.5),-abs(lo-1.3)-abs(hi-2.2));kp=(int((ppred==iy).sum()),-abs(tw-.5),-abs(lo-1.3)-abs(hi-2.2))
     if best_h_full is None or kh>best_h_full[0]:best_h_full=(kh,tw,lo,hi)
     if best_p_full is None or kp>best_p_full[0]:best_p_full=(kp,tw,lo,hi)
  hfs=float(lang[db][ote][0]*best_h_full[1]+hard_score*(1-best_h_full[1]));pfs=float(lang[db][ote][0]*best_p_full[1]+prob_score*(1-best_p_full[1]))
  hfp='低' if hfs<=best_h_full[2] else '中' if hfs<=best_h_full[3] else '高';pfp='低' if pfs<=best_p_full[2] else '中' if pfs<=best_p_full[3] else '高'
  records.append({'database':db,'participant_id':groups[ote][0],'true_label':y[ote][0],'audio_hard_label':outer_hard,'audio_prob_low':outer_prob[0],'audio_prob_mid':outer_prob[1],'audio_prob_high':outer_prob[2],'audio_hard_score':hard_score,'audio_probability_score':prob_score,'language_score':lang[db][ote][0],'fixed_hard_score':fixed_hard,'fixed_hard_prediction':label(np.array([fixed_hard]))[0],'fixed_probability_score':fixed_prob,'fixed_probability_prediction':label(np.array([fixed_prob]))[0],'nested_hard_text_weight':best_h[1],'nested_hard_prediction':label(np.array([nested_h]))[0],'nested_probability_text_weight':best_p[1],'nested_probability_prediction':label(np.array([nested_p]))[0],'full_nested_hard_text_weight':best_h_full[1],'full_nested_hard_low_threshold':best_h_full[2],'full_nested_hard_high_threshold':best_h_full[3],'full_nested_hard_prediction':hfp,'full_nested_probability_text_weight':best_p_full[1],'full_nested_probability_low_threshold':best_p_full[2],'full_nested_probability_high_threshold':best_p_full[3],'full_nested_probability_prediction':pfp,'audio_features':'|'.join(cols),'audio_C':C})
 print(f'{fold}/20 {groups[ote][0]} hard={outer_hard} prob={outer_prob.round(3)}')
out=pd.DataFrame(records);out.to_csv(OUT/'participant_results.csv',index=False,encoding='utf-8-sig')
summary=[]
for db,g in out.groupby('database'):
 for col,name in [('fixed_hard_prediction','確定ラベル・固定5:5'),('fixed_probability_prediction','予測確率・固定5:5'),('nested_hard_prediction','確定ラベル・Nested重み'),('nested_probability_prediction','予測確率・Nested重み'),('full_nested_hard_prediction','確定ラベル・Nested重み＋境界'),('full_nested_probability_prediction','予測確率・Nested重み＋境界')]:
  cm=confusion_matrix(g.true_label,g[col],labels=LABELS);summary.append({'database':db,'method':name,'correct':int((g.true_label==g[col]).sum()),'total':len(g),'accuracy':float((g.true_label==g[col]).mean()),'mid_correct':int(((g.true_label=='中')&(g[col]=='中')).sum()),'confusion_matrix_low_mid_high':str(cm.tolist())})
s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig');print(s.to_string(index=False))
