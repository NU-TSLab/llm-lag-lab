#!/usr/bin/env python3
"""6音声の特徴量平均方式と、個別分類後スコア平均方式をNested LOPOで比較する。"""
from pathlib import Path
import itertools,sys
import numpy as np,pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import confusion_matrix
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from train_audio_classifier import RAW_FEATURE_COLUMNS,FEATURE_COLUMNS,participant_id_from_filename,read_score_csv
OUT=ROOT/'20260728/results/audio_per_utterance_average';OUT.mkdir(parents=True,exist_ok=True)
LABELS=['低','中','高'];L2S={'低':1.0,'中':2.0,'高':3.0}
def make_model(C):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=C,max_iter=5000,class_weight='balanced',solver='lbfgs',random_state=42))
def average_label(score):return '低' if score<=1.5 else '中' if score<=2.5 else '高'
def integrated_label(score):return '低' if score<=1.3 else '中' if score<=2.2 else '高'
raw=pd.read_csv(ROOT/'0618_features.csv',encoding='utf-8-sig');x=raw[RAW_FEATURE_COLUMNS].apply(pd.to_numeric,errors='coerce');x.columns=FEATURE_COLUMNS;data=pd.concat([raw[['ファイル名']].copy(),x],axis=1);data['participant_id']=data['ファイル名'].map(participant_id_from_filename);scores=read_score_csv(ROOT/'score.csv')[['participant_id','score_cluster']];data=data.merge(scores,on='participant_id',validate='many_to_one');participants=np.array(sorted(data.participant_id.unique()));participant_y=scores.set_index('participant_id').loc[participants,'score_cluster'].to_numpy();configs=[(cols,C) for size in (1,2) for cols in itertools.combinations(FEATURE_COLUMNS,size) for C in (.01,.1,1.0)]
records=[]
for fold,(outer_train_p,outer_test_p) in enumerate(LeaveOneGroupOut().split(participants,participant_y,participants),1):
 train_ids=participants[outer_train_p];test_id=participants[outer_test_p][0];inner_y=participant_y[outer_train_p];best=None
 for cols,C in configs:
  inner_pred=[]
  for inner_train_p,inner_test_p in LeaveOneGroupOut().split(train_ids,inner_y,train_ids):
   tr_ids=train_ids[inner_train_p];te_id=train_ids[inner_test_p][0];tr=data.participant_id.isin(tr_ids);te=data.participant_id.eq(te_id);m=make_model(C);m.fit(data.loc[tr,list(cols)],data.loc[tr,'score_cluster']);labels=m.predict(data.loc[te,list(cols)]);avg=float(np.mean([L2S[z] for z in labels]));inner_pred.append(average_label(avg))
  correct=int((np.array(inner_pred)==inner_y).sum());key=(correct,-len(cols),-abs(np.log10(C)+1))
  if best is None or key>best[0]:best=(key,cols,C)
 _,cols,C=best;tr=data.participant_id.isin(train_ids);te=data.participant_id.eq(test_id);m=make_model(C);m.fit(data.loc[tr,list(cols)],data.loc[tr,'score_cluster']);utterance_labels=m.predict(data.loc[te,list(cols)]);utterance_scores=[L2S[z] for z in utterance_labels];avg_score=float(np.mean(utterance_scores));pred=average_label(avg_score);true=participant_y[outer_test_p][0]
 records.append({'participant_id':test_id,'true_label':true,'audio_average_score':avg_score,'audio_average_prediction':pred,'correct':pred==true,'utterance_predictions':'|'.join(utterance_labels),'utterance_scores':'|'.join(str(int(z)) for z in utterance_scores),'n_utterances':len(utterance_scores),'features':'|'.join(cols),'C':C,'inner_correct':best[0][0],'inner_total':len(train_ids)})
 print(f'{fold}/20 {test_id} true={true} utterance={list(utterance_labels)} avg={avg_score:.3f} pred={pred}')
out=pd.DataFrame(records);out.to_csv(OUT/'participant_results.csv',index=False,encoding='utf-8-sig')
summary=[]
cm=confusion_matrix(out.true_label,out.audio_average_prediction,labels=LABELS);summary.append({'database':'common','method':'音声個別分類後平均','correct':int(out.correct.sum()),'total':len(out),'accuracy':float(out.correct.mean()),'mid_correct':int(((out.true_label=='中')&(out.audio_average_prediction=='中')).sum()),'confusion_matrix_low_mid_high':str(cm.tolist())})
for db in ('Perovskite_db','Perovskite_db_ja'):
 base=pd.read_csv(ROOT/f'20260728/results/comprehension_lopo_results_{db}.csv',encoding='utf-8-sig');g=base.merge(out[['participant_id','audio_average_score','audio_average_prediction']],on='participant_id',validate='one_to_one');g['new_language_audio_score']=g.language_score*.5+g.audio_average_score*.5;g['new_language_audio']=g.new_language_audio_score.map(integrated_label);g.to_csv(OUT/f'integrated_results_{db}.csv',index=False,encoding='utf-8-sig')
 for col,name in [('audio_only','現行音声・特徴量平均後分類'),('audio_average_prediction','音声・個別分類後平均'),('language_audio','現行三情報'),('new_language_audio','個別音声平均による三情報')]:
  cm=confusion_matrix(g.true_label,g[col],labels=LABELS);summary.append({'database':db,'method':name,'correct':int((g.true_label==g[col]).sum()),'total':len(g),'accuracy':float((g.true_label==g[col]).mean()),'mid_correct':int(((g.true_label=='中')&(g[col]=='中')).sum()),'confusion_matrix_low_mid_high':str(cm.tolist())})
s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig');print(s.to_string(index=False))
