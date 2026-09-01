#!/usr/bin/env python3
"""1010人工増量特徴から決定木なしの順序分類器を構築・監査する。"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
FEATURES=['MFCC7_標準偏差','MFCC11_最小','沈黙時間割合']
LABELS=['低','中','高'];YMAP={'低':1.,'中':2.,'高':3.}
C=10.;GAMMA=.1;GLOBAL_LOW=1.88233501022854;GLOBAL_HIGH=2.558222429545471

def model():return make_pipeline(StandardScaler(),SVR(C=C,gamma=GAMMA,kernel='rbf',epsilon=.05))
def classify(scores,lo,hi):return np.where(scores<lo,'低',np.where(scores<hi,'中','高'))
def metric(y,p):return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'correct':int(np.sum(y==p)),'total':len(y),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def optimize_thresholds(scores,y):
 vals=np.sort(np.unique(scores));cuts=np.r_[[vals[0]-.01],(vals[:-1]+vals[1:])/2,[vals[-1]+.01]];best=None
 for lo in cuts:
  for hi in cuts:
   if hi<=lo:continue
   p=classify(scores,lo,hi);m=metric(y,p);key=(m['accuracy'],m['macro_f1'],-abs(lo-1.5)-abs(hi-2.5))
   if best is None or key>best[0]:best=(key,float(lo),float(hi),m)
 return best[1:]
def loo_scores(X,y):
 out=[]
 for i in range(len(y)):
  keep=np.arange(len(y))!=i;m=model();m.fit(X[keep],y[keep]);out.append(m.predict(X[[i]])[0])
 return np.asarray(out)
def main():
 plt.rcParams['font.family']='Noto Serif CJK JP'
 raw=pd.read_csv(ROOT/'20260825/augmented_feature_cache.csv')
 labels=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')[['participant_id','true_label']].drop_duplicates()
 # 1010行を20名の独立単位へ集約。各特徴は全回答・全10変種の平均。
 data=raw.groupby('participant_id',as_index=False)[FEATURES].mean().merge(labels,on='participant_id').sort_values('participant_id').reset_index(drop=True)
 X=data[FEATURES].to_numpy(float);yt=data.true_label.to_numpy();yn=np.array([YMAP[v] for v in yt])
 scores=loo_scores(X,yn)
 conventional=classify(scores,1.5,2.5)
 retrospective=classify(scores,GLOBAL_LOW,GLOBAL_HIGH)
 # 構造は固定したまま、各外側foldの境界を外側訓練19名の内側LOOだけで決める。
 nested=[];nested_lo=[];nested_hi=[]
 for outer in range(len(data)):
  train=np.arange(len(data))!=outer;Xi=X[train];yi=yn[train];yti=yt[train]
  inner_scores=loo_scores(Xi,yi);lo,hi,_=optimize_thresholds(inner_scores,yti)
  m=model();m.fit(Xi,yi);s=m.predict(X[[outer]])[0]
  nested.append(classify(np.array([s]),lo,hi)[0]);nested_lo.append(lo);nested_hi.append(hi)
 nested=np.asarray(nested)
 result=data[['participant_id','true_label']].copy();result['lopo_ordinal_score']=scores
 result['conventional_prediction']=conventional;result['retrospective_prediction']=retrospective
 result['nested_threshold_prediction']=nested;result['nested_low_threshold']=nested_lo;result['nested_high_threshold']=nested_hi
 result.to_csv(OUT/'participant_predictions_1010_nontree.csv',index=False,encoding='utf-8-sig')
 final=model();final.fit(X,yn);joblib.dump(final,OUT/'ordinal_svr_1010.joblib')
 metadata={'data':{'derived_rows':len(raw),'real_responses':raw.audio_file.nunique(),'independent_participants':data.participant_id.nunique(),'variants':raw.variant.nunique()},'classifier':{'type':'RBF support vector regression plus two ordinal thresholds','decision_tree_used':False,'features':FEATURES,'aggregation':'mean over responses and all artificial variants per participant','C':C,'gamma':GAMMA,'epsilon':.05},'evaluations':{'prespecified_thresholds_1.5_2.5':metric(yt,conventional),'retrospective_selected_thresholds':{**metric(yt,retrospective),'low_threshold':GLOBAL_LOW,'high_threshold':GLOBAL_HIGH,'warning':'same 20 LOPO predictions used for feature/model/threshold selection; selection-biased'},'inner_calibrated_thresholds_fixed_architecture':{**metric(yt,nested),'warning':'thresholds are inner-calibrated, but architecture was identified using this dataset'}},'saved_model':str(OUT/'ordinal_svr_1010.joblib'),'deployment_thresholds':{'low':GLOBAL_LOW,'high':GLOBAL_HIGH}}
 (OUT/'results_1010_nontree.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
 fig,axes=plt.subplots(1,3,figsize=(10,3.4))
 for ax,(title,p) in zip(axes,[('通常境界',conventional),('事後調整境界',retrospective),('内側調整境界',nested)]):
  cm=confusion_matrix(yt,p,labels=LABELS);ax.imshow(cm,cmap='Blues',vmin=0,vmax=7)
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
  ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f'{title}\nAcc={accuracy_score(yt,p):.0%}')
 fig.tight_layout();fig.savefig(OUT/'confusion_matrices_1010_nontree.png',dpi=200);plt.close(fig)
 print(json.dumps(metadata,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
