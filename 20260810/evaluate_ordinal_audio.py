#!/usr/bin/env python3
"""音声を累積ロジット型の順序回帰として完全ネストLOPO評価する。"""
from __future__ import annotations
import csv,itertools,json,math,re
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score,mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
LABELS=['低','中','高'];NUM={'低':1,'中':2,'高':3}
RAW=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
C_VALUES=(.01,.1,1.); SUBSETS=[('0.5秒超ポーズ数','最初の発話開始位置割合')]
def read(path,enc='utf-8-sig'):
 with open(path,encoding=enc,newline='') as f:return list(csv.DictReader(f))
def pid(name):return re.sub(r'_q\d+.*$','',Path(name).stem,flags=re.I)
def binary(c):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=3000,random_state=42))
def fit_predict(train_x,train_y,test_x,c):
 y=np.asarray([NUM[x] for x in train_y]);p=[]
 for cut in (1,2):
  m=binary(c);m.fit(train_x,(y>cut).astype(int));p.append(float(m.predict_proba(test_x)[0,1]))
 p1,p2=p
 # 独立二値モデルの順序違反 P(Y>中)>P(Y>低) を単調化する。
 if p2>p1:p1=p2=(p1+p2)/2
 probs=np.array([1-p1,p1-p2,p2]);probs=np.clip(probs,0,1);probs/=probs.sum()
 expected=float(probs@[1,2,3]);argmax=LABELS[int(np.argmax(probs))]
 threshold='低' if expected<=1.5 else '中' if expected<=2.5 else '高'
 return {'p_low':probs[0],'p_mid':probs[1],'p_high':probs[2],'score':expected,'argmax':argmax,'threshold':threshold}
def load_data():
 raw=read(ROOT/'0618_features.csv');labels=read(ROOT/'score.csv','cp932');lab={r[list(r)[0]].strip():r[list(r)[2]].strip() for r in labels};groups={}
 for r in raw:groups.setdefault(pid(r['ファイル名']),[]).append(r)
 corrected=read(HERE/'corrected_comprehension_results_Perovskite_db.csv');text={r['participant_id']:float(r['language_score']) for r in corrected}
 out=[]
 for p,rs in sorted(groups.items()):
  x={'participant_id':p,'true_label':lab[p],'language_score':text[p]}
  for f in RAW:x[f]=float(np.mean([float(r[f]) for r in rs]))
  out.append(x)
 assert len(out)==20
 return out
def pred_label(score,lo,hi):return '低' if score<=lo else '中' if score<=hi else '高'
def inner_predictions(data,indices,features,c,mode):
 truth=[];pred=[]
 for held in indices:
  tr=[i for i in indices if i!=held];res=fit_predict([[data[i][f] for f in features] for i in tr],[data[i]['true_label'] for i in tr],[[data[held][f] for f in features]],c)
  if mode=='fusion':out=pred_label(.5*data[held]['language_score']+.5*res['score'],1.3,2.2)
  else:out=res[mode]
  truth.append(data[held]['true_label']);pred.append(out)
 return truth,pred
def choose(data,train,mode):
 best=None
 for features in SUBSETS:
  for c in C_VALUES:
   y,p=inner_predictions(data,train,features,c,mode);macro=f1_score(y,p,labels=LABELS,average='macro',zero_division=0);acc=accuracy_score(y,p);mae=mean_absolute_error([NUM[x] for x in y],[NUM[x] for x in p]);key=(macro,acc,-mae,-len(features),-abs(math.log10(c)+1))
   if best is None or key>best[0]:best=(key,features,c,macro,acc,mae)
 return best[1:]
def nested(data,mode):
 rows=[]
 for held,test in enumerate(data):
  train=[i for i in range(len(data)) if i!=held];features,c,macro,acc,mae=choose(data,train,mode);res=fit_predict([[data[i][f] for f in features] for i in train],[data[i]['true_label'] for i in train],[[test[f] for f in features]],c)
  prediction=pred_label(.5*test['language_score']+.5*res['score'],1.3,2.2) if mode=='fusion' else res[mode]
  rows.append({'method':mode,'participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':prediction,'correct':prediction==test['true_label'],'ordinal_score':res['score'],'p_low':res['p_low'],'p_mid':res['p_mid'],'p_high':res['p_high'],'language_score':test['language_score'],'selected_features':'|'.join(features),'selected_C':c,'inner_macro_f1':macro,'inner_accuracy':acc,'inner_mae':mae})
  print(f'{mode} {held+1}/20',flush=True)
 return rows
def nested_all(data):
 modes=('argmax','threshold','fusion');results={m:[] for m in modes}
 for held,test in enumerate(data):
  train=[i for i in range(len(data)) if i!=held];best={m:None for m in modes}
  for features in SUBSETS:
   for c in C_VALUES:
    inner_res=[]
    for inner_held in train:
     tr=[i for i in train if i!=inner_held]
     inner_res.append((inner_held,fit_predict([[data[i][f] for f in features] for i in tr],[data[i]['true_label'] for i in tr],[[data[inner_held][f] for f in features]],c)))
    y=[data[i]['true_label'] for i,_ in inner_res]
    for mode in modes:
     p=[]
     for i,res in inner_res:p.append(pred_label(.5*data[i]['language_score']+.5*res['score'],1.3,2.2) if mode=='fusion' else res[mode])
     macro=f1_score(y,p,labels=LABELS,average='macro',zero_division=0);acc=accuracy_score(y,p);mae=mean_absolute_error([NUM[x] for x in y],[NUM[x] for x in p]);key=(macro,acc,-mae,-len(features),-abs(math.log10(c)+1))
     if best[mode] is None or key>best[mode][0]:best[mode]=(key,features,c,macro,acc,mae)
  for mode in modes:
   _,features,c,macro,acc,mae=best[mode];res=fit_predict([[data[i][f] for f in features] for i in train],[data[i]['true_label'] for i in train],[[test[f] for f in features]],c)
   prediction=pred_label(.5*test['language_score']+.5*res['score'],1.3,2.2) if mode=='fusion' else res[mode]
   results[mode].append({'method':mode,'participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':prediction,'correct':prediction==test['true_label'],'ordinal_score':res['score'],'p_low':res['p_low'],'p_mid':res['p_mid'],'p_high':res['p_high'],'language_score':test['language_score'],'selected_features':'|'.join(features),'selected_C':c,'inner_macro_f1':macro,'inner_accuracy':acc,'inner_mae':mae})
  print(f'outer {held+1}/20',flush=True)
 return results
def metrics(rows):
 y=[r['true_label'] for r in rows];p=[r['prediction'] for r in rows]
 return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'ordinal_mae':mean_absolute_error([NUM[x] for x in y],[NUM[x] for x in p]),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 data=load_data();results=nested_all(data);allrows=[r for rs in results.values() for r in rs]
 with (HERE/'ordinal_audio_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 current=json.loads((HERE/'../20260807/full_evaluation_report.json').resolve().read_text(encoding='utf-8'))['baseline_5methods']['音声情報のみ']
 output={'protocol':'outer LOPO; two interpretable features fixed in advance (pause count >0.5 sec, response-start position); inner LOPO selects C by macro-F1; cumulative binary logistic thresholds Y>low and Y>mid; corrected text used for fusion','current_nominal_audio':current,'ordinal':{m:metrics(rs) for m,rs in results.items()}}
 (HERE/'ordinal_audio_report.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(output,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
