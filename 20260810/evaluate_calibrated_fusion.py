#!/usr/bin/env python3
"""順序音声/名義音声の重みと閾値を内側LOPOだけで校正する。"""
import csv,itertools,json,math,re
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;LABELS=['低','中','高'];NUM={'低':1.,'中':2.,'高':3.}
FEAT=['0.5秒超ポーズ数','最初の発話開始位置割合'];CS=(.01,.1,1.);WEIGHTS=(0.,.25,.5,.75,1.);LOWS=np.arange(1.2,1.81,.1);HIGHS=np.arange(1.8,2.61,.1)
def read(p,e='utf-8-sig'):
 with open(p,encoding=e,newline='') as f:return list(csv.DictReader(f))
def pid(s):return re.sub(r'_q\d+.*$','',Path(s).stem,re.I)
def mod(c):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=3000,random_state=42))
def load():
 raw=read(ROOT/'0618_features.csv');g=defaultdict(list)
 for r in raw:g[pid(r['ファイル名'])].append(r)
 text={r['participant_id']:r for r in read(HERE/'corrected_comprehension_results_Perovskite_db.csv')};out=[]
 for p,rs in sorted(g.items()):
  x={'participant_id':p,'true_label':text[p]['true_label'],'language':float(text[p]['language_score'])}
  for f in FEAT:x[f]=np.mean([float(r[f]) for r in rs])
  out.append(x)
 return out
def audio(train,test,c,kind):
 x=np.array([[r[f] for f in FEAT] for r in train]);y=np.array([r['true_label'] for r in train]);xt=[[test[f] for f in FEAT]]
 if kind=='nominal':
  m=mod(c);m.fit(x,y);return NUM[m.predict(xt)[0]]
 ps=[];yn=np.array([NUM[v] for v in y])
 for cut in (1,2):m=mod(c);m.fit(x,(yn>cut).astype(int));ps.append(m.predict_proba(xt)[0,1])
 p1,p2=ps
 if p2>p1:p1=p2=(p1+p2)/2
 return float(1+p1+p2)
def lab(v,lo,hi):return '低' if v<=lo else '中' if v<=hi else '高'
def select(data,train,kind):
 best=None
 for c in CS:
  scores=[];truth=[]
  for held in train:
   tr=[data[i] for i in train if i!=held];scores.append(audio(tr,data[held],c,kind));truth.append(data[held]['true_label'])
  for w in WEIGHTS:
   fused=[(1-w)*data[i]['language']+w*a for i,a in zip(train,scores)]
   for lo in LOWS:
    for hi in HIGHS:
     if hi<=lo+.2:continue
     p=[lab(v,lo,hi) for v in fused];mf=f1_score(truth,p,labels=LABELS,average='macro',zero_division=0);acc=accuracy_score(truth,p);key=(mf,acc,-abs(w-.5),-abs(lo-1.5)-abs(hi-2.2),-abs(math.log10(c)+1))
     if best is None or key>best[0]:best=(key,c,w,float(lo),float(hi),mf,acc)
 return best[1:]
def nested(data,kind):
 out=[]
 for held,t in enumerate(data):
  idx=[i for i in range(20) if i!=held];c,w,lo,hi,mf,acc=select(data,idx,kind);a=audio([data[i] for i in idx],t,c,kind);f=(1-w)*t['language']+w*a;p=lab(f,lo,hi)
  out.append({'method':kind,'participant_id':t['participant_id'],'true_label':t['true_label'],'prediction':p,'correct':p==t['true_label'],'language_score':t['language'],'audio_score':a,'fused_score':f,'selected_C':c,'selected_audio_weight':w,'selected_low':lo,'selected_high':hi,'inner_macro_f1':mf,'inner_accuracy':acc})
 return out
def met(rs):
 y=[r['true_label'] for r in rs];p=[r['prediction'] for r in rs];return {'correct':sum(a==b for a,b in zip(y,p)),'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 d=load();res={k:nested(d,k) for k in ('nominal','ordinal')};rows=sum(res.values(),[])
 with (HERE/'calibrated_fusion_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 r={'protocol':'outer LOPO; inner LOPO selects C, audio weight, low/high boundaries by macro-F1; fixed two audio features; corrected text','results':{k:met(v) for k,v in res.items()}}
 (HERE/'calibrated_fusion_report.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(r,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
