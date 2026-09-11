#!/usr/bin/env python3
"""固定仕様で手順1～6を実施: 3/7音声特徴、人工増量、Nested LOPO、統計比較。"""
from __future__ import annotations
import json,re
from collections import Counter
from math import comb,sqrt
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score,precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
LABELS=np.array(['低','中','高']);CS=(.03,.1,.3,1.)
F7=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
F3=['MFCC7_標準偏差','MFCC11_最小','沈黙時間割合']

def pid(name):return re.sub(r'_q\d+.*$','',Path(str(name)).stem,flags=re.I)
def clf(c):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42))
def metrics(y,p):
 pr,rc,f1,_=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
 return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'correct':int(np.sum(y==p)),'total':len(y),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'per_class':{str(l):{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f1[i])} for i,l in enumerate(LABELS)}}
def wilson(k,n,z=1.95996398454):
 d=1+z*z/n;c=(k+z*z/2)/n/d;h=z*sqrt(k*(n-k)/n**3+z*z/(4*n*n))/d;return [c-h,c+h]
def fit_predict(train_views,train_y,test_x,c):
 m=clf(c);m.fit(np.stack(train_views),np.asarray(train_y));prob=m.predict_proba([test_x])[0];return m.predict([test_x])[0],float(prob.max())
def select_c(participants,viewfn,testfn):
 best=None
 for c in CS:
  yy=[];pp=[]
  for held,t in enumerate(participants):
   tr=[r for i,r in enumerate(participants) if i!=held];views=[];labels=[]
   for r in tr:
    vs=viewfn(r);views.extend(vs);labels.extend([r['true_label']]*len(vs))
   pred,_=fit_predict(views,labels,testfn(t),c);yy.append(t['true_label']);pp.append(pred)
  m=metrics(np.asarray(yy),np.asarray(pp));key=(m['macro_f1'],m['accuracy'],-abs(np.log10(c)+1))
  if best is None or key>best[0]:best=(key,c,m)
 return best[1],best[2]
def nested(data,viewfn,testfn,method,dataset):
 rows=[]
 for held,t in enumerate(data):
  train=[r for i,r in enumerate(data) if i!=held];c,inner=select_c(train,viewfn,testfn);views=[];labels=[]
  for r in train:
   vs=viewfn(r);views.extend(vs);labels.extend([r['true_label']]*len(vs))
  pred,conf=fit_predict(views,labels,testfn(t),c)
  rows.append({'dataset':dataset,'method':method,'participant_id':t['participant_id'],'true_label':t['true_label'],'prediction':pred,'correct':pred==t['true_label'],'confidence':conf,'selected_C':c,'inner_macro_f1':inner['macro_f1']})
 return rows
def make_data():
 text=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv',encoding='utf-8-sig').set_index('participant_id')
 raw=pd.read_csv(ROOT/'0618_features.csv',encoding='utf-8-sig');raw['participant_id']=raw['ファイル名'].map(pid);raw[F7]=raw[F7].apply(pd.to_numeric,errors='coerce')
 full=[]
 for p,g in raw.groupby('participant_id'):
  t=text.loc[p];full.append({'participant_id':p,'true_label':t.true_label,'text':np.array([t.sentence_score,t.vocabulary_score],float),'original':g[F7].mean().to_numpy(float)})
 aug=pd.read_csv(ROOT/'20260825/augmented_feature_cache.csv',encoding='utf-8-sig');clean=[]
 for p,g in aug.groupby('participant_id'):
  t=text.loc[p];views={v:q[F7].mean().to_numpy(float) for v,q in g.groupby('variant')}
  clean.append({'participant_id':p,'true_label':t.true_label,'text':np.array([t.sentence_score,t.vocabulary_score],float),'original':views['original'],'views':views})
 return sorted(full,key=lambda r:r['participant_id']),sorted(clean,key=lambda r:r['participant_id'])
def specs(augmented=False):
 out=[]
 out.append(('text2',lambda r:[r['text']],lambda r:r['text']))
 for n,idx in [('audio3',[0,2,4]),('audio7',list(range(7)))]:
  if augmented:
   av=lambda r,idx=idx:[x[idx] for x in r['views'].values()]
  else:av=lambda r,idx=idx:[r['original'][idx]]
  at=lambda r,idx=idx:r['original'][idx]
  out.append((n,av,at))
  out.append(('text_'+n,lambda r,av=av:[np.r_[r['text'],x] for x in av(r)],lambda r,at=at:np.r_[r['text'],at(r)]))
 return out
def paired_test(rows,a,b,rng):
 A=pd.DataFrame([r for r in rows if r['method']==a]).set_index('participant_id');B=pd.DataFrame([r for r in rows if r['method']==b]).set_index('participant_id');ids=sorted(set(A.index)&set(B.index));ca=A.loc[ids].correct.to_numpy(bool);cb=B.loc[ids].correct.to_numpy(bool);delta=cb.astype(int)-ca.astype(int);imp=int(np.sum(delta==1));wor=int(np.sum(delta==-1));n=imp+wor
 p=1. if n==0 else min(1.,2*sum(comb(n,i) for i in range(min(imp,wor)+1))/2**n)
 boot=np.mean(rng.choice(delta,size=(100000,len(delta)),replace=True),axis=1)
 return {'from':a,'to':b,'improved':imp,'worsened':wor,'unchanged':int(np.sum(delta==0)),'accuracy_difference':float(delta.mean()),'mcnemar_exact_p':p,'bootstrap_95pct_ci':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))]}
def main():
 OUT.mkdir(exist_ok=True);full,clean=make_data();rows=[]
 for name,v,t in specs(False):rows+=nested(full,v,t,name,'full120_original')
 for name,v,t in specs(False):rows+=nested(clean,v,t,name,'clean101_original')
 for name,v,t in specs(True):rows+=nested(clean,v,t,name,'clean101_augmented1010')
 pred=pd.DataFrame(rows);pred.to_csv(OUT/'nested_lopo_predictions.csv',index=False,encoding='utf-8-sig')
 summary={}
 for (ds,m),g in pred.groupby(['dataset','method']):
  z=metrics(g.true_label.to_numpy(),g.prediction.to_numpy());z['accuracy_wilson_95pct']=wilson(z['correct'],z['total']);z['selected_C_counts']={str(k):int(v) for k,v in g.selected_C.value_counts().items()};summary[f'{ds}|{m}']=z
 rng=np.random.default_rng(20260911);comparisons=[]
 for ds,pairs in [('full120_original',[('text2','text_audio3'),('text2','text_audio7'),('audio3','audio7'),('text_audio3','text_audio7')]),('clean101_augmented1010',[('text2','text_audio3'),('text2','text_audio7')])]:
  subset=[r for r in rows if r['dataset']==ds]
  for a,b in pairs:comparisons.append({'dataset':ds,**paired_test(subset,a,b,rng)})
 # augmentation effect: same clean101 participant set and same features.
 for n in ['audio3','audio7','text_audio3','text_audio7']:
  combined=[r for r in rows if r['dataset'] in ('clean101_original','clean101_augmented1010') and r['method']==n]
  # rename method by dataset for paired utility
  tmp=[]
  for r in combined:tmp.append({**r,'method':'original' if r['dataset']=='clean101_original' else 'augmented'})
  comparisons.append({'dataset':'clean101_matched','feature_condition':n,**paired_test(tmp,'original','augmented',rng)})
 # Change table for interpretation.
 base=pred[(pred.dataset=='full120_original')&(pred.method=='text2')][['participant_id','true_label','prediction','correct']].rename(columns={'prediction':'text_prediction','correct':'text_correct'})
 change=base.copy()
 for n in ['text_audio3','text_audio7']:
  q=pred[(pred.dataset=='full120_original')&(pred.method==n)][['participant_id','prediction','correct']].rename(columns={'prediction':f'{n}_prediction','correct':f'{n}_correct'});change=change.merge(q,on='participant_id')
  change[f'{n}_change']=np.select([~change.text_correct&change[f'{n}_correct'],change.text_correct&~change[f'{n}_correct']],['improved','worsened'],default='unchanged')
 change.to_csv(OUT/'participant_improvement_analysis.csv',index=False,encoding='utf-8-sig')
 report={'protocol':{'outer':'participant LOPO','inner':'participant LOPO for C selection','C_grid':CS,'classifier':'median imputation + RobustScaler + balanced multinomial logistic regression','fixed_audio_features_3':F3,'fixed_audio_features_7':F7,'augmentation':'training participants use all 10 views; held participant uses original only'},'datasets':{'full120':{'responses':120,'participants':20},'clean101_augmented':{'real_responses':101,'derived_rows':1010,'participants':20}},'metrics':summary,'paired_comparisons':comparisons}
 (OUT/'final_steps_1_6_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 plt.rcParams['font.family']='Noto Serif CJK JP';items=[('full120_original','text2'),('full120_original','text_audio3'),('full120_original','text_audio7'),('clean101_augmented1010','text_audio3'),('clean101_augmented1010','text_audio7')];titles=['既存2特徴','元音声3特徴追加','元音声7特徴追加','増量3特徴追加','増量7特徴追加'];fig,axes=plt.subplots(1,5,figsize=(17,3.4))
 for ax,title,(ds,m) in zip(axes,titles,items):
  cm=np.array(summary[f'{ds}|{m}']['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=7)
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
  ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f'{title}\nAcc={summary[f"{ds}|{m}"]["accuracy"]:.0%}')
 fig.tight_layout();fig.savefig(OUT/'final_confusion_matrices.png',dpi=200);plt.close(fig)
 print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
