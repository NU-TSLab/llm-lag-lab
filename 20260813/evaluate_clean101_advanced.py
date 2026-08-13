#!/usr/bin/env python3
"""101回答で堅牢集約・質問別特徴・直接統合・安全ゲートをnested LOPO比較する。"""
from __future__ import annotations
import csv,json,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.svm import SVC

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;LABELS=['低','中','高'];L2I={x:i for i,x in enumerate(LABELS)}
F=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
def read(p,e='utf-8-sig'):
 with open(p,encoding=e,newline='') as f:return list(csv.DictReader(f))
def pid(n):return re.sub(r'_q\d+.*$','',Path(n).stem,flags=re.I)
def qno(n):return int(re.search(r'_q(\d+)',Path(n).stem,re.I).group(1))
def load():
 use={r['audio_file'] for r in read(ROOT/'20260811/provisional_response_level_usable.csv')};text={r['participant_id']:r for r in read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')};g=defaultdict(dict)
 for r in read(ROOT/'0618_features.csv'):
  n=Path(r['ファイル名']).name
  if n in use:g[pid(n)][qno(n)]=np.array([float(r[f]) for f in F])
 d=[]
 for p in sorted(text):
  t=text[p];d.append({'participant_id':p,'true_label':t['true_label'],'language':float(t['language_score']),'sentence':float(t['sentence_score']),'vocabulary':float(t['vocabulary_score']),'text_prediction':t['language'],'q':g[p]})
 assert sum(len(x['q']) for x in d)==101;return d
def avec(r,kind):
 x=np.stack(list(r['q'].values()));mean=x.mean(0);med=np.median(x,0);std=x.std(0);q25=np.percentile(x,25,0);q75=np.percentile(x,75,0)
 if kind=='mean2':return mean[[1,5]]
 if kind=='mean7':return mean
 if kind=='median7':return med
 if kind=='robust14':return np.r_[med,q75-q25]
 if kind=='meanstd14':return np.r_[mean,std]
 if kind=='question42':return np.concatenate([r['q'].get(q,np.full(7,np.nan)) for q in range(1,7)])
 if kind=='questionmask48':return np.r_[np.concatenate([r['q'].get(q,np.full(7,np.nan)) for q in range(1,7)]),[q in r['q'] for q in range(1,7)]]
 raise ValueError(kind)
def vec(r,features):
 kind,mode=features;a=avec(r,kind)
 if mode=='audio':return a
 if mode=='language_audio':return np.r_[[r['language']],a]
 if mode=='text2_audio':return np.r_[[r['sentence'],r['vocabulary']],a]
 raise ValueError(mode)
def factory(name):
 if name.startswith('logistic'):
  c=float(name.split('_')[1]);return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42))
 if name.startswith('ridge'):
  a=float(name.split('_')[1]);return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RobustScaler(),RidgeClassifier(alpha=a,class_weight='balanced'))
 if name.startswith('lda'):
  shrink=float(name.split('_')[1]);return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage=shrink))
 if name.startswith('svm'):
  c=float(name.split('_')[1]);return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RobustScaler(),SVC(C=c,kernel='linear',class_weight='balanced',probability=True,random_state=42))
 if name.startswith('extra'):
  leaf=int(name.split('_')[1]);return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),ExtraTreesClassifier(n_estimators=300,min_samples_leaf=leaf,class_weight='balanced',max_features='sqrt',random_state=42))
 raise ValueError(name)
MODELS=['logistic_.03','logistic_.1','logistic_.3','ridge_1','lda_.3','svm_.1']
AUDIO_KINDS=['mean2','mean7','median7','robust14','meanstd14','questionmask48']
def fitpred(train,test,features,model):
 m=factory(model);m.fit(np.stack([vec(r,features) for r in train]),[r['true_label'] for r in train]);return m.predict([vec(test,features)])[0]
def met(rows,key='prediction'):
 y=[r['true_label'] for r in rows];p=[r[key] for r in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def inner_score(train,features,model):
 out=[]
 for i,t in enumerate(train):out.append({'true_label':t['true_label'],'prediction':fitpred([r for j,r in enumerate(train) if j!=i],t,features,model)})
 return met(out)
def configs(mode):return [((k,mode),m) for k in AUDIO_KINDS for m in MODELS]
def nested(data,mode):
 rows=[]
 for h,t in enumerate(data):
  train=[r for i,r in enumerate(data) if i!=h];best=None
  for features,model in configs(mode):
   try:s=inner_score(train,features,model)
   except Exception:continue
   dim=len(vec(train[0],features));key=(s['macro_f1'],s['accuracy'],-dim,model.startswith('logistic'),features[0]=='mean2')
   if best is None or key>best[0]:best=(key,features,model,s)
  _,features,model,s=best;pred=fitpred(train,t,features,model);rows.append({'participant_id':t['participant_id'],'true_label':t['true_label'],'text_prediction':t['text_prediction'],'prediction':pred,'correct':pred==t['true_label'],'selected_features':'|'.join(features),'selected_model':model,'inner_macro_f1':s['macro_f1'],'inner_accuracy':s['accuracy']});print(mode,h+1,'/20',flush=True)
 return rows
def fixed_oof(data,features,model):
 out=[]
 for h,t in enumerate(data):out.append({'participant_id':t['participant_id'],'true_label':t['true_label'],'text_prediction':t['text_prediction'],'prediction':fitpred([r for i,r in enumerate(data) if i!=h],t,features,model)})
 return out
def main():
 d=load();nested_results={m:nested(d,m) for m in ('audio','language_audio','text2_audio')};fixed={}
 # 固定候補の外側LOPOは探索的分析として全候補を記録する（Nested結果と区別）。
 for mode in ('audio','language_audio','text2_audio'):
  for f,m in configs(mode):
   try:r=fixed_oof(d,f,m);fixed['|'.join(f)+'|'+m]=met(r)
   except Exception:pass
 best_fixed=max(fixed,key=lambda k:(fixed[k]['macro_f1'],fixed[k]['accuracy']))
 rows=[]
 for mode,rs in nested_results.items():
  for r in rs:rows.append({'method':mode,**r})
 with (HERE/'clean101_advanced_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 report={'protocol':'outer participant LOPO; inner LOPO selects aggregation/model; only 101 provisional-use answers; fold-local imputation/scaling; corrected text fixed','nested_results':{m:met(r) for m,r in nested_results.items()},'nested_selections':{m:Counter(x['selected_features']+'|'+x['selected_model'] for x in r) for m,r in nested_results.items()},'exploratory_fixed_candidates':fixed,'best_exploratory_fixed':best_fixed,'best_exploratory_fixed_metrics':fixed[best_fixed]}
 (HERE/'clean101_advanced_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');plot(report);print(json.dumps({k:v for k,v in report.items() if k!='exploratory_fixed_candidates'},ensure_ascii=False,indent=2,default=float))
def plot(r):
 plt.rcParams['font.family']='Noto Sans CJK JP';items=[('音声のみ','audio'),('言語スコア＋音声','language_audio'),('文章・語彙＋音声','text2_audio')];fig,ax=plt.subplots(1,3,figsize=(11,3.7))
 for a,(title,key) in zip(ax,items):
  m=r['nested_results'][key];cm=np.array(m['confusion_matrix']);a.imshow(cm,cmap='Blues',vmin=0,vmax=7)
  for i in range(3):
   for j in range(3):a.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=13)
  a.set_xticks(range(3),LABELS);a.set_yticks(range(3),LABELS);a.set_xlabel('推定');a.set_ylabel('正解');a.set_title(f"{title}\nAcc {m['accuracy']:.0%} / F1 {m['macro_f1']:.3f}")
 fig.tight_layout();fig.savefig(HERE/'clean101_advanced_confusions.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
