#!/usr/bin/env python3
from pathlib import Path
import sys,json,warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix

ROOT=Path('/home/ts-lab/LLM/LLM_Main'); OUT=ROOT/'20260914'/'text_comprehensive_audio_fusion'
sys.path.insert(0,str(ROOT/'20260914'))
from search_audio_feature_combinations import load_data,LABEL_ORDER
CS=(.03,.1,.3,1.0); KS=(1,2,3,5,7,10); ALPHAS=np.linspace(0,1,11)

def met(y,p):
 return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=[0,1,2]).tolist()}
def key(m,complexity=0):return (m['macro_f1'],m['balanced_accuracy'],m['accuracy'],-complexity)
def prep(Xtr,Xte):
 im=SimpleImputer(strategy='median');a=im.fit_transform(Xtr);b=im.transform(Xte);sc=RobustScaler();return sc.fit_transform(a),sc.transform(b)
def select_audio(Xtr,y,k,Xte):
 im=SimpleImputer(strategy='median');a=im.fit_transform(Xtr);b=im.transform(Xte);var=np.var(a,axis=0)>1e-12;a=a[:,var];b=b[:,var];names=np.asarray(Xtr.columns)[var]
 with warnings.catch_warnings(): warnings.simplefilter('ignore'); s=f_classif(a,y)[0]
 ix=np.argsort(-np.nan_to_num(s,nan=-np.inf),kind='stable')[:min(k,a.shape[1])]
 sc=RobustScaler();return sc.fit_transform(a[:,ix]),sc.transform(b[:,ix]),names[ix].tolist()
def model(kind,c):
 if kind=='lr':return LogisticRegression(C=c,class_weight='balanced',solver='lbfgs',max_iter=3000,random_state=0)
 return SVC(C=c,kernel='linear',class_weight='balanced',probability=True,random_state=0)
def aligned(m,X):
 p=m.predict_proba(X);out=np.zeros((len(X),3))
 for j,c in enumerate(m.classes_):out[:,int(c)]=p[:,j]
 return out

def inner_predictions(T,A,y,idx,mode,k,kind,c,alpha=None):
 pp=[]
 for v in idx:
  tr=[i for i in idx if i!=v]
  if mode=='text':
   x,z=prep(T.iloc[tr],T.iloc[[v]]);m=model(kind,c).fit(x,y[tr]);pr=aligned(m,z)[0]
  elif mode=='early':
   aa,ab,_=select_audio(A.iloc[tr],y[tr],k,A.iloc[[v]])
   tt,tb=prep(T.iloc[tr],T.iloc[[v]]);x=np.c_[tt,aa];z=np.c_[tb,ab];m=model(kind,c).fit(x,y[tr]);pr=aligned(m,z)[0]
  else:
   tt,tb=prep(T.iloc[tr],T.iloc[[v]]);tm=model('lr',c[0]).fit(tt,y[tr]);pt=aligned(tm,tb)[0]
   aa,ab,_=select_audio(A.iloc[tr],y[tr],k,A.iloc[[v]]);am=model('lr',c[1]).fit(aa,y[tr]);pa=aligned(am,ab)[0];pr=(1-alpha)*pt+alpha*pa
  pp.append(pr)
 return np.stack(pp)

def choose_text(T,y,tr):
 best=None
 for kind in ('lr','svm'):
  for c in CS:
   p=inner_predictions(T,None,y,tr,'text',0,kind,c);m=met(y[tr],p.argmax(1));q=(key(m),kind,c,m)
   if best is None or q[0]>best[0]:best=q
 return best[1:]
def choose_early(T,A,y,tr):
 best=None
 for k in KS:
  for kind in ('lr','svm'):
   for c in CS:
    p=inner_predictions(T,A,y,tr,'early',k,kind,c);m=met(y[tr],p.argmax(1));q=(key(m,k),k,kind,c,m)
    if best is None or q[0]>best[0]:best=q
 return best[1:]
def choose_late(T,A,y,tr):
 best=None
 text_probs={}
 for ct in CS:
  text_probs[ct]=inner_predictions(T,None,y,tr,'text',0,'lr',ct)
 audio_probs={}
 for k in KS:
  for ca in CS:
   # alpha=1 returns the audio branch; text C is irrelevant in this call.
   audio_probs[(k,ca)]=inner_predictions(T,A,y,tr,'late',k,'lr',(CS[0],ca),1.0)
 for k in KS:
  for ct in CS:
   for ca in CS:
    pt=text_probs[ct];pa=audio_probs[(k,ca)]
    for alpha in ALPHAS:
     p=(1-alpha)*pt+alpha*pa;m=met(y[tr],p.argmax(1));q=(key(m,k),k,ct,ca,float(alpha),m)
     if best is None or q[0]>best[0]:best=q
 return best[1:]

def outer_eval(T,A,y,mode):
 pred=[];fold=[]
 for test in range(len(y)):
  tr=[i for i in range(len(y)) if i!=test]
  if mode=='text':
   kind,c,im=choose_text(T,y,tr);x,z=prep(T.iloc[tr],T.iloc[[test]]);m=model(kind,c).fit(x,y[tr]);p=int(m.predict(z)[0]);sel='';params=f'{kind},C={c}'
  elif mode=='early':
   k,kind,c,im=choose_early(T,A,y,tr);aa,ab,sel=select_audio(A.iloc[tr],y[tr],k,A.iloc[[test]]);tt,tb=prep(T.iloc[tr],T.iloc[[test]]);m=model(kind,c).fit(np.c_[tt,aa],y[tr]);p=int(m.predict(np.c_[tb,ab])[0]);sel=';'.join(sel);params=f'{kind},C={c},k={k}'
  else:
   k,ct,ca,alpha,im=choose_late(T,A,y,tr);tt,tb=prep(T.iloc[tr],T.iloc[[test]]);tm=model('lr',ct).fit(tt,y[tr]);pt=aligned(tm,tb)[0];aa,ab,sel=select_audio(A.iloc[tr],y[tr],k,A.iloc[[test]]);am=model('lr',ca).fit(aa,y[tr]);pa=aligned(am,ab)[0];p=int(np.argmax((1-alpha)*pt+alpha*pa));sel=';'.join(sel);params=f'textC={ct},audioC={ca},alpha={alpha},k={k}'
  pred.append(p);fold.append({'test_index':test,'mode':mode,'parameters':params,'selected_audio_features':sel,'inner_macro_f1':im['macro_f1'],'true':int(y[test]),'pred':p})
  print(mode,test+1,'/20',flush=True)
 return np.array(pred),fold

def main():
 OUT.mkdir(parents=True,exist_ok=True);ids,y,mats,_=load_data()
 text=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv',encoding='utf-8-sig').set_index('participant_id')
 T=text.loc[ids,['sentence_score','vocabulary_score']].reset_index(drop=True)
 configs={'テキストのみ':(None,'text'),'テキスト＋音声中央値（早期融合）':('回答6件の中央値','early'),'テキスト＋音声中央値（後期融合）':('回答6件の中央値','late'),'テキスト＋通常音声差分（早期融合）':('回答平均－通常音声','early'),'テキスト＋通常音声差分（後期融合）':('回答平均－通常音声','late')}
 rows=[];folds=[];preds=pd.DataFrame({'participant_id':ids,'true_label':[LABEL_ORDER[i] for i in y]})
 for name,(rep,mode) in configs.items():
  A=None if rep is None else mats[rep].reset_index(drop=True);p,f=outer_eval(T,A,y,mode);m=met(y,p);rows.append({'method':name,**m});preds[name]=[LABEL_ORDER[i] for i in p]
  for z in f:z['method']=name;z['participant_id']=ids[z['test_index']]
  folds+=f
 pd.DataFrame(rows).to_csv(OUT/'nested_lopo_summary.csv',index=False,encoding='utf-8-sig');preds.to_csv(OUT/'participant_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(folds).to_csv(OUT/'fold_details.csv',index=False,encoding='utf-8-sig')
 (OUT/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
