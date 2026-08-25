#!/usr/bin/env python3
"""固定多数決とGaussian NBの不一致補正を、外側を見ない内側LOPOで選択する。"""
from __future__ import annotations
import csv,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import tune_until_100_percent as tune
base=tune.base;L=base.LABELS
SPECS=[('none','mean','text2_audio','svm_0.1'),('none','mean','audio','svm_0.1'),('none','median','text2_audio','ridge_1.0')]
def locked(train,test):
 v=[base.fit_predict(train,test,s) for s in SPECS];c=Counter(v);return max(L,key=lambda z:(c[z],-L.index(z)))
def gnb(X,y,tr,te):
 m=make_pipeline(SimpleImputer(strategy='median'),GaussianNB(var_smoothing=.1));m.fit(X[tr,:10],y[tr]);return m.predict(X[te,:10])[0]
def met(y,p):return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=L,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=L).tolist()}
def apply(rule,a,b):
 if rule=='locked':return a
 if rule=='gnb':return b
 x,y=rule.split('->');return b if a==x and b==y else a
def main():
 data=base.load_data();X,y,ids,_,_=tune.load_matrix(0);rules=['locked','gnb']+[f'{a}->{b}' for a in L for b in L if a!=b];out=[]
 for test in range(len(y)):
  outer=np.array([i for i in range(len(y)) if i!=test]);cal=[]
  for val in outer:
   tr=np.array([i for i in outer if i!=val]);cal.append((val,locked([data[i] for i in tr],data[val]),gnb(X,y,tr,np.array([val]))))
  scored=[]
  for rule in rules:
   pred=[apply(rule,a,b) for _,a,b in cal];m=met(y[outer],pred);scored.append((m['macro_f1'],m['accuracy'],rule=='locked',rule))
  rule=max(scored)[3];a=locked([data[i] for i in outer],data[test]);b=gnb(X,y,outer,np.array([test]));p=apply(rule,a,b)
  out.append({'participant_id':ids[test],'true_label':y[test],'locked_prediction':a,'gnb_prediction':b,'selected_rule':rule,'prediction':p,'correct':p==y[test]})
 m=met(y,[r['prediction'] for r in out]);report={'protocol':'outer participant LOPO; correction rule selected only by inner participant LOPO','metrics':m,'rule_counts':dict(Counter(r['selected_rule'] for r in out)),'privacy':'local-only'}
 with (HERE/'nested_gnb_correction_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 (HERE/'nested_gnb_correction_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
