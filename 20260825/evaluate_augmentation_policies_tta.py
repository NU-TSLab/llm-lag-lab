#!/usr/bin/env python3
"""個別拡張方針とtest-time augmentationをLOPOで追加検証する。"""
from __future__ import annotations
import csv,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import evaluate_artificial_audio_augmentation as base
L=base.LABELS
POL={
 'none':['original'],'gain':['original','gain_minus4','gain_plus4'],'noise':['original','noise_snr30','noise_snr20'],
 'reverb':['original','light_reverb'],'speed':['original','speed_097','speed_103'],'pitch':['original','pitch_minus05','pitch_plus05'],
 'safe':base.POLICIES['safe'],'full':base.POLICIES['full']}
SPECS={
 'text_audio_svm':('mean','text2_audio','svm_0.1'),
 'audio_svm':('mean','audio','svm_0.1'),
 'text_audio_ridge':('median','text2_audio','ridge_1.0')}
def met(rows,key='prediction'):
 y=[r['true_label'] for r in rows];p=[r[key] for r in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=L,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=L).tolist()}
def train_predict(train,test,policy,spec,tta=False):
 agg,mode,mname=spec;x=[];y=[]
 for r in train:
  for v in POL[policy]:x.append(base.vec(r,v,agg,mode));y.append(r['true_label'])
 m=base.model(mname);m.fit(np.stack(x),y)
 variants=base.VARIANTS if tta else ['original'];votes=list(m.predict(np.stack([base.vec(test,v,agg,mode) for v in variants])));c=Counter(votes);return max(L,key=lambda z:(c[z],-L.index(z)))
def oof(data,policy,spec,tta=False):
 return [{'participant_id':t['participant_id'],'true_label':t['true_label'],'prediction':train_predict([r for j,r in enumerate(data) if i!=j],t,policy,spec,tta)} for i,t in enumerate(data)]
def select_policy(train,spec,tta=False):
 best=None
 for policy in POL:
  rows=[]
  for i,t in enumerate(train):rows.append({'true_label':t['true_label'],'prediction':train_predict([r for j,r in enumerate(train) if i!=j],t,policy,spec,tta)})
  m=met(rows);key=(m['macro_f1'],m['accuracy'],policy=='none',-len(POL[policy]))
  if best is None or key>best[0]:best=(key,policy,m)
 return best[1:]
def nested(data,spec,tta=False):
 out=[]
 for i,t in enumerate(data):
  tr=[r for j,r in enumerate(data) if i!=j];policy,inner=select_policy(tr,spec,tta);p=train_predict(tr,t,policy,spec,tta);out.append({'participant_id':t['participant_id'],'true_label':t['true_label'],'prediction':p,'selected_policy':policy,'inner_macro_f1':inner['macro_f1']})
 return out
def ensemble(data,policies,tta=False):
 bases={name:oof(data,policies[name],spec,tta) for name,spec in SPECS.items()};out=[]
 for i,t in enumerate(data):
  votes=[bases[n][i]['prediction'] for n in SPECS];c=Counter(votes);p=max(L,key=lambda z:(c[z],-L.index(z)));out.append({'participant_id':t['participant_id'],'true_label':t['true_label'],'prediction':p,'votes':'|'.join(votes)})
 return out
def main():
 data=base.load_data();fixed={};nested_results={}
 for name,spec in SPECS.items():
  for policy in POL:
   for tta in (False,True):fixed[f'{name}|train={policy}|tta={tta}']=oof(data,policy,spec,tta)
  for tta in (False,True):nested_results[f'{name}|tta={tta}']=nested(data,spec,tta)
 ens={}
 # 同一方針3モデル投票
 for p in POL:
  for tta in (False,True):ens[f'ensemble|train={p}|tta={tta}']=ensemble(data,{n:p for n in SPECS},tta)
 # 20名全体で方針組合せを探索する開発上限（一般化値ではない）
 best=None
 for a in POL:
  for b in POL:
   for c in POL:
    policies=dict(zip(SPECS,(a,b,c)));rows=ensemble(data,policies,False);m=met(rows);key=(m['correct'],m['macro_f1'],-sum(len(POL[x]) for x in (a,b,c)))
    if best is None or key>best[0]:best=(key,policies,rows,m)
 outrows=[]
 for section,dct in [('fixed',fixed),('nested',nested_results),('ensemble',ens),('biased_best',{'biased_best':best[2]})]:
  for method,rs in dct.items():
   for r in rs:outrows.append({'section':section,'method':method,**r})
 fields=[]
 for r in outrows:
  for k in r:
   if k not in fields:fields.append(k)
 with (HERE/'augmentation_policy_tta_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(outrows)
 report={'protocol':'outer participant LOPO; all derived views remain with source participant; test labels never used for training or TTA; TTA is deterministic label-free majority over test waveform views','policies':POL,'fixed':{k:met(v) for k,v in fixed.items()},'nested':{k:met(v) for k,v in nested_results.items()},'nested_policy_counts':{k:dict(Counter(r['selected_policy'] for r in v)) for k,v in nested_results.items()},'ensembles':{k:met(v) for k,v in ens.items()},'selection_biased_best_policy_combination':{'policies':best[1],'metrics':best[3]}}
 (HERE/'augmentation_policy_tta_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'nested':report['nested'],'nested_policy_counts':report['nested_policy_counts'],'best_fixed':max(report['fixed'].items(),key=lambda x:(x[1]['correct'],x[1]['macro_f1'])),'best_ensemble':max(report['ensembles'].items(),key=lambda x:(x[1]['correct'],x[1]['macro_f1'])),'biased':report['selection_biased_best_policy_combination']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
