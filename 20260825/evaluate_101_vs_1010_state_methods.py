#!/usr/bin/env python3
"""101原回答学習と1,010人工ビュー学習をparticipant-grouped LOPOで比較する。"""
from __future__ import annotations
import csv,json,sys,warnings
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import evaluate_artificial_audio_augmentation as aug
import evaluate_state_classification_methods as methods
warnings.filterwarnings('ignore');L=aug.LABELS
def met(y,p):return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=L,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=L).tolist()}
def majority(v):
 c=Counter(v);return max(L,key=lambda z:(c[z],-L.index(z)))
def main():
 cache=aug.read(HERE/'augmented_feature_cache.csv');pdata=aug.load_data();info={r['participant_id']:r for r in pdata}
 rows=[]
 for r in cache:
  t=info[r['participant_id']];rows.append({'pid':r['participant_id'],'variant':r['variant'],'y':t['true_label'],'x':np.r_[[t['sentence'],t['vocabulary'],t['language']],[float(r[f]) for f in aug.FEATURES]]})
 pids=sorted(info);specs=[s for s in methods.broad_specs()+methods.targeted_specs() if s[0]!='gaussian_process'];results=[];predrows=[]
 for policy,variants in [('original_101',{'original'}),('augmented_1010',set(aug.VARIANTS))]:
  for name,mode,factory in specs:
   # response-levelでは統計量特徴を作らないため、該当候補は同じtext+audio raw入力へ写像する。
   if mode=='text':ix=np.arange(3)
   elif mode=='audio_mean':ix=np.arange(3,10)
   else:ix=np.arange(10)
   yp=[];yt=[]
   for test_pid in pids:
    tr=[r for r in rows if r['pid']!=test_pid and r['variant'] in variants]
    te=[r for r in rows if r['pid']==test_pid and r['variant']=='original']
    X=np.stack([r['x'][ix] for r in tr]);y=np.array([r['y'] for r in tr]);m=factory();m.fit(X,y)
    rv=list(m.predict(np.stack([r['x'][ix] for r in te])));pred=majority(rv);true=info[test_pid]['true_label'];yp.append(pred);yt.append(true)
    predrows.append({'training_policy':policy,'method':name,'participant_id':test_pid,'true_label':true,'prediction':pred,'correct':pred==true,'response_votes':'|'.join(rv)})
   results.append({'training_policy':policy,'method':name,'feature_mode':mode,'training_feature_rows':101 if policy=='original_101' else 1010,**met(yt,yp)})
 with (HERE/'state_methods_101_vs_1010_results.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 with (HERE/'state_methods_101_vs_1010_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(predrows[0]));w.writeheader();w.writerows(predrows)
 summary={}
 for policy in ('original_101','augmented_1010'):
  rr=[r for r in results if r['training_policy']==policy];best=max(rr,key=lambda r:(r['accuracy'],r['macro_f1']))
  summary[policy]={'best':best,'accuracy_distribution':dict(Counter(str(r['accuracy']) for r in rr))}
 paired=[]
 for name in sorted(set(r['method'] for r in results)):
  a=next(r for r in results if r['method']==name and r['training_policy']=='original_101');b=next(r for r in results if r['method']==name and r['training_policy']=='augmented_1010');paired.append({'method':name,'accuracy_101':a['accuracy'],'accuracy_1010':b['accuracy'],'delta':b['accuracy']-a['accuracy'],'macro_f1_101':a['macro_f1'],'macro_f1_1010':b['macro_f1']})
 report={'protocol':'outer participant LOPO; all source-participant derivatives excluded from train; test uses original real responses only; response predictions majority-aggregated to participant','privacy':'local only','counts':{'original_training_rows':101,'augmented_training_rows':1010,'independent_source_responses':101,'independent_participants':20},'methods_evaluated':len(results)//2,'summary':summary,'paired':paired}
 (HERE/'state_methods_101_vs_1010_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'counts':report['counts'],'methods':report['methods_evaluated'],'summary':summary,'largest_gains':sorted(paired,key=lambda r:r['delta'],reverse=True)[:8],'largest_losses':sorted(paired,key=lambda r:r['delta'])[:8]},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
