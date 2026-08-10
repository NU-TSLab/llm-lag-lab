#!/usr/bin/env python3
"""Leakage-safe audio retrieval evaluation with nested participant-level selection."""
from __future__ import annotations
import csv,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score,mean_absolute_error
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
LABELS=['低','中','高'];NUM={'低':1,'中':2,'高':3}
CONFIGS=[]
for model in ('wavlm_base_plus','hubert_base_ls960'):
 for algorithm,param,temp in (('knn',5,.07),('class_top',2,.07),('prototype',0,.07)):
  for aggregation in ('uniform','confidence'):
   for audio_weight in (1.,.5,.25):CONFIGS.append((model,algorithm,param,temp,aggregation,audio_weight))
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def softmax(x,temp):
 z=(np.asarray(x)-np.max(x))/temp;z=np.exp(np.clip(z,-50,50));return z/z.sum()
def response_probability(query,candidates,config,vectors):
 _,algorithm,param,temp,_,_=config;idx=np.asarray(candidates);s=vectors[idx]@vectors[query];labs=np.array([RECORDS[i]['true_label'] for i in idx])
 if algorithm=='knn':
  order=np.argsort(-s)[:param];weights=softmax(s[order],temp);p=np.array([weights[labs[order]==label].sum() for label in LABELS])
 elif algorithm=='class_top':
  evidence=[]
  for label in LABELS:
   values=np.sort(s[labs==label])[-param:];evidence.append(float(values.mean()))
  p=softmax(evidence,temp)
 else:
  evidence=[]
  for label in LABELS:
   members=vectors[idx[labs==label]];proto=members.mean(0);proto/=max(np.linalg.norm(proto),1e-12);evidence.append(float(vectors[query]@proto))
  p=softmax(evidence,temp)
 confidence=float(np.sort(p)[-1]-np.sort(p)[-2]);return p,confidence
def predict(target,train_participants,config):
 model,_,_,_,aggregation,audio_weight=config;vectors=VECTORS[model];queries=BY_PARTICIPANT[target];probs=[];weights=[]
 for query in queries:
  q=RECORDS[query]['question_no'];candidates=[i for p in train_participants for i in BY_PARTICIPANT[p] if RECORDS[i]['question_no']==q]
  p,c=response_probability(query,candidates,config,vectors);probs.append(p);weights.append(max(c,.05) if aggregation=='confidence' else 1.)
 audio=np.average(np.asarray(probs),axis=0,weights=weights);audio/=audio.sum();expected=float(audio@np.array([1.,2.,3.]))
 language=LANGUAGE[target];fused=(1-audio_weight)*language+audio_weight*expected
 prediction=LABELS[int(np.argmax(audio))] if audio_weight==1 else ('低' if fused<=1.3 else '中' if fused<=2.2 else '高')
 return prediction,expected,audio,fused,float(np.mean(weights))
def metrics(rows):
 y=[r['true_label'] for r in rows];p=[r['prediction'] for r in rows]
 return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':accuracy_score(y,p),'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'ordinal_mae':mean_absolute_error([NUM[x] for x in y],[NUM[x] for x in p]),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def key_for(rows,config):
 m=metrics(rows);return (m['macro_f1'],m['accuracy'],-m['ordinal_mae'],-abs(config[-1]-.25),config)
def main():
 fixed={c:[] for c in CONFIGS};nested=[]
 for target in PARTICIPANTS:
  train=[p for p in PARTICIPANTS if p!=target]
  for config in CONFIGS:
   pred,score,prob,fused,conf=predict(target,train,config);fixed[config].append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'audio_score':score,'p_low':prob[0],'p_mid':prob[1],'p_high':prob[2],'fused_score':fused,'mean_query_weight':conf})
  best=None
  for config in CONFIGS:
   inner=[]
   for held in train:
    inner_train=[p for p in train if p!=held];pred,*_=predict(held,inner_train,config);inner.append({'true_label':TRUE[held],'prediction':pred})
   candidate=(key_for(inner,config),config)
   if best is None or candidate[0]>best[0]:best=candidate
  config=best[1];pred,score,prob,fused,conf=predict(target,train,config)
  nested.append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'audio_score':score,'p_low':prob[0],'p_mid':prob[1],'p_high':prob[2],'fused_score':fused,'mean_query_weight':conf,'selected_config':'|'.join(map(str,config)),'inner_macro_f1':best[0][0]})
  print(f'nested {len(nested)}/20',flush=True)
 summaries={('|'.join(map(str,c))):metrics(rows) for c,rows in fixed.items()};best_fixed=max(summaries,key=lambda c:(summaries[c]['macro_f1'],summaries[c]['accuracy']))
 report={'protocol':'outer participant LOPO; all six queries; candidate restricted to same question and training participants; fixed final layer; nested model/search/aggregation/fusion selection','participants':Counter(TRUE.values()),'fixed_results':summaries,'best_fixed_config':best_fixed,'best_fixed_metrics':summaries[best_fixed],'nested_selection':metrics(nested),'nested_config_counts':Counter(r['selected_config'] for r in nested)}
 (HERE/'retrieval_evaluation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
 rows=[]
 for c,rs in fixed.items():
  for r in rs:rows.append({'config':'|'.join(map(str,c)),**r})
 for r in nested:rows.append({'config':'NESTED',**r})
 keys=[]
 for r in rows:
  for k in r:
   if k not in keys:keys.append(k)
 with (HERE/'retrieval_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
 print(json.dumps({'best_fixed_config':best_fixed,'best_fixed_metrics':summaries[best_fixed],'nested':report['nested_selection'],'nested_counts':report['nested_config_counts']},ensure_ascii=False,indent=2,default=float))
manifest=json.loads((HERE/'embedding_manifest.json').read_text(encoding='utf-8'));RECORDS=manifest['records'];PARTICIPANTS=sorted({r['participant_id'] for r in RECORDS});BY_PARTICIPANT={p:[i for i,r in enumerate(RECORDS) if r['participant_id']==p] for p in PARTICIPANTS};TRUE={p:RECORDS[BY_PARTICIPANT[p][0]]['true_label'] for p in PARTICIPANTS};VECTORS={m:np.load(HERE/x['file'])['layer_12'] for m,x in manifest['models'].items()};LANGUAGE={r['participant_id']:float(r['language_score']) for r in read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')}
if __name__=='__main__':main()
