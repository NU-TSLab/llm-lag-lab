#!/usr/bin/env python3
"""Sequentially assess speech-only, layer choice and temporal pooling."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;LABELS=['低','中','高'];M=json.loads((HERE/'embedding_manifest.json').read_text());R=M['records'];P=sorted({r['participant_id'] for r in R});BY={p:[i for i,r in enumerate(R) if r['participant_id']==p] for p in P};TRUE={p:R[BY[p][0]]['true_label'] for p in P}
def unit(x):return x/max(float(np.linalg.norm(x)),1e-12)
def softmax(x,t=.07):
 z=(np.asarray(x)-max(x))/t;z=np.exp(np.clip(z,-50,50));return z/z.sum()
def load(model):
 parts=[]
 for r in R:parts.append(np.load(HERE/'vad_temporal_parts'/f'{model}_{Path(r["audio_file"]).stem}.npz'))
 return parts
def matrix(parts,layer,pool):
 out=[]
 for x in parts:
  if pool=='temporal':v=x[f'thirds_{layer}'].reshape(-1)
  elif pool=='mean_temporal':v=np.concatenate([x[f'mean_{layer}'],x[f'thirds_{layer}'].reshape(-1)])
  else:v=x[f'{pool}_{layer}']
  out.append(unit(v))
 return np.asarray(out)
def predict(target,train,vectors):
 probs=[];weights=[]
 for query in BY[target]:
  q=R[query]['question_no'];e=[]
  for label in LABELS:
   idx=[i for p in train for i in BY[p] if R[i]['question_no']==q and R[i]['true_label']==label];proto=unit(vectors[idx].mean(0));e.append(float(vectors[query]@proto))
  p=softmax(e);probs.append(p);weights.append(max(float(np.sort(p)[-1]-np.sort(p)[-2]),.05))
 p=np.average(probs,axis=0,weights=weights);return LABELS[int(np.argmax(p))],p
def evaluate(vectors):
 rows=[]
 for target in P:
  pred,p=predict(target,[x for x in P if x!=target],vectors);rows.append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'p_low':p[0],'p_mid':p[1],'p_high':p[2]})
 return rows
def metrics(rows):
 y=[x['true_label'] for x in rows];p=[x['prediction'] for x in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':20,'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 models=[m for m in ('wavlm_base_plus','hubert_base_ls960') if (HERE/'vad_temporal_parts'/f'{m}_{Path(R[0]["audio_file"]).stem}.npz').exists()];configs=[];vectors={}
 for model in models:
  parts=load(model)
  for layer in (6,9,12):
   for pool in ('mean','std','temporal','delta','mean_temporal'):
    c=f'{model}|layer{layer}|{pool}';configs.append(c);vectors[c]=matrix(parts,layer,pool)
 fixed={c:evaluate(vectors[c]) for c in configs};summaries={c:metrics(r) for c,r in fixed.items()}
 nested=[]
 for target in P:
  train=[p for p in P if p!=target];best=None
  for c in configs:
   inner=[]
   for held in train:
    pred,_=predict(held,[p for p in train if p!=held],vectors[c]);inner.append({'true_label':TRUE[held],'prediction':pred})
   m=metrics(inner);key=(m['macro_f1'],m['accuracy'],-len(vectors[c][0]),c)
   if best is None or key>best[0]:best=(key,c)
  c=best[1];pred,p=predict(target,train,vectors[c]);nested.append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'selected_config':c})
 report={'models_available':models,'stage_1_full_audio_wavlm':json.loads((HERE/'retrieval_evaluation_report.json').read_text())['best_fixed_metrics'],'stage_2_speech_only_final':summaries.get('wavlm_base_plus|layer12|mean'),'stage_3_layer_mean':{c:summaries[c] for c in summaries if c.endswith('|mean')},'stage_4_pooling_all':summaries,'best_exploratory':max(summaries,key=lambda c:(summaries[c]['macro_f1'],summaries[c]['accuracy'])),'nested_selection':metrics(nested),'nested_config_counts':Counter(x['selected_config'] for x in nested)}
 (HERE/'vad_stage_evaluation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
