#!/usr/bin/env python3
"""Leakage-safe question reliability weighting for two-model audio retrieval."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;LABELS=['低','中','高'];M=json.loads((HERE/'embedding_manifest.json').read_text());R=M['records'];P=sorted({r['participant_id'] for r in R});BY={p:{R[i]['question_no']:i for i in range(len(R)) if R[i]['participant_id']==p} for p in P};TRUE={p:R[next(iter(BY[p].values()))]['true_label'] for p in P}
def unit(x):return x/max(float(np.linalg.norm(x)),1e-12)
def softmax(x,t=.07):
 z=(np.asarray(x)-max(x))/t;z=np.exp(np.clip(z,-50,50));return z/z.sum()
def qprob(target,train,q,vectors):
 query=BY[target][q];e=[]
 for label in LABELS:
  idx=[BY[p][q] for p in train if TRUE[p]==label];e.append(float(vectors[query]@unit(vectors[idx].mean(0))))
 return softmax(e)
def reliability(train,vectors):
 out={}
 for q in range(1,7):
  correct=0
  for held in train:
   p=qprob(held,[x for x in train if x!=held],q,vectors);correct+=LABELS[int(np.argmax(p))]==TRUE[held]
  out[q]=(correct+1)/(len(train)+2)
 return out
def predict(target,train,mode):
 rw=reliability(train,W);rh=reliability(train,H);ps=[];weights=[]
 for q in range(1,7):
  pw=qprob(target,train,q,W);ph=qprob(target,train,q,H);p=(pw+ph)/2;margin=float(np.sort(p)[-1]-np.sort(p)[-2]);rel=(rw[q]+rh[q])/2
  weight=1 if mode=='uniform' else max(margin,.05) if mode=='confidence' else rel if mode=='reliability' else rel*max(margin,.05)
  ps.append(p);weights.append(weight)
 p=np.average(ps,axis=0,weights=weights);return LABELS[int(np.argmax(p))],p,{q:round((rw[q]+rh[q])/2,4) for q in range(1,7)}
def metrics(rows):
 y=[x['true_label'] for x in rows];p=[x['prediction'] for x in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':20,'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 modes=('uniform','confidence','reliability','reliability_confidence');results={m:[] for m in modes};nested=[]
 for target in P:
  train=[p for p in P if p!=target]
  for m in modes:
   pred,p,r=predict(target,train,m);results[m].append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'reliability':r})
  best=None
  for m in modes:
   inner=[]
   for held in train:
    pred,*_=predict(held,[p for p in train if p!=held],m);inner.append({'true_label':TRUE[held],'prediction':pred})
   met=metrics(inner);key=(met['macro_f1'],met['accuracy'],m=='reliability_confidence')
   if best is None or key>best[0]:best=(key,m)
  pred,p,r=predict(target,train,best[1]);nested.append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'mode':best[1]})
 report={'protocol':'outer LOPO; inner participant LOPO estimates Laplace-smoothed per-question accuracy; fixed WavLM full-final and HuBERT speech-only layer6-std; two-model probability average','fixed':{m:metrics(x) for m,x in results.items()},'nested':metrics(nested),'nested_modes':{m:sum(x['mode']==m for x in nested) for m in modes}}
 (HERE/'question_weighting_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
W=np.load(HERE/'wavlm_base_plus_embeddings.npz')['layer_12'];H=np.asarray([unit(np.load(HERE/'vad_temporal_parts'/f'hubert_base_ls960_{Path(r["audio_file"]).stem}.npz')['std_6']) for r in R])
if __name__=='__main__':main()
