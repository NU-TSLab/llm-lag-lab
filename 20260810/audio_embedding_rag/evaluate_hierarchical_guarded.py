#!/usr/bin/env python3
"""Question-centred participant retrieval and guarded use beside the 70% baseline."""
from __future__ import annotations
import csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];LABELS=['低','中','高']
def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def unit(x):return x/max(float(np.linalg.norm(x)),1e-12)
def softmax(x,t=.07):
 z=(np.asarray(x)-np.max(x))/t;z=np.exp(np.clip(z,-50,50));return z/z.sum()
def representations(participants,model,mode):
 vectors=V[model];centres={q:np.mean([vectors[i] for p in participants for i in BY[p] if R[i]['question_no']==q],axis=0) for q in range(1,7)};out={}
 for p in participants:
  parts=[]
  for i in BY[p]:parts.append(unit(vectors[i]-centres[R[i]['question_no']]) if mode=='question_residual' else vectors[i])
  out[p]=unit(np.mean(parts,axis=0))
 return out,centres
def probability(target,train,model,mode):
 tr,_=representations(train,model,mode);vectors=V[model]
 if mode=='question_residual':
  centres={q:np.mean([vectors[i] for p in train for i in BY[p] if R[i]['question_no']==q],axis=0) for q in range(1,7)}
  target_v=unit(np.mean([unit(vectors[i]-centres[R[i]['question_no']]) for i in BY[target]],axis=0))
 else:target_v=unit(np.mean([vectors[i] for i in BY[target]],axis=0))
 evidence=[]
 for label in LABELS:
  proto=unit(np.mean([tr[p] for p in train if TRUE[p]==label],axis=0));evidence.append(float(target_v@proto))
 return softmax(evidence),evidence
def base_prob(p):
 score=BASE[p]['score'];centres=np.array([1.,1.75,2.65]);return softmax(-np.abs(centres-score),.35)
def predict(target,train,config):
 mode,operation,param=config;pw,_=probability(target,train,'wavlm_base_plus',mode);ph,_=probability(target,train,'hubert_base_ls960',mode);audio=(pw+ph)/2;base=base_prob(target);base_label=BASE[target]['prediction'];agree=np.argmax(pw)==np.argmax(ph);margin=float(np.sort(audio)[-1]-np.sort(audio)[-2])
 if operation=='audio':pred=LABELS[int(np.argmax(audio))]
 elif operation=='blend':pred=LABELS[int(np.argmax((1-param)*base+param*audio))]
 elif operation=='gate':pred=LABELS[int(np.argmax(audio))] if agree and margin>=param else base_label
 else:pred=base_label
 return pred,audio,pw,ph,margin,agree
def metrics(rows):
 y=[x['true_label'] for x in rows];p=[x['prediction'] for x in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 configs=[(m,'audio',1.) for m in ('raw_participant','question_residual')]+[(m,'blend',a) for m in ('raw_participant','question_residual') for a in (.1,.25,.5)]+[(m,'gate',t) for m in ('raw_participant','question_residual') for t in (.05,.1,.2,.3)]+[('raw_participant','baseline',0.)]
 fixed={c:[] for c in configs};nested=[]
 for target in P:
  train=[p for p in P if p!=target]
  for c in configs:
   pred,a,pw,ph,margin,agree=predict(target,train,c);fixed[c].append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'margin':margin,'models_agree':agree,'p_low':a[0],'p_mid':a[1],'p_high':a[2]})
  best=None
  for c in configs:
   inner=[]
   for held in train:
    pred,*_=predict(held,[p for p in train if p!=held],c);inner.append({'true_label':TRUE[held],'prediction':pred})
   m=metrics(inner);key=(m['macro_f1'],m['accuracy'],c[1]=='baseline',-c[2]);candidate=(key,c)
   if best is None or candidate[0]>best[0]:best=candidate
  c=best[1];pred,a,pw,ph,margin,agree=predict(target,train,c);nested.append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'selected_config':'|'.join(map(str,c)),'margin':margin,'models_agree':agree})
 summaries={'|'.join(map(str,c)):metrics(v) for c,v in fixed.items()};best=max(summaries,key=lambda x:(summaries[x]['macro_f1'],summaries[x]['accuracy']))
 report={'protocol':'outer LOPO; participant vector from six questions; raw and question-centred residual; WavLM/HuBERT agreement; baseline correction only above margin; inner LOPO includes baseline-only','fixed_results':summaries,'best_fixed_config':best,'best_fixed_metrics':summaries[best],'nested':metrics(nested),'nested_config_counts':Counter(x['selected_config'] for x in nested)}
 (HERE/'guarded_retrieval_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
M=json.loads((HERE/'embedding_manifest.json').read_text());R=M['records'];P=sorted({r['participant_id'] for r in R});BY={p:[i for i,r in enumerate(R) if r['participant_id']==p] for p in P};TRUE={p:R[BY[p][0]]['true_label'] for p in P};V={m:np.load(HERE/x['file'])['layer_12'] for m,x in M['models'].items()};b=read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv');BASE={r['participant_id']:{'prediction':r['language_audio'],'score':float(r['language_audio_score'])} for r in b}
if __name__=='__main__':main()
