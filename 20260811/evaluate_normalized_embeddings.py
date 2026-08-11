#!/usr/bin/env python3
"""WavLM/HuBERT埋め込みから本人normal成分を除き、話者正規化RAGをLOPO評価する。"""
from __future__ import annotations
import csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ER=ROOT/'20260810/audio_embedding_rag'
LABELS=['低','中','高'];NUM={'低':1.,'中':2.,'高':3.}
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
manifest=json.loads((ER/'embedding_manifest.json').read_text(encoding='utf-8'));records=manifest['records'];people=sorted({r['participant_id'] for r in records});by={p:[i for i,r in enumerate(records) if r['participant_id']==p] for p in people};truth={p:records[by[p][0]]['true_label'] for p in people}
nman=json.loads((HERE/'normal_embedding_manifest.json').read_text(encoding='utf-8'));nidx={r['participant_id']:i for i,r in enumerate(nman['records'])}
base={r['participant_id']:r for r in read(ROOT/'20260810/best_model_predictions_70percent.csv')};language={r['participant_id']:float(r['language_score']) for r in read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')}
REPS={};DIST={}
for model in ('wavlm_base_plus','hubert_base_ls960'):
 q=np.load(ER/f'{model}_embeddings.npz')['layer_12'];n=np.load(HERE/f'normal_{model}_embeddings.npz')['layer_12'];nn=np.asarray([n[nidx[r['participant_id']]] for r in records]);dot=np.sum(q*nn,axis=1)
 REPS[(model,'raw')]=q;REPS[(model,'subtract')]=normalize(q-nn);REPS[(model,'orthogonal')]=normalize(q-dot[:,None]*nn);DIST[model]=dot
CONFIGS=[(m,r,a,agg) for m in ('wavlm_base_plus','hubert_base_ls960') for r in ('subtract','orthogonal') for a in ('knn5','class_top2','prototype') for agg in ('uniform','confidence')]
def softmax(x,t=.07):z=np.exp(np.clip((np.asarray(x)-np.max(x))/t,-50,50));return z/z.sum()
def one(query,candidates,config):
 model,rep,algo,_=config;v=REPS[(model,rep)];idx=np.asarray(candidates);s=v[idx]@v[query];labs=np.asarray([records[i]['true_label'] for i in idx])
 if algo=='knn5':o=np.argsort(-s)[:5];w=softmax(s[o]);p=np.asarray([w[labs[o]==l].sum() for l in LABELS])
 elif algo=='class_top2':p=softmax([np.sort(s[labs==l])[-2:].mean() for l in LABELS])
 else:
  ev=[]
  for l in LABELS:proto=normalize(v[idx[labs==l]].mean(0)[None,:])[0];ev.append(v[query]@proto)
  p=softmax(ev)
 return p,float(np.sort(p)[-1]-np.sort(p)[-2])
def predict(target,train,config):
 probs=[];weights=[]
 for q in by[target]:
  qno=records[q]['question_no'];cand=[i for p in train for i in by[p] if records[i]['question_no']==qno];p,c=one(q,cand,config);probs.append(p);weights.append(max(c,.05) if config[-1]=='confidence' else 1.)
 p=np.average(probs,axis=0,weights=weights);p/=p.sum();score=float(p@np.array([1.,2.,3.]));return {'prediction':LABELS[int(np.argmax(p))],'threshold_prediction':'低' if score<=1.5 else '中' if score<=2.5 else '高','score':score,'confidence':float(np.sort(p)[-1]-np.sort(p)[-2]),'probs':p}
def metrics(rows,key='prediction'):
 y=[r['true_label'] for r in rows];p=[r[key] for r in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def quality(rows,key='prediction'):m=metrics(rows,key);return m['macro_f1'],m['accuracy']
def main():
 fixed={str(c):[] for c in CONFIGS};nested=[];fusion=[];gate=[]
 for oi,target in enumerate(people):
  train=[p for p in people if p!=target];cache={}
  for c in CONFIGS:
   vals=[]
   for held in train:
    x=predict(held,[p for p in train if p!=held],c);vals.append({'participant_id':held,'true_label':truth[held],**x})
   cache[c]=vals;x=predict(target,train,c);fixed[str(c)].append({'participant_id':target,'true_label':truth[target],**x})
  choices=[]
  for c,rows in cache.items():
   for rule in ('prediction','threshold_prediction'):choices.append((quality(rows,rule),c,rule))
  _,bc,rule=max(choices);x=predict(target,train,bc);nested.append({'participant_id':target,'true_label':truth[target],'prediction':x[rule],'score':x['score'],'confidence':x['confidence'],'config':str(bc),'rule':rule})
  # Calibrated text/audio fusion (inner fold only).
  best=None
  for c,vals in cache.items():
   d={r['participant_id']:r for r in vals}
   for w in (0.,.25,.5,.75,1.):
    for lo in np.arange(1.2,1.81,.1):
     for hi in np.arange(1.9,2.61,.1):
      if hi<=lo+.2:continue
      rr=[]
      for p in train:
       s=(1-w)*language[p]+w*d[p]['score'];pred='低' if s<=lo else '中' if s<=hi else '高';rr.append({'true_label':truth[p],'prediction':pred})
      cand=(quality(rr),-abs(w-.25),-abs(lo-1.5)-abs(hi-2.2),c,w,float(lo),float(hi))
      if best is None or cand[:3]>best[:3]:best=cand
  _,_,_,fc,w,lo,hi=best;fx=predict(target,train,fc);fs=(1-w)*language[target]+w*fx['score'];fp='低' if fs<=lo else '中' if fs<=hi else '高';fusion.append({'participant_id':target,'true_label':truth[target],'prediction':fp,'score':fs,'config':str(fc),'weight':w,'low':lo,'high':hi})
  # Existing 70% prediction is changed only under an inner-selected confidence policy.
  vals={r['participant_id']:r for r in cache[bc]};pol=[]
  for scope in ('never','all','base_mid','base_mid_to_extreme'):
   for t in ((0.,) if scope=='never' else (.3,.5,.7,.8)):
    rr=[]
    for p in train:
     a=vals[p];use=scope!='never' and a['confidence']>=t and (scope=='all' or base[p]['predicted_label']=='中') and (scope!='base_mid_to_extreme' or a[rule]!='中');rr.append({'true_label':truth[p],'prediction':a[rule] if use else base[p]['predicted_label']})
    pol.append((quality(rr),-sum(r['prediction']!=base[p]['predicted_label'] for r,p in zip(rr,train)),scope,t))
  _,_,scope,t=max(pol);use=scope!='never' and x['confidence']>=t and (scope=='all' or base[target]['predicted_label']=='中') and (scope!='base_mid_to_extreme' or x[rule]!='中');gate.append({'participant_id':target,'true_label':truth[target],'prediction':x[rule] if use else base[target]['predicted_label'],'base_prediction':base[target]['predicted_label'],'audio_prediction':x[rule],'used_audio':use,'scope':scope,'threshold':t,'config':str(bc)})
  print(f'outer {oi+1}/20',flush=True)
 summaries={k:metrics(v) for k,v in fixed.items()};bestfixed=max(summaries,key=lambda k:(summaries[k]['macro_f1'],summaries[k]['accuracy']));baseline=[{'true_label':truth[p],'prediction':base[p]['predicted_label']} for p in people];methods={'baseline_70':metrics(baseline),'nested_embedding_audio':metrics(nested),'nested_embedding_fusion':metrics(fusion),'nested_embedding_gate':metrics(gate)}
 for name,rows in [('nested_embedding_audio',nested),('nested_embedding_fusion',fusion),('nested_embedding_gate',gate)]:
  b=sum(x['prediction']==x['true_label'] and y['prediction']!=y['true_label'] for x,y in zip(baseline,rows));c=sum(x['prediction']!=x['true_label'] and y['prediction']==y['true_label'] for x,y in zip(baseline,rows));methods[name]['paired_vs_baseline']={'baseline_only_correct':b,'method_only_correct':c,'mcnemar_exact_p':float(binomtest(min(b,c),b+c,.5).pvalue if b+c else 1.)}
 report={'protocol':'outer participant LOPO; normal-subtracted/orthogonal embedding retrieval; all config/fusion/gate choices in inner LOPO','fixed_configurations':len(CONFIGS),'best_fixed_exploratory':{'config':bestfixed,**summaries[bestfixed]},'methods':methods,'selection_counts':{'audio':Counter(r['config'] for r in nested),'fusion':Counter(r['config'] for r in fusion),'gate':Counter(r['scope'] for r in gate),'gate_used':sum(r['used_audio'] for r in gate)}}
 (HERE/'normalized_embedding_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
 rows=[]
 for method,rs in [('audio',nested),('fusion',fusion),('gate',gate)]:rows += [{'method':method,**r} for r in rs]
 keys=[]
 for r in rows:
  for k in r:
   if k not in keys:keys.append(k)
 with (HERE/'normalized_embedding_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
 print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
