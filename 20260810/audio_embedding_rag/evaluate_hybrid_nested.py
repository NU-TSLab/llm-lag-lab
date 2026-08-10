#!/usr/bin/env python3
"""Nested LOPO for legacy two features plus compressed SSL retrieval evidence."""
from __future__ import annotations
import csv,json,re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];LABELS=['低','中','高'];NUM={'低':1,'中':2,'高':3}
M=json.loads((HERE/'embedding_manifest.json').read_text());R=M['records'];P=sorted({r['participant_id'] for r in R});BY={p:[i for i,r in enumerate(R) if r['participant_id']==p] for p in P};TRUE={p:R[BY[p][0]]['true_label'] for p in P};RETR_CACHE={}
def unit(x):return x/max(float(np.linalg.norm(x)),1e-12)
def softmax(x,t=.07):
 z=(np.asarray(x)-max(x))/t;z=np.exp(np.clip(z,-50,50));return z/z.sum()
def retrieval(target,train,vectors):
 key=(target,tuple(train),'W' if vectors is W else 'H')
 if key in RETR_CACHE:return RETR_CACHE[key]
 ps=[];weights=[]
 for query in BY[target]:
  q=R[query]['question_no'];e=[]
  for label in LABELS:
   idx=[i for p in train for i in BY[p] if R[i]['question_no']==q and R[i]['true_label']==label];e.append(float(vectors[query]@unit(vectors[idx].mean(0))))
  p=softmax(e);ps.append(p);weights.append(max(float(np.sort(p)[-1]-np.sort(p)[-2]),.05))
 p=np.average(ps,axis=0,weights=weights);result=(p,float(p@np.array([1.,2.,3.])),float(np.sort(p)[-1]-np.sort(p)[-2]));RETR_CACHE[key]=result;return result
def features(target,reference,name):
 pw,ew,mw=retrieval(target,reference,W);ph,eh,mh=retrieval(target,reference,H);base=[LEGACY[target][0],LEGACY[target][1]];rag=[ew,mw,eh,mh,float(np.argmax(pw)==np.argmax(ph))]
 if name=='legacy2':return base
 if name=='legacy2_rag':return base+rag
 if name=='baseline_rag':return [BASE[target]['score'],BASE[target]['language']]+rag
 return [BASE[target]['score'],BASE[target]['language']]+base+rag
def factory(kind,c):
 if kind=='nominal':return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=3000,random_state=42))
 return None
def ordinal_predict(train_x,train_y,test_x,c):
 probs=[];y=np.array([NUM[v] for v in train_y])
 for cut in (1,2):
  m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=3000,random_state=42));m.fit(train_x,(y>cut).astype(int));probs.append(float(m.predict_proba([test_x])[0,1]))
 p1,p2=probs
 if p2>p1:p1=p2=(p1+p2)/2
 p=np.array([1-p1,p1-p2,p2]);return LABELS[int(np.argmax(p))]
def fit_predict(train,held,feature_set,kind,c):
 x=[];y=[]
 for p in train:x.append(features(p,[q for q in train if q!=p],feature_set));y.append(TRUE[p])
 test=features(held,train,feature_set)
 if kind=='ordinal':return ordinal_predict(x,y,test,c)
 m=factory(kind,c);m.fit(x,y);return m.predict([test])[0]
def metrics(rows):
 y=[x['true_label'] for x in rows];p=[x['prediction'] for x in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(rows),'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 sets=('legacy2','legacy2_rag','baseline_rag','all_compact');specs=[('nominal',.1),('ordinal',.1)];results={s:[] for s in sets};auto=[]
 for target in P:
  outer=[p for p in P if p!=target];best_all=None
  for s in sets:
   best=None
   for kind,c in specs:
    inner=[]
    for held in outer:inner.append({'true_label':TRUE[held],'prediction':fit_predict([p for p in outer if p!=held],held,s,kind,c)})
    m=metrics(inner);key=(m['macro_f1'],m['accuracy'],-len(features(target,outer,s)),-abs(np.log10(c)+1),kind)
    if best is None or key>best[0]:best=(key,kind,c)
   _,kind,c=best;pred=fit_predict(outer,target,s,kind,c);results[s].append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'model':kind,'C':c})
   candidate=(best[0],s,kind,c)
   if best_all is None or candidate[0]>best_all[0]:best_all=candidate
  _,s,kind,c=best_all;auto.append({'participant_id':target,'true_label':TRUE[target],'prediction':fit_predict(outer,target,s,kind,c),'feature_set':s,'model':kind,'C':c})
  print('outer',len(auto),'/20',flush=True)
 # Gate: tune only on outer training, using fold-local retrieval evidence.
 gates=[];policies=[('baseline',0,0)]+[('gate',d,t) for d in (.05,.1,.2,.4) for t in (0,.05,.1,.2)]
 for target in P:
  outer=[p for p in P if p!=target];best=None
  for policy,d,t in policies:
   rows=[]
   for held in outer:
    ref=[p for p in outer if p!=held];pw,_,mw=retrieval(held,ref,W);ph,_,mh=retrieval(held,ref,H);agree=np.argmax(pw)==np.argmax(ph);near=min(abs(BASE[held]['score']-1.3),abs(BASE[held]['score']-2.2));pred=LABELS[int(np.argmax((pw+ph)/2))] if policy=='gate' and agree and min(mw,mh)>=t and near<=d else BASE[held]['prediction'];rows.append({'true_label':TRUE[held],'prediction':pred})
   m=metrics(rows);key=(m['macro_f1'],m['accuracy'],policy=='baseline',-d,-t)
   if best is None or key>best[0]:best=(key,policy,d,t)
  _,policy,d,t=best;pw,_,mw=retrieval(target,outer,W);ph,_,mh=retrieval(target,outer,H);agree=np.argmax(pw)==np.argmax(ph);near=min(abs(BASE[target]['score']-1.3),abs(BASE[target]['score']-2.2));pred=LABELS[int(np.argmax((pw+ph)/2))] if policy=='gate' and agree and min(mw,mh)>=t and near<=d else BASE[target]['prediction'];gates.append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'policy':policy,'boundary':d,'margin':t})
 report={'protocol':'outer LOPO; inner LOPO selects nominal or ordinal model and feature set; C fixed at 0.1 or gate; fold-local retrieval features; fixed WavLM full final and HuBERT speech-only layer6 std','feature_sets':{s:metrics(r) for s,r in results.items()},'auto_feature_selection':metrics(auto),'auto_counts':Counter(x['feature_set']+'|'+x['model']+'|'+str(x['C']) for x in auto),'uncertainty_gate':metrics(gates),'gate_counts':Counter(x['policy']+'|'+str(x['boundary'])+'|'+str(x['margin']) for x in gates),'baseline':metrics([{'true_label':TRUE[p],'prediction':BASE[p]['prediction']} for p in P])}
 (HERE/'hybrid_nested_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
W=np.load(HERE/'wavlm_base_plus_embeddings.npz')['layer_12'];parts=[np.load(HERE/'vad_temporal_parts'/f'hubert_base_ls960_{Path(r["audio_file"]).stem}.npz') for r in R];H=np.asarray([unit(x['std_6']) for x in parts]);rows=[]
with (ROOT/'0618_features.csv').open(encoding='utf-8-sig',newline='') as f:
 for r in csv.DictReader(f):rows.append(r)
def pid(n):return re.sub(r'_q\d+.*$','',Path(n).stem,flags=re.I)
LEGACY={}
for p in P:
 rs=[r for r in rows if pid(r['ファイル名'])==p];LEGACY[p]=[float(np.mean([float(r['0.5秒超ポーズ数']) for r in rs])),float(np.mean([float(r['最初の発話開始位置割合']) for r in rs]))]
b=[]
with (ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv').open(encoding='utf-8-sig',newline='') as f:b=list(csv.DictReader(f))
BASE={r['participant_id']:{'prediction':r['language_audio'],'score':float(r['language_audio_score']),'language':float(r['language_score'])} for r in b}
if __name__=='__main__':main()
