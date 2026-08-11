#!/usr/bin/env python3
"""WavLM/HuBERTを各々単独補助として用いる融合・安全ゲートの完全ネストLOPO。"""
from __future__ import annotations
import csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ER=ROOT/'20260810/audio_embedding_rag';LABELS=['低','中','高']
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def unit(x):return x/max(float(np.linalg.norm(x)),1e-12)
def softmax(x,t=.07):z=np.exp(np.clip((np.asarray(x)-np.max(x))/t,-50,50));return z/z.sum()
M=json.loads((ER/'embedding_manifest.json').read_text(encoding='utf-8'));R=M['records'];P=sorted({r['participant_id'] for r in R});BY={p:[i for i,r in enumerate(R) if r['participant_id']==p] for p in P};TRUE={p:R[BY[p][0]]['true_label'] for p in P};V={m:np.load(ER/x['file'])['layer_12'] for m,x in M['models'].items()};b=read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv');BASE={r['participant_id']:{'prediction':r['language_audio'],'score':float(r['language_audio_score'])} for r in b}
def representation(participants,model,mode):
 v=V[model];centres={q:np.mean([v[i] for p in participants for i in BY[p] if R[i]['question_no']==q],0) for q in range(1,7)};out={}
 for p in participants:out[p]=unit(np.mean([unit(v[i]-centres[R[i]['question_no']]) if mode=='question_residual' else v[i] for i in BY[p]],0))
 return out,centres
def probability(target,train,model,mode):
 tr,centres=representation(train,model,mode);v=V[model];tv=unit(np.mean([unit(v[i]-centres[R[i]['question_no']]) if mode=='question_residual' else v[i] for i in BY[target]],0));ev=[]
 for lab in LABELS:proto=unit(np.mean([tr[p] for p in train if TRUE[p]==lab],0));ev.append(float(tv@proto))
 return softmax(ev)
def base_prob(p):return softmax(-np.abs(np.array([1.,1.75,2.65])-BASE[p]['score']),.35)
def predict(target,train,config):
 model,mode,op,param=config;a=probability(target,train,model,mode);bp=base_prob(target);bl=BASE[target]['prediction'];margin=float(np.sort(a)[-1]-np.sort(a)[-2]);al=LABELS[int(np.argmax(a))]
 if op=='audio':pred=al
 elif op=='blend':pred=LABELS[int(np.argmax((1-param)*bp+param*a))]
 elif op=='gate':pred=al if margin>=param else bl
 else:pred=bl
 return pred,a,margin,al
def met(rows):
 y=[r['true_label'] for r in rows];p=[r['prediction'] for r in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 allrows=[];report={}
 for model in ('wavlm_base_plus','hubert_base_ls960'):
  configs=[(model,m,'audio',1.) for m in ('raw','question_residual')]+[(model,m,'blend',w) for m in ('raw','question_residual') for w in (.1,.25,.5)]+[(model,m,'gate',t) for m in ('raw','question_residual') for t in (.05,.1,.2,.3)]+[(model,'raw','baseline',0.)];fixed={c:[] for c in configs};nested=[]
  for target in P:
   train=[p for p in P if p!=target]
   for c in configs:
    pred,a,margin,al=predict(target,train,c);fixed[c].append({'participant_id':target,'true_label':TRUE[target],'prediction':pred,'audio_prediction':al,'margin':margin})
   best=None
   for c in configs:
    inner=[]
    for held in train:
     pred,*_=predict(held,[p for p in train if p!=held],c);inner.append({'true_label':TRUE[held],'prediction':pred})
    x=met(inner);candidate=((x['macro_f1'],x['accuracy'],c[2]=='baseline',-c[3]),c)
    if best is None or candidate[0]>best[0]:best=candidate
   c=best[1];pred,a,margin,al=predict(target,train,c);nested.append({'model':model,'participant_id':target,'true_label':TRUE[target],'prediction':pred,'audio_prediction':al,'margin':margin,'selected_config':'|'.join(map(str,c))})
  summaries={'|'.join(map(str,c)):met(rs) for c,rs in fixed.items()};base=next(rs for c,rs in fixed.items() if c[2]=='baseline');mm=met(nested);bb=met(base);bo=sum(x['prediction']==x['true_label'] and y['prediction']!=y['true_label'] for x,y in zip(base,nested));mo=sum(x['prediction']!=x['true_label'] and y['prediction']==y['true_label'] for x,y in zip(base,nested));mm['paired_vs_baseline']={'baseline_only_correct':bo,'method_only_correct':mo,'mcnemar_exact_p':float(binomtest(min(bo,mo),bo+mo,.5).pvalue if bo+mo else 1.)};report[model]={'baseline':bb,'fixed_results':summaries,'nested_single_model_auxiliary':mm,'nested_selection_counts':Counter(r['selected_config'] for r in nested)};allrows+=nested
 with (HERE/'single_model_audio_rag_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 (HERE/'single_model_audio_rag_report.json').write_text(json.dumps({'protocol':'outer participant LOPO; each model evaluated independently; inner LOPO selects raw/question residual, audio/blend/gate/baseline and parameter','models':report},ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps({m:{'nested':x['nested_single_model_auxiliary'],'counts':x['nested_selection_counts']} for m,x in report.items()},ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
