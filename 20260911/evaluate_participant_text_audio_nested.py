#!/usr/bin/env python3
"""Participant-level Nested LOPO: text, refined audio, and probability fusion."""
from __future__ import annotations
from pathlib import Path
from math import comb
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,precision_recall_fscore_support

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'participant_level_revalidation'
LABELS=np.array(['低','中','高']);CS=(.03,.1,.3,1.0);ALPHAS=np.linspace(0,1,11)
TEXT=['sentence_score','vocabulary_score']
AUDIO4=['response_onset_latency_seconds','internal_pause_over_0_5_per_minute','internal_speech_ratio','continuous_speech_mean_seconds']
AUDIO5=AUDIO4+['filler_per_minute']

def clf(c):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42))
def aligned_prob(model,x):
 p=model.predict_proba(x);out=np.zeros((len(x),3))
 for i,c in enumerate(model.classes_):out[:,np.where(LABELS==c)[0][0]]=p[:,i]
 return out
def metric(y,p):
 pr,rc,f,_=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
 return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'correct':int(np.sum(y==p)),'total':len(y),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'per_class':{str(c):{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f[i])} for i,c in enumerate(LABELS)}}
def key(m,c):return (m['macro_f1'],m['balanced_accuracy'],m['accuracy'],-abs(np.log10(c)+1))

def inner_prob(data,features,c):
 probs=[];ys=[]
 for pid in data.participant_id:
  tr=data[data.participant_id!=pid];te=data[data.participant_id==pid]
  m=clf(c);m.fit(tr[features],tr.true_label);probs.append(aligned_prob(m,te[features])[0]);ys.append(te.true_label.iloc[0])
 return np.stack(probs),np.array(ys)

def choose_c(data,features):
 best=None
 for c in CS:
  prob,y=inner_prob(data,features,c);pred=LABELS[prob.argmax(1)];me=metric(y,pred)
  if best is None or key(me,c)>best[0]:best=(key(me,c),c,prob,y,me)
 return best[1:]

def choose_alpha(y,pt,pa):
 best=None
 for alpha in ALPHAS:
  pred=LABELS[((1-alpha)*pt+alpha*pa).argmax(1)];me=metric(y,pred)
  k=(me['macro_f1'],me['balanced_accuracy'],me['accuracy'],-abs(alpha-.3))
  if best is None or k>best[0]:best=(k,float(alpha),me)
 return best[1],best[2]

def evaluate(data,audio_features,suffix):
 rows=[];folds=[]
 for held in data.participant_id:
  tr=data[data.participant_id!=held];te=data[data.participant_id==held]
  ct,pti,yi,mt=choose_c(tr,TEXT);ca,pai,ya,ma=choose_c(tr,audio_features);assert np.array_equal(yi,ya)
  alpha,mf=choose_alpha(yi,pti,pai)
  tm=clf(ct).fit(tr[TEXT],tr.true_label);am=clf(ca).fit(tr[audio_features],tr.true_label)
  pt=aligned_prob(tm,te[TEXT])[0];pa=aligned_prob(am,te[audio_features])[0];pf=(1-alpha)*pt+alpha*pa
  for method,prob in [('text2',pt),(f'audio_{suffix}',pa),(f'fusion_{suffix}',pf)]:
   rows.append({'method':method,'participant_id':held,'true_label':te.true_label.iloc[0],'prediction':LABELS[prob.argmax()],'correct':LABELS[prob.argmax()]==te.true_label.iloc[0],**{f'prob_{c}':prob[i] for i,c in enumerate(LABELS)}})
  folds.append({'participant_id':held,'audio_set':suffix,'text_C':ct,'audio_C':ca,'audio_weight_alpha':alpha,'inner_text_macro_f1':mt['macro_f1'],'inner_audio_macro_f1':ma['macro_f1'],'inner_fusion_macro_f1':mf['macro_f1']})
 return rows,folds

def paired(rows,a,b):
 d=pd.DataFrame(rows).drop_duplicates(['method','participant_id']);x=d[d.method==a].set_index('participant_id');y=d[d.method==b].set_index('participant_id');ids=sorted(x.index)
 ca=x.loc[ids].correct.to_numpy(bool);cb=y.loc[ids].correct.to_numpy(bool);im=int(np.sum(~ca&cb));wo=int(np.sum(ca&~cb));n=im+wo
 p=1 if n==0 else min(1,2*sum(comb(n,i) for i in range(min(im,wo)+1))/2**n)
 delta=cb.astype(int)-ca.astype(int);rng=np.random.default_rng(20260911);boot=rng.choice(delta,(100000,len(delta)),replace=True).mean(1)
 return {'from':a,'to':b,'improved':im,'worsened':wo,'unchanged':int(np.sum(ca==cb)),'accuracy_difference':float(delta.mean()),'mcnemar_exact_p':p,'bootstrap_difference_95ci':np.quantile(boot,[.025,.975]).tolist()}

def main():
 score=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'test_score','クラスタ':'true_label'})
 text=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv',encoding='utf-8-sig')[['participant_id','sentence_score','vocabulary_score']]
 audio=pd.read_csv(OUT/'refined_fluency_features_120.csv')
 numeric=AUDIO5+['filler_count_conservative'];agg=audio.groupby('participant_id')[numeric].mean().reset_index()
 data=score.merge(text,on='participant_id',validate='one_to_one').merge(agg,on='participant_id',validate='one_to_one').sort_values('participant_id')
 assert len(data)==20 and data[AUDIO5+TEXT].notna().all().all()
 rows4,folds4=evaluate(data,AUDIO4,'acoustic4');rows5,folds5=evaluate(data,AUDIO5,'speech5');rows=rows4+rows5
 pred=pd.DataFrame(rows).drop_duplicates(['method','participant_id']);pred.to_csv(OUT/'nested_lopo_participant_predictions.csv',index=False,encoding='utf-8-sig')
 methods=['text2','audio_acoustic4','fusion_acoustic4','audio_speech5','fusion_speech5'];metrics={m:metric(pred[pred.method==m].true_label.to_numpy(),pred[pred.method==m].prediction.to_numpy()) for m in methods}
 comparisons=[paired(rows,'text2','fusion_acoustic4'),paired(rows,'text2','fusion_speech5'),paired(rows,'audio_acoustic4','audio_speech5'),paired(rows,'fusion_acoustic4','fusion_speech5')]
 report={'unit':'participant (six answers averaged)','independent_samples':20,'labels':'score.csv cluster','features':{'text2':TEXT,'acoustic4':AUDIO4,'speech5':AUDIO5},'outer':'participant LOPO','inner':'participant LOPO for separate C and fusion alpha','C_grid':CS,'alpha_grid':ALPHAS.tolist(),'metrics':metrics,'comparisons':comparisons}
 (OUT/'nested_lopo_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 pd.DataFrame(folds4+folds5).to_csv(OUT/'nested_lopo_selected_parameters.csv',index=False,encoding='utf-8-sig')
 changes=pred.pivot(index=['participant_id','true_label'],columns='method',values=['prediction','correct']).reset_index();changes.to_csv(OUT/'participant_method_changes.csv',index=False,encoding='utf-8-sig')
 print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
