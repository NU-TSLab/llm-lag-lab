#!/usr/bin/env python3
"""追加収録なしで可能な低次元話者正規化・融合・ゲートを完全ネストLOPO評価する。"""
from __future__ import annotations
import csv,json,math,re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score,mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
LABELS=['低','中','高'];NUM={'低':1.,'中':2.,'高':3.};CS=(.01,.1,1.)
RAW=['MFCC7_標準偏差','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']

def read(p,e='utf-8-sig'):
 with open(p,encoding=e,newline='') as f:return list(csv.DictReader(f))
def pid(s):return re.sub(r'_q\d+.*$','',Path(s).stem,re.I)
def safe_ratio(x,b):return (x-b)/(abs(b)+1e-3)
def label(v,lo=1.5,hi=2.5):return '低' if v<=lo else '中' if v<=hi else '高'

def load():
 normals={r['participant_id']:{k:float(v) for k,v in r.items() if k not in ('participant_id','file')} for r in read(HERE/'normal_audio_features.csv')}
 corrected={r['participant_id']:r for r in read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')}
 base={r['participant_id']:r for r in read(ROOT/'20260810/best_model_predictions_70percent.csv')}
 groups=defaultdict(list)
 for r in read(ROOT/'0618_features.csv'):groups[pid(r['ファイル名'])].append(r)
 participants=[];answers=[]
 for p,rs in sorted(groups.items()):
  n=normals[p];pr={'participant_id':p,'true_label':corrected[p]['true_label'],'language':float(corrected[p]['language_score']),
   'base_prediction':base[p]['predicted_label'],'base_score':float(base[p]['final_fusion_score_50text_50audio'])}
  for f in RAW:
   x=float(np.mean([float(r[f]) for r in rs]));pr['raw_'+f]=x;pr['normal_'+f]=n[f];pr['delta_'+f]=x-n[f];pr['ratio_'+f]=safe_ratio(x,n[f])
  total=sum(float(r['音声長_秒']) for r in rs);rate=sum(float(r['0.5秒超ポーズ数']) for r in rs)*60/total;nrate=n['ポーズ頻度_毎分']
  for pref,val in [('raw_',rate),('normal_',nrate),('delta_',rate-nrate),('ratio_',safe_ratio(rate,nrate))]:pr[pref+'ポーズ頻度_毎分']=val
  participants.append(pr)
  for r in rs:
   a={'participant_id':p,'true_label':pr['true_label'],'language':pr['language']}
   duration=float(r['音声長_秒']);rate=float(r['0.5秒超ポーズ数'])*60/max(duration,1e-3)
   for f in RAW:
    x=float(r[f]);a['raw_'+f]=x;a['delta_'+f]=x-n[f];a['ratio_'+f]=safe_ratio(x,n[f])
   for pref,val in [('raw_',rate),('delta_',rate-nrate),('ratio_',safe_ratio(rate,nrate))]:a[pref+'ポーズ頻度_毎分']=val
   answers.append(a)
 return participants,answers

TIM=['ポーズ頻度_毎分','沈黙時間割合','最初の発話開始位置割合']
MF=['MFCC7_標準偏差','MFCC11_最小','MFCC6_標準偏差']
SETS={
 'raw_compact':['raw_ポーズ頻度_毎分','raw_最初の発話開始位置割合'],
 'raw_timing':['raw_'+x for x in TIM],
 'delta_compact':['delta_ポーズ頻度_毎分','delta_最初の発話開始位置割合'],
 'delta_timing':['delta_'+x for x in TIM],
 'ratio_timing':['ratio_'+x for x in TIM],
 'delta_mfcc':['delta_'+x for x in MF],
 'delta_all':['delta_'+x for x in TIM+MF],
 'raw_delta_compact':['raw_ポーズ頻度_毎分','raw_最初の発話開始位置割合','delta_ポーズ頻度_毎分','delta_最初の発話開始位置割合'],
 'raw_delta_timing':['raw_'+x for x in TIM]+['delta_'+x for x in TIM],
 'normal_timing':['normal_'+x for x in TIM],
}
ANSWER_SETS={k:v for k,v in SETS.items() if k!='normal_timing'}
CONFIGS=[(level,kind,name,c) for level,sets in [('participant',SETS),('answer',ANSWER_SETS)] for kind in ('ordinal','nominal','ridge','lda') for name in sets for c in (CS if kind in ('ordinal','nominal','ridge') else (0.,))]
NESTED_NAMES=('raw_compact','delta_compact','delta_timing','ratio_timing','raw_delta_compact')
NESTED_CONFIGS=[(level,kind,name,.1) for level in ('participant','answer') for kind in ('ordinal','nominal') for name in NESTED_NAMES]

def estimator(kind,c):
 if kind=='nominal':return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=4000,random_state=42))
 if kind=='ridge':return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),Ridge(alpha=1/c))
 if kind=='lda':return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
 return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=4000,random_state=42))

def predict(train_people,test_person,answers,config):
 level,kind,setname,c=config;features=(SETS if level=='participant' else ANSWER_SETS)[setname]
 if level=='participant':train=train_people;tests=[test_person]
 else:
  ids={x['participant_id'] for x in train_people};train=[x for x in answers if x['participant_id'] in ids];tests=[x for x in answers if x['participant_id']==test_person['participant_id']]
 x=np.asarray([[r[f] for f in features] for r in train]);xt=np.asarray([[r[f] for f in features] for r in tests]);yn=np.asarray([NUM[r['true_label']] for r in train]);y=np.asarray([r['true_label'] for r in train])
 if kind=='ordinal':
  tails=[]
  for cut in (1,2):m=estimator(kind,c);m.fit(x,(yn>cut).astype(int));tails.append(m.predict_proba(xt)[:,1])
  p1,p2=tails;bad=p2>p1;avg=(p1+p2)/2;p1=np.where(bad,avg,p1);p2=np.where(bad,avg,p2);probs=np.column_stack([1-p1,p1-p2,p2]);probs=np.clip(probs,0,1);probs/=probs.sum(1,keepdims=True)
 elif kind=='nominal':
  m=estimator(kind,c);m.fit(x,y);raw=m.predict_proba(xt);probs=np.zeros((len(xt),3))
  for j,l in enumerate(m.classes_):probs[:,LABELS.index(l)]=raw[:,j]
 elif kind=='ridge':
  m=estimator(kind,c);m.fit(x,yn);score=np.clip(m.predict(xt),1,3);probs=np.maximum(0,1-np.abs(score[:,None]-np.array([1,2,3])[None,:]));probs/=probs.sum(1,keepdims=True)
 else:
  m=estimator(kind,c);m.fit(x,y);raw=m.predict_proba(xt);probs=np.zeros((len(xt),3))
  for j,l in enumerate(m.classes_):probs[:,LABELS.index(l)]=raw[:,j]
 probs=probs.mean(0);score=float(probs@np.array([1.,2.,3.]));return {'probs':probs,'score':score,'argmax':LABELS[int(np.argmax(probs))],'threshold':label(score),'confidence':float(np.sort(probs)[-1]-np.sort(probs)[-2])}

def metrics(rows,key='prediction'):
 y=[r['true_label'] for r in rows];p=[r[key] for r in rows];cm=confusion_matrix(y,p,labels=LABELS)
 return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'mae':float(mean_absolute_error([NUM[x] for x in y],[NUM[x] for x in p])),'confusion_matrix':cm.tolist()}
def quality(rows,key='prediction'):
 m=metrics(rows,key);return (m['macro_f1'],m['accuracy'],-m['mae'])
def cfgname(c):return '|'.join(map(str,c))

def evaluate(data,answers):
 fixed={cfgname(c):[] for c in CONFIGS};nested_audio=[];nested_fusion=[];nested_gate=[]
 # For each outer fold, all model/feature choices are scored only on inner LOPO.
 for outer,test in enumerate(data):
  train=[r for r in data if r is not test];inner_cache={}
  for config in NESTED_CONFIGS:
   vals=[]
   for held in train:
    tr=[r for r in train if r is not held];res=predict(tr,held,answers,config);vals.append({'participant_id':held['participant_id'],'true_label':held['true_label'],'prediction':res['threshold'],'argmax':res['argmax'],**res})
   inner_cache[config]=vals
  # Fixed configuration: C is part of config; these results support transparent audit.
  for config in CONFIGS:
   res=predict(train,test,answers,config);fixed[cfgname(config)].append({'participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':res['threshold'],'argmax':res['argmax']})
  # Deployable nested audio selector, including threshold and argmax decision rules.
  candidates=[]
  for config,vals in inner_cache.items():
   for rule in ('threshold','argmax'):
    key=quality(vals,rule);candidates.append((key,-len((SETS if config[0]=='participant' else ANSWER_SETS)[config[2]]),config,rule))
  _,_,bestcfg,rule=max(candidates);res=predict(train,test,answers,bestcfg);ap=res[rule]
  nested_audio.append({'method':'nested_audio','participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':ap,'score':res['score'],'confidence':res['confidence'],'selected_config':cfgname(bestcfg),'decision_rule':rule})
  # Jointly select configuration, audio weight and two class boundaries in the inner fold.
  best=None
  for config,vals in inner_cache.items():
   byid={v['participant_id']:v for v in vals}
   for w in (0.,.25,.5,.75,1.):
    scores=[(1-w)*r['language']+w*byid[r['participant_id']]['score'] for r in train]
    for lo in np.arange(1.2,1.81,.1):
     for hi in np.arange(1.9,2.61,.1):
      if hi<=lo+.2:continue
      rows=[{'true_label':r['true_label'],'prediction':label(s,float(lo),float(hi))} for r,s in zip(train,scores)];key=quality(rows)
      candidate=(key,-abs(w-.25),-abs(lo-1.5)-abs(hi-2.2),config,w,float(lo),float(hi))
      if best is None or candidate[:3]>best[:3]:best=candidate
  _,_,_,fcfg,w,lo,hi=best;fres=predict(train,test,answers,fcfg);fs=(1-w)*test['language']+w*fres['score'];fp=label(fs,lo,hi)
  nested_fusion.append({'method':'nested_fusion','participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':fp,'fused_score':fs,'audio_score':fres['score'],'selected_config':cfgname(fcfg),'audio_weight':w,'low_boundary':lo,'high_boundary':hi})
  # Selective replacement of the existing 70% result; policy chosen inside outer train only.
  inner_best=inner_cache[bestcfg];byid={v['participant_id']:v for v in inner_best}
  policies=[('never',0.)]+[(scope,t) for scope in ('all','base_mid','base_mid_to_extreme','base_wrong_side') for t in (.3,.5,.7,.8)]
  policy_scores=[]
  for scope,t in policies:
   rr=[]
   for r in train:
    a=byid[r['participant_id']];use=a['confidence']>=t and (scope=='all' or (scope=='base_mid' and r['base_prediction']=='中') or (scope=='base_mid_to_extreme' and r['base_prediction']=='中' and a[rule]!='中') or (scope=='base_wrong_side' and abs(NUM[r['base_prediction']]-a['score'])>=.75))
    rr.append({'true_label':r['true_label'],'prediction':a[rule] if use else r['base_prediction']})
   policy_scores.append((quality(rr),-sum(x['prediction']!=r['base_prediction'] for x,r in zip(rr,train)),scope,t))
  _,_,scope,t=max(policy_scores);use=res['confidence']>=t and (scope=='all' or (scope=='base_mid' and test['base_prediction']=='中') or (scope=='base_mid_to_extreme' and test['base_prediction']=='中' and ap!='中') or (scope=='base_wrong_side' and abs(NUM[test['base_prediction']]-res['score'])>=.75));gp=ap if use else test['base_prediction']
  nested_gate.append({'method':'nested_gate','participant_id':test['participant_id'],'true_label':test['true_label'],'prediction':gp,'base_prediction':test['base_prediction'],'audio_prediction':ap,'audio_confidence':res['confidence'],'used_audio':use,'selected_scope':scope,'selected_threshold':t,'selected_audio_config':cfgname(bestcfg)})
  print(f'outer {outer+1}/20',flush=True)
 return fixed,nested_audio,nested_fusion,nested_gate

def main():
 data,answers=load();fixed,audio,fusion,gate=evaluate(data,answers)
 summaries={k:metrics(v) for k,v in fixed.items()};best_fixed=max(summaries,key=lambda k:quality(fixed[k]));base=[{'true_label':r['true_label'],'prediction':r['base_prediction']} for r in data]
 methods={'baseline_70':metrics(base),'nested_audio':metrics(audio),'nested_fusion':metrics(fusion),'nested_gate':metrics(gate)}
 for name,rows in [('nested_audio',audio),('nested_fusion',fusion),('nested_gate',gate)]:
  b=sum(x['prediction']==x['true_label'] and y['prediction']!=y['true_label'] for x,y in zip(base,rows));c=sum(x['prediction']!=x['true_label'] and y['prediction']==y['true_label'] for x,y in zip(base,rows));methods[name]['paired_vs_baseline']={'baseline_only_correct':b,'method_only_correct':c,'mcnemar_exact_p':float(binomtest(min(b,c),b+c,.5).pvalue if b+c else 1.)}
 allrows=audio+fusion+gate
 with (HERE/'exhaustive_nested_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
  keys=[]
  for r in allrows:
   for k in r:
    if k not in keys:keys.append(k)
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(allrows)
 ranked=sorted(({'configuration':k,**v} for k,v in summaries.items()),key=lambda x:(x['macro_f1'],x['accuracy']),reverse=True)
 with (HERE/'all_fixed_configuration_results.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(ranked[0]));w.writeheader();w.writerows(ranked)
 report={'protocol':'outer participant LOPO; all model/feature/fusion/gate selection inside inner participant LOPO','tested_fixed_configurations':len(CONFIGS),'best_fixed_exploratory':ranked[0],'warning':'best fixed is selected after observing outer results and is exploratory; nested methods are deployable estimates','methods':methods,'nested_selection_counts':{'audio_config':Counter(r['selected_config'] for r in audio),'audio_rule':Counter(r['decision_rule'] for r in audio),'fusion_config':Counter(r['selected_config'] for r in fusion),'fusion_weight':Counter(str(r['audio_weight']) for r in fusion),'gate_policy':Counter(r['selected_scope'] for r in gate),'gate_audio_used':sum(r['used_audio'] for r in gate)}}
 (HERE/'exhaustive_current_data_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
