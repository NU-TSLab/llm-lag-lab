#!/usr/bin/env python3
"""実波形の人工増量をparticipant-grouped nested LOPOで評価する。"""
from __future__ import annotations
import csv, hashlib, json, math, re
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
LABELS=['低','中','高'];FEATURES=['MFCC7_標準偏差','0.5秒超ポーズ数','MFCC11_最小','MFCC6_標準偏差','沈黙時間割合','最初の発話開始位置割合','発話時間割合']
SR=16000;FRAME=2048;HOP=512
VARIANTS=['original','gain_minus4','gain_plus4','noise_snr30','noise_snr20','light_reverb','speed_097','speed_103','pitch_minus05','pitch_plus05']
POLICIES={'none':['original'],'safe':['original','gain_minus4','gain_plus4','noise_snr30','noise_snr20','light_reverb'],'full':VARIANTS}
def read(p,e='utf-8-sig'):
 with open(p,encoding=e,newline='') as f:return list(csv.DictReader(f))
def pid(n):return re.sub(r'_q\d+.*$','',Path(n).stem,flags=re.I)
def segments(mask,times,duration):
 out=[];start=None
 for active,t in zip(mask,times):
  if active and start is None:start=float(t)
  elif not active and start is not None:out.append((start,float(t)));start=None
 if start is not None:out.append((start,duration))
 return [(max(0.,s),min(duration,e)) for s,e in out if e>s]
def extract(y):
 y=np.asarray(y,np.float32);duration=len(y)/SR;rms=librosa.feature.rms(y=y,frame_length=FRAME,hop_length=HOP)[0];thr=max(float(np.percentile(rms,65))*.35,float(np.max(rms))*.03,1e-5);mask=rms>thr;times=librosa.frames_to_time(np.arange(len(rms)),sr=SR,hop_length=HOP);speech=segments(mask,times,duration);silence=segments(~mask,times,duration)
 if not speech:
  raise ValueError('no speech')
 sd=sum(e-s for s,e in speech)
 mfcc=librosa.feature.mfcc(y=y,sr=SR,n_mfcc=13)
 x=np.array([np.std(mfcc[6]),sum((e-s)>.5 for s,e in silence),np.min(mfcc[10]),np.std(mfcc[5]),(duration-sd)/duration,speech[0][0]/duration,sd/duration],float)
 if not np.isfinite(x).all():raise ValueError('nonfinite');return x
 return x
def rng_for(name,variant):return np.random.default_rng(int(hashlib.sha256((name+'|'+variant).encode()).hexdigest()[:16],16))
def augment(y,name,variant):
 if variant=='original':z=y.copy()
 elif variant.startswith('gain_'):
  db=-4 if 'minus' in variant else 4;z=y*(10**(db/20))
 elif variant.startswith('noise_'):
  snr=30 if variant.endswith('30') else 20;r=rng_for(name,variant);noise=r.normal(0,1,len(y));noise=noise/(np.sqrt(np.mean(noise**2))+1e-12);amp=np.sqrt(np.mean(y**2))/(10**(snr/20));z=y+amp*noise
 elif variant=='light_reverb':
  # 120 msの減衰インパルス応答。直接音を強く保つ。
  n=int(.12*SR);r=rng_for(name,variant);rir=np.zeros(n);rir[0]=1.;idx=[int(.025*SR),int(.055*SR),int(.095*SR)];amps=[.18,.10,.05]
  for i,a in zip(idx,amps):rir[i]=a*(1+r.uniform(-.1,.1));z=fftconvolve(y,rir,mode='full')[:len(y)]
 elif variant.startswith('speed_'):
  rate=.97 if variant.endswith('097') else 1.03;z=librosa.effects.time_stretch(y,rate=rate)
 elif variant.startswith('pitch_'):
  steps=-.5 if 'minus' in variant else .5;z=librosa.effects.pitch_shift(y,sr=SR,n_steps=steps)
 else:raise ValueError(variant)
 peak=np.max(np.abs(z));return (z/max(1.,peak/.98)).astype(np.float32)
def build_cache():
 usable=read(ROOT/'20260811/provisional_response_level_usable.csv');names=[r['audio_file'] for r in usable];rows=[];arrays=[]
 for k,name in enumerate(names,1):
  y,_=librosa.load(ROOT/'audio_inputs'/name,sr=SR,mono=True)
  for variant in VARIANTS:
   z=augment(y,name,variant);x=extract(z);arrays.append(x);rows.append({'audio_file':name,'participant_id':pid(name),'variant':variant,**{f:float(v) for f,v in zip(FEATURES,x)}})
  print('features',k,'/',len(names),flush=True)
 with (HERE/'augmented_feature_cache.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return rows
def load_data():
 cache=HERE/'augmented_feature_cache.csv';rows=read(cache) if cache.exists() else build_cache();text={r['participant_id']:r for r in read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')};g=defaultdict(lambda:defaultdict(list))
 for r in rows:g[r['participant_id']][r['variant']].append(np.array([float(r[f]) for f in FEATURES]))
 data=[]
 for p in sorted(text):
  views={v:{'mean':np.mean(xs,0),'median':np.median(xs,0)} for v,xs in g[p].items()};t=text[p];data.append({'participant_id':p,'true_label':t['true_label'],'sentence':float(t['sentence_score']),'vocabulary':float(t['vocabulary_score']),'language':float(t['language_score']),'text_prediction':t['language'],'views':views})
 assert len(data)==20 and sum(len(g[p]['original']) for p in g)==101;return data
def vec(r,variant,agg,mode):
 a=r['views'][variant][agg]
 if mode=='audio':return a
 if mode=='language_audio':return np.r_[[r['language']],a]
 if mode=='text2_audio':return np.r_[[r['sentence'],r['vocabulary']],a]
 raise ValueError(mode)
def model(name):
 kind,val=name.split('_');val=float(val)
 if kind=='lr':est=LogisticRegression(C=val,class_weight='balanced',max_iter=5000,random_state=42)
 elif kind=='svm':est=SVC(C=val,kernel='linear',class_weight='balanced',random_state=42)
 else:est=RidgeClassifier(alpha=val,class_weight='balanced')
 return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),est)
MODELS=['lr_0.03','lr_0.1','lr_0.3','svm_0.03','svm_0.1','svm_0.3','ridge_0.3','ridge_1.0','ridge_3.0']
def train_rows(participants,policy,agg,mode):
 x=[];y=[];groups=[]
 for r in participants:
  for v in POLICIES[policy]:x.append(vec(r,v,agg,mode));y.append(r['true_label']);groups.append(r['participant_id'])
 return np.stack(x),np.array(y),np.array(groups)
def fit_predict(train,test,config):
 policy,agg,mode,mname=config;x,y,_=train_rows(train,policy,agg,mode);m=model(mname);m.fit(x,y);return m.predict([vec(test,'original',agg,mode)])[0]
def metric(y,p):return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def configs(mode,policies):return [(p,a,mode,m) for p in policies for a in ('mean','median') for m in MODELS]
def select(train,mode,policies):
 best=None
 for c in configs(mode,policies):
  y=[];p=[]
  for i,t in enumerate(train):y.append(t['true_label']);p.append(fit_predict([r for j,r in enumerate(train) if i!=j],t,c))
  mt=metric(y,p);key=(mt['macro_f1'],mt['accuracy'],c[0]=='none',c[1]=='mean',c[3]=='lr_0.1')
  if best is None or key>best[0]:best=(key,c,mt)
 return best[1:]
def nested(data,mode,policies):
 rows=[]
 for i,t in enumerate(data):
  train=[r for j,r in enumerate(data) if i!=j];c,inner=select(train,mode,policies);pred=fit_predict(train,t,c);rows.append({'participant_id':t['participant_id'],'true_label':t['true_label'],'text_prediction':t['text_prediction'],'prediction':pred,'correct':pred==t['true_label'],'policy':c[0],'aggregation':c[1],'mode':c[2],'model':c[3],'inner_macro_f1':inner['macro_f1'],'inner_accuracy':inner['accuracy']});print('nested',mode,policies,i+1,'/20',flush=True)
 return rows
def fixed(data,config):
 return [{'participant_id':t['participant_id'],'true_label':t['true_label'],'prediction':fit_predict([r for j,r in enumerate(data) if i!=j],t,config)} for i,t in enumerate(data)]
def main():
 HERE.mkdir(exist_ok=True);data=load_data();results={}
 # 公平な主要比較: 同じ探索空間でaugmentationの有無だけを変える。
 for mode in ('audio','text2_audio'):
  results[f'{mode}_no_augmentation']=nested(data,mode,('none',))
  results[f'{mode}_augmentation_nested']=nested(data,mode,('none','safe','full'))
 # 事前候補の固定比較。選択バイアス込みの80%方式を構成する3基底器も再評価。
 fixed_specs={
  'fixed_text_audio_svm_noaug':('none','mean','text2_audio','svm_0.1'),
  'fixed_text_audio_svm_safe':('safe','mean','text2_audio','svm_0.1'),
  'fixed_audio_svm_noaug':('none','mean','audio','svm_0.1'),
  'fixed_audio_svm_safe':('safe','mean','audio','svm_0.1'),
  'fixed_text_audio_ridge_noaug':('none','median','text2_audio','ridge_1.0'),
  'fixed_text_audio_ridge_safe':('safe','median','text2_audio','ridge_1.0')}
 fixed_results={k:fixed(data,v) for k,v in fixed_specs.items()}
 ensembles={}
 for suffix in ('noaug','safe'):
  keys=[f'fixed_text_audio_svm_{suffix}',f'fixed_audio_svm_{suffix}',f'fixed_text_audio_ridge_{suffix}'];rows=[]
  for i,t in enumerate(data):
   votes=[fixed_results[k][i]['prediction'] for k in keys];count=Counter(votes);pred=max(LABELS,key=lambda l:(count[l],-LABELS.index(l)));rows.append({'participant_id':t['participant_id'],'true_label':t['true_label'],'prediction':pred,'votes':'|'.join(votes)})
  ensembles[f'fixed_three_model_ensemble_{suffix}']=rows
 allrows=[]
 for method,rs in {**results,**fixed_results,**ensembles}.items():
  for r in rs:allrows.append({'method':method,**r})
 fields=[]
 for r in allrows:
  for k in r:
   if k not in fields:fields.append(k)
 with (HERE/'augmentation_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(allrows)
 report={'data':{'real_responses':101,'participants':20,'variants_per_response':len(VARIANTS),'derived_feature_rows':101*len(VARIANTS),'independent_participants_remain':20},'leakage_control':['outer test participant and every derived view excluded from training','inner validation participant and every derived view excluded from inner training','validation/test always original real waveform','augmentation created deterministically from training-source waveform only','text scores fixed and no target labels used as inputs'],'variants':VARIANTS,'policies':POLICIES,'nested_results':{k:metric([r['true_label'] for r in v],[r['prediction'] for r in v]) for k,v in results.items()},'fixed_results':{k:metric([r['true_label'] for r in v],[r['prediction'] for r in v]) for k,v in fixed_results.items()},'ensembles':{k:metric([r['true_label'] for r in v],[r['prediction'] for r in v]) for k,v in ensembles.items()},'selection_counts':{k:dict(Counter(r['policy']+'|'+r['aggregation']+'|'+r['model'] for r in v)) for k,v in results.items()}}
 (HERE/'augmentation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');plot(report);print(json.dumps(report,ensure_ascii=False,indent=2))
def plot(r):
 items=[('音声・拡張なし','audio_no_augmentation','nested_results'),('音声・拡張候補','audio_augmentation_nested','nested_results'),('テキスト音声・拡張なし','text2_audio_no_augmentation','nested_results'),('テキスト音声・拡張候補','text2_audio_augmentation_nested','nested_results'),('3モデル投票・拡張なし','fixed_three_model_ensemble_noaug','ensembles'),('3モデル投票・安全拡張','fixed_three_model_ensemble_safe','ensembles')];plt.rcParams['font.family']='Noto Sans CJK JP';fig,axes=plt.subplots(2,3,figsize=(12,7))
 for ax,(title,key,section) in zip(axes.flat,items):
  m=r[section][key];cm=np.array(m['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=7)
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=13)
  ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f"{title}\nAcc {m['accuracy']:.0%} / F1 {m['macro_f1']:.3f}")
 fig.tight_layout();fig.savefig(HERE/'augmentation_confusion_matrices.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
