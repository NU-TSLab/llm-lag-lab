#!/usr/bin/env python3
"""ASCOE音声から包括的音響特徴を抽出し、話者・質問別に集約する。"""
from __future__ import annotations
import json,re
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
from scipy.stats import kurtosis,skew

ROOT=Path(__file__).resolve().parent.parent;SRC=ROOT/'20260831/ascoe_stage12/source';OUT=Path(__file__).resolve().parent/'ascoe_feature_analysis';OUT.mkdir(parents=True,exist_ok=True)
SR=16000;FRAME=2048;HOP=512;PAT=re.compile(r'(J\d+)([A-E])(\d+)$')

def stats(row,prefix,x,extended=False):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 if not len(x):
  for s in ('mean','std','median','min','max'):row[f'{prefix}_{s}']=np.nan
  if extended:row[f'{prefix}_skew']=row[f'{prefix}_kurtosis']=np.nan
  return
 row[f'{prefix}_mean']=float(np.mean(x));row[f'{prefix}_std']=float(np.std(x));row[f'{prefix}_median']=float(np.median(x));row[f'{prefix}_min']=float(np.min(x));row[f'{prefix}_max']=float(np.max(x))
 if extended:
  row[f'{prefix}_skew']=float(skew(x,bias=False)) if len(x)>2 else np.nan;row[f'{prefix}_kurtosis']=float(kurtosis(x,bias=False)) if len(x)>3 else np.nan

def segments(mask,times,duration):
 out=[];start=None
 for active,t in zip(mask,times):
  if active and start is None:start=float(t)
  elif not active and start is not None:out.append((start,float(t)));start=None
 if start is not None:out.append((start,duration))
 return [(max(0.,s),min(duration,e)) for s,e in out if e>s]

def read_text(path):
 for enc in ('utf-8-sig','cp932','shift_jis'):
  try:return path.read_text(encoding=enc),enc
  except UnicodeDecodeError:pass
 raise ValueError('text encoding')

def extract(path):
 m=PAT.fullmatch(path.stem)
 if not m:raise ValueError(f'bad filename {path.name}')
 y,_=librosa.load(path,sr=SR,mono=True);y=np.asarray(y,np.float32);duration=len(y)/SR
 text,enc=read_text(path.with_suffix('.txt'));compact=re.sub(r'\s+','',text)
 row={'response_id':path.stem,'participant_id':m.group(1),'question_type':m.group(2),'question_number':int(m.group(3)),'question_id':m.group(2)+m.group(3),'audio_file':path.name,'duration_seconds':duration,'sample_rate_analysis':SR,'transcript_encoding':enc,'transcript_characters':len(compact)}
 rms=librosa.feature.rms(y=y,frame_length=FRAME,hop_length=HOP)[0];times=librosa.frames_to_time(np.arange(len(rms)),sr=SR,hop_length=HOP)
 thr=max(float(np.percentile(rms,65))*.35,float(np.max(rms))*.03,1e-5);active=rms>thr
 speech=segments(active,times,duration);silence=segments(~active,times,duration);sd=np.array([e-s for s,e in speech]);pdur=np.array([e-s for s,e in silence]);speech_sec=float(sd.sum());silence_sec=max(0.,duration-speech_sec)
 row.update({'peak_amplitude':float(np.max(np.abs(y))),'dc_offset':float(np.mean(y)),'speech_threshold_rms':thr,'speech_duration_seconds':speech_sec,'silence_duration_seconds':silence_sec,'speech_ratio':speech_sec/duration,'silence_ratio':silence_sec/duration,'speech_segment_count':len(sd),'silence_segment_count':len(pdur),'leading_silence_seconds':speech[0][0] if speech else duration,'trailing_silence_seconds':duration-speech[-1][1] if speech else 0.,'pause_over_0_25_count':int(np.sum(pdur>.25)),'pause_over_0_5_count':int(np.sum(pdur>.5)),'pause_over_1_0_count':int(np.sum(pdur>1.)),'pause_over_2_0_count':int(np.sum(pdur>2.)),'pause_over_0_5_per_minute':float(np.sum(pdur>.5)/(duration/60)),'transcript_chars_per_total_second':len(compact)/duration,'transcript_chars_per_speech_second':len(compact)/speech_sec if speech_sec else np.nan})
 stats(row,'speech_segment_seconds',sd);stats(row,'silence_segment_seconds',pdur)
 stats(row,'rms',rms,True);zcr=librosa.feature.zero_crossing_rate(y,frame_length=FRAME,hop_length=HOP)[0];stats(row,'zero_crossing_rate',zcr,True)
 centroid=librosa.feature.spectral_centroid(y=y,sr=SR,n_fft=FRAME,hop_length=HOP)[0];band=librosa.feature.spectral_bandwidth(y=y,sr=SR,n_fft=FRAME,hop_length=HOP)[0];roll85=librosa.feature.spectral_rolloff(y=y,sr=SR,n_fft=FRAME,hop_length=HOP,roll_percent=.85)[0];roll95=librosa.feature.spectral_rolloff(y=y,sr=SR,n_fft=FRAME,hop_length=HOP,roll_percent=.95)[0];flat=librosa.feature.spectral_flatness(y=y,n_fft=FRAME,hop_length=HOP)[0]
 for n,x in [('spectral_centroid_hz',centroid),('spectral_bandwidth_hz',band),('spectral_rolloff85_hz',roll85),('spectral_rolloff95_hz',roll95),('spectral_flatness',flat)]:stats(row,n,x,True)
 mfcc=librosa.feature.mfcc(y=y,sr=SR,n_mfcc=13,n_fft=FRAME,hop_length=HOP);delta=librosa.feature.delta(mfcc)
 for i in range(13):stats(row,f'mfcc{i+1}',mfcc[i],True);stats(row,f'mfcc_delta{i+1}',delta[i])
 try:
  f0,voiced_flag,voiced_prob=librosa.pyin(y,fmin=60,fmax=500,sr=SR,frame_length=FRAME,hop_length=HOP)
  vf=f0[np.isfinite(f0)];stats(row,'f0_hz',vf,True);row['f0_range_hz']=float(np.ptp(vf)) if len(vf) else np.nan;row['voiced_frame_ratio']=float(np.mean(voiced_flag));row['voiced_probability_mean']=float(np.nanmean(voiced_prob));row['f0_mean_absolute_change_hz']=float(np.mean(np.abs(np.diff(vf)))) if len(vf)>1 else np.nan
 except Exception:
  stats(row,'f0_hz',[]);row.update({'f0_range_hz':np.nan,'voiced_frame_ratio':np.nan,'voiced_probability_mean':np.nan,'f0_mean_absolute_change_hz':np.nan})
 active_rms=rms[active];silent_rms=rms[~active];row['active_to_silent_rms_db']=float(20*np.log10((np.mean(active_rms)+1e-10)/(np.mean(silent_rms)+1e-10))) if len(silent_rms) else np.nan
 return row

def eta_squared(df,feature,group):
 q=df[[feature,group]].dropna();grand=q[feature].mean();total=float(((q[feature]-grand)**2).sum())
 if total<=0:return 0.
 between=sum(len(g)*(g[feature].mean()-grand)**2 for _,g in q.groupby(group));return float(between/total)

def aggregate(df,group,path):
 nums=[c for c in df.select_dtypes(include=[np.number]).columns if c not in ('question_number','sample_rate_analysis')]
 out=df.groupby(group)[nums].agg(['mean','std','median','min','max']);out.columns=[f'{a}_{b}' for a,b in out.columns];out.insert(0,'response_count',df.groupby(group).size());out.reset_index().to_csv(path,index=False,encoding='utf-8-sig')

def main():
 rows=[];errors=[];files=sorted(SRC.glob('*.mp3'))
 for i,p in enumerate(files,1):
  try:rows.append(extract(p))
  except Exception as e:errors.append({'audio_file':p.name,'error':f'{type(e).__name__}: {e}'})
  print(f'抽出 {i}/{len(files)}',flush=True)
 df=pd.DataFrame(rows);df.to_csv(OUT/'ascoe_audio_features_per_response.csv',index=False,encoding='utf-8-sig')
 aggregate(df,'participant_id',OUT/'ascoe_audio_features_by_participant.csv');aggregate(df,'question_type',OUT/'ascoe_audio_features_by_question_type.csv');aggregate(df,'question_id',OUT/'ascoe_audio_features_by_question_id.csv')
 numeric=[c for c in df.select_dtypes(include=[np.number]).columns if c not in ('question_number','sample_rate_analysis')]
 effects=[]
 for c in numeric:effects.append({'feature':c,'participant_eta_squared':eta_squared(df,c,'participant_id'),'question_type_eta_squared':eta_squared(df,c,'question_type'),'question_id_eta_squared':eta_squared(df,c,'question_id')})
 eff=pd.DataFrame(effects).sort_values('participant_eta_squared',ascending=False);eff.to_csv(OUT/'ascoe_group_effect_sizes.csv',index=False,encoding='utf-8-sig')
 summary={'audio_files':len(files),'successful':len(df),'errors':errors,'participants':int(df.participant_id.nunique()),'question_types':df.question_type.value_counts().sort_index().to_dict(),'question_ids':int(df.question_id.nunique()),'numeric_features':len(numeric),'columns_total':len(df.columns),'duration_hours':float(df.duration_seconds.sum()/3600),'top_participant_effects':eff.nlargest(15,'participant_eta_squared')[['feature','participant_eta_squared']].to_dict('records'),'top_question_type_effects':eff.nlargest(15,'question_type_eta_squared')[['feature','question_type_eta_squared']].to_dict('records'),'top_question_id_effects':eff.nlargest(15,'question_id_eta_squared')[['feature','question_id_eta_squared']].to_dict('records')}
 (OUT/'ascoe_audio_feature_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
