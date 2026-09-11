#!/usr/bin/env python3
"""Extract response-onset, internal-pause and conservative filler features."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import re
import librosa
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'audio_inputs'
OUT=Path(__file__).resolve().parent/'participant_level_revalidation'
SR=16000;FRAME=512;HOP=160  # 32-ms analysis frame, 10-ms step
NAME=re.compile(r'(.+)_q([1-6])$')
FILLER=re.compile(r'(?<![ぁ-んァ-ヶ一-龥])(?:えー+っと?|ええと|えっと|うー+ん|んー+|あのー+|そのー+|まあー+)(?![ぁ-んァ-ヶ一-龥])')

def spans(mask):
    changes=np.diff(np.r_[False,mask,False].astype(np.int8))
    return list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))

def clean_mask(mask,min_speech=.10,fill_gap=.15):
    x=mask.copy();min_frames=int(round(min_speech*SR/HOP));gap_frames=int(round(fill_gap*SR/HOP))
    for s,e in spans(x):
        if e-s<min_frames:x[s:e]=False
    for s,e in spans(~x):
        if s>0 and e<len(x) and e-s<gap_frames:x[s:e]=True
    return x

def extract(path):
    m=NAME.fullmatch(path.stem)
    if not m:raise ValueError(path.name)
    y,_=librosa.load(path,sr=SR,mono=True);duration=len(y)/SR
    rms=librosa.feature.rms(y=y,frame_length=FRAME,hop_length=HOP,center=True)[0]
    db=20*np.log10(rms+1e-10);noise=float(np.percentile(db,10));speech=float(np.percentile(db,90))
    # Adaptive threshold; cap at 30 dB below the recording peak.
    threshold=max(noise+.35*(speech-noise),float(db.max()-30))
    active=clean_mask(db>threshold)
    speech_spans=spans(active)
    text=path.with_suffix('.txt').read_text(encoding='utf-8-sig')
    compact=re.sub(r'\s+','',text)
    filler_matches=FILLER.findall(text)
    row={'response_id':path.stem,'participant_id':m.group(1),'question_id':'q'+m.group(2),'audio_file':path.name,
         'duration_seconds':duration,'vad_noise_floor_db':noise,'vad_speech_level_db':speech,'vad_threshold_db':threshold,
         'filler_count_conservative':len(filler_matches),'filler_forms':'|'.join(filler_matches),'transcript_characters':len(compact)}
    if not speech_spans:
        row.update(response_onset_latency_seconds=np.nan,trailing_silence_seconds=np.nan,analysis_span_seconds=np.nan,
                   internal_pause_count=np.nan,internal_pause_over_0_25_count=np.nan,internal_pause_over_0_5_count=np.nan,
                   internal_pause_over_1_0_count=np.nan,internal_pause_seconds=np.nan,internal_pause_mean_seconds=np.nan,
                   internal_pause_max_seconds=np.nan,internal_pause_over_0_5_per_minute=np.nan,internal_speech_ratio=np.nan,
                   continuous_speech_mean_seconds=np.nan,continuous_speech_max_seconds=np.nan,filler_per_minute=np.nan,
                   filler_per_100_characters=np.nan)
        return row
    first,last=speech_spans[0][0],speech_spans[-1][1]
    internal=[(s,e) for s,e in spans(~active) if s>=first and e<=last and s>first and e<last]
    pauses=np.array([(e-s)*HOP/SR for s,e in internal],float)
    utter=np.array([(e-s)*HOP/SR for s,e in speech_spans],float)
    span=max((last-first)*HOP/SR,1e-9);internal_sec=float(pauses.sum())
    row.update(response_onset_latency_seconds=first*HOP/SR,
               trailing_silence_seconds=max(0,duration-last*HOP/SR),analysis_span_seconds=span,
               internal_pause_count=len(pauses),internal_pause_over_0_25_count=int(np.sum(pauses>.25)),
               internal_pause_over_0_5_count=int(np.sum(pauses>.5)),internal_pause_over_1_0_count=int(np.sum(pauses>1)),
               internal_pause_seconds=internal_sec,internal_pause_mean_seconds=float(pauses.mean()) if len(pauses) else 0.,
               internal_pause_max_seconds=float(pauses.max()) if len(pauses) else 0.,
               internal_pause_over_0_5_per_minute=float(np.sum(pauses>.5)/(span/60)),
               internal_speech_ratio=max(0,1-internal_sec/span),continuous_speech_mean_seconds=float(utter.mean()),
               continuous_speech_max_seconds=float(utter.max()),filler_per_minute=len(filler_matches)/(span/60),
               filler_per_100_characters=100*len(filler_matches)/max(len(compact),1))
    return row

def main():
    OUT.mkdir(exist_ok=True)
    files=sorted(SRC.glob('*_q[1-6].wav'));rows=[];manifest=[];errors=[]
    for i,p in enumerate(files,1):
        for f in (p,p.with_suffix('.txt')):
            manifest.append({'file':str(f.relative_to(ROOT)),'sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest()})
        try:rows.append(extract(p))
        except Exception as e:errors.append({'file':p.name,'error':repr(e)})
        print(f'{i}/{len(files)}',flush=True)
    for x in manifest:assert hashlib.file_digest((ROOT/x['file']).open('rb'),'sha256').hexdigest()==x['sha256']
    data=pd.DataFrame(rows).sort_values(['participant_id','question_id'])
    assert not errors and len(data)==120 and data.participant_id.nunique()==20
    data.to_csv(OUT/'refined_fluency_features_120.csv',index=False,encoding='utf-8-sig')
    numeric=[c for c in data.select_dtypes('number').columns]
    agg=data.groupby('participant_id')[numeric].agg(['mean','std','median','min','max'])
    agg.columns=[f'{a}_{b}' for a,b in agg.columns];agg.reset_index().to_csv(OUT/'refined_fluency_by_participant.csv',index=False,encoding='utf-8-sig')
    q=data.groupby('question_id')[numeric].agg(['mean','std','median','min','max']);q.columns=[f'{a}_{b}' for a,b in q.columns];q.reset_index().to_csv(OUT/'refined_fluency_by_question.csv',index=False,encoding='utf-8-sig')
    (OUT/'extraction_manifest.json').write_text(json.dumps({'files':manifest,'errors':errors},ensure_ascii=False,indent=2))
    print(json.dumps({'responses':len(data),'participants':data.participant_id.nunique(),'missing':int(data.isna().sum().sum()),'filler_total':int(data.filler_count_conservative.sum())},ensure_ascii=False))

if __name__=='__main__':main()
