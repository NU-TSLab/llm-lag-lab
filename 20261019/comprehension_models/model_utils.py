"""ローカル音声抽出・固定前処理・分類の共通実装。外部通信なし。"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import librosa
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression

LABELS = np.array(['低', '中', '高'])
AUDIO = ['response_onset_latency_seconds', 'internal_speech_ratio', 'continuous_speech_mean_seconds']
TEXT = ['sentence_score', 'vocabulary_score']
SETTINGS = dict(sample_rate=16000, frame_length=512, hop_length=160, alpha=.35,
                peak_cap_db=30., min_speech_seconds=.10, fill_gap_seconds=.15)
MODES = ('audio', 'text_audio')
FORMAT_VERSION = 'comprehension_20261019_v1'

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def spans(mask):
    change=np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(change==1),np.flatnonzero(change==-1)))

def extract_audio(path, settings=None):
    cfg = dict(SETTINGS if settings is None else settings)
    y,sr=librosa.load(path,sr=cfg['sample_rate'],mono=True)
    if len(y)<cfg['frame_length'] or not np.isfinite(y).all():
        raise ValueError(f'短すぎる音声、または非有限値: {path}')
    peak=float(np.max(np.abs(y)))
    if peak<1e-7:
        raise ValueError(f'無音音声は推定できません: {path}')
    rms=librosa.feature.rms(y=y,frame_length=cfg['frame_length'],hop_length=cfg['hop_length'],center=True)[0]
    db=20*np.log10(rms+1e-10)
    threshold=max(np.percentile(db,10)+cfg['alpha']*(np.percentile(db,90)-np.percentile(db,10)),
                  db.max()-cfg['peak_cap_db'])
    active=db>threshold
    step=cfg['hop_length']/sr
    for s,e in spans(active):
        if e-s < round(cfg['min_speech_seconds']/step): active[s:e]=False
    for s,e in spans(~active):
        if s>0 and e<len(active) and e-s < round(cfg['fill_gap_seconds']/step): active[s:e]=True
    runs=spans(active)
    if not runs: raise ValueError(f'有効な活動区間を検出できません: {path}')
    first,last=runs[0][0],runs[-1][1]
    # 演算順も従来と揃え、既存特徴との一致を確認する。
    pauses=np.array([(e-s)*cfg['hop_length']/sr for s,e in spans(~active) if s>first and e<last])
    lengths=np.array([(e-s)*cfg['hop_length']/sr for s,e in runs])
    span=(last-first)*cfg['hop_length']/sr
    result=dict(response_onset_latency_seconds=first*cfg['hop_length']/sr,
        internal_speech_ratio=max(0.,1-pauses.sum()/span),continuous_speech_mean_seconds=float(lengths.mean()))
    qc=dict(duration_seconds=len(y)/sr,activity_seconds=float(active.sum()*step),
            peak=peak,clipped_sample_fraction=float(np.mean(np.abs(y)>=.999)),threshold_db=float(threshold))
    if qc['activity_seconds']<.1: raise ValueError(f'活動区間が短すぎます: {path}')
    return result,qc

def relative(frame, floors):
    a=frame[AUDIO].to_numpy(float)
    n=frame[['normal_'+f for f in AUDIO]].to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(n).all():
        raise ValueError('回答・基準音声の特徴には有限値が必要です')
    return (a-n)/(np.abs(n)+np.asarray(floors))

def fit_preprocessor(frame):
    n=frame[['normal_'+f for f in AUDIO]].to_numpy(float)
    floor=np.maximum(np.nanmedian(np.abs(n),axis=0)*.1,.001)
    x=relative(frame,floor)
    med={str(q):np.median(x[frame.question_id.eq(q).to_numpy()],axis=0).tolist()
         for q in sorted(frame.question_id.unique())}
    return dict(speaker_floors=floor.tolist(),question_medians=med)

def transform(frame, prep, mode, question_policy='training'):
    if mode not in MODES: raise ValueError(mode)
    if question_policy not in ('training','none'): raise ValueError(question_policy)
    x=relative(frame,prep['speaker_floors'])
    if question_policy=='training':
        for q in frame.question_id.unique():
            if str(q) not in prep['question_medians']: raise ValueError(f'未登録の設問: {q}')
            x[frame.question_id.eq(q).to_numpy()]-=np.asarray(prep['question_medians'][str(q)])
    if mode=='text_audio':
        t=frame[TEXT].to_numpy(float)
        if not np.isfinite(t).all(): raise ValueError('統合モデルには有限の文章難易度・専門語彙難易度が必要です')
        x=np.c_[t,x]
    return x

def classifier():
    return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),
        LogisticRegression(C=.1,penalty='l2',class_weight='balanced',max_iter=3000,random_state=42))

def probabilities(pipeline,x):
    p=pipeline.predict_proba(x)
    return p[:,[list(pipeline.classes_).index(z) for z in LABELS]]

def aggregate(p):
    s=np.sort(p,axis=1)
    w=np.maximum(s[:,-1]-s[:,-2],.05)
    out=np.average(p,axis=0,weights=w)
    return out/out.sum()

def predict_frame(bundle,frame,question_policy='training'):
    if bundle.get('format_version')!=FORMAT_VERSION: raise ValueError('モデル形式が一致しません')
    return probabilities(bundle['pipeline'],transform(frame,bundle['preprocessor'],bundle['mode'],question_policy))
