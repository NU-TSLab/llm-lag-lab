"""Reuse the frozen acoustic extractor on the two new participants, read-only inputs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
INPUT=ROOT/'audio_inputs/新規'
PEOPLE={'N01':'miyazono','N02':'tooikunn'}
X=None


def init(out):
    global X
    p=ROOT/'20261113/weighted_score_audio_correlations/extract.py'
    spec=importlib.util.spec_from_file_location('pilot_historical_extractor',p)
    X=importlib.util.module_from_spec(spec);spec.loader.exec_module(X)
    X.OUT=out
    os.environ['NUMBA_CACHE_DIR']=str(out/'cache/numba')
    X.initialize()


def work(task):
    import numpy as np
    import soundfile as sf
    import librosa
    p=Path(task['path']);meta=sf.info(p);y,sr=sf.read(p,always_2d=True,dtype='float32')
    assert meta.channels>0 and y.shape[0]/sr>0
    target,_=librosa.load(p,sr=16000,mono=True)
    info=dict(sample_rate=int(sr),channels=int(meta.channels),subtype=meta.subtype,duration_seconds=meta.duration,
        peak_dbfs=float(20*np.log10(np.max(np.abs(y))+1e-10)),
        clipping_fraction=float(np.mean((y>=1-1/32768) |(y<=-1))),
        rms_dbfs=float(20*np.log10(np.sqrt(np.mean(y**2))+1e-10)),
        stereo_correlation=float(np.corrcoef(y.T)[0,1]) if meta.channels==2 else np.nan)
    v,ss=X.extract(task)
    db=20*np.log10(librosa.feature.rms(y=target,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    mask,raw,tmp,vals,th=X.segment(db,X.G['a'].WIN)
    spans=X.G['a'].m.spans(mask)
    runs=[dict(recording=task['recording'],run=i+1,start_s=s*.01,end_s=min(e*.01,meta.duration)) for i,(s,e) in enumerate(spans)]
    return dict(**v,**{k:q for k,q in info.items() if k not in v},pilot_id=task['pilot_id'],question_id=task['question_id']),ss,runs


def main(out):
    import hashlib
    import pandas as pd
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    if out.exists():raise FileExistsError(out)
    (out/'private').mkdir(parents=True,mode=0o700)
    materials=list((INPUT/' Materials').glob('*'));tasks=[]
    for pid,stem in PEOPLE.items():
        for q in [f'q{i}' for i in range(1,7)]+['normal']:
            p=INPUT/('normal' if q=='normal' else 'answer')/f'{stem}_{q}.wav'
            tasks.append(dict(recording=len(tasks)+1,pilot_id=pid,question_id=q,path=str(p),sha256=sha(p),transcript=''))
    history=pd.read_csv(ROOT/'diagnosis/tables/audio_inventory.csv')
    assert len(set(t['sha256'] for t in tasks))==14 and not set(history.sha256)&{t['sha256'] for t in tasks}
    watch={p:sha(p) for p in materials}|{Path(t['path']):t['sha256'] for t in tasks}
    f=[];s=[];a=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(out,),mp_context=get_context('spawn')) as pool:
        for i,(row,sen,seg) in enumerate(pool.map(work,tasks),1):
            f.append(row);s.extend(sen);a.extend(seg);print('Audio feature extraction',i,'/ 14',flush=True)
    for n,rows in [('音声特徴_全14録音.csv',f),('検出条件の感度.csv',s),('活動区間の時刻.csv',a)]:
        pd.DataFrame(rows).to_csv(out/n,index=False,encoding='utf-8-sig')
    pd.DataFrame(tasks).to_csv(out/'private/manifest.csv',index=False,encoding='utf-8-sig')
    assert all(sha(p)==h for p,h in watch.items())
    (out/'抽出の確認.json').write_text(json.dumps(dict(n_recordings=len(tasks),n_answers=12,n_baselines=2,
        waveforms_and_materials_preserved=True,byte_duplicates_vs_old_recordings=0,
        existing_extractor='20261113/weighted_score_audio_correlations/extract.py; both answer/normal mono 16 kHz before analysis',
        source_scores_used=False,initial_voice_not_true_response_latency=True),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'features');main(p.parse_args().out.resolve())
