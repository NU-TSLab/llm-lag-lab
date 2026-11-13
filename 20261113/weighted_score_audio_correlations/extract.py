"""Re-extract acoustic/temporal candidates from196 originals, without altering sources."""
from pathlib import Path
import os,sys,json,time,hashlib,importlib.util,re,argparse
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
os.environ['NUMBA_CACHE_DIR']=str(OUT/'runtime_cache/numba')
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

# name: Japanese label, family, unit, mechanism/limitation. Fixed before results.
FEATURES={
 'onset':('発声待ち時間','時間・流暢性','秒','カット後録音開始から最初の活動まで。質問終了後潜時ではない'),
 'span':('回答区間長','発話量','秒','最初から最後の活動まで'),
 'active_raw':('実活動時間合計','発話量','秒','短い間を結合する前の活動フレーム合計。正しい説明時間ではない'),
 'run_mean':('平均連続発話時間','時間・流暢性','秒','結合後の活動区間長の平均'),
 'run_median':('連続発話時間中央値','時間・流暢性','秒','結合後の活動区間長中央値'),
 'run_max':('最大連続発話時間','時間・流暢性','秒','結合後の活動区間長最大値'),
 'run_sd':('連続発話時間標準偏差','時間・流暢性','秒','区間長のばらつき'),
 'run_cv':('連続発話時間変動係数','時間・流暢性','無次元','標準偏差/平均。区間1個は欠測'),
 'ratio':('内部発話割合','時間・流暢性','割合','最初から最後の活動区間内の結合後活動割合'),
 'pause_mean':('内部ポーズ平均時間','ポーズ','秒','内部の低音量区間長の平均。0区間は欠測'),
 'pause_median':('内部ポーズ中央値','ポーズ','秒','内部ポーズ中央値'),
 'pause_max':('内部ポーズ最大時間','ポーズ','秒','内部ポーズ最大値'),
 'pause_cv':('内部ポーズ変動係数','ポーズ','無次元','標準偏差/平均。0または1区間は欠測'),
 'pause_per_minute':('内部ポーズ頻度','ポーズ','回/分','ポーズ数×60/回答区間長'),
 'pause_ge_1_fraction':('1秒以上ポーズの割合','ポーズ','割合','内部ポーズ中の1秒以上の比率。0区間は欠測'),
 'early_pause_fraction':('冒頭3秒のポーズ占有割合','ポーズ','割合','発声後3秒に重なるポーズ時間/内部ポーズ合計'),
 'post2_speech_ratio':('長いポーズ後2秒の活動割合','ポーズ後','割合','1秒以上ポーズ後に2秒確保できた区間のみ'),
 'f0_mean':('F0平均','韻律','Hz','pYIN有声推定のみ。声質・性別・収録条件も影響'),
 'f0_std':('F0標準偏差','韻律','Hz','pYIN有声推定の標準偏差'),
 'f0_cv':('F0変動係数','韻律','無次元','有声F0標準偏差/平均'),
 'f0_change':('F0隣接フレーム変化量','韻律','Hz/フレーム','時間的に隣接した有声フレーム対だけの絶対差平均'),
 'active_db_mean':('活動区間の平均音量','音量','相対dB','録音内RMSのdB。校正音圧ではなくマイク条件に依存'),
 'active_db_std':('活動区間の音量変動','音量','dB','活動中RMS dB標準偏差'),
 'flux':('活動区間のスペクトル変化量','音響・探索','無次元','L2正規化スペクトルの隣接差。両フレームとも活動時のみ'),
 'centroid':('活動区間のスペクトル重心','音響・探索','Hz','声質・発音・録音条件にも影響'),
 'zcr':('活動区間のゼロ交差率','音響・探索','割合','声質・雑音に依存する探索指標'),
 'speech_rate_proxy':('話速（モーラ近似）','文字起こし補助','モーラ/秒','辞書読みモーラ数/回答区間長。ASR誤りの影響あり'),
 'articulation_rate_proxy':('調音速度（モーラ近似）','文字起こし補助','モーラ/秒','辞書読みモーラ数/結合前活動時間'),
 'filler_rate_proxy':('フィラー頻度（転記近似）','文字起こし補助','回/分','既存の正規表現検出。逐語転記の完全性に依存'),
 'repeat_rate_proxy':('隣接語繰り返し頻度（転記近似）','文字起こし補助','回/分','隣接同一語トークン/回答分数。言い直しの真の回数ではない'),
}
PROXY={f for f in FEATURES if f.endswith('_proxy')}
G={}


def exclusive(name):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    return p
def csvnew(name,rows):
    with exclusive(name).open('x',encoding='utf-8-sig',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)
def jsonnew(name,obj):
    with exclusive(name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def mdnew(name,text):
    with exclusive(name).open('x',encoding='utf-8') as f:f.write(text)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def initialize():
    import librosa
    # Reuse the actual old segmentation core and temporal/text feature functions.
    a=module('readonly_legacy_audio',ROOT/'20261029/six_step_diagnostics/analyze.py')
    temporal=module('readonly_temporal_values',ROOT/'20261022/temporal_dependency_validation/extract.py')
    tx=module('readonly_transcript_proxy',ROOT/'20261022/onset_fluency_validation/extract.py')
    G.update(librosa=librosa,a=a,temporal=temporal,tx=tx)


def segment(db,config):
    a=G['a'];r=a.r
    # One recording, fresh waveform-derived RMS. r.features supplies the unchanged3 features.
    r.G.update(db=[db],qlo=np.array([np.percentile(db,10)]),qhi=np.array([np.percentile(db,90)]),peaks=np.array([db.max()]))
    v,qc=r.features(config);assert v is not None
    threshold=max(r.G['qlo'][0]+config['alpha']*(r.G['qhi'][0]-r.G['qlo'][0]),db.max()-config['cap_db'])+config['shift_db']
    mask=db>threshold
    for s,e in a.m.spans(mask):
        if e-s<round(config['min_speech_seconds']/.01):mask[s:e]=False
    unmerged=mask.copy()
    for s,e in a.m.spans(~mask):
        if s>0 and e<len(mask) and e-s<round(config['gap_seconds']/.01):mask[s:e]=True
    runs=a.m.spans(mask);first,last=runs[0][0],runs[-1][1];pauses=[dict(start=s*.01,end=e*.01,duration=(e-s)*.01) for s,e in a.m.spans(~mask) if s>first and e<last]
    pa=pd.DataFrame(pauses,columns=['start','end','duration']);vals=G['temporal'].values(first*.01,(last-first)*.01,pa)
    assert np.allclose(v[0],[first*.01,vals['run_mean'],mask[first:last].mean()])
    return mask,unmerged,vals,v[0],threshold


def extract(task):
    started=time.monotonic();librosa=G['librosa'];a=G['a'];path=Path(task['path']);assert sha(path)==task['sha256']
    y,sr=librosa.load(path,sr=16000,mono=True);assert sr==16000 and np.isfinite(y).all()
    rms=librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0];db=20*np.log10(rms+1e-10)
    mask,raw,t,core,threshold=segment(db,a.WIN)
    out={f:np.nan for f in FEATURES};out.update(onset=core[0],run_mean=core[1],ratio=core[2],span=t['S']+t['P'],active_raw=float(raw.sum()*.01),
        **{f:t[f] for f in ['run_median','run_max','run_sd','run_cv','pause_mean','pause_median','pause_max','pause_cv','pause_per_minute','pause_ge_1_fraction','early_pause_fraction','post2_speech_ratio']})
    if t['N']==0:out['pause_mean']=np.nan
    out['active_db_mean']=float(db[mask].mean());out['active_db_std']=float(db[mask].std())
    S=np.abs(librosa.stft(y,n_fft=512,hop_length=160,center=True));assert S.shape[1]==len(mask)
    normalized=S/(np.linalg.norm(S,axis=0,keepdims=True)+1e-12);flux=np.linalg.norm(np.diff(normalized,axis=1),axis=0);active_pairs=mask[1:]&mask[:-1]
    out['flux']=float(flux[active_pairs].mean()) if active_pairs.any() else np.nan
    centroid=librosa.feature.spectral_centroid(S=S,sr=sr)[0];out['centroid']=float(centroid[mask].mean())
    zcr=librosa.feature.zero_crossing_rate(y,frame_length=512,hop_length=160,center=True)[0];out['zcr']=float(zcr[mask].mean())
    pitch_start=time.monotonic()
    f0,vf,vp=librosa.pyin(y,fmin=60,fmax=500,sr=16000,frame_length=2048,hop_length=512)
    finite=np.isfinite(f0)&vf
    if finite.sum()>=3:
        v=f0[finite];out.update(f0_mean=float(v.mean()),f0_std=float(v.std()),f0_cv=float(v.std()/v.mean()))
        adjacent=finite[1:]&finite[:-1]
        out['f0_change']=float(abs(np.diff(f0))[adjacent].mean()) if adjacent.any() else np.nan
    if task['transcript']:
        text=Path(task['transcript']).read_text(encoding='utf-8-sig');tf=G['tx'].textfeatures(text)
        out.update(speech_rate_proxy=tf['mora_proxy']/out['span'],articulation_rate_proxy=tf['mora_proxy']/out['active_raw'] if out['active_raw']>0 else np.nan,
            filler_rate_proxy=60*tf['filler_count_proxy']/out['span'],repeat_rate_proxy=60*tf['repeat_adjacent_proxy']/out['span'])
    sensitivities=[]
    for name,config in [('legacy',a.BASE),('gap035',dict(a.WIN,gap_seconds=.35))]:
        mm,rr,tt,cc,th=segment(db,config)
        sensitivities.append(dict(recording=task['recording'],setting=name,onset=cc[0],run_mean=cc[1],ratio=cc[2],pause_mean=tt['pause_mean'] if tt['N'] else np.nan))
    assert sha(path)==task['sha256']
    out.update(recording=task['recording'],threshold_db=float(threshold),duration_seconds=len(y)/sr,run_count=t['run_count'],pause_count=t['N'],
        pitch_voiced_frames=int(finite.sum()),pitch_total_frames=len(f0),pitch_seconds=time.monotonic()-pitch_start,
        extraction_seconds=time.monotonic()-started)
    with exclusive(f'private/recording_{task["recording"]:03d}.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    return out,sensitivities


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=12);args=parser.parse_args();start=time.monotonic()
    manifest=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv');mapping=pd.read_csv(ROOT/'20261028/extended_vad_search/recording_map.csv')
    rawmap=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text());reverse={pid:raw for raw,pid in rawmap.items()}
    byrecord={int(r.answer):r for r in mapping.itertuples()};tasks=[]
    for r in manifest.itertuples():
        tx=''
        if r.recording in byrecord:
            info=byrecord[r.recording];p=Path(r.path).with_suffix('.txt')
            if not p.exists():p=ROOT/'20261019/comprehension_models/transcriptions/session1/text'/f'{reverse[info.participant_id]}_{info.question_id}.txt'
            assert p.exists();tx=str(p)
        tasks.append(dict(recording=int(r.recording),path=r.path,sha256=r.sha256,transcript=tx))
    (OUT/'private').mkdir(exist_ok=True);os.chmod(OUT/'private',0o700)
    csvnew('private/source_manifest.csv',tasks);os.chmod(OUT/'private/source_manifest.csv',0o600)
    jsonnew('protocol.json',dict(target='Previously all28-defined difficulty weighted continuous score, no new class label or model search',
        candidates=FEATURES,n_base_features=len(FEATURES),pure_audio=26,transcript_proxy=4,
        normalization='Raw and (answer-baseline)/(|baseline|+max(.1*old20 median abs baseline,.001)). Proxy has no baseline transcript: raw only.',
        aggregation='6-answer arithmetic mean per person; median sensitivity; no treating168 answers as168 people',
        primary='All28 Spearman, person permutation p, BH across all raw+relative candidate tests',
        secondary='old20/new8 subgroups, participant bootstrap CI, leave-one-person-out stability, score-length/cohort rank residuals',
        primary_feature_scope='Candidates fixed before correlations, based on prior extraction code and uncertainty/answering literature; not known-valid knowledge indicators',
        pitch='Fresh librosa.pyin 60..500Hz sr16000 frame2048 hop512; adjacent voiced pairs only; at least3 voiced frames',
        VAD='Frozen WIN (.425,25,+1,.20,.08); no VAD selection by new score',
        sensitivity='legacy (.35,30,0,.15,.10) and WIN withgap.35 for3 original features andpause_mean',
        no_pause='pause statistics missing if none; never infer no pause means perfect fluency',
        literature=['https://aclanthology.org/N09-2027/','https://web.stanford.edu/~clark/1990s/Smith.Clark.93.pdf'],
        causal='No causal or heldout prediction claim; weighted score definition itself exploratory',workers=args.workers))
    rows=[];sensitivity=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
        for i,(result,sens) in enumerate(pool.map(extract,tasks),1):
            rows.append(result);sensitivity.extend(sens)
            if i%10==0 or i==len(tasks):print('Extracted',i,'/',len(tasks),'elapsed',round(time.monotonic()-start,1),flush=True)
    csvnew('recording_features_196.csv',rows);csvnew('sensitivity_recording_features.csv',sensitivity)
    csvnew('feature_dictionary.csv',[dict(feature=f,name_ja=v[0],family=v[1],unit=v[2],definition=v[3],baseline_available=f not in PROXY) for f,v in FEATURES.items()])
    assert all(sha(r.path)==r.sha256 for r in manifest.itertuples())
    jsonnew('extraction_validation.json',dict(recordings=196,answers=168,baselines=28,original_audio_hashes_unchanged=True,
        seconds=time.monotonic()-start,fresh_pyin=True,all_features_reextracted=True))
    print('EXTRACTION COMPLETE',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':main()
