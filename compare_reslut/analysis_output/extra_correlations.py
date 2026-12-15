"""Exploratory condition correlations excluding the three production features."""
from itertools import product
from pathlib import Path
import json

import librosa
import numpy as np
import pandas as pd
from scipy import fft
from scipy.stats import rankdata

from analyze import HERE, MAIN, SEED, change_runs, sources, bh

PREVIOUS = {
    'pause_mean':'内部ポーズの平均時間', 'pause_max':'最長の内部ポーズ',
    'long_pauses_per_min':'0.5秒以上の内部ポーズ数（内部1分あたり）',
    'active_seconds':'発話時間の合計', 'whole_ratio':'録音全体の発話割合', 'duration':'録音の長さ',
}
NEW = {
    'pause_median':'内部ポーズの中央値', 'pause_p90':'内部ポーズ長の90パーセンタイル',
    'pause_total':'内部ポーズの合計時間', 'pause_count':'内部ポーズの回数',
    'long_pause_fraction':'0.5秒以上のポーズの割合（回数ベース）',
    'run_p90':'連続発話区間長の90パーセンタイル',
    'long_run_fraction':'1秒以上続いた発話区間の割合（回数ベース）',
    'first_run_seconds':'最初の発話区間の長さ', 'speech_span_seconds':'最初から最後の発話までの長さ',
    'pitch_median_hz':'声の高さ（推定F0中央値）', 'pitch_iqr_st':'声の高さの変動幅（F0四分位範囲、半音）',
    'periodic_fraction':'周期性の高いフレームの割合（VAD活動内）',
    'level_iqr':'活動区間の音量変動幅（RMS dBFSの四分位範囲）',
    'centroid_median':'周期性の高い音のスペクトル重心の中央値',
}
LABEL = PREVIOUS | NEW


def fixed_mask(db):
    q10,q90=np.percentile(db,[10,90])
    c=MAIN
    t=max(q10+c['alpha']*(q90-q10),db.max()-c['cap_db'])+c['shift_db']
    mask=db>t
    for a,b in change_runs(mask):
        if b-a<round(c['min_speech_seconds']/.01):
            mask[a:b]=False
    for a,b in change_runs(~mask):
        if 0<a and b<len(mask) and b-a<round(c['gap_seconds']/.01):
            mask[a:b]=True
    return mask


def pitch_and_spectrum(y,mask):
    # Centered 50 ms windows, sampled every second 10 ms VAD frame.
    n=800
    steps=np.flatnonzero(mask[::2])*2
    k=steps*160
    keep=(k>=n//2)&(k+n//2<=len(y))
    k=k[keep]
    if not len(k):
        return {f:np.nan for f in ('pitch_median_hz','pitch_iqr_st','periodic_fraction','centroid_median')}
    x=np.lib.stride_tricks.sliding_window_view(y,n)[k-n//2].astype(np.float64)
    x-=x.mean(axis=1,keepdims=True)
    # Normalized autocorrelation on each overlapping segment; search 55--450 Hz.
    lag=np.arange(34,293)
    ft=fft.rfft(x,n=1600,axis=1)
    corr=fft.irfft(np.abs(ft)**2,n=1600,axis=1)[:,lag]
    energy=np.c_[np.zeros(len(x)),np.cumsum(x*x,axis=1)]
    denom=np.sqrt(np.maximum(energy[:,n-lag]*(energy[:,-1:]-energy[:,lag]),1e-24))
    val=corr/denom
    peaks=(val[:,1:-1]>=val[:,:-2])&(val[:,1:-1]>val[:,2:])
    peaks=np.pad(peaks,((0,0),(1,1)),constant_values=False)
    cand=np.where(peaks,val,-1)
    best=np.max(cand,axis=1)
    idx=np.argmax(peaks&(cand>=.90*best[:,None]),axis=1)
    ok=best>=.70
    f0=16000/lag[idx[ok]]
    out=dict(periodic_fraction=float(np.mean(ok)),pitch_median_hz=np.nan,pitch_iqr_st=np.nan,centroid_median=np.nan)
    if len(f0)>=5:
        out['pitch_median_hz']=float(np.median(f0))
        out['pitch_iqr_st']=float(np.subtract(*np.percentile(12*np.log2(f0),[75,25])))
        spectrum=np.abs(fft.rfft(x[ok]*np.hanning(n),axis=1))
        hz=fft.rfftfreq(n,1/16000)
        out['centroid_median']=float(np.median(spectrum@hz/np.maximum(1e-12,spectrum.sum(1))))
    return out


def measure(y):
    db=20*np.log10(librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    mask=fixed_mask(db)
    runs=change_runs(mask)
    assert runs
    first,last=runs[0][0],runs[-1][1]
    runsizes=np.array([b-a for a,b in runs])
    gaps=np.array([b-a for a,b in change_runs(~mask) if a>first and b<last])
    return dict(pause_median=np.median(gaps)*.01 if len(gaps) else 0.,
                pause_p90=np.percentile(gaps,90)*.01 if len(gaps) else 0.,
                pause_total=float(gaps.sum()*.01),pause_count=len(gaps),
                long_pause_fraction=float(np.mean(gaps>=50)) if len(gaps) else 0.,
                run_p90=float(np.percentile(runsizes,90)*.01),long_run_fraction=float(np.mean(runsizes>=100)),
                first_run_seconds=runsizes[0]*.01,speech_span_seconds=(last-first)*.01,
                level_iqr=float(np.subtract(*np.percentile(db[mask],[75,25]))),
                **pitch_and_spectrum(y,mask))


def rho(d):
    n=d.shape[-1]
    r=rankdata(np.concatenate([-d,d],axis=-1),axis=-1)-(2*n+1)/2
    x=np.r_[-np.ones(n),np.ones(n)]*.5
    den=np.linalg.norm(r,axis=-1)*np.linalg.norm(x)
    return np.divide(r@x,den,out=np.full(np.shape(den),np.nan),where=den>0)


def compare_one(data,k):
    z=data.pivot(index=['id','slot'],columns='condition',values=k).dropna()[['easy','difficult']]
    p=z.groupby('id',sort=True).mean()
    d=(p.easy-p.difficult).to_numpy()
    n=len(p)
    rng=np.random.default_rng(SEED)
    obs=float(rho(d))
    flips=np.asarray(list(product([-1,1],repeat=n)),dtype=np.int8)
    pv=float(np.mean(np.abs(rho(flips*d))>=abs(obs)-1e-12))
    ci=np.nanquantile(rho(d[rng.integers(n,size=(10000,n))]),[.025,.975])
    return dict(feature=k,label=LABEL[k],n_people=n,n_recording_pairs=len(z),rho=obs,
                abs_rho=abs(obs),ci_low=ci[0],ci_high=ci[1],paired_p=pv)


def main():
    existing=HERE/'results'
    out=HERE/'extra_correlations'
    out.mkdir(exist_ok=False,mode=0o700)
    old=pd.read_csv(existing/'特徴_回答別.csv')
    rows=[]
    for i,r in enumerate(sources(),1):
        y,sr=librosa.load(r['file'],sr=16000,mono=True)
        assert sr==16000
        rows.append({k:r[k] for k in ('id','condition','slot')}|measure(y))
        if i%49==0:
            print(f'{i}/196 files processed',flush=True)
    fresh=pd.DataFrame(rows)
    keys=['id','condition','slot']
    a=old[keys+list(PREVIOUS)+['first_run_seconds','speech_span_seconds']].merge(
        fresh,on=keys,validate='one_to_one',suffixes=('_old',''))
    assert len(a)==196
    for k in ['first_run_seconds','speech_span_seconds']:
        assert np.allclose(a[k],a.pop(k+'_old'),rtol=0,atol=1e-12)
    result=pd.DataFrame([compare_one(a,k) for k in LABEL])
    result['q_bh_20']=bh(result.paired_p)
    result=result.sort_values('abs_rho',ascending=False,kind='stable',ignore_index=True)
    result.insert(0,'rank',np.arange(len(result))+1)
    a.to_csv(out/'追加特徴_回答別.csv',index=False,encoding='utf-8-sig')
    result.to_csv(out/'条件と追加特徴の相関_全20候補.csv',index=False,encoding='utf-8-sig')
    (out/'設定.json').write_text(json.dumps(dict(scope='exploratory; easy=1, difficult=0; within-person centered',
        candidates=LABEL,seed=SEED,n_bootstrap=10000,n_audio=len(a),frozen_vad=MAIN),ensure_ascii=False,indent=2),encoding='utf-8')
    print(result[['rank','feature','n_people','n_recording_pairs','rho','ci_low','ci_high','paired_p','q_bh_20']]
          .round(4).to_string(index=False))


if __name__=='__main__':
    main()
