"""Audio extraction, 243-condition sensitivity, and blinded listening materials."""
import argparse
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from run_models import (ROOT,HERE,CODE_ROOT,SRC,D,IDS,Y,S,N,PS,AA,NN,QA,SEED,LABEL,MODELS,LOPO_TR,
                        prep,fit,predict,assess,correction,to_csv,to_json)

EXT=ROOT/'20261028/extended_vad_search'
from lopo32_new_features import load

def files():
    qc=pd.read_csv(EXT/'source_hashes_private.csv').set_index('recording')
    m=pd.read_csv(EXT/'recording_map.csv').set_index(['participant_id','question_id'])
    z=pd.read_csv(SRC/'private/source_manifest.csv').set_index(['participant_id','question_id'])
    paths={}; baseline={}
    for p in IDS:
        for j in range(1,7):
            k=(p,f'q{j}')
            if k in m.index:
                paths[k]=Path(qc.loc[m.loc[k,'answer'],'path'])
                baseline[p]=Path(qc.loc[m.loc[k,'baseline'],'path'])
            else:
                paths[k]=Path(z.loc[k,'path']); baseline[p]=Path(z.loc[(p,'normal'),'path'])
    assert len(paths)==192 and len(baseline)==32 and all(p.is_file() for p in [*paths.values(),*baseline.values()])
    return paths,baseline

def texts():
    z=pd.read_csv(EXT/'input_snapshot.csv',keep_default_na=False).set_index(['participant_id','question_id'])
    result=[]
    for r in D.itertuples():
        k=(r.participant_id,r.question_id)
        if k in z.index:
            line=z.loc[k,'transcription']
        else:
            f=SRC/'private/asr'/f'{k[0]}_{k[1]}.json'
            line=''.join(s['text'] for s in json.loads(f.read_text())['segments']) if f.is_file() else None
        result.append(len(''.join(line.split())) if isinstance(line,str) else np.nan)
    return np.array(result)

R=None
NEW_INDEX=None
OLD_INDEX=None

def vad_input():
    import librosa
    global R,NEW_INDEX,OLD_INDEX
    diag=load('evidence_vad',ROOT/'20261029/six_step_diagnostics/analyze.py')
    R=diag.r; R.init()
    raw=R.G['db'][:]
    mapping=pd.read_csv(EXT/'recording_map.csv').set_index(['participant_id','question_id'])
    old_keys=list(D.iloc[:28*6][['participant_id','question_id']].itertuples(index=False,name=None))
    OLD_INDEX=mapping.loc[old_keys,['answer','baseline']].to_numpy()
    p,b=files()
    ix={}
    for who in IDS[-4:]:
        for q in [*(f'q{s}' for s in range(1,7)),'normal']:
            wave,_=librosa.load(b[who] if q=='normal' else p[who,q],sr=16000,mono=True)
            ix[who,q]=len(raw)
            raw.append(20*np.log10(librosa.feature.rms(y=wave,frame_length=512,hop_length=160,center=True)[0]+1e-10))
    NEW_INDEX=np.array([[ix[who,f'q{q}'],ix[who,'normal']] for who in IDS[-4:] for q in range(1,7)])
    R.G.update(db=raw,qlo=np.array([np.percentile(z,10) for z in raw]),
               qhi=np.array([np.percentile(z,90) for z in raw]),peaks=np.array([z.max() for z in raw]))
    v,_=R.features(diag.WIN)
    both=np.vstack([OLD_INDEX,NEW_INDEX])
    np.testing.assert_allclose(v[both[:,0]],AA,rtol=0,atol=1e-12)
    np.testing.assert_allclose(v[both[:,1]],NN,rtol=0,atol=1e-12)
    return diag.WIN,both

def vad_trial(c):
    v,qc=R.features(c)
    if v is None:return dict(**c,valid=False,invalid_recording=qc['invalid_recording'])
    idx=np.vstack([OLD_INDEX,NEW_INDEX])
    a,n=v[idx[:,0]],v[idx[:,1]]
    z={m:[] for m in ('audio3','A')}
    for i,tr in enumerate(LOPO_TR):
        x,_,_=prep(tr,a,n)
        for m in z:
            cols=MODELS[m]; z[m].append(predict(fit(x,tr,cols),x,i,cols)[0].argmax())
    ars={m:assess(m,np.array(val)) for m,val in z.items()}
    return dict(**c,valid=True,a_correct=ars['A']['correct'],ref_correct=ars['audio3']['correct'],
                a_mid_correct=ars['A']['mid_correct'],ref_mid_correct=ars['audio3']['mid_correct'],
                delta=ars['A']['correct']-ars['audio3']['correct'])

def vad():
    vad_input()
    dev=ROOT/'20261029/six_step_diagnostics/01_planned_conditions.csv'
    pp=pd.read_csv(dev).query('family=="neighborhood"').to_dict('records')
    assert len(pp)==243
    with ProcessPoolExecutor(8,mp_context=get_context('fork')) as pool:
        rows=[]
        for i,row in enumerate(pool.map(vad_trial,pp,chunksize=2),1):
            rows.append(row)
            if i%40==0: print('VAD',i,flush=True)
    to_csv('vad243_a_vs_audio3.csv',rows)

def runs(w,config):
    import librosa
    db=20*np.log10(librosa.feature.rms(y=w,frame_length=512,hop_length=160,center=True)[0]+1e-10)
    qlo=np.percentile(db,10); qhi=np.percentile(db,90)
    threshold=max(qlo+config['alpha']*(qhi-qlo),db.max()-config['cap_db'])+config['shift_db']
    mask=db>threshold
    def spans(z):
        ix=np.flatnonzero(np.diff(np.r_[False,z,False]))
        return zip(ix[::2],ix[1::2])
    for s,e in spans(mask):
        if e-s<round(config['min_speech_seconds']/.01):mask[s:e]=False
    for s,e in spans(~mask):
        if s>0 and e<len(mask) and e-s<round(config['gap_seconds']/.01):mask[s:e]=True
    return np.array(list(spans(mask)),int)*.01,threshold

CONFIG=dict(alpha=.425,cap_db=25.,shift_db=1.,gap_seconds=.20,min_speech_seconds=.08)

def approx(w,secs,chars):
    import librosa
    f=librosa.yin(w,fmin=65,fmax=450,sr=16000,frame_length=1024,hop_length=320)
    auto=[]; voiced=[]
    for i,x in enumerate(f):
        loc=i*320
        if not any(a<=loc/16000<b for a,b in secs):continue
        chunk=w[max(0,loc-512):loc+512]
        lag=int(round(16000/x))
        if len(chunk)<lag*2:continue
        a=chunk[:-lag];b=chunk[lag:];r=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-16))
        if r>.45:voiced.append(x);auto.append(10*np.log10(r/max(1-r,1e-8)))
    a=np.array(voiced)
    return dict(f0_mean=np.mean(a) if len(a) else np.nan,f0_sd=np.std(a) if len(a) else np.nan,
                f0_median=np.median(a) if len(a) else np.nan,f0_iqr=np.diff(np.percentile(a,[25,75]))[0] if len(a) else np.nan,
                hnr_proxy=np.median(auto) if len(a) else np.nan,chars_per_active_sec=chars/np.diff(secs).sum() if len(secs) else np.nan)

def extract():
    import librosa
    table=HERE/'cache/deps'
    if not table.is_dir():table=CODE_ROOT/'cache/deps'
    if table.is_dir():sys.path.append(str(table))
    try:
        import opensmile
        extractor=opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,feature_level=opensmile.FeatureLevel.Functionals)
        version=opensmile.__version__
    except (ImportError, OSError, ValueError) as e:
        extractor=None;version=None;print('Optional eGeMAPS unavailable:',repr(e),flush=True)
    paths,base=files(); rows=[]; extra=[]; char=texts()
    for i,(key,path) in enumerate(list(paths.items())+[((p,'normal'),w) for p,w in base.items()]):
        w,_=librosa.load(path,sr=16000,mono=True)
        seg,thr=runs(w,CONFIG)
        dur=len(w)/16000; act=float(np.diff(seg).sum())
        if i<192:
            np.testing.assert_allclose([seg[0,0],np.diff(seg).mean(),act/(seg[-1,1]-seg[0,0])],AA[i],atol=1e-12,rtol=0)
        v=extractor.process_signal(w,16000).iloc[0].to_dict() if extractor else approx(w,seg,char[i] if i<192 else np.nan)
        rows.append(dict(participant_id=key[0],question_id=key[1],**v))
        extra.append(dict(participant_id=key[0],question_id=key[1],duration=dur,activity=act,asr_chars=char[i] if i<192 else np.nan,
                          wait=seg[0,0],first_end=seg[0,1],threshold_dbfs=thr))
        if (i+1)%48==0:print('extracted',i+1,flush=True)
    to_csv('duration_activity_chars.csv',extra)
    to_csv('eGeMAPSv02.csv' if version else 'acoustic_proxy.csv',rows)
    to_json('acoustics_version.json',dict(version=version,method='eGeMAPSv02 Functionals' if version else 'librosa YIN / periodic HNR proxy / ASR char per active s',
                                         sample_rate=16000,answer_count=192,baseline_count=32,n_acoustic_features=len(rows[0])-2))

def collect_correlations():
    info=json.loads((HERE/'tables/acoustics_version.json').read_text())
    z=pd.read_csv(HERE/'tables'/('eGeMAPSv02.csv' if info['version'] else 'acoustic_proxy.csv'))
    v=z[z.question_id!='normal'].set_index(['participant_id','question_id'])
    b=z[z.question_id=='normal'].set_index('participant_id').loc[IDS,v.columns].to_numpy()
    a=v.to_numpy(); bref=np.repeat(b,6,axis=0)
    rel=np.full_like(a,np.nan)
    for i,tr in enumerate(LOPO_TR):
        f=np.maximum(np.nanmedian(abs(b[tr]),axis=0)*.1,.001)
        x=(a-bref)/(abs(bref)+f)
        for q in range(6):
            mask=(QA==q)&(~D.cohort.eq('added4').to_numpy())
            x[mask]-=np.nanmedian(x[mask&np.isin(np.repeat(PS,6),tr)],axis=0)
        rel[i*6:i*6+6]=x[i*6:i*6+6]
    oof=pd.read_csv(HERE/'tables/oof_corrected_features.csv')
    all_rows=[]
    for used,o,vs in [('raw_raw','raw_',a),('corrected_raw','',a),('corrected_corrected','',rel)]:
        for unit in ['answers','participants']:
            for f in ['onset','run_mean']:
                y=oof[o+f].to_numpy()
                if unit=='participants':y=np.nanmean(y.reshape(N,6),axis=1)
                xx=vs if unit=='answers' else np.nanmean(vs.reshape(N,6,-1),axis=1)
                for j,k in enumerate(v.columns):
                    x=xx[:,j]; ok=np.isfinite(x)&np.isfinite(y)
                    rho=spearmanr(x[ok],y[ok]).statistic if ok.sum()>3 and np.std(x[ok])>0 and np.std(y[ok])>0 else np.nan
                    all_rows.append(dict(preprocessing=used,unit=unit,temporal=f,acoustic=k,rho=rho,n=int(ok.sum())))
    res=pd.DataFrame(all_rows).assign(abs_rho=lambda q:abs(q.rho)).sort_values('abs_rho',ascending=False)
    to_csv('acoustic_feature_correlations.csv',res)
    to_csv('acoustic_correlations_top10.csv',res.dropna(subset=['rho']).groupby(['preprocessing','unit','temporal'],sort=False).head(10))

def listening():
    p,_=files()
    rng=np.random.default_rng(SEED+2)
    raw=HERE/'annotation'
    (raw/'case_audio').mkdir(mode=0o700,exist_ok=False)
    ch=pd.read_csv(HERE/'tables/prediction_changes.csv')
    cases=ch[ch.outcome.isin(['improved','worsened'])]
    selected=[]
    for r in cases.itertuples():
        pool=ch[(ch.pair==r.pair)&(ch.truth==r.truth)&(ch.outcome=='both_correct')].copy()
        if pool.empty:raise ValueError(r)
        pool['other_cohort']=pool.cohort!=r.cohort;pool['score_delta']=abs(pool.score-r.score)
        ctl=pool.sort_values(['other_cohort','score_delta','participant_id']).iloc[0]
        selected.append(dict(pair=r.pair,participant_id=r.participant_id,control_id=ctl.participant_id,outcome=r.outcome,truth=r.truth,
                             same_cohort=not ctl.other_cohort,score_delta=ctl.score_delta))
    selected=pd.DataFrame(selected)
    members=sorted(set(selected.participant_id)|set(selected.control_id))
    targets=[k for k in p if k[0] in members]
    blind=[];key=[]
    for i,j in enumerate(rng.permutation(len(targets)),1):
        k=targets[j]; code=f'L{i:03}'; filename=f'case_audio/{code}.wav'
        with p[k].open('rb') as source,(raw/filename).open('xb') as dest:shutil.copyfileobj(source,dest)
        blind.append(dict(file=filename,review_code=code,question_id=k[1],speech_start_s='',content_start_s='',onset_sound_type='',vad_missed_or_extra='',vad_interval_s='',content_grade='',essential_points_and_notes=''))
        key.append(dict(review_code=code,participant_id=k[0],question_id=k[1]))
    pd.DataFrame(blind).to_csv(raw/'blind_listening.csv',index=False,mode='x',encoding='utf-8-sig')
    to_csv('private_listening_key.csv',key);to_csv('private_listening_case_control.csv',selected)

def extremes():
    import librosa
    from scipy.signal import stft
    from matplotlib import pyplot as plt
    from lopo32_figures import plot_style
    plot_style()
    p,_=files()
    out=HERE/'figures/vad_extremes';out.mkdir(mode=0o700,exist_ok=True)
    clips=HERE/'annotation/vad_extreme_audio';clips.mkdir(mode=0o700,exist_ok=True)
    old=pd.read_csv(HERE/'tables/duration_activity_chars.csv').query('question_id!="normal"')
    ranks=[]
    for typ,asc in [('low',True),('high',False)]:
        z=old.sort_values(['wait','participant_id','question_id'],ascending=[asc,True,True]).head(10)
        for j,r in enumerate(z.itertuples(),1):
            k=(r.participant_id,r.question_id); code=f'{typ}_{j:02}'
            with p[k].open('rb') as source,(clips/f'{code}.wav').open('xb') as dest:shutil.copyfileobj(source,dest)
            w,_=librosa.load(p[k],sr=16000,mono=True)
            seg,th=runs(w,CONFIG); a=max(0,r.wait-2.); b=min(r.duration,r.wait+2.5)
            st=int(a*16000);en=int(b*16000)
            f,t,Sz=stft(w[st:en],16000,nperseg=384,noverlap=288)
            fig,ax=plt.subplots(3,1,figsize=(10,5.7),height_ratios=[1,1,1.35],layout='constrained')
            for u in (0,1):
                sl=slice(None) if u==0 else slice(st,en)
                ix=np.arange(len(w))[sl]/16000
                ax[u].plot(ix,w[sl],color='#243651',lw=.65)
                ax[u].set_ylabel('振幅');ax[u].set_xlim((0,r.duration) if u==0 else (a,b))
            db=20*np.log10(abs(Sz)+1e-10)
            ax[2].pcolormesh(a+t,f,db,vmin=max(-100,db.max()-65),vmax=db.max(),cmap='magma',shading='auto')
            ax[2].set(xlim=(a,b),ylim=(0,6500),ylabel='周波数 [Hz]',xlabel='録音からの秒数（下2段は検出開始付近）')
            for u in range(3):
                for s,e in seg:ax[u].axvspan(s,e,facecolor='#00b994',alpha=.19)
                ax[u].axvline(r.wait,color='#e82b50',ls='--',lw=1.2)
            fig.suptitle(f'{code}｜最初の検出 {r.wait:.2f} 秒　緑：VAD活動　赤線：最初の検出')
            with (out/f'{code}.png').open('xb') as image_out:fig.savefig(image_out,format='png',dpi=150)
            plt.close(fig)
            ranks.append(dict(review_code=code,participant_id=k[0],question_id=k[1],wait_seconds=r.wait,first_end_seconds=r.first_end,
                              duration_seconds=r.duration,image=f'../figures/vad_extremes/{code}.png',audio=f'vad_extreme_audio/{code}.wav',
                              image_prescreen='音種は聴取で確定（自動判定なし）',heard_type='',actual_speech_start_s='',note=''))
    to_csv('vad_extremes_index.csv',ranks)
    pd.DataFrame(ranks).drop(columns=['participant_id']).to_csv(HERE/'annotation/vad_extremes_listening.csv',index=False,mode='x',encoding='utf-8-sig')

def triage():
    import librosa
    from scipy.signal import find_peaks
    z=pd.read_csv(HERE/'annotation/vad_extremes_listening.csv')
    rows=[]
    for r in z.itertuples():
        w,_=librosa.load(HERE/'annotation'/r.audio,sr=16000,mono=True)
        a,b=np.rint(np.array([r.wait_seconds,r.first_end_seconds])*16000).astype(int)
        flags=[]
        for i in range(a,min(b,len(w))-479,160):
            v=w[i:i+480].astype(float);v-=v.mean()
            lags=np.arange(36,247)
            values=np.array([(v[:-k]@v[k:])/(np.linalg.norm(v[:-k])*np.linalg.norm(v[k:])+1e-16) for k in lags])
            pk,_=find_peaks(values)
            flags.append(bool(len(pk) and values[pk].max()>=.65))
        consecutive=max((len(s) for s in ''.join('1' if f else '0' for f in flags).split('0')),default=0)
        if consecutive>=3:
            note='周期性あり：発声・フィラー・うなり等の候補。実質回答かは要聴取'
        elif r.first_end_seconds-r.wait_seconds<=.12+1e-12:
            note='短い音：息・雑音・短い有声／無声音の区別を要聴取'
        else:
            note='保留：周期性の基準を満たさず。子音・息・雑音などの区別は要聴取'
        rows.append(dict(review_code=r.review_code,first_segment_duration_s=r.first_end_seconds-r.wait_seconds,
                         analyzed_frames=len(flags),periodic_frames=sum(flags),longest_periodic_streak=consecutive,acoustic_prescreen=note))
    z=z.merge(pd.DataFrame(rows),on='review_code',validate='one_to_one')
    z.to_csv(HERE/'annotation/vad_extremes_prescreen.csv',index=False,mode='x',encoding='utf-8-sig')

def blind_intervals():
    import librosa
    z=pd.read_csv(HERE/'annotation/blind_listening.csv')
    rows=[]
    for r in z.itertuples():
        wav,_=librosa.load(HERE/'annotation'/r.file,sr=16000,mono=True)
        seg,th=runs(wav,CONFIG)
        rows.extend(dict(review_code=r.review_code,segment=j,start_s=a,end_s=b,threshold_dbfs=th)
                    for j,(a,b) in enumerate(seg,1))
    pd.DataFrame(rows).to_csv(HERE/'annotation/blind_vad_intervals.csv',index=False,mode='x',encoding='utf-8-sig')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    choose={'extract':extract,'correlate':collect_correlations,'vad':vad,'extremes':extremes,'listening':listening,'triage':triage,'blind_intervals':blind_intervals}
    p.add_argument('stage',choices=choose);a=p.parse_args();tic=time.monotonic()
    assert (HERE/'tables/replay_check.json').exists()
    choose[a.stage]();print(a.stage,'seconds',round(time.monotonic()-tic,3),flush=True)
