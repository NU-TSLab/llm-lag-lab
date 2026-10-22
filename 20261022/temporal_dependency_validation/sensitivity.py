"""VADの結合間隔を変更したときの特徴・分類結果の感度データを作る。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import librosa
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;SOURCE=ROOT/'20261022/onset_fluency_validation'
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
import model_utils as m
GAPS={15:'0.15',20:'0.20',30:'0.30',50:'0.50'}
def mask_for(y,gap_frames,shift_db=0):
    rms=librosa.feature.rms(y=y,frame_length=512,hop_length=160,center=True)[0]
    db=20*np.log10(rms+1e-10);threshold=max(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10)),db.max()-30)+shift_db
    mask=db>threshold
    for s,e in m.spans(mask):
        if e-s<10:mask[s:e]=False
    for s,e in m.spans(~mask):
        if s>0 and e<len(mask) and e-s<gap_frames:mask[s:e]=True
    runs=m.spans(mask)
    if not runs:return None
    first,last=runs[0][0],runs[-1][1];gaps=[(s,e) for s,e in m.spans(~mask) if s>first and e<last]
    lengths=np.array([(e-s)*.01 for s,e in runs]);p=np.array([(e-s)*.01 for s,e in gaps]);span=(last-first)*.01
    return dict(response_onset_latency_seconds=first*.01,internal_speech_ratio=1-p.sum()/span,continuous_speech_mean_seconds=float(lengths.mean()),pause_mean=float(p.mean()) if len(p) else 0,
        S=float(lengths.sum()),P=float(p.sum()),N=len(p),span=span)
def main():
    original=pd.read_csv(SOURCE/'private/source_manifest.csv');ids=json.loads((SOURCE/'private/id_map.json').read_text())
    ans=pd.read_csv(SOURCE/'answer_features_168.csv').set_index(['participant_id','question_id'])
    paths=list(dict.fromkeys([*original.answer_audio,*original.normal_audio]));data={}
    for i,path in enumerate(paths,1):
        y,_=librosa.load(path,sr=16000,mono=True)
        data[path]={f'gap_{name}':mask_for(y,g) for g,name in GAPS.items()}
        data[path]['db_minus3']=mask_for(y,15,-3);data[path]['db_plus3']=mask_for(y,15,3)
        if i%24==0 or i==len(paths):print('[VAD再抽出]',i,'/',len(paths),flush=True)
    records=[]
    missing=[]
    for _,r in original.iterrows():
        pid=ids[r.participant_id];baseline=ans.loc[(pid,r.question_id)]
        for setting in [*(f'gap_{name}' for name in GAPS.values()),'db_minus3','db_plus3']:
            a=data[r.answer_audio][setting];n=data[r.normal_audio][setting]
            if a is None or n is None:
                missing.append(dict(participant_id=pid,question_id=r.question_id,setting=setting,answer_missing=a is None,baseline_missing=n is None))
                empty={k:np.nan for k in [*m.AUDIO,'pause_mean','S','P','N','span']}
                a=a if a is not None else empty;n=n if n is not None else empty
            records.append(dict(participant_id=pid,cohort=baseline.cohort,question_id=r.question_id,true_label=baseline.true_label,test_score=baseline.test_score,
                setting=setting,**a,**{'normal_'+k:n[k] for k in m.AUDIO},normal_pause_mean=n['pause_mean']))
    d=pd.DataFrame(records);d.to_csv(OUT/'vad_sensitivity_features.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(missing).to_csv(OUT/'vad_failed_cases.csv',index=False,encoding='utf-8-sig')
    z=d[d.setting=='gap_0.15'].set_index(['participant_id','question_id'])
    assert np.allclose(z[m.AUDIO].to_numpy(),ans.loc[z.index,m.AUDIO].to_numpy(),atol=1e-9)
    assert np.allclose(z.pause_mean.to_numpy(),ans.loc[z.index,'pause_mean'].to_numpy(),atol=1e-9)
    (OUT/'sensitivity_settings.json').write_text(json.dumps(dict(gaps_seconds=list(GAPS.values()),energy_db_shifts=[-3,0,3],base_exact_match=True,missing_answer_or_baseline_cases=len(missing),
        original_audio_sha256_source='20261022/expanded_audio_correlations/metadata.json; all source files previously validated'),ensure_ascii=False,indent=2))
    print('既定0.15秒の元特徴と完全に一致しました')
if __name__=='__main__':main()
