"""ファイル名で回答・基準音声を対応付け、推定用CSVと前処理確認を保存する。分類はしない。"""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from model_utils import AUDIO,extract_audio,relative,sha256

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'20261022/audio_inference_8'

def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError(f'保存先が存在します: {OUT}')
    src=HERE/'input_audio/participant001/session1'
    answers=sorted((src/'answers').glob('*_q[1-6].wav'))
    normal={p.stem.removesuffix('_normal'):p for p in (src/'baseline').glob('*_normal.wav')}
    ids={p.stem.rsplit('_q',1)[0] for p in answers}
    assert ids==set(normal) and len(ids)==8 and len(answers)==48
    model_path=HERE/'artifacts/audio_model.joblib'
    bundle=joblib.load(model_path);model_hash=sha256(model_path)
    rows=[];qc=[];cache={};hashes={}
    for i,p in enumerate(answers,1):
        pid,q=p.stem.rsplit('_',1)
        n=normal[pid]
        row=dict(participant_id=pid,session_id='session1',question_id=q,answer_audio=str(p),normal_audio=str(n))
        for path,prefix in [(p,''),(n,'normal_')]:
            if path not in cache:
                hashes[str(path)]=sha256(path)
                v,checks=extract_audio(path,bundle['audio_settings']);cache[path]=v
                qc.append(dict(file=str(path),**checks))
            row.update({prefix+f:cache[path][f] for f in AUDIO})
        rows.append(row)
        print(f'[前処理確認] {i}/48',flush=True)
    d=pd.DataFrame(rows)
    assert d.groupby('participant_id').question_id.apply(lambda x:set(x)=={'q1','q2','q3','q4','q5','q6'}).all()
    x=relative(d,bundle['preprocessor']['speaker_floors'])
    for j,f in enumerate(AUDIO):d['relative_'+f]=x[:,j]
    assert all(sha256(p)==h for p,h in hashes.items()) and sha256(model_path)==model_hash
    OUT.mkdir(parents=True)
    d[['participant_id','session_id','question_id','answer_audio','normal_audio']].to_csv(OUT/'input_manifest.csv',index=False,encoding='utf-8-sig')
    d.to_csv(OUT/'raw_and_baseline_relative_features.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(qc).to_csv(OUT/'audio_preflight.csv',index=False,encoding='utf-8-sig')
    (OUT/'preflight.json').write_text(json.dumps(dict(audio_count=48,baseline_count=8,participants=sorted(ids),
        input_sha256=hashes,model_sha256=model_hash,settings=bundle['audio_settings'],
        speaker_floors=bundle['preprocessor']['speaker_floors'],
        question_policy='pending_confirmation',inference_performed=False,
        labels_or_scores_used=False),ensure_ascii=False,indent=2))
    print('前処理確認完了。分類は未実行。')
    print(d.head(1).to_string(index=False))
    print('安定化定数',bundle['preprocessor']['speaker_floors'])

if __name__=='__main__':main()
