"""VAD測定感度、既存値・分割の検算。正解ラベルを使って閾値を選ばない。"""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import librosa
from scipy.stats import spearmanr
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
sys.path.insert(0,str(OUT));from extract import ref,spans,sha256
d=pd.read_csv(OUT/'answer_features_168.csv');m=pd.read_csv(OUT/'private/source_manifest.csv');ids=json.loads((OUT/'private/id_map.json').read_text())
rows=[]
for i,(_,r) in enumerate(m.iterrows()):
    y,_=librosa.load(r.answer_audio,sr=16000,mono=True);rms=librosa.feature.rms(y=y,frame_length=512,hop_length=160)[0];db=20*np.log10(rms+1e-10)
    threshold=max(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10)),db.max()-30)
    values={}
    for off in [-3,0,3]:
        a=ref.clean_mask(db>threshold+off);sp=spans(a);values[off]=sp[0][0]*.01 if sp else np.nan
    rows.append(dict(participant_id=ids[r.participant_id],question_id=r.question_id,onset_minus3db=values[-3],onset_default=values[0],onset_plus3db=values[3],max_change_seconds=max(abs(values[-3]-values[0]),abs(values[3]-values[0]))))
    if (i+1)%24==0:print('[VAD感度]',i+1,'/168',flush=True)
z=pd.DataFrame(rows);z.to_csv(OUT/'vad_onset_sensitivity.csv',index=False,encoding='utf-8-sig')
joined=d.merge(z,on=['participant_id','question_id']);assert np.allclose(joined.response_onset_latency_seconds,joined.onset_default,atol=1e-9)
pred=pd.read_csv(OUT/'participant_predictions.csv');reference=pd.read_csv(ROOT/'20261022/vocabulary_stability_repair/participant_predictions.csv');reference.participant_id=reference.participant_id.map(ids)
for evaluation,ev in [('old20_LOPO','old20_LOPO'),('all28_LOPO','all28_LOPO'),('old20_to_new8','old20_train_new8_test')]:
    for mode,refmode,var in [('audio_features','audio','historical'),('text_audio','text_audio','stable_v1')]:
        a=pred[(pred.evaluation==evaluation)&(pred.model=='H_legacy3')&(pred.correction=='baseline_question')&(pred['mode']==mode)].set_index('participant_id')
        b=reference[(reference.evaluation==ev)&(reference['mode']==refmode)&(reference.variant==var)].set_index('participant_id')
        assert a.predicted.eq(b.loc[a.index].predicted).all()
folds=json.loads((OUT/'fold_audit.json').read_text());assert all(not set(f['train_ids'])&set(f['test_ids']) for f in folds)
assert d.groupby('participant_id').size().eq(6).all() and d[['participant_id','question_id']].duplicated().sum()==0
meta=json.loads((OUT/'extraction_metadata.json').read_text());oldhash=json.loads((ROOT/'20261022/expanded_audio_correlations/metadata.json').read_text())['audio_sha256']
assert all(sha256(path)==h for path,h in oldhash.items())
normal='normal_response_onset_latency_seconds';floor=max(abs(d[d.cohort=='old20'][normal]).median()*.1,.001)
d['relative_onset']=(d.response_onset_latency_seconds-d[normal])/(abs(d[normal])+floor)
rel=[]
for cohort,g in [('old20',d[d.cohort=='old20']),('new8',d[d.cohort=='new8']),('all28',d)]:
    means=g.groupby('participant_id')[['relative_onset','test_score']].mean();r=spearmanr(means.relative_onset,means.test_score)
    rel.append(dict(cohort=cohort,n=len(means),relative_onset_score_rho=r.statistic,p_asymptotic_unadjusted=r.pvalue,floor_from_old20=floor))
pd.DataFrame(rel).to_csv(OUT/'relative_onset_correlations_supplement.csv',index=False,encoding='utf-8-sig')
out=dict(legacy_predictions_reproduced=True,all_original_audio_hashes_unchanged=True,group_disjoint_folds=len(folds),n_answers=len(d),
    vad_any_change_count=int((z.max_change_seconds>1e-8).sum()),vad_change_over_100ms=int((z.max_change_seconds>.1+1e-8).sum()),vad_change_over_500ms=int((z.max_change_seconds>.5+1e-8).sum()),vad_max_change_seconds=float(z.max_change_seconds.max()),
    asr_content_before_vad_count=int((pd.read_csv(OUT/'onset_annotation_template.csv').content_minus_vad_seconds<0).sum()),pitch_source_counts=pd.read_csv(OUT/'recording_features_196.csv').pitch_source.value_counts().to_dict())
(OUT/'validation_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False))
