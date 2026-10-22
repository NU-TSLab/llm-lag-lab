"""ローカル音声監査。既存VAD・キャッシュを再利用、研究原本は変更しない。"""
from pathlib import Path
import sys,json,re,importlib.util,os
import numpy as np
import pandas as pd
import librosa
from sudachipy import dictionary
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
from model_utils import spans,sha256,AUDIO
spec=importlib.util.spec_from_file_location('refined',ROOT/'20260911/extract_refined_fluency_features.py')
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
tokenizer=dictionary.Dictionary().create()
FILL=re.compile(r'(?<![ぁ-んァ-ヶ一-龥])(?:えー+(?:っと?)?|ええと|えっと|うー+ん|んー+|あのー+|そのー+|まあー+)(?![ぁ-んァ-ヶ一-龥])')
def read(p):
    for enc in ('utf-8-sig','cp932'):
        try:return p.read_text(encoding=enc)
        except UnicodeDecodeError:pass
    raise ValueError('encoding')
def textfeatures(text):
    tokens=tokenizer.tokenize(text);readings=[t.reading_form() for t in tokens]
    mora=sum(len(re.findall(r'[ァ-ヶー]',r))-len(re.findall('[ァィゥェォャュョヮ]',r)) for r in readings)
    words=[t.surface() for t in tokens if t.part_of_speech()[0]!='補助記号']
    return dict(mora_proxy=mora,character_count=len(re.sub(r'[\W_]','',text)),filler_count_proxy=len(FILL.findall(text)),repeat_adjacent_proxy=sum(a==b for a,b in zip(words,words[1:])),reading_unknown_tokens=sum(not re.fullmatch('[ァ-ヶー]+',r) for r in readings if re.search(r'\w',r)))
def main():
    old=pd.read_csv(ROOT/'20261019/comprehension_models/artifacts/existing_data_manifest.csv');old['cohort']='old20'
    new=pd.read_csv(ROOT/'20261022/audio_inference_8/input_manifest.csv');new['cohort']='new8'
    manifest=pd.concat([old,new],ignore_index=True)
    ids={pid:f'P{i+1:03d}' for i,pid in enumerate(sorted(manifest.participant_id.unique()))}
    private=OUT/'private';private.mkdir(exist_ok=True);os.chmod(private,0o700)
    (private/'id_map.json').write_text(json.dumps(ids,ensure_ascii=False,indent=2));os.chmod(private/'id_map.json',0o600)
    manifest.to_csv(private/'source_manifest.csv',index=False);os.chmod(private/'source_manifest.csv',0o600)
    cache=pd.read_csv(ROOT/'20261022/expanded_audio_correlations/recording_features_196.csv').set_index('audio_file')
    pitch=pd.read_csv(ROOT/'20260911/audio_inputs_feature_analysis/all_audio_features.csv').set_index('audio_file')
    pc=['f0_hz_mean','f0_hz_std','f0_mean_absolute_change_hz','voiced_frame_ratio']
    rows=[];segments={};hashes={};paths=list(dict.fromkeys([*manifest.answer_audio,*manifest.normal_audio]))
    for i,path in enumerate(paths):
        p=Path(path);rid=f'R{i+1:03d}';hashes[rid]=sha256(p)
        checkpoint=private/f'{rid}.json'
        if checkpoint.exists():
            result=json.loads(checkpoint.read_text());assert result['sha256']==hashes[rid]
            row=result['row'];pauses=result['pauses']
        else:
            row=cache.loc[path].to_dict();row['recording_id']=rid
            y,sr=librosa.load(p,sr=16000,mono=True)
            rms=librosa.feature.rms(y=y,frame_length=512,hop_length=160)[0];db=20*np.log10(rms+1e-10)
            threshold=max(np.percentile(db,10)+.35*(np.percentile(db,90)-np.percentile(db,10)),db.max()-30)
            active=ref.clean_mask(db>threshold);runs=spans(active);first,last=runs[0][0],runs[-1][1]
            pauses=[dict(start=s*.01,end=e*.01,duration=(e-s)*.01) for s,e in spans(~active) if s>first and e<last]
            row.update(pause_count=len(pauses),pause_total=sum(t['duration'] for t in pauses),pause_ratio=1-row['internal_speech_ratio'],
                       pause_first3_seconds=sum(max(0,min(t['end'],first*.01+3)-t['start']) for t in pauses if t['start']<first*.01+3),
                       pause_later_seconds=sum(max(0,t['end']-max(t['start'],first*.01+3)) for t in pauses),
                       active_db_mean=float(db[active].mean()),vad_threshold=threshold)
            assert abs(first*.01-row[AUDIO[0]])<1e-8
            if p.name in pitch.index:
                row.update(pitch.loc[p.name,pc].to_dict());row['pitch_source']='existing_pyin_2048_512'
            else:
                f0,vf,vp=librosa.pyin(y,fmin=60,fmax=500,sr=16000,frame_length=2048,hop_length=512)
                finite=f0[np.isfinite(f0)]
                row.update(f0_hz_mean=float(finite.mean()) if len(finite) else None,f0_hz_std=float(finite.std()) if len(finite) else None,
                    f0_mean_absolute_change_hz=float(np.abs(np.diff(finite)).mean()) if len(finite)>1 else None,
                    voiced_frame_ratio=float(vf.mean()),pitch_source='new_pyin_2048_512')
            row['f0_cv']=row['f0_hz_std']/row['f0_hz_mean'] if row['f0_hz_mean'] else None
            checkpoint.write_text(json.dumps(dict(sha256=hashes[rid],row=row,pauses=pauses),ensure_ascii=False,default=float));os.chmod(checkpoint,0o600)
        rows.append(row);segments[path]=pauses
        print(f'[抽出] {i+1}/{len(paths)}',flush=True)
    records=pd.DataFrame(rows);records.to_csv(OUT/'recording_features_196.csv',index=False,encoding='utf-8-sig')
    bypath={p:rows[i] for i,p in enumerate(paths)}
    score=pd.concat([pd.read_csv(ROOT/'score.csv',encoding='cp932'),pd.read_csv(ROOT/'20261019/comprehension_models/input_audio/score.csv')]).set_index('参加者ID')
    answers=[];audit=[];pauserows=[]
    for _,r in manifest.iterrows():
        a=bypath[r.answer_audio];normal=bypath[r.normal_audio];pid=ids[r.participant_id]
        textpath=Path(r.answer_audio).with_suffix('.txt') if r.cohort=='old20' else ROOT/f'20261019/comprehension_models/transcriptions/session1/text/{r.participant_id}_{r.question_id}.txt'
        text=read(textpath);tf=textfeatures(text)
        row=dict(participant_id=pid,cohort=r.cohort,question_id=r.question_id,test_score=score.loc[r.participant_id,'テスト点数'],true_label=score.loc[r.participant_id,'クラスタ'],**a,**tf)
        row.update(speech_rate=tf['mora_proxy']/a['span'],articulation_rate=tf['mora_proxy']/a['active_total'],filler_rate=tf['filler_count_proxy']*60/a['span'],repeat_rate=tf['repeat_adjacent_proxy']*60/a['span'])
        for f in a:
            if isinstance(a[f],(float,int)) or a[f] is None:row['normal_'+f]=normal.get(f)
        answers.append(row)
        timestamp=ROOT/f'20260803/audio_pipeline/step1_outputs_large_v3/{Path(r.answer_audio).stem}.word_timestamps.json'
        rec=dict(participant_id=pid,question_id=r.question_id,question_end_seconds=np.nan,first_vad_activity_seconds=a[AUDIO[0]],first_asr_word_seconds=np.nan,first_content_candidate_seconds=np.nan,content_minus_vad_seconds=np.nan,needs_human_review=True,first_substantive_word_verified=False)
        if r.cohort=='old20' and timestamp.exists():
            obj=json.loads(timestamp.read_text());words=obj.get('morphological_words',[])
            rec['first_asr_word_seconds']=words[0]['start'] if words else np.nan
            eligible=[w for w in words if w.get('pos') in ['NOUN','PROPN','VERB','ADJ'] and not re.fullmatch('えー*|あの|その|はい|うん|そう|えっと|ええと',w['word'])]
            if eligible:rec['first_content_candidate_seconds']=eligible[0]['start'];rec['content_minus_vad_seconds']=eligible[0]['start']-a[AUDIO[0]]
            rec['timestamp_status']='ASR/interpolated_not_verified'
        else:rec['timestamp_status']='no_uniform_word_alignment'
        audit.append(rec)
        for p in segments[r.answer_audio]:pauserows.append(dict(participant_id=pid,question_id=r.question_id,**p,position='first3sec' if p['start']<a[AUDIO[0]]+3 else 'later',syntactic_boundary='unverified'))
    pd.DataFrame(answers).to_csv(OUT/'answer_features_168.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(audit).to_csv(OUT/'onset_annotation_template.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(pauserows).to_csv(OUT/'pause_segments.csv',index=False,encoding='utf-8-sig')
    assert all(sha256(p)==hashes[f'R{i+1:03d}'] for i,p in enumerate(paths))
    (OUT/'extraction_metadata.json').write_text(json.dumps(dict(audio_hashes=hashes,answer_count=len(answers),baseline_count=28,external_transfer=False,
        onset_definition='recording start to first energy activity, NOT question end',pitch='librosa.pyin 60-500Hz 16kHz frame2048 hop512',
        existing_pitch_reused=int((records.pitch_source=='existing_pyin_2048_512').sum()),new_pitch_extracted=int((records.pitch_source=='new_pyin_2048_512').sum()),transcript_rate='dictionary reading mora proxy; no semantic content used',
        unavailable=['verified question offset','verified substantive word onset','human verified fillers/repairs','syntactic pause boundaries','openSMILE absent']),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
