"""既存の時刻・逐語記録の品質監査。原本を修正せず、聴取用画面を作る。"""
from pathlib import Path
import sys,json,re,html,os
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;PRE=OUT.parent;ROOT=OUT.parents[2]
if (OUT/'human_review_168.csv').exists():
    raise FileExistsError('確認表が既にあります。記入内容の保護のため再初期化しません。')
sys.path.insert(0,str(PRE));from extract import read,FILL,sha256
m=pd.read_csv(PRE/'private/source_manifest.csv');ids=json.loads((PRE/'private/id_map.json').read_text())
sens=pd.read_csv(PRE/'vad_onset_sensitivity.csv').set_index(['participant_id','question_id'])
features=pd.read_csv(PRE/'answer_features_168.csv').set_index(['participant_id','question_id'])
private=OUT/'private';private.mkdir(exist_ok=True);os.chmod(private,0o700)
# 広い規則は候補探索にだけ使う。「あの」などの指示語を誤検出するので正解数にしない。
broad=re.compile(r'えー+(?:と|っと)?|ええと|えっと|うー+ん|んー+|あのー*|そのー+|まあー*')
rows=[];review=[];cards=[]
for _,r in m.iterrows():
    pid=ids[r.participant_id];key=(pid,r.question_id);s=sens.loc[key];f=features.loc[key]
    textpath=Path(r.answer_audio).with_suffix('.txt') if r.cohort=='old20' else ROOT/f'20261019/comprehension_models/transcriptions/session1/text/{r.participant_id}_{r.question_id}.txt'
    text=read(textpath)
    jp=ROOT/f'20260803/audio_pipeline/step1_outputs_large_v3/{Path(r.answer_audio).stem}.word_timestamps.json' if r.cohort=='old20' else ROOT/f'20261019/comprehension_models/transcriptions/session1/json/{Path(r.answer_audio).stem}.json'
    j=json.loads(jp.read_text()) if jp.exists() else {};asr=j.get('asr_text',j.get('text',''))
    words=j.get('word_units',[w for seg in j.get('segments',[]) for w in seg.get('words',[])])
    start=float(words[0]['start']) if words else np.nan
    normalize=lambda t:re.sub(r'\s+','',t)
    flags=[]
    if s.max_change_seconds>.5:flags.append('VAD差>0.5秒')
    if not words:flags.append('単語時刻なし')
    if words and abs(start-s.onset_default)>.5:flags.append('ASRとVAD差>0.5秒')
    if len(broad.findall(text))>len(FILL.findall(text)):flags.append('フィラー規則の取りこぼし候補')
    if asr and normalize(asr)!=normalize(text):flags.append('ASRと現文章が異なる')
    if pid=='P028' and r.question_id in ['q1','q3','q5']:flags.append('高→低の長待ち時間ケース')
    boundbad=sum(float(w['start'])<0 or float(w['end'])<float(w['start']) or float(w['end'])>f.duration+.05 for w in words)
    zero=sum(float(w['end'])==float(w['start']) for w in words)
    hash_match=(sha256(r.answer_audio)==j['audio_sha256']) if 'audio_sha256' in j else None
    row=dict(participant_id=pid,question_id=r.question_id,cohort=r.cohort,vad_onset=s.onset_default,asr_first_word=start,asr_minus_vad=start-s.onset_default,
        vad_sensitivity_seconds=s.max_change_seconds,word_timing_available=bool(words),asr_audio_hash_match=hash_match,
        invalid_time_units=boundbad,zero_duration_units=zero,word_units=len(words),filler_strict=len(FILL.findall(text)),filler_broad_candidates=len(broad.findall(text)),
        asr_filler_strict=len(FILL.findall(asr)) if asr else np.nan,asr_text_matches_current=normalize(asr)==normalize(text) if asr else None,
        question_end_verified=False,first_voice_verified=False,substantive_onset_verified=False,flags=';'.join(flags),priority=100*('高→低の長待ち時間ケース' in flags)+10*len(flags)+min(s.max_change_seconds,20))
    rows.append(row)
    review.append(dict(participant_id=pid,question_id=r.question_id,priority=row['priority'],flags=row['flags'],question_in_recording='unknown',question_end_seconds='',first_voice_seconds='',first_substantive_answer_seconds='',first_voice_type='',verbatim_text='',filler_count_verified='',repair_count_verified='',reviewer='',review_date='',notes=''))
    esc=html.escape
    cards.append((row['priority'],f'''<section><h2>{pid} / {r.question_id}</h2><p>{esc(row['flags'])}</p>
<p>VAD {s.onset_default:.2f}秒／ASR先頭 {start:.2f}秒／閾値感度 {s.max_change_seconds:.2f}秒</p>
<audio controls preload="none" src="{Path(r.answer_audio).as_uri()}"></audio>
<p>現在の文字起こし</p><pre>{esc(text)}</pre><p>保存済みASR</p><pre>{esc(asr or '保存なし')}</pre>
<p>確認：質問の有無 → 質問終了 → 初回発声（フィラーを含む） → 最初の実質回答。CSVへ記入。</p></section>'''))
df=pd.DataFrame(rows).sort_values('priority',ascending=False);df.to_csv(OUT/'audit_168.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(review).sort_values('priority',ascending=False).to_csv(OUT/'human_review_168.csv',index=False,encoding='utf-8-sig')
page='''<!doctype html><meta charset="utf-8"><title>発声開始・逐語記録の聴取監査</title>
<style>body{font-family:sans-serif;max-width:980px;margin:32px auto;line-height:1.6}section{border:1px solid #bbb;padding:16px;margin:20px 0}pre{white-space:pre-wrap}audio{width:100%}</style>
<h1>発声開始・逐語記録の聴取監査</h1><p>ローカル専用。ネットワーク通信なし。原音声を参照するためHTML内には元ファイルパスが含まれます。外部共有しないでください。自動候補は未確認です。</p>
<p>プレーヤーの秒数を確認しhuman_review_168.csvに記入してください。聞こえない質問終了時刻は推測せず空欄にします。</p>'''
page+=''.join(c for _,c in sorted(cards,key=lambda x:-x[0]));dest=private/'listening_review.html';dest.write_text(page);os.chmod(dest,0o600)
summary=dict(n_answers=len(df),word_timing_available=int(df.word_timing_available.sum()),missing_timing=int((~df.word_timing_available).sum()),asr_vad_difference_over_half_second=int((df.asr_minus_vad.abs()>.5).sum()),
    invalid_time_units=int(df.invalid_time_units.sum()),zero_duration_units=int(df.zero_duration_units.sum()),
    broader_filler_candidate_answers=int((df.filler_broad_candidates>df.filler_strict).sum()),
    current_filler_by_cohort=df.groupby('cohort')[['filler_strict','filler_broad_candidates']].sum().to_dict('index'),
    missing_asr_by_cohort=df.groupby('cohort').word_timing_available.apply(lambda x:int((~x).sum())).to_dict(),
    present_asr_text_differences=int(df.asr_text_matches_current.eq(False).sum()),
    audio_hash_verified_asr=int(df.asr_audio_hash_match.eq(True).sum()),manual_listening_performed=False)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
