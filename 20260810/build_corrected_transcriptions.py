#!/usr/bin/env python3
"""0618_featuresの文字起こしを保存済み人手参照文で置換し、監査証跡を出力する。"""
import csv,difflib,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent; HERE=Path(__file__).resolve().parent
source=ROOT/'0618_features.csv'; refs=ROOT/'20260803/audio_pipeline/step1_outputs_large_v3'
with source.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f)); fields=list(rows[0])
audit=[]; exact=0
for row in rows:
    name=row['ファイル名']; p=refs/(Path(name).stem+'.word_timestamps.json')
    obj=json.loads(p.read_text(encoding='utf-8'))
    old=row['文字起こしテキスト'].strip(); new=obj['human_reference'].strip()
    ratio=difflib.SequenceMatcher(None,old,new).ratio(); exact+=old==new
    suspicious_old=bool(re.search(r'[А-Яа-я가-힣\u0B80-\u0BFF]|[A-Za-z]{5,}|次回の動画|ご視聴ありがとう|質問者の方',old))
    audit.append({'audio_file':name,'changed':old!=new,'similarity_ratio':ratio,'old_chars':len(old),'corrected_chars':len(new),'suspicious_pattern_in_old':suspicious_old,'whisper_large_v3_cer_against_human':obj.get('character_error_rate'),'original_transcription':old,'corrected_transcription':new})
    row['文字起こしテキスト']=new
with (HERE/'0618_features_human_corrected.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
with (HERE/'transcription_correction_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
summary={'total':len(rows),'unchanged_exact':exact,'changed':len(rows)-exact,'suspicious_pattern_count_before':sum(x['suspicious_pattern_in_old'] for x in audit),'mean_old_human_similarity':sum(x['similarity_ratio'] for x in audit)/len(audit),'source':'word_timestamps.json human_reference; all 120 present','policy':'replace with saved human reference; no semantic invention'}
(HERE/'transcription_correction_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
