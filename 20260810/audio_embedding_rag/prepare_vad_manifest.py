#!/usr/bin/env python3
import ast,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];out={}
with (ROOT/'0618_features.csv').open(encoding='utf-8-sig',newline='') as f:
 for r in csv.DictReader(f):
  intervals=ast.literal_eval(r['発話区間リスト']);merged=[]
  for start,end in intervals:
   if merged and start-merged[-1][1]<=.25:merged[-1][1]=end
   else:merged.append([start,end])
  merged=[x for x in merged if x[1]-x[0]>=.15]
  out[r['ファイル名']]={'raw_intervals':len(intervals),'merged_intervals':merged,'speech_seconds':sum(b-a for a,b in merged),'original_seconds':float(r['音声長_秒'])}
(Path(__file__).resolve().parent/'vad_manifest.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'files':len(out),'speech_seconds':sum(x['speech_seconds'] for x in out.values()),'original_seconds':sum(x['original_seconds'] for x in out.values()),'mean_retained_ratio':sum(x['speech_seconds'] for x in out.values())/sum(x['original_seconds'] for x in out.values())},indent=2))
