#!/usr/bin/env python3
"""ASCOE手順1（選定）と手順2（メモリ上の16 kHz mono統一・品質検査）。"""
from __future__ import annotations
import argparse,csv,json,re
from collections import Counter
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf

TARGET_SR=16000; MIN_SECONDS=5.0
PATTERN=re.compile(r"(?P<speaker>J\d+)(?P<type>[A-E])(?P<number>\d+)$")

def decode_text(path):
    for enc in ('utf-8-sig','cp932','shift_jis'):
        try:return path.read_text(encoding=enc),enc
        except UnicodeDecodeError:pass
    raise ValueError('unsupported transcript encoding')

def edges(y):
    rms=librosa.feature.rms(y=y,frame_length=2048,hop_length=512)[0]
    threshold=max(float(np.percentile(rms,65))*.35,float(np.max(rms))*.03,1e-5)
    active=rms>threshold
    if not active.any():return len(y)/TARGET_SR,0.,0.
    first=int(np.argmax(active));last=int(len(active)-1-np.argmax(active[::-1]))
    lead=float(librosa.frames_to_time(first,sr=TARGET_SR,hop_length=512))
    trail=max(0.,len(y)/TARGET_SR-float(librosa.frames_to_time(last+1,sr=TARGET_SR,hop_length=512)))
    return lead,trail,float(np.mean(active))

def inspect(audio_path,text_path):
    stem=audio_path.stem;m=PATTERN.fullmatch(stem)
    row={'response_id':stem,'speaker_id':m.group('speaker') if m else '',
         'question_id':(m.group('type')+m.group('number')) if m else '',
         'question_type':m.group('type') if m else '',
         'audio_file':audio_path.name,'text_file':text_path.name,
         'source_audio_unchanged':True,'derived_audio_saved':False,
         'target_sample_rate':TARGET_SR,'target_channels':1,
         'selected':False,'selection_reason':'','status':'error','quality_flags':'','error':''}
    try:
        info=sf.info(audio_path);text,enc=decode_text(text_path)
        # デコード、mono化、16 kHz化はメモリ上だけ。派生音声は保存しない。
        y,_=librosa.load(audio_path,sr=TARGET_SR,mono=True);y=np.asarray(y,np.float32)
        duration=len(y)/TARGET_SR;peak=float(np.max(np.abs(y))) if len(y) else 0.
        rms=float(np.sqrt(np.mean(y**2))) if len(y) else 0.
        clip=float(np.mean(np.abs(y)>=.999)) if len(y) else 0.
        dc=float(np.mean(y)) if len(y) else 0.;lead,trail,active=edges(y)
        hard=[];flags=[]
        if not m:hard.append('invalid_filename')
        if not text.strip():hard.append('empty_transcript')
        if duration<MIN_SECONDS:hard.append('too_short')
        if rms<1e-4:hard.append('near_silent')
        if clip>.001:flags.append('possible_clipping')
        if lead>5:flags.append('long_leading_silence')
        if trail>5:flags.append('long_trailing_silence')
        if abs(dc)>.01:flags.append('dc_offset')
        if active<.10:flags.append('low_active_ratio')
        selected=not hard
        row.update({'original_format':info.format,'original_subtype':info.subtype,
          'original_sample_rate':info.samplerate,'original_channels':info.channels,
          'duration_seconds':round(duration,4),'peak_amplitude':round(peak,8),
          'rms':round(rms,8),'clipping_ratio':round(clip,8),'dc_offset':round(dc,8),
          'leading_silence_seconds':round(lead,4),'trailing_silence_seconds':round(trail,4),
          'active_frame_ratio':round(active,8),'transcript_encoding':enc,
          'transcript_characters':len(text.strip()),'quality_flags':'|'.join(flags),
          'selected':selected,'selection_reason':'usable' if selected else '|'.join(hard),
          'status':'usable_with_review_flag' if selected and flags else ('usable' if selected else 'excluded')})
    except Exception as exc:
        row['selection_reason']='read_or_conversion_error';row['error']=f'{type(exc).__name__}: {exc}'
    return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'output');a=ap.parse_args()
    source=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    aud={p.stem:p for p in source.glob('*.mp3')};txt={p.stem:p for p in source.glob('*.txt')};paired=sorted(aud.keys()&txt.keys())
    rows=[]
    for i,s in enumerate(paired,1):
        rows.append(inspect(aud[s],txt[s]));print(f'検査 {i}/{len(paired)}',flush=True)
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields:fields.append(k)
    with (out/'ascoe_stage12_selection_quality.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    flags=Counter(x for r in rows for x in str(r['quality_flags']).split('|') if x)
    summary={'audio_files':len(aud),'text_files':len(txt),'paired_files':len(paired),
      'audio_without_text':sorted(aud.keys()-txt.keys()),'text_without_audio':sorted(txt.keys()-aud.keys()),
      'selected':sum(bool(r['selected']) for r in rows),'excluded':sum(not bool(r['selected']) for r in rows),
      'usable_with_review_flag':sum(r['status']=='usable_with_review_flag' for r in rows),
      'quality_flag_counts':dict(flags),'speakers':len({r['speaker_id'] for r in rows if r['speaker_id']}),
      'question_type_counts':dict(Counter(r['question_type'] for r in rows)),
      'total_duration_hours':round(sum(float(r.get('duration_seconds',0)) for r in rows)/3600,6),
      'processing':'decoded and converted to 16 kHz mono in memory for validation only',
      'source_audio_modified':False,'derived_audio_saved':False}
    (out/'ascoe_stage12_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
