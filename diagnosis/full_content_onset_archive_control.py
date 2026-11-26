"""Re-use archived large-v3 timing for old20 and local regenerated timing for new8."""
import argparse
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/'20260803/audio_pipeline/step1_outputs_large_v3'


def run(gen,out):
    with (HERE/'tables/audio_inventory.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['kind']=='answer']
    assert len(rows)==168
    combined=[]
    for r in rows:
        pid,q=r['participant_id'],r['question_id']; key=f'{pid}_{q}';f=Path(r['file']);duration=float(r['duration_s'])
        if r['cohort']=='old20':
            j=json.loads((OLD/(f.stem+'.word_timestamps.json')).read_text())
            if 'audio_file' in j:assert Path(j['audio_file']).stem==f.stem
            words=j['word_units'];source='archived_openai_whisper_large_v3'
            v=dict(participant_id=pid,question_id=q,recording=int(r['recording']),duration_s=duration,
                   audio_sha256=r['sha256'],words=words,text=j.get('asr_text',''))
        else:
            v=json.loads((gen/'word_timestamps'/(key+'.json')).read_text());source='regenerated_faster_whisper_large_v3'
            assert (v['participant_id'],v['question_id'],v['audio_sha256'])==(pid,q,r['sha256'])
        combined.append((key,dict(v,timing_source=source)))
    dest=out/'word_timestamps';dest.mkdir(parents=True,exist_ok=False,mode=0o700)
    for key,v in combined:
        with (dest/(key+'.json')).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False)
    (out/'asr_protocol.json').write_text(json.dumps(dict(n_records=len(combined),failures=[],n_archived=120,n_regenerated=48,
        caveat='Underlying large-v3, but old and new cohorts use different runs/backends/settings. Old source matched by basename, not an embedded source hash. Regenerated new files checked against the source SHA. Same candidate extraction applied to all.'),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gen',type=Path,default=HERE/'full_content_onset');p.add_argument('--out',type=Path,default=HERE/'full_content_onset_archive_control');a=p.parse_args();o=a.out.resolve()
    if not o.is_relative_to(HERE) or o==HERE:p.error('Output must be under diagnosis/')
    run(a.gen.resolve(),o)
