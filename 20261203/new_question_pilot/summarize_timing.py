"""Compare VAD activity and ASR starts without inferring question-end times."""
import argparse
import json
import sys
from pathlib import Path

from inspect_audio import HERE, ROOT
sys.path.insert(0,str(ROOT/'diagnosis'))
from full_content_onset_evaluate import onset
from run import pd, write


def main(src,features,out):
    audio=pd.read_csv(features/'private/manifest.csv');f=pd.read_csv(features/'音声特徴_全14録音.csv').set_index('recording')
    rows=[]
    for r in audio.loc[audio.question_id.ne('normal')].itertuples():
        j=json.loads((src/f'{r.pilot_id}_{r.question_id}.json').read_text());assert j['sha256']==r.sha256
        w=[q for s in j['segments'] for q in s['words'] if q['start'] is not None and q['end'] is not None]
        m=onset(dict(words=w,duration_s=j['duration']));z=f.loc[r.recording]
        rows.append(dict(pilot_id=r.pilot_id,question_id=r.question_id,duration=z.duration_seconds,
            vad_onset=z.onset,asr_first=m['asr_first'],estimated_content_onset=m['content'],status=m['status'],
            content_word_confidence=m['content_word_confidence'],question_end='not known from file metadata',
            timing_difference_asr_first_vs_vad=m['asr_first']-z.onset))
    assert len(rows)==12 and not out.exists()
    write(out.parent,out.name,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--asr',type=Path,default=HERE/'asr_verified_private');p.add_argument('--features',type=Path,default=HERE/'features');p.add_argument('--out',type=Path,default=HERE/'results/開始時刻の点検.csv');a=p.parse_args();main(a.asr,a.features,a.out)
