"""Locally regenerate the 12 candidate recordings without a recent independent ASR pass."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import os

from full_content_onset_asr import ROOT, HERE, sha

os.environ['HF_HUB_OFFLINE'] = '1'
MODEL = Path('/home/ts-lab/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478')
DEST = HERE/'candidate_data_quality_recheck'/'private_regenerated_asr'


def main():
    from faster_whisper import WhisperModel
    DEST.mkdir(parents=True, mode=0o700)
    with (HERE/'tables/audio_inventory.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['kind']=='answer' and
                r['participant_id'] in ('P021','P026')]
    assert len(rows)==12 and (MODEL/'model.bin').is_file()
    m = WhisperModel(str(MODEL),device='cpu',compute_type='int8',
                     cpu_threads=3,num_workers=2,local_files_only=True)
    def run(r):
        p=(ROOT/r['file']).resolve(strict=True)
        assert p.is_relative_to(ROOT) and sha(p)==r['sha256']
        seq,_=m.transcribe(str(p),language='ja',beam_size=1,word_timestamps=True,
                           vad_filter=False,condition_on_previous_text=False,temperature=0.)
        text, words = [], []
        for s in seq:
            text.append(s.text)
            for w in s.words or []:
                words.append(dict(word=w.word, start=w.start, end=w.end, probability=w.probability))
        key=f"{r['participant_id']}_{r['question_id']}"
        f=DEST/f'{key}.json'
        with f.open('x',encoding='utf-8') as out:
            json.dump(dict(text=''.join(text),words=words,audio_sha256=r['sha256'],
                           participant_id=r['participant_id'],question_id=r['question_id']),
                      out,ensure_ascii=False)
        print(key,len(words),flush=True)
    with ThreadPoolExecutor(max_workers=2) as e:
        list(e.map(run,rows))


if __name__ == '__main__':
    main()
