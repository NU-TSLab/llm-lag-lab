"""Optional offline audit of audio content and prompt overlap; no ASR features in classifier."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
from pathlib import Path

from inspect_audio import HERE, INPUT, PEOPLE

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'


def transcribe(out, model):
    from faster_whisper import WhisperModel
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True,mode=0o700)
    fw=WhisperModel(str(model),device='cpu',compute_type='int8',cpu_threads=3,num_workers=3,local_files_only=True)
    args=dict(language='ja',task='transcribe',beam_size=1,word_timestamps=True,vad_filter=False,condition_on_previous_text=False,temperature=0.)
    def one(k):
        pid,q=k;p=INPUT/'answer'/f'{PEOPLE[pid]}_{q}.wav'
        with p.open('rb') as f:h=file_digest(f,'sha256').hexdigest()
        seg,info=fw.transcribe(str(p),**args)
        a=[dict(start=x.start,end=x.end,text=x.text,words=[dict(word=w.word,start=w.start,end=w.end,probability=w.probability) for w in (x.words or [])]) for x in seg]
        with p.open('rb') as f:assert file_digest(f,'sha256').hexdigest()==h
        (out/f'{pid}_{q}.json').write_text(json.dumps(dict(pilot_id=pid,question=q,sha256=h,duration=info.duration,segments=a),ensure_ascii=False,indent=2))
        print(pid,q,'transcribed',flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(one,[(p,f'q{i}') for p in PEOPLE for i in range(1,7)]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'asr_private');p.add_argument('--model',type=Path,
        default=Path('/home/ts-lab/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478'))
    a=p.parse_args();transcribe(a.out,a.model)
