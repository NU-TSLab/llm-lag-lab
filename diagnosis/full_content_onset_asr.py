"""Generate one consistent set of local Japanese ASR word times for all 168 answers."""
import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run(out,model_path,workers,threads):
    from faster_whisper import WhisperModel, __version__ as fw_version
    import ctranslate2
    with (HERE/'tables/audio_inventory.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['kind']=='answer']
    assert len(rows)==168 and len({(r['participant_id'],r['question_id']) for r in rows})==168
    assert model_path.is_dir() and (model_path/'model.bin').is_file()
    dest=out/'word_timestamps';dest.mkdir(parents=True,exist_ok=False,mode=0o700)
    model=WhisperModel(str(model_path),device='cpu',compute_type='int8',cpu_threads=threads,num_workers=workers,local_files_only=True)
    config=dict(language='ja',task='transcribe',beam_size=1,word_timestamps=True,vad_filter=False,condition_on_previous_text=False,temperature=0.0)
    start=time.monotonic()

    def one(r):
        f=(ROOT/r['file']).resolve(strict=True);assert f.is_relative_to(ROOT.resolve())
        audio_hash=sha(f);assert audio_hash==r['sha256']
        words=[];text=[]
        seq,info=model.transcribe(str(f),**config)
        for s in seq:
            text.append(s.text)
            for w in s.words or []:
                if w.start is not None and w.end is not None:
                    words.append(dict(word=w.word,start=float(w.start),end=float(w.end),probability=float(w.probability)))
        assert sha(f)==audio_hash
        key=r['participant_id']+'_'+r['question_id'];duration=float(r['duration_s'])
        with (dest/(key+'.json')).open('x',encoding='utf-8') as stream:
            json.dump(dict(participant_id=r['participant_id'],question_id=r['question_id'],recording=int(r['recording']),
                duration_s=duration,audio_sha256=audio_hash,words=words,text=''.join(text)),stream,ensure_ascii=False)
        return key,len(words)

    failures=[];total=0;done=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(one,r):r for r in rows}
        for fut in as_completed(jobs):
            try:_,n=fut.result();total+=n
            except Exception as exc:
                r=jobs[fut];failures.append(dict(participant_id=r['participant_id'],question_id=r['question_id'],error=str(exc)))
            done+=1
            if done%12==0 or done==len(rows):print(f'ASR {done}/{len(rows)}; errors={len(failures)}; elapsed={time.monotonic()-start:.1f}s',flush=True)
    meta=dict(model='large-v3 (CTranslate2 cached checkpoint)',local_checkpoint=model_path.name,execution='CPU int8; local only',
              faster_whisper=fw_version,ctranslate2=ctranslate2.__version__,config=config,n_records=done,word_units=total,failures=failures,
              seconds=round(time.monotonic()-start,2))
    (out/'asr_protocol.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    assert not failures and len(list(dest.glob('*.json')))==168


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HERE/'full_content_onset')
    p.add_argument('--model',type=Path,default=Path('/home/ts-lab/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478'))
    p.add_argument('--workers',type=int,default=6);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    o=a.out.resolve()
    if o==HERE or not o.is_relative_to(HERE):p.error('Use a subdirectory of diagnosis/')
    run(o,a.model.resolve(),a.workers,a.threads)
