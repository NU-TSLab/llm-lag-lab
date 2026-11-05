"""Local CPU forced alignment. Existing transcripts are NOT certified verbatim."""
import os
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.environ['HF_HUB_DISABLE_XET']='1'
from common import *
import argparse,hashlib,torch
from huggingface_hub import snapshot_download,HfApi
from qwen_asr import Qwen3ForcedAligner

O=OUT/'step3';O.mkdir(exist_ok=True)
PRIVATE=O/'private_alignment';PRIVATE.mkdir(exist_ok=True);os.chmod(PRIVATE,0o700)
def manifest():
    p=ROOT/'20261022/onset_fluency_validation/private'
    d=pd.read_csv(p/'source_manifest.csv');ids=json.loads((p/'id_map.json').read_text())
    d['original_id']=d.participant_id;d.participant_id=d.participant_id.map(ids)
    qc=pd.read_csv(a.r.OUT/'source_hashes_private.csv').set_index('path')
    d['duration']=d.answer_audio.map(qc.duration)
    return d
def transcript_path(row):
    return Path(row.answer_audio).with_suffix('.txt') if row.cohort=='old20' else ROOT/f'20261019/comprehension_models/transcriptions/session1/text/{row.original_id}_{row.question_id}.txt'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int);parser.add_argument('--batch-size',type=int,default=2);parser.add_argument('--threads',type=int,default=2);args=parser.parse_args()
    d=manifest()
    # Short sample from each collection first; no labels used to choose the pilot.
    pilot=d[d.duration>=10].sort_values('duration').groupby('cohort',sort=True).head(1)
    rest=d.drop(pilot.index).sort_values(['participant_id','question_id']);d=pd.concat([pilot,rest])
    todo=[]
    for row in d.itertuples():
        target=PRIVATE/f'{row.participant_id}_{row.question_id}.json'
        if not target.exists():todo.append(row)
        else:
            record=json.loads(target.read_text())
            assert a.m.sha256(Path(row.answer_audio))==record['audio_sha256'], 'Original audio changed; use a fresh output directory'
            assert a.m.sha256(transcript_path(row))==record['text_sha256'], 'Transcript changed; use a fresh output directory'
    if args.limit is not None:todo=todo[:args.limit]
    if not todo:log('nothing to align');return
    torch.set_num_threads(args.threads)
    model_id='Qwen/Qwen3-ForcedAligner-0.6B'
    protocol=O/'alignment_protocol.json'
    revision=json.loads(protocol.read_text())['revision'] if protocol.exists() else HfApi().model_info(model_id).sha
    log('download public weights; no participant data transmitted')
    local=snapshot_download(model_id,revision=revision,cache_dir=OUT/'.models',
                            allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken'])
    model=Qwen3ForcedAligner.from_pretrained(local,dtype=torch.float32,device_map='cpu',attn_implementation='eager')
    dump(dict(model=model_id,revision=revision,device='cpu',dtype='float32',qwen_asr='0.0.6',
        transformers='4.57.6',batch_size=args.batch_size,threads=args.threads,timestamp_quantization_ms=80,transcripts='existing unverified; old human reference text, new ASR text',
        external_audio_transmission=False),O/'alignment_protocol.json')
    for offset in range(0,len(todo),args.batch_size):
        batch=todo[offset:offset+args.batch_size];records=[];texts=[];paths=[]
        for row in batch:
            p=Path(row.answer_audio)
            textpath=transcript_path(row)
            text=textpath.read_text(encoding='utf-8-sig').strip();texts.append(text);paths.append(str(p))
            records.append(dict(participant_id=row.participant_id,question_id=row.question_id,cohort=row.cohort,
                audio_sha256=a.m.sha256(p),text_sha256=a.m.sha256(textpath),duration=row.duration,
                original_transcript=text,model_revision=revision))
        t=time.monotonic()
        try:
            with torch.inference_mode():results=model.align(audio=paths,text=texts,language=['Japanese']*len(batch))
            for record,aligned in zip(records,results):record.update(status='ok',words=[dict(text=x.text,start=float(x.start_time),end=float(x.end_time)) for x in aligned])
        except Exception as ex:
            for record in records:record.update(status='error',error=repr(ex),words=[])
        seconds=time.monotonic()-t
        for record in records:
            record['seconds']=seconds;record['batch_n']=len(batch)
            path=PRIVATE/f'{record["participant_id"]}_{record["question_id"]}.json';dump(record,path);os.chmod(path,0o600)
        log(f'align {min(offset+len(batch),len(todo))}/{len(todo)} batch={len(batch)} status={[r["status"] for r in records]} audio={sum(r.duration for r in batch):.1f}s cpu={seconds:.1f}s')
if __name__=='__main__':main()
