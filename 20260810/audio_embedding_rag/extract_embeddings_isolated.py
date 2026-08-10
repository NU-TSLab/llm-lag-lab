#!/usr/bin/env python3
"""Run each audio embedding in an isolated process and assemble manifests."""
from __future__ import annotations
import csv,hashlib,json,re,subprocess,sys,time
from pathlib import Path
import numpy as np
from transformers import AutoConfig
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
MODELS={'wavlm_base_plus':'microsoft/wavlm-base-plus','hubert_base_ls960':'facebook/hubert-base-ls960'}
def read(path,enc='utf-8-sig'):
 with path.open(encoding=enc,newline='') as f:return list(csv.DictReader(f))
def pid(name):return re.sub(r'_q\d+.*$','',Path(name).stem,flags=re.I)
def qno(name):return int(re.search(r'_q(\d+)',name,re.I).group(1))
def main():
 scores=read(ROOT/'score.csv','cp932');labels={r[list(r)[0]].strip():r[list(r)[2]].strip() for r in scores};points={r[list(r)[0]].strip():float(r[list(r)[1]]) for r in scores}
 texts={r['audio_file']:r['corrected_transcription'] for r in read(ROOT/'20260810/transcription_correction_audit.csv')}
 records=[]
 for path in sorted((ROOT/'audio_inputs').glob('*.wav')):
  name=path.name;p=pid(name);records.append({'audio_file':name,'audio_path':str(path),'participant_id':p,'question_no':qno(name),'true_label':labels[p],'test_score':points[p],'transcript':texts[name]})
 assert len(records)==120 and len({r['participant_id'] for r in records})==20
 temp=HERE/'isolated_parts';temp.mkdir(exist_ok=True);models={}
 for short,model in MODELS.items():
  started=time.time();vectors=[];norms=[];durations=[]
  for i,r in enumerate(records,1):
   part=temp/f'{short}_{Path(r["audio_file"]).stem}.npz'
   if not part.exists():subprocess.run([sys.executable,str(HERE/'extract_worker.py'),'--model',model,'--audio',r['audio_path'],'--output',str(part)],check=True)
   x=np.load(part);vectors.append(x['embedding']);norms.append(x['norm']);durations.append(x['duration'])
   if i%10==0:print(f'{short}: {i}/120',flush=True)
  out=HERE/f'{short}_embeddings.npz';np.savez_compressed(out,layer_12=np.asarray(vectors,np.float32),norm_12=np.asarray(norms,np.float32),durations=np.asarray(durations,np.float32))
  config=AutoConfig.from_pretrained(model,local_files_only=True);revision=hashlib.sha256(json.dumps(config.to_dict(),sort_keys=True,default=str).encode()).hexdigest()[:16]
  models[short]={'model_name':model,'revision':revision,'file':out.name,'seconds':time.time()-started}
 manifest={'records':records,'models':models,'layers':[12],'pooling':'15s_window_frame_weighted_mean_then_l2','window_seconds':15,'worker_isolation':'one process per audio to bound CPU memory'}
 (HERE/'embedding_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(models,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
