#!/usr/bin/env python3
"""既存キャッシュ済みWavLM/HuBERTからnormal音声20件の固定埋め込みを抽出する。"""
from __future__ import annotations
import json,subprocess,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;WORKER=ROOT/'20260810/audio_embedding_rag/extract_worker.py'
MODELS={'wavlm_base_plus':'microsoft/wavlm-base-plus','hubert_base_ls960':'facebook/hubert-base-ls960'}
def pid(p):return p.stem.rsplit('_',1)[0]
def main():
 paths=sorted((ROOT/'audio_inputs/normal').glob('*.wav'));assert len(paths)==20
 out={'records':[{'participant_id':pid(p),'audio_file':p.name,'audio_path':str(p)} for p in paths],'models':{}}
 temp=HERE/'normal_embedding_parts';temp.mkdir(exist_ok=True)
 for short,model in MODELS.items():
  started=time.time();vectors=[];norms=[];durations=[]
  for i,p in enumerate(paths,1):
   part=temp/f'{short}_{pid(p)}.npz'
   if not part.exists():subprocess.run([sys.executable,str(WORKER),'--model',model,'--audio',str(p),'--output',str(part)],check=True)
   x=np.load(part);vectors.append(x['embedding']);norms.append(x['norm']);durations.append(x['duration']);print(f'{short} {i}/20',flush=True)
  target=HERE/f'normal_{short}_embeddings.npz';np.savez_compressed(target,layer_12=np.asarray(vectors,np.float32),norm_12=np.asarray(norms,np.float32),durations=np.asarray(durations,np.float32));out['models'][short]={'model_name':model,'file':target.name,'seconds':time.time()-started}
 (HERE/'normal_embedding_manifest.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
