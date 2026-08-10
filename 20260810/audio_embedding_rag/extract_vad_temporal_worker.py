#!/usr/bin/env python3
"""One-file, memory-isolated speech-only layer and temporal pooling extractor."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor,AutoModel
LAYERS=(6,9,12);DIM=768
def unit(x):return x/max(float(np.linalg.norm(x)),1e-12)
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--audio',required=True);p.add_argument('--vad-manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 sr,x=wavfile.read(a.audio);x=x.astype(np.float32).mean(1) if x.ndim==2 else x.astype(np.float32);x/=max(32767.,float(np.abs(x).max()),1.);g=int(np.gcd(sr,16000));x=resample_poly(x,16000//g,sr//g).astype(np.float32) if sr!=16000 else x
 info=json.loads(Path(a.vad_manifest).read_text())[Path(a.audio).name];parts=[]
 for start,end in info['merged_intervals']:
  parts.append(x[max(0,int(start*16000)):min(len(x),int(end*16000))]);parts.append(np.zeros(800,np.float32))
 speech=np.concatenate(parts) if parts else x;bounds=np.linspace(0,len(speech),4,dtype=int)
 fe=AutoFeatureExtractor.from_pretrained(a.model,local_files_only=True);model=AutoModel.from_pretrained(a.model,local_files_only=True).eval();captured={}
 handles=[]
 for layer in LAYERS:
  def hook(module,inputs,output,layer=layer):captured[layer]=output[0] if isinstance(output,tuple) else output
  handles.append(model.encoder.layers[layer-1].register_forward_hook(hook))
 sums={l:np.zeros(DIM,np.float64) for l in LAYERS};squares={l:np.zeros(DIM,np.float64) for l in LAYERS};counts={l:0 for l in LAYERS};thirds={l:[] for l in LAYERS};window=15*16000
 for third in range(3):
  segment=speech[bounds[third]:bounds[third+1]];ts={l:np.zeros(DIM,np.float64) for l in LAYERS};tc={l:0 for l in LAYERS}
  for start in range(0,len(segment),window):
   chunk=segment[start:start+window]
   if len(chunk)<400:continue
   inp=fe(chunk,sampling_rate=16000,return_tensors='pt');captured.clear()
   with torch.inference_mode():model(**inp)
   for l in LAYERS:
    h=captured[l][0].float();arr=h.cpu().numpy();ts[l]+=arr.sum(0);tc[l]+=len(arr);sums[l]+=arr.sum(0);squares[l]+=(arr*arr).sum(0);counts[l]+=len(arr)
  for l in LAYERS:thirds[l].append(unit((ts[l]/max(tc[l],1)).astype(np.float32)))
 for h in handles:h.remove()
 output={'speech_seconds':np.float32(len(speech)/16000),'original_seconds':np.float32(len(x)/16000)}
 for l in LAYERS:
  mean=(sums[l]/counts[l]).astype(np.float32);var=np.maximum(squares[l]/counts[l]-mean.astype(np.float64)**2,0);std=np.sqrt(var).astype(np.float32);tri=np.asarray(thirds[l],np.float32)
  output[f'mean_{l}']=unit(mean);output[f'std_{l}']=unit(std);output[f'thirds_{l}']=tri;output[f'delta_{l}']=unit(tri[2]-tri[0]);output[f'raw_mean_norm_{l}']=np.float32(np.linalg.norm(mean))
 np.savez_compressed(a.output,**output)
if __name__=='__main__':main()
