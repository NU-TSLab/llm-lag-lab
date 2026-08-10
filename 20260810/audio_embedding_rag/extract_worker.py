#!/usr/bin/env python3
"""Memory-isolated single-file SSL speech embedding worker."""
from __future__ import annotations
import argparse
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModel

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--audio',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    sr,x=wavfile.read(a.audio);x=x.astype(np.float32).mean(1) if x.ndim==2 else x.astype(np.float32)
    x/=max(32767.,float(np.abs(x).max()),1.);g=int(np.gcd(sr,16000));x=resample_poly(x,16000//g,sr//g).astype(np.float32) if sr!=16000 else x
    fe=AutoFeatureExtractor.from_pretrained(a.model,local_files_only=True);m=AutoModel.from_pretrained(a.model,local_files_only=True).eval()
    total=np.zeros(768,np.float64);frames=0;window=15*16000
    for start in range(0,len(x),window):
        inp=fe(x[start:start+window],sampling_rate=16000,return_tensors='pt')
        with torch.inference_mode():h=m(**inp).last_hidden_state[0]
        total+=h.sum(0).cpu().numpy();frames+=h.shape[0]
    raw=(total/frames).astype(np.float32);norm=float(np.linalg.norm(raw));vector=raw/max(norm,1e-12)
    np.savez_compressed(a.output,embedding=vector,norm=np.float32(norm),duration=np.float32(len(x)/16000))
if __name__=='__main__':main()
