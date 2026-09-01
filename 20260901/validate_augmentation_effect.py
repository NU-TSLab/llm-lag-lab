#!/usr/bin/env python3
"""元音声のみ対1010件人工増量の参加者対応効果を検証する。"""
from __future__ import annotations
import json
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import train_1010_nontree_ordinal as base

ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
def nested_predictions(raw,labels):
 data=raw.groupby('participant_id',as_index=False)[base.FEATURES].mean().merge(labels,on='participant_id').sort_values('participant_id').reset_index(drop=True)
 X=data[base.FEATURES].to_numpy(float);yt=data.true_label.to_numpy();yn=np.array([base.YMAP[v] for v in yt]);pred=[]
 for outer in range(len(data)):
  keep=np.arange(len(data))!=outer;Xi=X[keep];yi=yn[keep];yti=yt[keep]
  inner=base.loo_scores(Xi,yi);lo,hi,_=base.optimize_thresholds(inner,yti)
  m=base.model();m.fit(Xi,yi);pred.append(base.classify(m.predict(X[[outer]]),lo,hi)[0])
 data['prediction']=pred;data['correct']=data.prediction==data.true_label
 return data[['participant_id','true_label','prediction','correct']]
def main():
 raw=pd.read_csv(ROOT/'20260825/augmented_feature_cache.csv');labels=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')[['participant_id','true_label']].drop_duplicates()
 orig=nested_predictions(raw[raw.variant=='original'],labels).rename(columns={'prediction':'original_prediction','correct':'original_correct'})
 aug=nested_predictions(raw,labels).rename(columns={'prediction':'augmented_prediction','correct':'augmented_correct'})
 paired=orig.merge(aug,on=['participant_id','true_label']);paired['change']=np.select([~paired.original_correct&paired.augmented_correct,paired.original_correct&~paired.augmented_correct],['improved','worsened'],default='unchanged')
 paired.to_csv(OUT/'augmentation_effect_paired_predictions.csv',index=False,encoding='utf-8-sig')
 improved=int((paired.change=='improved').sum());worsened=int((paired.change=='worsened').sum());discordant=improved+worsened
 # Exact two-sided McNemar/binomial test among discordant pairs.
 if discordant:
  k=min(improved,worsened);p=min(1.,2*sum(comb(discordant,i) for i in range(k+1))/(2**discordant))
 else:p=1.
 rng=np.random.default_rng(20260901);delta=(paired.augmented_correct.astype(int)-paired.original_correct.astype(int)).to_numpy()
 boots=np.mean(rng.choice(delta,size=(100000,len(delta)),replace=True),axis=1)
 ci=[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))]
 result={'participants':len(paired),'original_accuracy':float(paired.original_correct.mean()),'augmented_accuracy':float(paired.augmented_correct.mean()),'accuracy_difference':float(paired.augmented_correct.mean()-paired.original_correct.mean()),'improved':improved,'worsened':worsened,'unchanged':int((paired.change=='unchanged').sum()),'mcnemar_exact_two_sided_p':p,'participant_bootstrap_95pct_ci_for_difference':ci,'conclusion':'not statistically established' if p>=.05 or ci[0]<=0 else 'statistically supported','caveat':'classifier architecture was selected using the same 20 participants'}
 (OUT/'augmentation_effect_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2));print(paired.to_string(index=False))
if __name__=='__main__':main()
