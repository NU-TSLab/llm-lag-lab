#!/usr/bin/env python3
"""現在保存されている既存/提案スコアリング結果の対応比較。"""
import json
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;L=['低','中','高']
d=pd.read_csv(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')
d['existing_correct']=d.language==d.true_label;d['proposed_correct']=d.language_audio==d.true_label
d['change']=np.select([~d.existing_correct&d.proposed_correct,d.existing_correct&~d.proposed_correct],['improved','worsened'],default='unchanged')
d[['participant_id','true_label','language','language_audio','existing_correct','proposed_correct','change']].to_csv(HERE/'fixed_reference_participant_changes.csv',index=False,encoding='utf-8-sig')
imp=int((d.change=='improved').sum());wor=int((d.change=='worsened').sum());n=imp+wor
p=1. if not n else min(1.,2*sum(comb(n,i) for i in range(min(imp,wor)+1))/2**n)
rng=np.random.default_rng(20260911);delta=d.proposed_correct.astype(int).to_numpy()-d.existing_correct.astype(int).to_numpy();b=np.mean(rng.choice(delta,size=(100000,len(delta)),replace=True),axis=1)
def metric(col):return {'accuracy':float(accuracy_score(d.true_label,d[col])),'macro_f1':float(f1_score(d.true_label,d[col],labels=L,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(d.true_label,d[col],labels=L).tolist()}
r={'existing_text_scoring':metric('language'),'saved_text_audio_scoring':metric('language_audio'),'improved':imp,'worsened':wor,'unchanged':int((d.change=='unchanged').sum()),'accuracy_difference':float(delta.mean()),'mcnemar_exact_p':p,'bootstrap_95pct_ci':[float(np.quantile(b,.025)),float(np.quantile(b,.975))],'note':'saved fixed scoring outputs; not the newly controlled Nested-LOPO logistic comparison'}
(HERE/'fixed_reference_comparison.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(r,ensure_ascii=False,indent=2))
