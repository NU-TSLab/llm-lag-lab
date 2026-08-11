#!/usr/bin/env python3
"""選択的補正におけるWavLM/HuBERT不一致と正誤への寄与を監査する。"""
from __future__ import annotations
import csv,importlib.util,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;SRC=ROOT/'20260810/audio_embedding_rag/evaluate_hierarchical_guarded.py';LABELS=['低','中','高']
def main():
 spec=importlib.util.spec_from_file_location('guarded',SRC);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 rows=[]
 for mode in ('raw_participant','question_residual'):
  for target in m.P:
   train=[p for p in m.P if p!=target];pw,_=m.probability(target,train,'wavlm_base_plus',mode);ph,_=m.probability(target,train,'hubert_base_ls960',mode);pa=(pw+ph)/2
   w=LABELS[int(np.argmax(pw))];h=LABELS[int(np.argmax(ph))];a=LABELS[int(np.argmax(pa))];base=m.BASE[target]['prediction'];true=m.TRUE[target];disagree=w!=h
   rows.append({'representation':mode,'participant_id':target,'true_label':true,'baseline_prediction':base,'wavlm_prediction':w,'hubert_prediction':h,'two_model_prediction':a,'models_disagree':disagree,'baseline_correct':base==true,'wavlm_correct':w==true,'hubert_correct':h==true,'two_model_correct':a==true,'abstain_keeps_correct':disagree and base==true,'abstain_keeps_wrong':disagree and base!=true,'either_model_can_fix_baseline_error':disagree and base!=true and (w==true or h==true),'both_models_wrong_when_disagree':disagree and w!=true and h!=true,'wavlm_p_low':pw[0],'wavlm_p_mid':pw[1],'wavlm_p_high':pw[2],'hubert_p_low':ph[0],'hubert_p_mid':ph[1],'hubert_p_high':ph[2]})
 with (HERE/'wavlm_hubert_disagreement_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 report={}
 for mode in ('raw_participant','question_residual'):
  x=[r for r in rows if r['representation']==mode];d=[r for r in x if r['models_disagree']]
  report[mode]={'total':len(x),'disagreements':len(d),'agreement_rate':1-len(d)/len(x),'disagreement_participants':[r['participant_id'] for r in d],'among_disagreements':{'baseline_correct_and_preserved_by_abstention':sum(r['baseline_correct'] for r in d),'baseline_wrong_and_preserved_wrong_by_abstention':sum(not r['baseline_correct'] for r in d),'wavlm_correct':sum(r['wavlm_correct'] for r in d),'hubert_correct':sum(r['hubert_correct'] for r in d),'two_model_average_correct':sum(r['two_model_correct'] for r in d),'either_model_could_fix_baseline_error':sum(r['either_model_can_fix_baseline_error'] for r in d),'both_models_wrong':sum(r['both_models_wrong_when_disagree'] for r in d)},'details':[{k:r[k] for k in ('participant_id','true_label','baseline_prediction','wavlm_prediction','hubert_prediction','two_model_prediction','baseline_correct','wavlm_correct','hubert_correct','two_model_correct','either_model_can_fix_baseline_error')} for r in d]}
 (HERE/'wavlm_hubert_disagreement_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
