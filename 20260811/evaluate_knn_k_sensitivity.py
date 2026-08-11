#!/usr/bin/env python3
"""音声RAGのk近傍件数1/3/5/7を既存と同じ完全ネストLOPOで比較する。"""
from __future__ import annotations
import importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;SOURCE=ROOT/'20260810/audio_embedding_rag/evaluate_retrieval.py';OUT=ROOT/'20260811/knn_k_sensitivity'
def main():
 spec=importlib.util.spec_from_file_location('retrieval_k_sensitivity',SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 OUT.mkdir(exist_ok=True);m.HERE=OUT
 m.CONFIGS=[]
 for model in ('wavlm_base_plus','hubert_base_ls960'):
  for k in (1,3,5,7):
   for aggregation in ('uniform','confidence'):
    for audio_weight in (1.,.5,.25):m.CONFIGS.append((model,'knn',k,.07,aggregation,audio_weight))
 m.main();report=json.loads((OUT/'retrieval_evaluation_report.json').read_text(encoding='utf-8'))
 # kごとの探索上の最高値と、モデル・集約・重み・kを全て内側選択した結果。
 summary={'protocol':report['protocol'],'candidate_count_per_question':19,'k_values':[1,3,5,7],'per_k_best':{},'nested_selection':report['nested_selection'],'nested_config_counts':report['nested_config_counts']}
 for k in (1,3,5,7):
  xs=[(v['macro_f1'],v['accuracy'],name,v) for name,v in report['fixed_results'].items() if f'|knn|{k}|' in name];best=max(xs);summary['per_k_best'][str(k)]={'config':best[2],**best[3]}
 (OUT/'knn_k_sensitivity_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=float),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
