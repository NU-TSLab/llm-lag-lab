#!/usr/bin/env python3
"""音声RAG実装後の大枠6施策について代表混同行列をまとめる。"""
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;ER=ROOT/'20260810/audio_embedding_rag';LABELS=['低','中','高']
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
 guarded=load(ER/'guarded_retrieval_report.json');single=load(HERE/'single_model_audio_rag_report.json');normal=load(HERE/'exhaustive_current_data_report.json')
 def best_audio(model):
  rows=single['models'][model]['fixed_results'];candidates=[(v['macro_f1'],v['accuracy'],k,v) for k,v in rows.items() if '|audio|' in k];return max(candidates)[2:]
 wk,w=best_audio('wavlm_base_plus');hk,h=best_audio('hubert_base_ls960')
 methods=[
  ('WavLM＋HuBERT\n2モデル音声推定','raw_participant|audio|1.0',guarded['fixed_results']['raw_participant|audio|1.0']),
  ('WavLMのみ\n音声推定',wk,w),
  ('HuBERTのみ\n音声推定',hk,h),
  ('安全ゲート\n2モデル・完全ネスト','nested',guarded['nested']),
  ('話者正規化\n完全ネスト音声','nested_audio',normal['methods']['nested_audio']),
  ('選択的補正\n完全ネストゲート','nested_gate',normal['methods']['nested_gate']),
 ]
 rows=[]
 plt.rcParams['font.family']='Noto Sans CJK JP';fig,axes=plt.subplots(2,3,figsize=(13,8))
 vmax=max(max(max(r) for r in x[2]['confusion_matrix']) for x in methods)
 for ax,(title,config,m) in zip(axes.flat,methods):
  cm=np.asarray(m['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=vmax)
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=13)
  ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f"{title}\nAccuracy {m['accuracy']*100:.0f}% / Macro-F1 {m['macro_f1']:.3f}")
  rows.append({'method':title.replace('\n',' '),'representative_configuration':config,'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],'cm_low_low':cm[0,0],'cm_low_mid':cm[0,1],'cm_low_high':cm[0,2],'cm_mid_low':cm[1,0],'cm_mid_mid':cm[1,1],'cm_mid_high':cm[1,2],'cm_high_low':cm[2,0],'cm_high_mid':cm[2,1],'cm_high_high':cm[2,2]})
 fig.suptitle('音声RAG実装後に試した6施策の混同行列',fontsize=16);fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(HERE/'audio_rag_six_methods_confusion_matrices.png',dpi=180);plt.close(fig)
 with (HERE/'audio_rag_six_methods_confusion_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(rows,ensure_ascii=False,indent=2,default=int))
if __name__=='__main__':main()
