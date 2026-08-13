#!/usr/bin/env python3
"""LOPO済みMIL/ロジスティック音声確率を言語スコアと固定式で融合評価する。"""
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;LABELS=['低','中','高']
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def label(v,lo=1.3,hi=2.2):return '低' if v<=lo else '中' if v<=hi else '高'
def met(rows,key):
 y=[r['true_label'] for r in rows];p=[r[key] for r in rows];return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'per_class_recall':{l:sum(a==l and b==l for a,b in zip(y,p))/sum(a==l for a in y) for l in LABELS},'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def main():
 rows=read(HERE/'mil_nn_lopo_predictions.csv');lang={r['participant_id']:r for r in read(ROOT/'20260810/corrected_comprehension_results_Perovskite_db.csv')};legacy={r['participant_id']:r for r in read(ROOT/'20260810/best_model_predictions_70percent.csv')}
 for r in rows:
  l=float(lang[r['participant_id']]['language_score']);mil=sum((i+1)*float(r[f'mil_p_{x}']) for i,x in enumerate(('low','mid','high')));log=sum((i+1)*float(r[f'logistic_p_{x}']) for i,x in enumerate(('low','mid','high')))
  r.update(language_score=l,text_only_prediction=lang[r['participant_id']]['language'],mil_audio_score=mil,text_mil_fusion_score=.5*l+.5*mil,text_mil_prediction=label(.5*l+.5*mil),logistic_audio_score=log,text_logistic_fusion_score=.5*l+.5*log,text_logistic_prediction=label(.5*l+.5*log),existing_hard_fusion_prediction=legacy[r['participant_id']]['predicted_label'])
 keys=['mil_nn_prediction','text_only_prediction','text_mil_prediction','logistic_prediction','text_logistic_prediction','existing_hard_fusion_prediction'];names={'mil_nn_prediction':'MIL型NN・音声のみ','text_only_prediction':'テキストのみ','text_mil_prediction':'テキスト＋MIL型NN','logistic_prediction':'多項ロジスティック・音声のみ','text_logistic_prediction':'テキスト＋多項ロジスティック確率','existing_hard_fusion_prediction':'既存テキスト＋従来音声'};report={'fusion_rule':'language=0.7*sentence+0.3*vocabulary; audio_expected=1*p_low+2*p_mid+3*p_high; fusion=0.5*language+0.5*audio_expected; <=1.3 low, <=2.2 mid, otherwise high','note':'MIL and logistic audio probabilities are outer participant-LOPO predictions. Fusion weights and boundaries are fixed, not tuned on test participants.','results':{names[k]:met(rows,k) for k in keys}}
 with (HERE/'mil_nn_text_fusion_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (HERE/'mil_nn_text_fusion_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');plot(report);print(json.dumps(report,ensure_ascii=False,indent=2))
def plot(report):
 shown=['MIL型NN・音声のみ','テキスト＋MIL型NN','多項ロジスティック・音声のみ','テキスト＋多項ロジスティック確率','既存テキスト＋従来音声'];plt.rcParams['font.family']='Noto Sans CJK JP';fig,axes=plt.subplots(2,3,figsize=(13,8));axes.flat[-1].axis('off')
 for ax,name in zip(axes.flat,shown):
  m=report['results'][name];cm=np.asarray(m['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=7)
  for i in range(3):
   for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=13)
  ax.set_xticks(range(3),LABELS);ax.set_yticks(range(3),LABELS);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f"{name}\nAccuracy {m['accuracy']*100:.0f}% / Macro-F1 {m['macro_f1']:.3f}")
 fig.tight_layout();fig.savefig(HERE/'mil_nn_audio_and_text_fusion_confusions.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
