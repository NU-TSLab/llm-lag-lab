#!/usr/bin/env python3
"""全改善試行を統合し、信頼区間・比較図・要約JSONを生成する。"""
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;LABELS=['低','中','高']
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def bootstrap(y,p,n=20000):
 rng=np.random.default_rng(42);vals=[]
 for _ in range(n):
  i=rng.integers(0,len(y),len(y));vals.append(f1_score(np.asarray(y)[i],np.asarray(p)[i],labels=LABELS,average='macro',zero_division=0))
 return [float(x) for x in np.quantile(vals,[.025,.975])]
def main():
 low=load(HERE/'exhaustive_current_data_report.json');emb=load(HERE/'normalized_embedding_report.json');base=read(ROOT/'20260810/best_model_predictions_70percent.csv');y=[r['true_label'] for r in base];p=[r['predicted_label'] for r in base]
 ci=binomtest(14,20).proportion_ci(.95,method='exact')
 methods={
  '既存最良（文章＋語彙＋音声）':low['methods']['baseline_70'],
  '話者正規化・190構成中最高（探索値）':low['best_fixed_exploratory'],
  '話者正規化・完全ネスト音声':low['methods']['nested_audio'],
  '話者正規化・完全ネスト融合':low['methods']['nested_fusion'],
  '話者正規化・選択ゲート':low['methods']['nested_gate'],
  '埋め込み正規化・24構成中最高（探索値）':emb['best_fixed_exploratory'],
  '埋め込み正規化・完全ネスト音声':emb['methods']['nested_embedding_audio'],
  '埋め込み正規化・完全ネスト融合':emb['methods']['nested_embedding_fusion'],
  '埋め込み正規化・選択ゲート':emb['methods']['nested_embedding_gate'],
 }
 out={'independent_participants':20,'responses':120,'baseline_accuracy_95ci_exact':[float(ci.low),float(ci.high)],'baseline_macro_f1_95ci_participant_bootstrap':bootstrap(y,p),'methods':methods,'conclusion':'No leakage-safe method exceeded the existing 70%; both nested gates selected no correction in all 20 outer folds.'}
 (HERE/'final_exhaustive_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
 names=list(methods);acc=[methods[n]['accuracy']*100 for n in names];colors=['#2c7fb8' if i==0 else '#7fcdbb' if 'ゲート' in n else '#fdae61' for i,n in enumerate(names)]
 plt.rcParams['font.family']='Noto Sans CJK JP';fig,ax=plt.subplots(figsize=(11,6));bars=ax.barh(range(len(names)),acc,color=colors);ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Accuracy (%)');ax.axvline(70,color='#225ea8',ls='--',lw=1)
 for b,v in zip(bars,acc):ax.text(v+1,b.get_y()+b.get_height()/2,f'{v:.0f}%',va='center')
 ax.set_title('追加データなしで実施した話者基準改善の比較');fig.tight_layout();fig.savefig(HERE/'final_exhaustive_method_comparison.png',dpi=180);plt.close(fig)
 print(json.dumps({'accuracy_ci':out['baseline_accuracy_95ci_exact'],'macro_f1_ci':out['baseline_macro_f1_95ci_participant_bootstrap']},ensure_ascii=False))
if __name__=='__main__':main()
