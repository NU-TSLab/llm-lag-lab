from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
ROOT=Path('/home/ts-lab/LLM/LLM_Main');OUT=ROOT/'20260914'/'text_comprehensive_audio_fusion';plt.rcParams['font.family']='Noto Sans CJK JP'
def main():
 s=pd.read_csv(OUT/'fixed_logistic_supplement_summary.csv');late=json.loads((OUT/'late_fusion_final_result.json').read_text())
 s=pd.concat([s,pd.DataFrame([{'method':'テキスト＋音声中央値・後期確率融合',**late}])],ignore_index=True)
 s.to_csv(OUT/'final_summary.csv',index=False,encoding='utf-8-sig')
 base=pd.read_csv(OUT/'fixed_logistic_supplement_predictions.csv');lp=pd.read_csv(OUT/'late_fusion_final_predictions.csv');d=base.merge(lp,on=['participant_id','true_label']);tb=d['従来テキスト固定LR']==d.true_label;lb=d.predicted_label==d.true_label
 d['text_correct']=tb;d['late_fusion_correct']=lb;d['change']=['改善' if not a and b else '悪化' if a and not b else '不変' for a,b in zip(tb,lb)];d.to_csv(OUT/'text_to_audio_fusion_changes.csv',index=False,encoding='utf-8-sig')
 ff=pd.read_csv(OUT/'late_fusion_final_folds.csv');ff['audio_weight']=ff.parameters.str.extract(r'alpha=([0-9.]+)')[0].astype(float)
 fig,axes=plt.subplots(1,3,figsize=(10.5,3.4));labels=['低','中','高']
 for ax,row in zip(axes,s.itertuples()):
  cm=row.confusion_matrix if isinstance(row.confusion_matrix,list) else json.loads(row.confusion_matrix);sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax,xticklabels=labels,yticklabels=labels);ax.set_title(f'{row.method}\nAcc={row.accuracy:.0%}',fontsize=9);ax.set_xlabel('推定');ax.set_ylabel('正解')
 fig.tight_layout();fig.savefig(OUT/'final_confusion_matrices.png',dpi=180,bbox_inches='tight');plt.close(fig)
 changes=d.change.value_counts();alph=ff.audio_weight.value_counts().sort_index();
 report=f'''# テキスト＋包括音声特徴の理解度推定検証

## 結論

従来の文章難易度＋専門語彙難易度は完全Nested LOPOで **50%（10/20名）** だった。包括音声特徴を直接追加する早期融合は **30%（6/20名）**、テキストと音声を別々に推定して確率を混合する後期融合は **40%（8/20名）** であり、今回の包括音声特徴ではテキスト単独を超えなかった。

## 方法

- 評価単位は被験者20名。各人6回答の音声特徴を中央値で集約した。
- テキスト特徴は従来どおり`sentence_score`と`vocabulary_score`。
- 音声候補は文字起こし由来・処理用・不安定な近似列を除いた包括音響特徴。
- 外側LOPOで評価者1名を完全除外。内側LOPOだけで音声特徴数1・2・3・5・7・10、特徴、正則化を選択した。
- 早期融合はテキスト2特徴と選択音声特徴を1つの多クラスロジスティック回帰へ入力した。
- 後期融合はテキストモデルと音声モデルの3クラス確率を混ぜた。音声重みは0～1の0.1刻みで内側LOPOだけから選んだ。

## 結果

| 手法 | Accuracy | Balanced accuracy | Macro F1 | 混同行列（低・中・高） |
|---|---:|---:|---:|---|
| テキストのみ | {s.iloc[0].accuracy:.0%} | {s.iloc[0].balanced_accuracy:.3f} | {s.iloc[0].macro_f1:.3f} | `{s.iloc[0].confusion_matrix}` |
| テキスト＋音声・早期融合 | {s.iloc[1].accuracy:.0%} | {s.iloc[1].balanced_accuracy:.3f} | {s.iloc[1].macro_f1:.3f} | `{s.iloc[1].confusion_matrix}` |
| テキスト＋音声・後期融合 | {s.iloc[2].accuracy:.0%} | {s.iloc[2].balanced_accuracy:.3f} | {s.iloc[2].macro_f1:.3f} | `{s.iloc[2].confusion_matrix}` |

![混同行列](final_confusion_matrices.png)

テキスト単独から後期融合への変化は、改善{int(changes.get('改善',0))}名、悪化{int(changes.get('悪化',0))}名、不変{int(changes.get('不変',0))}名だった。音声で新たに正解できた被験者は存在するが、それを上回る悪化が発生した。

内側LOPOで選ばれた音声重みの分布は `{alph.to_dict()}` だった。重み0が選ばれる分割もある一方、多くの分割で音声を使用すると判断された。しかし、その判断が外側の未知被験者では安定して改善につながらなかった。

## 考察

早期融合では、被験者20名に対して音声候補が非常に多く、テキストによる境界が音声特徴の個人差に引かれて崩れた可能性がある。後期融合は低下を抑えたが、それでもテキスト単独より2名少なかった。音声単独の厳密評価が30%だったこととも整合し、包括音声特徴を広く探索して融合する方針は現状では有効でない。

なお、以前の理論的な純音響4特徴による後期融合では55%（11/20名）が得られている。今回との差は、包括特徴の選択が小標本で不安定なためと考えられる。したがって、音声は多数のMFCC・log-melから探索するより、発話率・内部ポーズ・連続発話時間など、理解度との関係を説明できる少数特徴に事前固定して補助利用する方が妥当である。ただし55%もテキスト50%との差は1名で、統計的な改善は確認されていない。

## 採用判断

今回の包括特徴融合は採用しない。現時点の候補は、テキスト50%と、別途検証済みのテキスト＋理論的音声4特徴55%である。人工増量は、この少数音声特徴の頑健性を高める目的で、評価参加者由来の加工音をすべて学習から除外して検証する。
'''
 (OUT/'テキストと包括音声特徴の融合検証_結果と考察.md').write_text(report,encoding='utf-8')
 print(s[['method','accuracy','balanced_accuracy','macro_f1']].to_string(index=False));print(changes.to_dict());print(alph.to_dict())
if __name__=='__main__':main()
