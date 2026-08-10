#!/usr/bin/env python3
import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
HERE=Path(__file__).resolve().parent
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['font.family']='Noto Sans CJK JP'
r=json.loads((HERE/'ordinal_audio_report.json').read_text(encoding='utf-8'));base=r['current_nominal_audio'];o=r['ordinal']
items=[('現行多クラス',base),('順序確率最大',o['argmax']),('順序連続値',o['threshold']),('順序連続値＋言語',o['fusion'])]
fig,axes=plt.subplots(1,4,figsize=(14,3.5))
for ax,(name,x) in zip(axes,items):
 cm=np.array(x['confusion_matrix']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=7)
 for i in range(3):
  for j in range(3):ax.text(j,i,cm[i,j],ha='center',va='center')
 ax.set_xticks(range(3),['低','中','高']);ax.set_yticks(range(3),['低','中','高']);ax.set_title(f"{name}\nAcc={x['accuracy']:.0%}, F1={x['macro_f1']:.3f}");ax.set_xlabel('予測');ax.set_ylabel('真値')
fig.tight_layout();fig.savefig(HERE/'ordinal_audio_confusion_matrices.png',dpi=180);plt.close(fig)
md=f'''# 音声順序回帰の検証結果

## 結論

順序回帰化で一部改善したが、全面的な改善ではなかった。確率最大クラス方式はAccuracy 60%→65%となったが、中群は依然0/6。連続順序スコア方式は中群を0/6→3/6へ改善しMacro-F1も0.468→0.561となったが、Accuracyは55%へ低下した。したがって、中群を出す目的には順序連続値が有効だが、総合精度では現行方式を上回らない。

## 評価条件

- 20参加者（低7・中6・高7）、外側LOPO
- 音声は参加者6回答の平均
- 特徴は事前固定した`0.5秒超ポーズ数`と`最初の発話開始位置割合`
- 内側LOPOでC=`0.01, 0.1, 1.0`を選択
- 2つの累積二値モデル `P(Y>低)`、`P(Y>中)`から低・中・高確率と期待値を構成
- 人手修正後の文章＋語彙スコアを融合条件で使用

## 結果

|方式|Accuracy|Balanced Accuracy|Macro-F1|順序MAE|中群正解|
|---|---:|---:|---:|---:|---:|
|現行多クラス分類|{base['accuracy']:.0%}|{base['balanced_accuracy']:.1%}|{base['macro_f1']:.3f}|0.500|0/6|
|順序回帰・確率最大|{o['argmax']['accuracy']:.0%}|{o['argmax']['balanced_accuracy']:.1%}|{o['argmax']['macro_f1']:.3f}|{o['argmax']['ordinal_mae']:.3f}|0/6|
|順序回帰・連続値閾値|{o['threshold']['accuracy']:.0%}|{o['threshold']['balanced_accuracy']:.1%}|{o['threshold']['macro_f1']:.3f}|{o['threshold']['ordinal_mae']:.3f}|3/6|
|文章語彙＋順序音声|{o['fusion']['accuracy']:.0%}|{o['fusion']['balanced_accuracy']:.1%}|{o['fusion']['macro_f1']:.3f}|{o['fusion']['ordinal_mae']:.3f}|5/6|

![混合行列](ordinal_audio_confusion_matrices.png)

混合行列:

- 現行: `{base['confusion_matrix']}`
- 順序確率最大: `{o['argmax']['confusion_matrix']}`
- 順序連続値: `{o['threshold']['confusion_matrix']}`
- 言語融合: `{o['fusion']['confusion_matrix']}`

## 解釈

確率最大方式では中クラスの確率が最大にならず、問題は残った。期待値を1.5・2.5で区切ると中を表現できたが、低3人・高3人も中へ寄せたためAccuracyが下がった。文章語彙との固定50:50融合は中5/6を拾う一方、低4人・高5人を中へ寄せ、Accuracy 50%となった。現行の融合閾値1.3/2.2は連続音声スコア向けに設計されておらず、そのまま流用できない。

現行多クラス対順序確率最大の対応比較は、改善1人・悪化0人だが、McNemar正確検定p=1.0で有意ではない。標本20人の予備結果である。

## 判断

- 音声単独の総合Accuracyを優先: 順序確率最大65%が候補。ただし中群問題は未解決。
- 中群識別とクラス均衡を優先: 順序連続値55%、Macro-F1 0.561が候補。
- 最終融合: 現在の固定式には入れ替えない。訓練fold内で連続値用の重み・境界を選び直す必要がある。
- 次の試行は、低・中・高ではなく元テスト得点を目的変数にしたRidge/Huber回帰とするのが妥当。
'''
(HERE/'20260810_音声順序回帰検証.md').write_text(md,encoding='utf-8')
print(HERE/'20260810_音声順序回帰検証.md')
