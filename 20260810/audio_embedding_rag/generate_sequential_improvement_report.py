#!/usr/bin/env python3
import json
from pathlib import Path
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;plt.rcParams['font.family']='Noto Sans CJK JP'
v=json.loads((HERE/'vad_stage_evaluation_report.json').read_text());h=json.loads((HERE/'hybrid_nested_report.json').read_text());q=json.loads((HERE/'question_weighting_report.json').read_text());g=json.loads((HERE/'guarded_retrieval_report.json').read_text())
items=[('既存固定融合',g['baseline'] if 'baseline' in g else g['fixed_results']['raw_participant|baseline|0.0']),('全音声WavLM RAG',v['stage_1_full_audio_wavlm']),('発話限定WavLM',v['stage_2_speech_only_final']),('HuBERT L6分散',v['stage_4_pooling_all']['hubert_base_ls960|layer6|std']),('質問重みRAG',q['nested']),('従来2特徴',h['feature_sets']['legacy2']),('従来2特徴＋RAG',h['feature_sets']['legacy2_rag']),('安全補正',h['uncertainty_gate'])]
fig,ax=plt.subplots(figsize=(11,4.8));names=[x[0] for x in items];acc=[x[1]['accuracy']*100 for x in items];colors=['#2563eb' if a==max(acc) else '#94a3b8' for a in acc];bars=ax.bar(names,acc,color=colors);ax.axhline(70,color='#dc2626',ls='--',label='既存最高 70%');ax.set_ylim(0,85);ax.set_ylabel('Accuracy (%)');ax.tick_params(axis='x',rotation=25);ax.legend()
for b,a in zip(bars,acc):ax.text(b.get_x()+b.get_width()/2,a+1,f'{a:.0f}%',ha='center')
fig.tight_layout();fig.savefig(HERE/'sequential_improvement_accuracy.png',dpi=180);plt.close(fig)
report=f'''# 現状データのまま行った音声埋め込み精度改善の逐次検証

## 結論

提案した改善を順番にすべて検証したが、既存方式の **Accuracy 70%・Macro-F1 0.700** を上回る方式は得られなかった。従来のポーズ数・応答開始位置だけをネスト選択するとAccuracyは同じ70%になったが、Macro-F1は0.620で、中群Recallも1/6に低下するため改善とは判断しない。

![逐次比較](sequential_improvement_accuracy.png)

## 共通評価条件

- 対象: 20人（低7・中6・高7）、120回答
- 外側評価: 参加者単位LOPO
- モデル・特徴・補正条件の選択: 外側参加者を除いた内側LOPO
- 音声検索候補: 同じ質問、かつ問い合わせ参加者以外
- 主指標: Macro-F1、併記指標: Accuracyと混合行列
- WavLM・HuBERT本体はfine-tuningせず固定

## 逐次結果

|順序|変更|Accuracy|Macro-F1|判断|
|---:|---|---:|---:|---|
|基準|人手修正文章＋語彙＋従来音声|70%|0.700|基準|
|1|全音声WavLM RAG|50%|0.463|不採用|
|2|発話区間だけのWavLM最終層|45%|0.363|悪化|
|3|WavLM第6・9・12層の平均|最高45%|最高0.363|改善なし|
|4|WavLM時間pooling|最高45%|最高0.357|改善なし|
|5|HuBERT第6・9・12層の平均|最高50%|最高0.404|不採用|
|6|HuBERT時間pooling|50%|0.467|不採用|
|7|質問別信頼度重み付け|50%|0.463|不採用|
|8|従来2特徴のみ|70%|0.620|中群低下のため不採用|
|9|従来2特徴＋RAG要約|55%|0.458|悪化|
|10|文章・従来2特徴・RAG要約|65%|0.509|不採用|
|11|不確実な場合だけRAG補正|70%|0.700|全foldで補正なし|

## 1. 発話区間のみ

既存VAD区間を監査し、0.25秒以下の間を結合、0.15秒未満の断片を除外した。元音声3,347.7秒のうち2,662.9秒、79.5%を保持した。

発話限定WavLMは50%から45%へ低下した。長い無音や回答開始の遅れは理解度に関連する可能性があり、それを埋め込みから除いたことが不利に働いたと考えられる。したがって音声RAGでは無音を単純削除せず、ポーズ特徴を別経路で保持する必要がある。

## 2. 中間層

- WavLM平均: 第6層45%、第9層45%、第12層45%
- HuBERT平均: 第6層45%、第9層50%、第12層45%

最終層以外にも理解度を安定して分離する層は見つからなかった。内側LOPOによる層・pooling選択はAccuracy {v['nested_selection']['accuracy']:.0%}まで低下し、foldごとに選択条件が変わった。これは層選択が20人では不安定なことを示す。

## 3. 時系列pooling

各層について、平均、標準偏差、冒頭・中盤・終盤の連結、終盤－冒頭差、平均＋三分割を比較した。探索上の最高はHuBERT第6層の標準偏差50%だった。

時間情報を増やしても改善しなかった。参加者20人に対して表現次元が大きく、理解度より話者性・発話内容・録音差を保持した可能性が高い。

## 4. 質問別信頼度

各外側foldで、訓練参加者だけを使って6問それぞれの正解率を推定し、Laplace平滑化した重みを計算した。

- 均等: 45%
- 検索確率差による重み: 50%
- 質問信頼度: 45%
- 質問信頼度×確率差: 50%
- 内側選択: 50%

質問ごとの有用性はfold間で安定せず、重み付けによる改善はなかった。

## 5. 従来2特徴との統合

高次元埋め込みを直接学習せず、WavLMとHuBERTを期待理解度、確率差、モデル一致の5要約特徴へ圧縮した。これを0.5秒超ポーズ数と最初の発話開始位置へ追加した。

- 従来2特徴: 70%、Macro-F1 0.620
- 従来2特徴＋RAG: 55%、Macro-F1 0.458
- 全コンパクト特徴: 65%、Macro-F1 0.509
- 特徴集合自動選択: 65%、Macro-F1 0.509

RAG特徴は従来特徴を補完せず、特に中群を不安定化した。従来2特徴の70%も中群正解は1/6であり、既存固定融合の中群4/6より悪い。

## 6. 不確実な場合だけ補正

既存融合スコアが境界付近、WavLMとHuBERTが一致、両モデルの確率差が閾値以上、という条件を内側LOPOで選択した。全20外側foldで「補正しない」が選択され、結果は既存方式と同じ70%だった。

これは安全ゲートが悪化を防いだ一方、現データには一般化可能な補正条件が見つからなかったことを意味する。

## 精度が上がらなかった主因

1. 独立標本は120回答ではなく20参加者しかない。
2. WavLM・HuBERT類似度は理解度だけでなく話者、声質、発話内容、録音条件を含む。
3. 中群が音響空間で独立した集団を形成していない。
4. 正解は別テスト得点であり、6問の話し方と直接対応しない。
5. 発話区間だけにすると、理解度に関連し得る無音・応答遅延情報を失う。
6. 条件を増やすほど内側foldごとの選択が変わり、分散が増える。

## 最終採否

最終推定は引き続き、人手修正文章＋専門語彙＋従来音声の固定融合70%を使用する。音声埋め込みはDB内の類似事例・文献根拠提示には使うが、理解度ラベルを上書きしない。

今回生成した発話限定・中間層・時系列埋め込みは検証成果として保存するが、精度向上が確認できなかったためDBの採用embeddingテーブルには追加していない。既存DBと稼働中の音声RAG DBは変更していない。
'''
(HERE/'20260810_現状データ内での精度改善逐次検証.md').write_text(report,encoding='utf-8');print(HERE/'20260810_現状データ内での精度改善逐次検証.md')
