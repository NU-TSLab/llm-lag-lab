#!/usr/bin/env python3
import csv,json,math
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams['font.family']='Noto Sans CJK JP'
reg=json.loads((HERE/'registration_ratio_report.json').read_text(encoding='utf-8'))
full=json.loads((ROOT/'20260807/full_evaluation_report.json').read_text(encoding='utf-8'))
def wilson(k,n,z=1.96):
 p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return c-h,c+h
lo,hi=wilson(15,20)
summary=reg['summary']; ratios=sorted(set(x['target_registration_ratio'] for x in summary))
fig,ax=plt.subplots(figsize=(9,5))
for feat,label,color in [('result_ratio','生の検索割合','#1769aa'),('result_enrichment','登録率補正','#d35400'),('stratified_similarity','層別類似度差','#198754')]:
 xs=[];ys=[];low=[];high=[]
 for r in ratios:
  x=next(v for v in summary if v['target_registration_ratio']==r and v['feature']==feat);xs.append(r*100);ys.append(x['accuracy_mean']*100);low.append(x['accuracy_min']*100);high.append(x['accuracy_max']*100)
 ax.plot(xs,ys,marker='o',label=label,color=color);ax.fill_between(xs,low,high,alpha=.13,color=color)
ax.axhline(reg['no_tree_baseline']['accuracy']*100,color='black',ls='--',label='DB特徴なし 55%');ax.set(xlabel='「結果」ノードの仮想登録率 (%)',ylabel='LOPO Accuracy (%)',ylim=(35,70));ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(HERE/'registration_ratio_sensitivity.png',dpi=180);plt.close(fig)

table='\n'.join(f"|{r*100:.1f}%|"+'|'.join(f"{next(v for v in summary if v['target_registration_ratio']==r and v['feature']==f)['accuracy_mean']:.1%}（{next(v for v in summary if v['target_registration_ratio']==r and v['feature']==f)['accuracy_min']:.0%}–{next(v for v in summary if v['target_registration_ratio']==r and v['feature']==f)['accuracy_max']:.0%}）" for f in ('result_ratio','result_enrichment','stratified_similarity'))+'|' for r in ratios)
md=f'''# 登録割合・精度算出・DB用途・音声分類・指標融合の検証報告

実施日: 2026-08-10

## 結論

1. **登録割合は分類に影響する。** `結果`ノードの登録率を仮想的に5～50%へ変更すると、検索上位10件の`結果`割合はほぼ同じ方向へ動き、分類Accuracyは試行により40～65%へ変動した。生のtype割合を理解度特徴として使うと、内容だけでなくDB構成比を学習してしまう。
2. 現在公表している75%は、20人中15人正解という点推定である。95% Wilson区間は**{lo:.1%}～{hi:.1%}**と広い。Macro-F1や中群Recallも併記する必要がある。
3. DBは文章・専門語彙の難易度検索と、回答に近い論文階層ノードの検索に使用する。音声分類そのものはDBではなく音声特徴CSVと学習器で行う。
4. 音声は参加者ごとに6回答を平均し、7候補特徴から1～2個と正則化係数を訓練参加者内の内側LOPOで選ぶ、多項ロジスティック回帰で低・中・高を推定する。
5. 現行の最終融合は、文章70%＋語彙30%を言語スコアとし、その言語50%＋音声ラベル数値50%を混ぜる後期融合である。階層DB特徴はこの固定75%の式には入っていない。

## 1. 登録割合は分類に影響するか

### 検証方法

- DB: `Perovskite_tree_db_20260807`、3,691ノード
- `結果`型: 646件、実登録率17.50%
- 120回答それぞれについて全ノードをコサイン類似度順に取得
- ハッシュによる再現可能な間引きで、`結果`対`非結果`の登録率を5、10、17.5、25、40、50%へ変更
- 各比率10回、上位10件の`結果`割合を算出
- 文章2特徴＋音声7特徴へDB特徴を1個追加し、参加者単位の外側LOPOで評価
- 登録割合以外の影響を固定するため、分類器はRobustScaler＋class-weight balanced多項ロジスティック回帰、C=0.1で統一

|仮想登録率|生割合 Accuracy平均（最小–最大）|登録率補正 Accuracy平均（最小–最大）|層別類似度差 Accuracy平均（最小–最大）|
|---:|---:|---:|---:|
{table}

![登録割合感度分析](registration_ratio_sensitivity.png)

DB特徴なしは55%。実登録率17.5%では生割合を加えても55%で同一だった。登録率40～50%ではseedによって40～65%まで変わり、登録集合の偏りだけで最大25ポイント動いた。登録率で割るodds enrichmentも安定化できなかった。改善として実装した「結果型上位3件と非結果型上位3件の平均類似度差」は、40～50%条件の最大値を55%に抑えて極端な振れを減らしたが、平均Accuracyは52.5～53.5%でDBなし55%を上回らなかった。したがって安定性は多少改善しても、精度改善特徴としては採用しない。

### 改善

- **生のtype割合を主特徴にしない。** 現段階では類似度、順位、質問内比較を優先する。
- typeごとの層別類似度差も今回実装・検証したが精度を改善しなかったため、現モデルには追加しない。次は質問内相対順位を候補とする。
- DB更新のたびにtype・level登録率を保存し、この感度試験を回帰テストにする。
- 人手ラベルでtype分類精度を測る。登録割合を揃えても、type自体が誤っていれば改善しない。
- 今回の単純な登録率補正は採用しない。実測で安定化しなかったためである。

## 2. 精度はどのように求めているか

正解ラベルは`score.csv`の低7人・中6人・高7人、合計20人。各人6回答をまとめて1人1予測とする。

- Accuracy = 正解人数 / 全人数。提案固定融合は15/20 = **75%**。
- クラス別Precision = TP / (TP + FP)。そのクラスと予測した中で正解した割合。
- クラス別Recall = TP / (TP + FN)。そのクラスの人を拾えた割合。
- F1 = 2 × Precision × Recall / (Precision + Recall)。
- Macro-F1 = 低・中・高のF1の単純平均。クラス数差の影響を受けにくい。
- Balanced Accuracy = 低・中・高のRecallの平均。
- 混合行列 = 行が真値、列が予測値、順序は低・中・高。

固定提案手法はAccuracy 75%、Balanced Accuracy 73.8%、Macro-F1 0.730、混合行列`[[7,0,0],[1,3,2],[1,1,5]]`。中群Recallは3/6=50%であり、75%だけを示すと弱点が隠れる。

音声モデルの特徴・C選択は二重LOPOでテスト参加者から分離されている。一方、固定重み・閾値は同じ20人を使った過去の探索を経ているため、75%は完全な外部検証値ではなく予備的なデータ内結果として扱う。

## 3. DBは何に使っているか

|処理|DBテーブル|用途|
|---|---|---|
|文章難易度|`sentence_difficulty` 90件|回答埋め込みに近い9文を検索し、距離逆数重み付き平均。対象参加者自身の登録文は除外|
|専門語彙難易度|`technical_terms` 458件、`vocab_difficulty` 771,636件|専門語の完全一致または埋め込み最近傍を検索し、一般語を抑制して重み付き平均|
|論文知識検索|`documents`、`hierarchy_nodes` 3,691件|回答に近い論文チャンク、level、type、類似度を取得|
|音声分類|DB不使用|`0618_features.csv`の音声特徴を使用|

重要なのは、DBは正解ラベルを直接返す分類器ではない点である。文章・語彙・階層に関する中間特徴を返し、最後に閾値または分類器で低・中・高へ変換する。現行固定75%では階層type/levelは最終式に使っていない。

## 4. 音声はどう分類しているか

使用候補はMFCC7標準偏差、0.5秒超ポーズ数、MFCC11最小、MFCC6標準偏差、沈黙時間割合、最初の発話開始位置割合、発話時間割合の7特徴。

1. 各回答から7特徴を抽出。
2. 参加者6回答の特徴を平均。
3. 外側LOPOで1人をテスト、残り19人を訓練にする。
4. 訓練19人の内側LOPOだけで、7特徴から1～2特徴の組合せとC=`0.01, 0.1, 1.0`を選ぶ。
5. 欠損を訓練中央値で補完し、RobustScalerで標準化。
6. class-weight balanced多項ロジスティック回帰で低・中・高を予測。

この音声単独結果は12/20=60%だが、混合行列は`[[7,0,0],[3,0,3],[2,0,5]]`で中を一度も予測せず、Macro-F1は0.468。Accuracyだけなら良く見えるが、中群分類器としては不十分である。

## 5. それぞれの指標をどう混ぜるか

### 現行式

```text
言語スコア L = 0.7 × 文章難易度 S + 0.3 × 専門語彙難易度 V
音声ラベル A = 低:1, 中:2, 高:3
最終スコア F = 0.5 × L + 0.5 × A
F ≤ 1.3       → 低
1.3 < F ≤ 2.2 → 中
2.2 < F       → 高
```

この固定式では、文章＋語彙70%から音声追加75%へ1人分改善した。ただし音声の確定ラベルを1/2/3に置き換えるため、確信度を失い、低→中と中→高の距離を同一と仮定する。

### 検証した別方式

- 音声予測確率の期待値を50:50で混ぜる方式: 30%。確率が1/3付近に集中し、ほぼ全員が中になった。
- 確率融合の重み・境界を内側選択: 45%。固定75%を上回らなかった。
- 文章・語彙・音声の早期融合: 45%。20人に対して特徴が多く過学習した。
- 階層特徴追加: 条件によって50→60%の例はあったが、p=0.5で未確定。20260807のより広い二重LOPOでは改善を再現できなかった。

### 現時点の改善案

研究報告の主結果には固定融合を残すが、名称を「予備的固定ルール結果75%」とする。次の独立参加者データを集める前に式と閾値を固定し、そのデータだけで外部検証する。音声確率融合を再導入するなら、温度スケーリング等の確率校正を訓練fold内で行い、Brier scoreやlog lossも確認する。階層DBは、生割合ではなくtype別検索順位・類似度を使う方式を次候補とする。

## 最終判断

- 登録割合は無影響ではない。現在のtype割合特徴には明確なDB構成依存性がある。
- 75%は正しく計算された20人の点推定だが、母集団性能を保証しない。
- DBは文章・語彙・論文知識の検索器であり、音声分類器ではない。
- 音声分類は参加者分離の二重LOPOで行われ、手順上の直接的なテスト漏洩はない。
- 現データでは固定ハードラベル融合が最高だが、探索済みデータ内結果である。次の改善は複雑なモデル追加より、登録率に頑健なDB検索と独立参加者での外部検証を優先する。

## 成果物

- `validate_registration_ratio.py`: 登録割合感度分析
- `registration_ratio_trials.csv`: 120条件の集計結果
- `registration_ratio_predictions.csv`: 参加者別予測
- `registration_ratio_summary.csv`: 登録割合別要約
- `registration_ratio_report.json`: 機械可読レポート
- `registration_ratio_sensitivity.png`: 感度分析図
'''
(HERE/'20260810_質問5項目の検証・改善報告.md').write_text(md,encoding='utf-8')
print(HERE/'20260810_質問5項目の検証・改善報告.md')
