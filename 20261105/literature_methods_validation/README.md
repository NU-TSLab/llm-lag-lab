# 文献から選んだ4段階の実験

まず`実施結果_総括.md`を参照。各段階の方法・結果・考察は`01_`～`04_`のMarkdown、数値と全予測は`step1`～`step4`のCSV、図は`figures`のPNG/PDF。

## 環境

- 基本集計・LR・GiNZA・リズム：既存`/home/ts-lab/LLM/LLM_Main/rakuten-env/bin/python`。
- Qwen時刻合わせ・TabICLv2：このフォルダの`.venv/bin/python`。
- `.venv`は既存環境のパッケージを`research_base_environment.pth`で参照し、追加パッケージを専用側に入れた。元の仮想環境は更新していない。
- 専用側ではtransformers 4.57.6、accelerate 1.12.0を使う。他用途のrefchecker等の依存仕様とは異なるため、この専用環境を他の研究アプリの起動に流用しない。
- torch 2.7.0、numpy 2.2.4、pandas 2.2.3、scipy 1.15.2、scikit-learn 1.6.1は元と同じ版に固定。GPUは使わずCPUで実行した。
- 重みは`.models/`。QwenとTabICLのrevision/ハッシュを保存。公開重みの取得通信のみで、研究音声・転記を外部推論へ送っていない。有料LLM API呼び出しは0回。

環境の再作成が必要な場合は、専用venv作成後、`.venv/lib/python3.12/site-packages/research_base_environment.pth`に基本環境のsite-packagesのパスが設定されていることを確認し、専用Pythonで`pip install -r requirements-extra.txt`を実行する。パスはこの計算機用で、他の計算機へ移す場合は変更が必要。

## 一括再実行

リポジトリルートで：

```bash
./rakuten-env/bin/python 20261105/literature_methods_validation/run_all.py
```

この実験フォルダ内の集計を更新する。元の原音・転記・ラベル・既存モデルは変更しない。時刻合わせはハッシュ一致を確認してチェックポイントから再開する。元データが変わっていた場合は停止する。

## 個別再実行

```bash
./rakuten-env/bin/python 20261105/literature_methods_validation/step1_probability_feasibility.py
./rakuten-env/bin/python 20261105/literature_methods_validation/step2_baseline_covariates.py --nested
./rakuten-env/bin/python 20261105/literature_methods_validation/step2_covariate_sensitivity.py
20261105/literature_methods_validation/.venv/bin/python 20261105/literature_methods_validation/step3_align.py --batch-size 2 --threads 4
./rakuten-env/bin/python 20261105/literature_methods_validation/step3_rhythm.py
./rakuten-env/bin/python 20261105/literature_methods_validation/step3_pause_positions.py
./rakuten-env/bin/python 20261105/literature_methods_validation/step3_evaluate.py --nested
./rakuten-env/bin/python 20261105/literature_methods_validation/diagnostics.py
20261105/literature_methods_validation/.venv/bin/python 20261105/literature_methods_validation/step4_tabicl.py
./rakuten-env/bin/python 20261105/literature_methods_validation/step4_fusion_followup.py
./rakuten-env/bin/python 20261105/literature_methods_validation/reports.py
./rakuten-env/bin/python 20261105/literature_methods_validation/figures.py
./rakuten-env/bin/python 20261105/literature_methods_validation/finalize.py
```

## 評価条件

- 主ラベル：従来の被験者ペーパーテスト由来の低・中・高。
- 主分割：旧20名LOPO、全28名LOPO、旧20名→追加8名。同じ人の他回答を学習側へ残していない。
- 前処理・質問統計・条件選択：それぞれの学習側だけで計算。
- 段階2/3：回答を個別分類後、6回答の確率を確信度加重平均。
- 段階4：6回答の特徴を先に平均して1人1行。LRとTabICLの両方で同じ表を使う。
- `audio`の意味：S/Vの2テキスト特徴を含まない。位置特徴にはASR転記の構文・読みを用いるため、全条件が純音響だけという意味ではない。
- Macro-F1：常に低・中・高の3クラス固定。新8名には高がないため、高Recallは未定義。
- 結果は既に探索済みのデータでの追加探索。新しい独立検証や、真の事前知識の測定ではない。

## 測定の限界

Qwenの語時刻は80ms格子。文字列の一致は正しい音声時刻の証明ではない。位置の自動QCは異常候補を弾くルールであり、人手の正解区間を作ったものではない。未測定を0とせずNaNにし、学習側で補完。ポーズ後話速も、辞書モーラと単語時刻・VADに依存する近似値である。

発声待ち時間は質問終了からではなく、質問提示後の準備5秒を切ったファイル先頭を基準とする既存測定。息・非言語発声・物音の影響が残り得る。今回、それを完全に修正したとは言わない。

## 保存範囲・公開時の注意

`step3/private_alignment/`には転記本文と語時刻を保存し、ディレクトリ700、各ファイル600にした。一般向けの表・図は匿名IDを使う。モデル重みや`.venv`を報告資料へ添付する必要はない。

外部コードの利用条件は`THIRD_PARTY_NOTICES.md`を参照。Bark抽出の原コードとGPLライセンスを保持した。本実験は既存の本番モデルへ自動反映していない。
