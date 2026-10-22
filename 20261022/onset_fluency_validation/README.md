# 回答開始潜時・発話後特徴の検証

## 報告書

- [A：現状調査・定義・実施可能範囲](A_現状調査.md)
- [B：相関・モデル比較・誤分類の検証結果](B_検証結果.md)
- [C：改善提案・次回実験](C_改善提案.md)

## 実行

ワークスペースのルートから既存仮想環境を明示する。

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
./rakuten-env/bin/python 20261022/onset_fluency_validation/run_all.py
```

必要ライブラリ：numpy、pandas、scipy、scikit-learn、librosa、soundfile、SudachiPyと日本語辞書、matplotlib、日本語フォント（Noto Sans CJK JP）。この環境で実行済み。openSMILE、Praat/parselmouth、Silero VAD、webrtcvadは当該仮想環境に存在せず、使用していない。追加のAPI・DB接続・モデルダウンロードは不要。外部サイトへの研究音声の送信はない。

新しく作ったのは本フォルダ内のみ。既存コード・音声・スコア・本番モデルは編集していない。再実行では本フォルダのCSV・図・B報告書が更新される。抽出は音声ハッシュ付きキャッシュを再利用する。抽出方法を変更するときは同じキャッシュを無条件に流用せず、別の出力フォルダで検証する。

## 主な出力

|ファイル|内容|
|---|---|
|answer_features_168.csv|匿名ID・設問・特徴・被験者ラベル・得点|
|recording_features_196.csv|回答＋基準音声の特徴。録音IDのみ|
|participant_predictions.csv|全条件の被験者予測|
|answer_predictions.csv|回答ごとの診断予測。正解は被験者ラベルの転記|
|metrics.csv|Accuracy、Macro-F1、中Recall、高→低・低→高、混同行列、区間|
|model_comparisons.csv|Aからの改善／悪化人数、対応差の区間・検定|
|extreme_error_cases.csv|高→低・低→高の回答ごとの特徴と変化|
|long_onset_comparisons.csv|学習側で定義した長い待ち時間の回答比較|
|correlations.csv / partial_correlations.csv|相関、置換検定、多重比較補正、調整後相関|
|feature_intercorrelations.csv / vif.csv|特徴の重複の検証|
|onset_annotation_template.csv|時刻の候補と未確認欄。人手確認用|
|pause_segments.csv|内部ポーズの時刻と冒頭3秒／それ以降の区分|
|vad_onset_sensitivity.csv|閾値±3 dBによる待ち時間の変化|
|validation_checks.json|旧予測再現、原音声ハッシュ、被験者分離等の検算|
|fold_audit.json / analysis_settings.json|分割・固定条件|
|figures/|要求された7種類の図。PNGとPDF|

`private/` に原ID対応表・入力パス・抽出キャッシュを保存し、ディレクトリを所有者のみアクセス可能にした。公開・発表時はこのフォルダを含めない。P番号は匿名化した識別子であり、対応表が存在するため厳密には仮名化である。

## 解釈

これは現在のデータを用いた探索的検証であり、最適モデルや原因を確定した研究ではない。最高値だけを採用せず、旧20名・28名LOPO・旧20名→新8名を分けて読む。新8名には高クラスがない。録音先頭の活動待ち時間を、質問終了後の真の回答開始潜時と呼ばない。
