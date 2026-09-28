# 固定5特徴モデルの使用方法

## ファイル

- `final_five_feature_model.joblib`: 前処理器と最終分類器を一括保存したモデル
- `model_metadata.json`: 固定条件、検証指標、モデルSHA-256
- `lopo_verification_predictions.csv`: 80%再現確認の参加者別結果
- `new_cohort_manifest_template.csv`: 新規データ入力用テンプレート
- `predict_new_cohort.py`: 特徴抽出、補正、6回答集約、評価

## 新規データの準備

テンプレートを複製し、1回答を1行として記入する。各参加者は原則6行とする。音声パスはCSVからの相対パスまたは絶対パスでよい。

テキストスコアを既存処理で別途算出できる場合は、`sentence_score`と`vocabulary_score`へ記入する。この方法が最も再現性を確認しやすい。

文字起こしだけから既存RAG DBで算出する場合は、`transcript_file`を記入して`--score-text-from-db`を付ける。PostgreSQLの`ragdb`、PLaMo埋め込みモデル、専門語彙テーブルが必要である。資料テーマを変更した場合は、テスト結果を見る前にDBの語彙・難易度被覆を確認する。

## 実行例

```bash
./rakuten-env/bin/python \
  20260928/final_comprehension_model/predict_new_cohort.py \
  /path/to/new_cohort_manifest.csv \
  --output-dir /path/to/output
```

RAG DBからテキストスコアを算出する場合:

```bash
./rakuten-env/bin/python \
  20260928/final_comprehension_model/predict_new_cohort.py \
  /path/to/new_cohort_manifest.csv \
  --score-text-from-db \
  --output-dir /path/to/output
```

## 出力

- `response_predictions.csv`: 回答ごとの5特徴、低・中・高確率、推定ラベル
- `participant_predictions.csv`: 6回答統合後の被験者推定
- `run_summary.json`: 件数、モデル再学習の有無、正解ラベルがあれば評価指標

## 評価時の禁止事項

- 新規データの正解ラベルを見てC、特徴、補正、集約方法を変更しない。
- 精度が低い参加者を事後的に除外しない。
- 120回答を独立した120名として主精度を計算しない。
- 同一被験者の再収集は「未知被験者評価」と呼ばない。異なる資料・質問・収録時点への検証として報告する。

新質問の補正値は、新コホートの評価対象者本人を除く参加者の音声からラベルを使わずに算出する。したがって、各質問に複数参加者が必要である。
