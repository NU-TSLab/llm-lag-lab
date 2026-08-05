# Perovskite_tree_db 最小実用版

40件のPerovskite論文をL0（基礎・概要）、L1（方法・関係）、L2（専門・詳細）へ
分類し、親子関係と出典を持つベクトル検索可能なノードとして保存する。
既存ファイルと既存DBは更新しない。

## 設計

- 新規DB: `Perovskite_tree_db`
- 既存の`metadata`と`documents`を複製し、後方互換性を維持
- 新規`hierarchy_nodes`に`node_id`、`metadata_id`、`parent_id`、`level`、
  `type`、`content`、`embedding`、`source_text`、`source_location`、`metadata`を保存
- 既存3,691チャンクと2048次元PLaMo埋め込みをそのまま再利用
- L1は同一論文の先頭L0、L2は直前のL1（なければL0）を親にする
- 分類は見出し中心の抽出的ルールであり、原文にない内容を生成しない

## 構築

```bash
cd /home/ts-lab/LLM/LLM_Main
export PEROVSKITE_PG_USER=postgres
export PEROVSKITE_PG_PASSWORD='接続パスワード'
python3 20260805/build_database.py
```

スクリプトは`Perovskite_hier_DB`をテンプレートとして新規DBを作成する。対象DBが
すでに存在する場合は削除せず、マイグレーションとノード再構築だけを実行する。

## 検索

依存関係を導入後、次を実行する。Kは`config.json`または`--top-k`で変更できる。

```bash
python3 -m pip install -r 20260805/requirements.txt
python3 20260805/search_tree.py 'ペロブスカイト太陽電池の劣化要因は何ですか' --top-k 10
```

出力にはL0～L2の件数・割合、平均階層、エントロピー、type別件数・割合、
最大・平均・標準偏差・1位K位差が含まれる。

## 理解度統合

検索結果をファイルへ保存した例:

```bash
python3 20260805/search_tree.py '質問文' > /tmp/tree_search.json
python3 20260805/estimate_comprehension.py \
  --sentence-score 1.8 --vocabulary-score 2.0 \
  --search-result /tmp/tree_search.json --method integrated
```

`--method`は`existing`、`hierarchy_only`、`integrated`、`future_audio`から選択する。
重みとしきい値は`config.json`で変更できる。

## テストと比較

```bash
PYTHONPATH=20260805 python3 -m unittest discover -s 20260805/tests -v
PYTHONPATH=20260805 python3 20260805/evaluate_methods.py
PYTHONPATH=20260805 python3 20260805/optimize_integrated.py
```

比較結果は`evaluation_report.json`と`evaluation_predictions.csv`へ保存される。
評価は20参加者単位で行い、accuracy、低・中・高それぞれのprecision、recall、F1と
混同行列を出力する。

`optimize_integrated.py`は文章・専門語彙・階層の重みを0.1刻み（各特徴0.1以上）、
低・中のしきい値を0.1刻みで探索する。外側LOPOの各回でテスト参加者を除外し、
残り19名だけからパラメータを選ぶ。ルール分類器は追加学習を行わないため、これは
固定候補群に対する内側LOPO集約と同値である。漏洩のない性能は
`nested_lopo_optimization_report.json`、参加者別結果は
`nested_lopo_optimized_predictions.csv`に保存する。

`optimized_config.json`は全20名から選んだ将来運用用候補であり、そこに含まれる
学習内精度をテスト性能として報告してはならない。

## 現時点の制約

- 3時間枠の最小実用版のため、分類はLLMではなく見出しルールを使用する。
- 全656ページの分類結果を人手では確認していない。
- 簡易比較は既存実験で作成済みの120回答の検索特徴を再利用する。
- 学習型分類器の新規ハイパーパラメータ探索は含まない。
- 最適化後も20参加者と少数であるため、独立した追加参加者による外部検証が必要。
