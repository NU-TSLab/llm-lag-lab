# ragcheck_traffic9：参照回答を交通の 9 本から作り直した RAGChecker 評価（2026-11-23 新規）

ragcheck_pooled（前回＋今回の 549 件）の評価では、参照回答（擬似正解）の根拠の論文を DB の全論文 32 本から選んでいた。
システムが検索するのは交通の 9 本だけなので、NIRS・ロボットの安全・鉄道などの論文が正解になり、検索の指標が低く出ていた。
ここでは、参照回答の作り方だけを直して評価し直す。指標・LLM・参照回答の書き方（rag_eval.py）は同じ。

| | ragcheck_pooled（前回） | ragcheck_traffic9（今回） |
|---|---|---|
| 参照回答の論文を選ぶ範囲 | 全論文 32 本 | 交通の 9 本（model_config の search_pdf_names） |
| 論文を選ぶ検索に使う文 | 質問文・書き換えた質問 | 質問文・書き換えた質問・同じ質問時間の直前のユーザーの質問 |

選んだ 3 本が前回とまったく同じなら、参照回答も同じになるので、前回の結果をそのまま使う（LLM を呼ばない。`reused_from_pooled`）。

## 使い方（このフォルダで）

| コマンド | 内容 |
|---|---|
| `./ragcheck9.sh start` / `stop` / `status` | 始める・止める・進み具合（ragcheck_pooled と同じ。参加者が動いている間は自動で待つ） |
| `./ragcheck9.sh summary` | まとめ（`out/summary_v2.md`・`out/results_v2.csv`）。当たったチャンクだけの Context Precision も出す |

前回の結果のまとめ（同じ形式）は `ragcheck_pooled` で `../../rakuten-env/bin/python summarize_v2.py` を実行する。
