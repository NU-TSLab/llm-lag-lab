# ragcheck_pooled：前回＋今回の応答の RAGChecker 評価（2026-11-19 新規）

前回（instance_v3、383 件）と今回（instance_v6、166 件）の、参加者のすべての応答（合わせて 549 件）を RAGChecker で評価する。

## 使い方（Test_system/ragcheck_pooled で実行）

| コマンド | 内容 |
|---|---|
| `./ragcheck.sh start` | 裏で評価を始める。端末を閉じても続く。止めたところから続きを評価する |
| `./ragcheck.sh status` | 進み具合（何件終わったか・最近のログ） |
| `./ragcheck.sh stop` | 止める。評価済みの分は残る |
| `./ragcheck.sh summary` | まとめ（`out/summary.md`・`out/results.csv`）を作る。途中でも使える |

## 時間

- 1 件 3〜4 分（論文に答えがない質問は数秒）。全件でおよそ 24〜30 時間。
- 参加者が動いている間（本番の DB で、直近 15 分に画面の切り替え・質問・参加者の作成・応答待ちがある間）は自動で待ち、
  動きがなくなると続きから再開する。そのぶん長くなる。待つ時間は `RAGCHECK_IDLE_MIN=30 ./ragcheck.sh start` のように変えられる。
- 判定は LLM を呼ぶ前に毎回行う。参加者が動き出した時点ですでに送った呼び出し（多くは数十秒）は最後まで動くので、
  完全に重ならないようにしたいときは、実験の前に `./ragcheck.sh stop` で止める。

## 中身

- 評価の方法は管理画面の「RAGChecker で評価」ボタンと同じ（`model_server.ragcheck` → `rag_eval.py`：参照回答の作り方・指標・LLM も同じ）。
  LLM の接続先は model_server.py が `../.env` から読む（研究室の LLM サーバー）。
- 違い：既存の DB（`rag_checks` テーブル）には書かない。DB は読み取り専用で開き、結果は `out/results.jsonl` に 1 件ずつ追記する。
- 本番のモデルサーバー（3101）とは別のプロセスで動く（ポートは使わない）。
- 評価の順番は、版 × 条件 × 段階を順番に回す（途中で止めても偏らない）。

## ファイル

| ファイル | 内容 |
|---|---|
| `run_ragcheck_pooled.py` | 評価の本体 |
| `ragcheck.sh` | 起動・停止・進み具合・まとめ |
| `summarize.py` | まとめ（参加者ごとに平均し、版で層別した van Elteren 検定で推定あり・なしを比べる） |
| `out/results.jsonl` | 結果（応答ごと：指標・参照回答・主張と判定の内訳） |
| `out/run.log` / `out/status.json` | ログ・進み具合 |
