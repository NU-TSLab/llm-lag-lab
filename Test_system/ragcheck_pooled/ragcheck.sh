#!/usr/bin/env bash
# ▶️ ragcheck_pooled/ragcheck.sh（2026-11-19 新規）
# 前回（instance_v3）＋今回（instance_v6）の全応答を RAGChecker で評価する（run_ragcheck_pooled.py）
#   ./ragcheck.sh start    … 裏で評価を始める（端末を閉じても続く）。止めたところから続きを評価する
#   ./ragcheck.sh stop     … 評価を止める（評価済みの分は out/results.jsonl に残る）
#   ./ragcheck.sh status   … 進み具合と、最後に評価した数件を表示する
#   ./ragcheck.sh summary  … 結果のまとめ（out/summary.md・out/results.csv）を作る（評価の途中でも使える）
# 参加者が動いている間（直近 15 分に画面の切り替え・質問など）は自動で待つ。待つ時間は RAGCHECK_IDLE_MIN（分）で変えられる
set -euo pipefail
cd "$(dirname "$0")"
PY=../../rakuten-env/bin/python
PIDFILE=out/run.pid
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p out

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null && grep -q run_ragcheck_pooled "/proc/$(cat "$PIDFILE")/cmdline" 2>/dev/null; }

case "${1:-}" in
  start)
    if running; then echo "すでに動いています（pid $(cat "$PIDFILE")）"; exit 0; fi
    nohup setsid "$PY" run_ragcheck_pooled.py >> out/run.log 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "評価を始めました（pid $!）。進み具合: ./ragcheck.sh status"
    ;;
  stop)
    if running; then kill -TERM "$(cat "$PIDFILE")"; rm -f "$PIDFILE"; echo "止めました（評価済みの分は残っています）"
    else echo "動いていません"; fi
    ;;
  status)
    running && echo "状態: 動いています（pid $(cat "$PIDFILE")）" || echo "状態: 止まっています"
    n_ok=$(grep -c '"status": "ok"' out/results.jsonl 2>/dev/null || true)
    n_nr=$(grep -c '"status": "no_reference"' out/results.jsonl 2>/dev/null || true)
    n_er=$(grep -c '"status": "error"' out/results.jsonl 2>/dev/null || true)
    echo "評価済み: 指標あり ${n_ok:-0} 件、正解なし ${n_nr:-0} 件、エラー ${n_er:-0} 件（全 549 件。エラーは次の start でやり直す）"
    [ -f out/status.json ] && echo "status.json: $(cat out/status.json)"
    echo "--- 最近のログ"; grep -E "^\[[0-9]+/|待つ|再開|対象|終了|Traceback" out/run.log 2>/dev/null | tail -5 || true
    ;;
  summary)
    "$PY" summarize.py
    ;;
  *)
    sed -n 2,8p "$0"; exit 1
    ;;
esac
