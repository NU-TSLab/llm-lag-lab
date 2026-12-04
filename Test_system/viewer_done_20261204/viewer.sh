#!/bin/bash
# 使い方: ./viewer.sh start | stop | status
V="$(cd "$(dirname "$0")" && pwd)"; PY=/home/ts-lab/LLM/LLM_Main/rakuten-env/bin/python; PID="$V/logs/viewer.pid"; PORT="${VIEWER_PORT:-5054}"
mkdir -p "$V/logs"
case "$1" in
  start)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "起動済み（pid $(cat "$PID")）"; exit 0; fi
    cd "$V"; PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 VIEWER_PORT="$PORT" nohup "$PY" run_viewer.py >> "$V/logs/viewer.log" 2>&1 &
    echo $! > "$PID"; sleep 3; "$0" status ;;
  stop)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then kill "$(cat "$PID")"; echo "停止しました（pid $(cat "$PID")）"; rm -f "$PID"; else echo "起動していません"; fi ;;
  status)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "起動中（pid $(cat "$PID")）: http://<SERVER_IP>:$PORT/admin"; else echo "起動していません"; fi ;;
  *) echo "使い方: $0 start | stop | status" ;;
esac
