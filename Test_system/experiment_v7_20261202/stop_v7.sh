#!/usr/bin/env bash
# ▶️ stop_v7.sh（2026-12-04）：start_v7.sh で起動した実験アプリ（app_v7）・モデルサーバー（model_server_v15）を止める
# - Test_system/logs/v7.pids に書いた番号のプロセスだけを止める（cloudflared のトンネルは止めない。止めると URL が変わり、QR コードを作り直すことになる）
cd "$(dirname "$0")/.." || exit 1
[ -s logs/v7.pids ] || { echo "logs/v7.pids がありません（起動していないか、手で止めてください）"; exit 0; }
while read -r pid; do
  [ -n "$pid" ] && kill "$pid" 2>/dev/null && echo "停止: $pid $(cat /proc/$pid/cmdline 2>/dev/null | tr '\0' ' ' | cut -c1-80)"
done < logs/v7.pids
rm -f logs/v7.pids
