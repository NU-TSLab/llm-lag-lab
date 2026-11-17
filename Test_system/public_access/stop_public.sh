#!/usr/bin/env bash
# ▶️ stop_public.sh：start_public.sh で起動したトンネル・実験アプリ・モデルサーバーを止める（このスクリプトが起動したものだけ）
cd "$(dirname "$0")"
for f in tunnel app model; do
  [ -f "logs/$f.pid" ] && kill "$(cat "logs/$f.pid")" 2>/dev/null && echo "停止: $f"
  rm -f "logs/$f.pid"
done
