#!/usr/bin/env bash
# ▶️ start_public.sh（2026-11-17）：実験システムを研究室の外からも使えるようにする起動スクリプト
# - モデルサーバー（model_server_v7.py、ポート 3101）→ 実験アプリ（app_v3.py、ポート 5050。2026-11-17 に app_v2.py から変更：テスト問題 traffic-v4・時間の記録）→ Cloudflare のトンネル（trycloudflare）の順に起動する
# - トンネルがすでに動いていれば使い回す（URL は変わらない）
# - トンネルの URL（https://〜.trycloudflare.com）は起動のたびに変わる。public_url.txt に書き、QR コード（qr.png・qr.svg）を作り直す
#   → URL が変わったら、ポスター（participant_request）も作り直すこと
# - 管理者パスワードは admin_password.txt（このフォルダ、本人だけ読める）
# - 止める：./stop_public.sh
# - 既存のファイル・設定は変更しない。ログはこのフォルダの logs/ に書く
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
TS=$(dirname "$HERE")
PY="$TS/../rakuten-env/bin/python"
mkdir -p logs

if [ ! -s admin_password.txt ]; then
  (umask 077; "$PY" -c "import secrets; print(secrets.token_urlsafe(12))" > admin_password.txt)
fi

up() { curl -sf "$1" >/dev/null 2>&1; }

if ! up http://127.0.0.1:3101/health; then
  (cd "$TS" && PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 EXP_MODEL_PORT=3101 \
     setsid -f nohup "$PY" model_server_v7.py >> "$HERE/logs/model_server_v7.log" 2>&1 < /dev/null)
  sleep 1; pgrep -n -f "python model_server_v7.py" > logs/model.pid
  echo "モデルサーバーを起動中..."
  for _ in $(seq 1 300); do up http://127.0.0.1:3101/health && break; sleep 1; done
  up http://127.0.0.1:3101/health || { echo "モデルサーバーが起動しませんでした（logs/model_server_v7.log）" >&2; exit 1; }
fi

if ! up http://127.0.0.1:5050/; then
  (cd "$TS" && PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EXP_HOST=127.0.0.1 EXP_PORT=5050 EXP_ADMIN_PASSWORD="$(cat "$HERE/admin_password.txt")" \
     setsid -f nohup "$PY" app_v3.py >> "$HERE/logs/app_v3.log" 2>&1 < /dev/null)
  sleep 1; pgrep -n -f "python app_v3.py" > logs/app.pid
  for _ in $(seq 1 60); do up http://127.0.0.1:5050/ && break; sleep 1; done
  up http://127.0.0.1:5050/ || { echo "実験アプリが起動しませんでした（logs/app_v3.log）" >&2; exit 1; }
fi

if [ -s logs/tunnel.pid ] && kill -0 "$(cat logs/tunnel.pid)" 2>/dev/null && [ -s public_url.txt ]; then
  echo "トンネルは動いています（URL は変わりません）: $(cat public_url.txt)"; exit 0
fi
: > logs/cloudflared.log
setsid -f nohup ./cloudflared tunnel --no-autoupdate --url http://127.0.0.1:5050 >> logs/cloudflared.log 2>&1 < /dev/null
sleep 1; pgrep -n -f "cloudflared tunnel --no-autoupdate" > logs/tunnel.pid
URL=""
for _ in $(seq 1 60); do
  URL=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" logs/cloudflared.log | head -1 || true)
  [ -n "$URL" ] && break; sleep 1
done
[ -n "$URL" ] || { echo "トンネルの URL が取れませんでした（logs/cloudflared.log）" >&2; exit 1; }
echo "$URL/" > public_url.txt
PYTHONPATH="$HERE/vendor" "$PY" -c "
import segno, sys
q = segno.make(sys.argv[1], error='m')
q.save('qr.png', scale=12, border=2)
q.save('qr.svg', scale=1, border=2)
" "$URL/"
echo "公開 URL: $URL/"
echo "管理者画面: $URL/admin（パスワードは admin_password.txt）"
