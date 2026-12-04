#!/usr/bin/env bash
# 次の実験（2026-12-02）の起動：モデルサーバー model_server_v15.py（3101）→ 実験アプリ app_v7.py（5050）
# - 2026-12-04：推定を v12 から v15（混合・低の境 1.2）に切り替えた
#     高 = 文章難易度 > 2.4 または 専門語彙 ≥ 2、低 = 0.6×文章 ＋ 0.4×専門語彙 ≤ 1.2、それ以外は中（④ 一度出てきた語を伏せる も入る）
#   v12 に戻すときは、下の MODEL_SERVER を model_server_v12.py にする
# Test_system/start.sh と同じ手順で、起動するファイルだけが違う。
# 今の本番（model_server_v8.py・app_v6.py）を止めてから使う（同じポートを使うため）
# 使い方: EXP_ADMIN_PASSWORD='管理者パスワード' ./start_v7.sh   （どこから実行してもよい）
#   研究室の外から使う（QR コード）ときは、Test_system/public_access の cloudflared のトンネル（127.0.0.1:5050 を公開）を動かしたままにする
#   画面を閉じても動かし続けるとき（2026-12-04 はこれで起動）：Test_system で
#     EXP_ADMIN_PASSWORD="$(cat public_access/admin_password.txt)" EXP_HOST=127.0.0.1 HF_HUB_OFFLINE=1 setsid -f nohup experiment_v7_20261202/start_v7.sh >> logs/start_v7.out 2>&1 < /dev/null
#   止める：experiment_v7_20261202/stop_v7.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"   # …/Test_system/experiment_v7_20261202
cd "$HERE/.."                           # Test_system（設定のパス・logs/ は Test_system 基準）
PY=../rakuten-env/bin/python

if [ -z "${EXP_ADMIN_PASSWORD:-}" ]; then
  echo "EXP_ADMIN_PASSWORD を設定してください（管理者画面のパスワード）" >&2
  exit 1
fi
mkdir -p logs

MODEL_SERVER=model_server_v15.py
MODEL_LOG="logs/${MODEL_SERVER%.py}.log"
EXP_WEIGHTED_MODE=mixed EXP_WEIGHTED_LOW_MAX=1.2 PYTHONUNBUFFERED=1 "$PY" "$HERE/2_model_server/$MODEL_SERVER" >> "$MODEL_LOG" 2>&1 &
MODEL_PID=$!
trap 'kill $MODEL_PID 2>/dev/null; rm -f logs/v7.pids' EXIT
printf "%s\n%s\n" "$MODEL_PID" "$$" > logs/v7.pids   # stop_v7.sh が止める番号

echo "モデルサーバーを起動中（埋め込みモデルの読み込みに数十秒かかります）..."
for _ in $(seq 1 300); do
  curl -sf http://127.0.0.1:3101/health >/dev/null && break
  kill -0 $MODEL_PID 2>/dev/null || { echo "モデルサーバーが終了しました。Test_system/$MODEL_LOG を確認してください" >&2; exit 1; }
  sleep 1
done
curl -sf http://127.0.0.1:3101/health >/dev/null || { echo "モデルサーバーが起動しませんでした" >&2; exit 1; }

echo "実験アプリ: http://$(hostname -I | awk '{print $1}'):${EXP_PORT:-5050}/   管理者: /admin"
PYTHONUNBUFFERED=1 "$PY" "$HERE/1_app/app_v7.py" > >(tee -a logs/app_v7.log) 2>&1 &
APP_PID=$!
printf "%s\n%s\n%s\n" "$APP_PID" "$MODEL_PID" "$$" > logs/v7.pids
wait "$APP_PID"
