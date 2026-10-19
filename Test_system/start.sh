#!/usr/bin/env bash
# 実験システムの起動（モデルサーバー → 実験アプリ）
# 使い方: EXP_ADMIN_PASSWORD='管理者パスワード' ./start.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=../rakuten-env/bin/python

if [ -z "${EXP_ADMIN_PASSWORD:-}" ]; then
  echo "EXP_ADMIN_PASSWORD を設定してください（管理者画面のパスワード）" >&2
  exit 1
fi
mkdir -p logs

PYTHONUNBUFFERED=1 "$PY" model_server.py >> logs/model_server.log 2>&1 &
MODEL_PID=$!
trap 'kill $MODEL_PID 2>/dev/null' EXIT

echo "モデルサーバーを起動中（埋め込みモデルの読み込みに数十秒かかります）..."
for _ in $(seq 1 300); do
  curl -sf http://127.0.0.1:3101/health >/dev/null && break
  kill -0 $MODEL_PID 2>/dev/null || { echo "モデルサーバーが終了しました。logs/model_server.log を確認してください" >&2; exit 1; }
  sleep 1
done
curl -sf http://127.0.0.1:3101/health >/dev/null || { echo "モデルサーバーが起動しませんでした" >&2; exit 1; }

echo "実験アプリ: http://$(hostname -I | awk '{print $1}'):${EXP_PORT:-5050}/   管理者: /admin"
PYTHONUNBUFFERED=1 "$PY" app.py 2>&1 | tee -a logs/app.log
