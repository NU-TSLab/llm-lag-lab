#!/bin/bash
# 信号制御テストの実験サイトを起動する（traffic_test/app）。Test_system とは別に動く
#   使い方：TT_ADMIN_PASSWORD='管理者のパスワード' ./start.sh
#   ポートは TT_PORT（既定 5080）。研究室の外から開くときは TT_HOST=0.0.0.0 にするか、トンネルを 127.0.0.1:5080 に向ける
#   ログは logs/server.log
cd "$(dirname "$0")"
if [ -z "$TT_ADMIN_PASSWORD" ]; then echo "TT_ADMIN_PASSWORD を指定してください（管理者画面のパスワード）"; exit 1; fi
mkdir -p logs
export TT_PORT="${TT_PORT:-5080}"  # 5060・5061 はブラウザが開かないポートなので使わない
echo "起動します：http://127.0.0.1:${TT_PORT}/ （管理者画面は /admin）"
exec ../../rakuten-env/bin/python server.py 2>&1 | tee -a logs/server.log
