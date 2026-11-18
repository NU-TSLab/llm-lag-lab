# ▶️ app_v5_1.py
# - 実験アプリの起動用ファイル（2026-11-18）。app_v5.py（予備実験5で使った版）はそのまま残し、次だけを替える
#   1. 設定：config_v5_1.json（テスト・課題・アンケート = items_v5_1/、DB = instance_v5_1）
#   2. フロー：flow_v5_1.py（テストの答えを聞く質問の判定を直した版）
#   モデルサーバーは model_server_v9_1.py（研究の要点の表・用語の質問の判定の直し）
# - 起動: EXP_ADMIN_PASSWORD=... python app_v5_1.py
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("EXP_CONFIG", os.path.join(HERE, "config_v5_1.json"))

import app_v4  # noqa: E402
import app_v5  # noqa: E402
import flow_v5_1  # noqa: E402

APP_VERSION = "app-v5.1-2026-11-18a"
app_v5.flow_v5 = flow_v5_1  # app_v5.create_app が flow_v5.install を名前で呼ぶ


def create_app():
    application = app_v5.create_app()
    application.config["EXP_APP_VERSION"] = APP_VERSION
    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    with open(os.environ["EXP_CONFIG"], encoding="utf-8") as f:
        print(app_v4.check_model_server(json.load(f)["model_server_url"]))
    print(f"▶️ {APP_VERSION}：設定 {os.environ['EXP_CONFIG']}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
