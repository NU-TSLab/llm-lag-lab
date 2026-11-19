# ▶️ app_v6_1.py
# - 実験アプリの起動用ファイル（2026-11-19）。app_v6.py（画面：タイマーの修正・質問の意図を伝える文）をそのまま使い、
#   組み合わせるモデルサーバーを model_server_v7_1.py（本実験と同じ v7 ＋ 言い直しの頼みへの対応だけ）にした版
#   1. 設定：config_v6_1.json（config_v6.json との違いは DB = instance_v6_1/experiment.db だけ）
#   2. 起動時に、モデルサーバーが model_server_v7_1.py かを確かめ、違えば警告を出す
# - 起動: EXP_ADMIN_PASSWORD=... python app_v6_1.py   （ポートは EXP_PORT、既定 5050）
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("EXP_CONFIG", os.path.join(HERE, "config_v6_1.json"))

import app_v6  # noqa: E402

APP_VERSION = "app-v6.1-2026-11-19a"


def check_model_server(url: str) -> str:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/info", timeout=5) as r:
            info = json.load(r)
    except Exception as e:  # noqa: BLE001
        return f"⚠️ モデルサーバー {url} に接続できません（{type(e).__name__}）"
    if "v7_1" not in info or "v8" in info:
        return f"⚠️ モデルサーバー {url} は model_server_v7_1.py ではありません（{info.get('server')}）"
    return f"✅ モデルサーバー：{info['v7_1'].get('version')}"


def create_app():
    application = app_v6.create_app()
    application.config["EXP_APP_VERSION"] = APP_VERSION
    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    with open(os.environ["EXP_CONFIG"], encoding="utf-8") as f:
        print(check_model_server(json.load(f)["model_server_url"]))
    print(f"▶️ {APP_VERSION}：設定 {os.environ['EXP_CONFIG']}：あいさつ文 {app_v6.load_greeting()}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
