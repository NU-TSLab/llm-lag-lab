# ▶️ app_v4.py
# - 実験アプリの起動用ファイル（2026-11-18）。既存の app*.py・templates*・static*・config*.json は変更しない。app_v3.create_app をそのまま使い、次だけを足す
#   1. 設定：config_v4.json（config_v3.json との違いは DB = instance_v4/experiment.db だけ）
#   2. 参加者画面：templates_v4/participant.html → static_v4/participant_v4.js
#      残り時間・経過時間の表示を、スリープ・別のアプリ・別のタブから戻ってもサーバーの時刻とずれないようにした（制限時間・待ち時間は同じ）
#   3. 起動時に、モデルサーバーが model_server_v8.py（対話履歴の流れを使う版）かを確かめ、違えば警告を出す
# - 起動: EXP_ADMIN_PASSWORD=... python app_v4.py   （ポートは EXP_PORT、既定 5050。app_v3.py と同時に同じポートでは起動しない）

import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("EXP_CONFIG", os.path.join(HERE, "config_v4.json"))

from flask import send_from_directory  # noqa: E402
from jinja2 import ChoiceLoader, FileSystemLoader  # noqa: E402

import app_v3  # noqa: E402

APP_VERSION = "app-v4-2026-11-18a"
TEMPLATES_V4 = os.path.join(HERE, "templates_v4")
STATIC_V4 = os.path.join(HERE, "static_v4")


def check_model_server(url: str) -> str:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/info", timeout=5) as r:
            info = json.load(r)
    except Exception as e:  # noqa: BLE001
        return f"⚠️ モデルサーバー {url} に接続できません（{type(e).__name__}）"
    if "v8" not in info:
        return f"⚠️ モデルサーバー {url} は model_server_v8.py ではありません（{info.get('server')}）。対話履歴の流れは使われません"
    return f"✅ モデルサーバー：{info['v8'].get('version')}"


def create_app():
    application = app_v3.create_app()
    application.jinja_loader = ChoiceLoader([FileSystemLoader(TEMPLATES_V4), application.jinja_loader])
    application.config["EXP_APP_VERSION"] = APP_VERSION

    @application.get("/static_v4/<path:filename>")
    def static_v4(filename):
        return send_from_directory(STATIC_V4, filename)

    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    with open(os.environ["EXP_CONFIG"], encoding="utf-8") as f:
        print(check_model_server(json.load(f)["model_server_url"]))
    print(f"▶️ {APP_VERSION}：設定 {os.environ['EXP_CONFIG']}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
