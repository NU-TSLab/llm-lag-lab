# ▶️ app_v6.py
# - 実験アプリの起動用ファイル（2026-11-19）。既存の app*.py・templates*・static*・config*.json は変更しない。
#   app_v4.create_app（流れ・アンケート・テスト・時間の記録・残り時間の表示は v4 と同じ）をそのまま使い、次だけを足す
#   1. 設定：config_v6.json（config_v4.json との違いは greeting と DB = instance_v6/experiment.db）
#   2. 参加者画面：templates_v6/participant.html → static_v6/participant_v6.js
#      チャット画面の一番上に、AI のあいさつ文（greeting.chat1 / greeting.chat2）を出す。
#      画面に出すだけで、モデルへの入力・DB の記録には入れない。どのあいさつ文だったかは、参加者ごとの config_snapshot に残る
# - モデルサーバーは model_server_v8.py（v4 と同じ）
# - 起動: EXP_ADMIN_PASSWORD=... python app_v6.py   （ポートは EXP_PORT、既定 5050）
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("EXP_CONFIG", os.path.join(HERE, "config_v6.json"))

from flask import Response, send_from_directory  # noqa: E402
from jinja2 import ChoiceLoader, FileSystemLoader  # noqa: E402

import app_v4  # noqa: E402

APP_VERSION = "app-v6-2026-11-19a"
TEMPLATES_V6 = os.path.join(HERE, "templates_v6")
STATIC_V6 = os.path.join(HERE, "static_v6")


def load_greeting() -> dict:
    with open(os.environ["EXP_CONFIG"], encoding="utf-8") as f:
        g = json.load(f).get("greeting") or {}
    return {k: g.get(k) for k in ("chat1", "chat2")}


def create_app():
    application = app_v4.create_app()
    application.jinja_loader = ChoiceLoader([FileSystemLoader(TEMPLATES_V6), application.jinja_loader])
    application.config["EXP_APP_VERSION"] = APP_VERSION
    greeting = load_greeting()

    @application.get("/static_v6/<path:filename>")
    def static_v6(filename):
        return send_from_directory(STATIC_V6, filename)

    @application.get("/greeting_v6.js")
    def greeting_js():
        body = "window.EXP_GREETING = " + json.dumps(greeting, ensure_ascii=False) + ";"
        return Response(body, mimetype="application/javascript", headers={"Cache-Control": "no-store"})

    @application.get("/greeting_v6.json")
    def greeting_json():
        return Response(json.dumps(greeting, ensure_ascii=False), mimetype="application/json")

    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    with open(os.environ["EXP_CONFIG"], encoding="utf-8") as f:
        print(app_v4.check_model_server(json.load(f)["model_server_url"]))
    print(f"▶️ {APP_VERSION}：設定 {os.environ['EXP_CONFIG']}：あいさつ文 {load_greeting()}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
