# ▶️ app_v2.py
# - 実験アプリの起動用ファイル（2026-11-12）。既存の app.py・config.json・templates・static は変更しない。app.create_app をそのまま使い、次だけを変える
#   1. 設定：config_v2.json（アンケート = items/survey_items_v2.json、DB = instance_v2/experiment.db）
#      DB を分けるのは、今の版（質問の目標・新しいアンケート）の参加者だけを本番のデータにするため。これまでの instance/experiment.db は予備実験として残す
#   2. 参加者画面：templates_v2/participant.html → static_v2/participant_v2.js（質問のしかたに目標を書いた版）
#      管理者画面（templates/admin.html・static/admin.js）は今のまま
# - 起動: EXP_ADMIN_PASSWORD=... python app_v2.py   （ポートは app.py と同じ EXP_PORT、既定 5050。app.py と同時には起動しない）
#   EXP_CONFIG で設定ファイルを差し替えられる（確認用）

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flask import send_from_directory  # noqa: E402
from jinja2 import ChoiceLoader, FileSystemLoader  # noqa: E402

import app as base  # noqa: E402

CONFIG_PATH = os.getenv("EXP_CONFIG", os.path.join(HERE, "config_v2.json"))
TEMPLATES_V2 = os.path.join(HERE, "templates_v2")
STATIC_V2 = os.path.join(HERE, "static_v2")
APP_VERSION = "app-v2-2026-11-12a"


def create_app(cfg: dict | None = None, model_client=None, admin_password: str | None = None):
    cfg = cfg or base.load_config(CONFIG_PATH)
    os.makedirs(os.path.dirname(os.path.join(base.BASE_DIR, cfg["db_path"])), exist_ok=True)
    application = base.create_app(cfg, model_client=model_client, admin_password=admin_password)
    # templates_v2 にある participant.html を先に使う（admin.html などは templates のまま）
    application.jinja_loader = ChoiceLoader([FileSystemLoader(TEMPLATES_V2), application.jinja_loader])

    @application.get("/static_v2/<path:filename>")
    def static_v2(filename):
        return send_from_directory(STATIC_V2, filename)

    application.config["EXP_APP_VERSION"] = APP_VERSION
    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    print(f"▶️ {APP_VERSION}：設定 {CONFIG_PATH}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
