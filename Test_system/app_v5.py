# ▶️ app_v5.py
# - 実験アプリの起動用ファイル（2026-11-18）。既存の app*.py・experiment.py・templates*・static*・config*.json は変更しない。
#   app_v4.create_app（＝ v3 ＋ 残り時間の表示の修正）をそのまま使い、次を足す
#   1. 設定：config_v5.json（テスト・アンケート・課題・DB = instance_v5）
#   2. フロー（flow_v5.py）：chat1 → survey1 → test1 → chat2 → test2 → survey。課題（3 つの問い）、研究をしぼる、テストの答えを聞く質問の印
#   3. 参加者画面：templates_v5/participant.html → static_v5/participant_v5.js
#      課題の表示、正解 1 つのテスト（ラジオボタン）、1 回目のアンケート、回答ごとの「分かった／分からなかった」ボタン
#   4. 回答ごとの「分かった／分からなかった」：表 response_feedback（この DB にだけ作る）。/chat の返事に xid（質問の行の id）を足す
# - 起動: EXP_ADMIN_PASSWORD=... python app_v5.py   （モデルサーバーは model_server_v9.py。app_v3・app_v4 と同時に同じポートでは起動しない）

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("EXP_CONFIG", os.path.join(HERE, "config_v5.json"))

from flask import jsonify, request, send_from_directory  # noqa: E402
from jinja2 import ChoiceLoader, FileSystemLoader  # noqa: E402

import app_v4  # noqa: E402
import db  # noqa: E402
import experiment  # noqa: E402
import flow_v5  # noqa: E402
from items import load_survey_items  # noqa: E402

APP_VERSION = "app-v5-2026-11-18a"
TEMPLATES_V5 = os.path.join(HERE, "templates_v5")
STATIC_V5 = os.path.join(HERE, "static_v5")
FEEDBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS response_feedback (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id INTEGER NOT NULL REFERENCES participants(id),
    exchange_id    INTEGER NOT NULL REFERENCES exchanges(id),
    value          TEXT NOT NULL CHECK (value IN ('understood', 'not_understood')),
    answered_at    TEXT NOT NULL,
    changes        INTEGER NOT NULL DEFAULT 0,          -- 押し直した回数
    UNIQUE (exchange_id)
)"""


def create_app():
    application = app_v4.create_app()
    application.jinja_loader = ChoiceLoader([FileSystemLoader(TEMPLATES_V5), application.jinja_loader])
    application.config["EXP_APP_VERSION"] = APP_VERSION
    exp = application.extensions["experiment"]
    cfg = exp.cfg
    base = os.path.dirname(os.path.abspath(experiment.__file__))
    survey1 = load_survey_items(os.path.join(base, cfg["survey1_items_file"]))
    with open(os.path.join(base, cfg["tasks_file"]), encoding="utf-8") as f:
        tasks = json.load(f)
    flow_v5.install(experiment, exp, survey1, exp.survey_items, tasks)
    exp.survey1_items = survey1

    conn = exp.conn()
    try:
        conn.execute(FEEDBACK_SCHEMA)
    finally:
        conn.close()

    @application.get("/static_v5/<path:filename>")
    def static_v5(filename):
        return send_from_directory(STATIC_V5, filename)

    # /chat の返事に、その質問の行の id（xid）を足す（「分かった／分からなかった」を結び付けるため）
    orig_chat = application.view_functions["p_chat"]

    def p_chat_v5(token):
        resp = orig_chat(token)
        data = resp.get_json() if hasattr(resp, "get_json") else None
        if not isinstance(data, dict) or "response" not in data:
            return resp
        text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
        conn = exp.conn()
        try:
            row = conn.execute("SELECT e.id FROM exchanges e JOIN participants p ON p.id = e.participant_id "
                               "WHERE p.token = ? AND e.user_text = ? AND e.status = 'ok' ORDER BY e.id DESC LIMIT 1",
                               (token, text)).fetchone()
        finally:
            conn.close()
        data["xid"] = row["id"] if row else None
        return jsonify(data)

    application.view_functions["p_chat"] = p_chat_v5

    @application.post("/api/p/<token>/feedback")
    def p_feedback(token):
        body = request.get_json(silent=True) or {}
        value = body.get("value")
        try:
            xid = int(body.get("xid"))
        except (TypeError, ValueError):
            return jsonify({"error": "xid が必要です"}), 400
        if value not in ("understood", "not_understood"):
            return jsonify({"error": "value が不正です"}), 400
        conn = exp.conn()
        try:
            p = conn.execute("SELECT id FROM participants WHERE token = ?", (token,)).fetchone()
            ok = p and conn.execute("SELECT 1 FROM exchanges WHERE id = ? AND participant_id = ?", (xid, p["id"])).fetchone()
            if not ok:
                return jsonify({"error": "見つかりません"}), 404
            conn.execute("INSERT INTO response_feedback (participant_id, exchange_id, value, answered_at) VALUES (?, ?, ?, ?) "
                         "ON CONFLICT(exchange_id) DO UPDATE SET value = excluded.value, answered_at = excluded.answered_at, "
                         "changes = changes + 1", (p["id"], xid, value, db.now_iso()))
            db.log_event(conn, p["id"], "response_feedback", {"exchange_id": xid, "value": value})
        finally:
            conn.close()
        return jsonify({"ok": True})

    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    with open(os.environ["EXP_CONFIG"], encoding="utf-8") as f:
        url = json.load(f)["model_server_url"]
    print(app_v4.check_model_server(url))
    print(f"▶️ {APP_VERSION}：設定 {os.environ['EXP_CONFIG']}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
