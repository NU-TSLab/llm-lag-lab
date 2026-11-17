# ▶️ app_v3.py
# - 実験アプリの起動用ファイル（2026-11-17）。既存の app.py・app_v2.py・templates*・static* は変更しない。app_v2.create_app をそのまま使い、次だけを足す
#   1. 設定：config_v3.json（テスト問題 = items_v4/test_items_traffic_v4.json、DB = instance_v3/experiment.db）
#   2. 参加者画面：templates_v3/participant.html → static_v3/participant_v3.js（画面・待ち時間は v2 と同じ。質問ごとの時間を記録して送る）
#   3. 時間の記録：表 client_timings（この DB にだけ作る）。/chat に送られた timing を、その質問（exchanges の行）と結び付けて保存し、
#      回答が表示された時点を /timing_shown で受け取る
#   4. 管理者画面：「時間の内訳」ページ（/admin/timing）と CSV（/api/admin/timing.csv）。templates_v3/admin.html にボタンを足した
#      1 問ごとに、生成の待ち時間（サーバー）・画面での待ち時間・読む・考える時間・入力時間（うち 5 秒以上止まった時間）・別の画面にいた時間を分けて見る
#   5. テストの出し方（2026-11-17 追加）：各回の 12 問から、理解度の段階ごとに 3 問ずつランダムに選んで 9 問を出す（items_select_v3.py）
# - 起動: EXP_ADMIN_PASSWORD=... python app_v3.py   （ポートは EXP_PORT、既定 5050。app.py・app_v2.py と同時には起動しない）

import csv
import io
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("EXP_CONFIG", os.path.join(HERE, "config_v3.json"))

from flask import Response, jsonify, redirect, render_template, request, send_from_directory, session, url_for  # noqa: E402
from jinja2 import ChoiceLoader, FileSystemLoader  # noqa: E402

import app_v2  # noqa: E402
import db  # noqa: E402
import experiment  # noqa: E402
import items_select_v3  # noqa: E402

# 5. テストの出し方：各回 12 問から、低・中・高を 3 問ずつランダムに選んで 9 問（items_select_v3.py。問題ファイルの per_test）
items_select_v3.install(experiment)

APP_VERSION = "app-v3-2026-11-17b"
TEMPLATES_V3 = os.path.join(HERE, "templates_v3")
STATIC_V3 = os.path.join(HERE, "static_v3")

TIMING_SCHEMA = """
CREATE TABLE IF NOT EXISTS client_timings (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id INTEGER NOT NULL REFERENCES participants(id),
    exchange_id    INTEGER REFERENCES exchanges(id),   -- 結び付けた質問（失敗して見つからなければ NULL）
    phase          TEXT,
    received_at    TEXT NOT NULL,                       -- サーバーが質問を受け取った時刻
    timing         TEXT NOT NULL,                       -- 画面から送られた記録（JSON：think_ms・type_ms・pause_ms・hidden_ms など）
    shown          TEXT                                 -- 回答が表示された時点の記録（JSON：client_wait_ms・hidden_while_waiting_ms）
)"""

# 画面に出す列（キー, 見出し, 説明）
COLUMNS = [
    ("think_s", "読む・考える", "回答が表示されてから（1問目はチャット画面が出てから）入力を始めるまで"),
    ("type_s", "入力", "入力を始めてから送信まで（下の「止まり」を含む）"),
    ("pause_s", "入力中の止まり", "入力中に 5 秒以上手が止まった時間の合計（考えながら書いている時間の目安）"),
    ("active_type_s", "手を動かした入力", "入力 − 入力中の止まり"),
    ("gen_s", "生成の待ち（サーバー）", "サーバーが質問を受け取ってから回答ができるまで（モデルサーバーの処理）"),
    ("wait_s", "画面での待ち", "送信してから回答が画面に出るまで（通信を含む）"),
    ("hidden_s", "別の画面", "回答の表示から送信までに、ページが隠れていた（別のタブ・アプリ）時間"),
]


def _iso_diff_ms(a, b):
    try:
        return (db.parse_iso(b) - db.parse_iso(a)).total_seconds() * 1000
    except Exception:  # noqa: BLE001
        return None


def create_app():
    application = app_v2.create_app()
    application.jinja_loader = ChoiceLoader([FileSystemLoader(TEMPLATES_V3), application.jinja_loader])
    application.config["EXP_APP_VERSION"] = APP_VERSION
    exp = application.extensions["experiment"]

    conn = exp.conn()
    try:
        conn.execute(TIMING_SCHEMA)
    finally:
        conn.close()

    @application.get("/static_v3/<path:filename>")
    def static_v3(filename):
        return send_from_directory(STATIC_V3, filename)

    # ---------- 参加者：/chat に時間の記録を足す ----------
    orig_chat = application.view_functions["p_chat"]

    def p_chat_v3(token):
        body = request.get_json(silent=True) or {}
        timing = body.get("timing") if isinstance(body.get("timing"), dict) else None
        received = db.now_iso()
        try:
            resp = orig_chat(token)
        finally:
            if timing is not None:
                tid = _save_timing(token, body.get("text", ""), timing, received)
            else:
                tid = None
        if tid is not None:
            data = resp.get_json()
            data["tid"] = tid
            return jsonify(data)
        return resp

    def _save_timing(token, text, timing, received):
        conn = exp.conn()
        try:
            p = conn.execute("SELECT id, phase FROM participants WHERE token = ?", (token,)).fetchone()
            if not p:
                return None
            ex = conn.execute("SELECT id, phase FROM exchanges WHERE participant_id = ? AND user_text = ? AND user_sent_at >= ? "
                              "ORDER BY id DESC LIMIT 1", (p["id"], (text or "").strip(), received)).fetchone()
            keep = {k: timing[k] for k in timing if k in (
                "v", "anchor_kind", "think_ms", "type_ms", "pause_ms", "hidden_ms", "typed_during_wait",
                "inputs", "deletes", "pastes", "text_len", "client_sent_epoch_ms")}
            cur = conn.execute("INSERT INTO client_timings (participant_id, exchange_id, phase, received_at, timing) VALUES (?, ?, ?, ?, ?)",
                               (p["id"], ex["id"] if ex else None, ex["phase"] if ex else p["phase"], received,
                                json.dumps(keep, ensure_ascii=False)))
            return cur.lastrowid
        finally:
            conn.close()

    application.view_functions["p_chat"] = p_chat_v3

    @application.post("/api/p/<token>/timing_shown")
    def p_timing_shown(token):
        body = request.get_json(silent=True) or {}
        try:
            tid = int(body.get("tid"))
        except (TypeError, ValueError):
            return jsonify({"error": "tid が必要です"}), 400
        shown = {k: body.get(k) for k in ("ok", "client_wait_ms", "hidden_while_waiting_ms")}
        conn = exp.conn()
        try:
            conn.execute("UPDATE client_timings SET shown = ? WHERE id = ? AND shown IS NULL AND participant_id = "
                         "(SELECT id FROM participants WHERE token = ?)", (json.dumps(shown), tid, token))
        finally:
            conn.close()
        return jsonify({"ok": True})

    # ---------- 管理者：時間の内訳 ----------
    def _admin():
        return bool(session.get("admin"))

    def _rows():
        conn = exp.conn()
        try:
            q = """SELECT e.id AS exchange_id, e.phase, e.user_text, e.user_sent_at, e.assistant_at, e.latency_ms, e.status,
                          e.comprehension, p.id AS pid, p.code, p.condition, p.display_name, p.is_test, p.excluded,
                          t.timing, t.shown
                   FROM exchanges e JOIN participants p ON p.id = e.participant_id
                   LEFT JOIN client_timings t ON t.exchange_id = e.id
                   ORDER BY p.id, e.id"""
            rows = [dict(r) for r in conn.execute(q)]
        finally:
            conn.close()
        out, seq = [], {}
        for r in rows:
            k = (r["pid"], r["phase"])
            seq[k] = seq.get(k, 0) + 1
            t = json.loads(r["timing"]) if r["timing"] else {}
            s = json.loads(r["shown"]) if r["shown"] else {}
            sec = lambda v: None if v is None else round(v / 1000, 1)  # noqa: E731
            pause = t.get("pause_ms")
            typ = t.get("type_ms")
            out.append({
                "participant": r["code"], "condition": r["condition"], "chat_name": r["display_name"],
                "is_test": r["is_test"], "excluded": r["excluded"], "phase": r["phase"], "turn": seq[k],
                "exchange_id": r["exchange_id"], "status": r["status"], "comprehension": r["comprehension"],
                "user_sent_at": r["user_sent_at"], "question": r["user_text"],
                "think_s": sec(t.get("think_ms")), "type_s": sec(typ), "pause_s": sec(pause),
                "active_type_s": sec(typ - pause) if typ is not None and pause is not None else None,
                "gen_s": sec(r["latency_ms"]), "wait_s": sec(s.get("client_wait_ms")),
                "hidden_s": sec(t.get("hidden_ms")), "typed_during_wait": t.get("typed_during_wait"),
                "anchor_kind": t.get("anchor_kind"), "inputs": t.get("inputs"), "deletes": t.get("deletes"),
                "pastes": t.get("pastes"), "text_len": t.get("text_len") if t else len(r["user_text"] or ""),
                "recorded": bool(t),
            })
        return out

    def _summary(rows):
        groups = {}
        for r in rows:
            for key in ((r["participant"], r["condition"], r["phase"]), ("条件：" + r["condition"], r["condition"], r["phase"])):
                groups.setdefault(key, []).append(r)
        out = []
        for (who, cond, phase), rs in groups.items():
            row = {"who": who, "condition": cond, "phase": phase, "n": len(rs), "recorded": sum(r["recorded"] for r in rs)}
            for k, _, _ in COLUMNS:
                vals = [r[k] for r in rs if r[k] is not None]
                row[k + "_sum"] = round(sum(vals), 1) if vals else None
                row[k + "_median"] = round(statistics.median(vals), 1) if vals else None
            out.append(row)
        out.sort(key=lambda x: (x["who"].startswith("条件"), x["who"], x["phase"]))
        return out

    @application.get("/admin/timing")
    def admin_timing_page():
        if not _admin():
            return redirect(url_for("admin_login"))
        return render_template("admin_timing.html", columns=COLUMNS)

    @application.get("/api/admin/timing")
    def a_timing():
        if not _admin():
            return jsonify({"error": "ログインが必要です"}), 401
        rows = _rows()
        return jsonify({"columns": [{"key": k, "label": l, "note": n} for k, l, n in COLUMNS],
                        "rows": rows, "summary": _summary([r for r in rows if not r["excluded"]])})

    @application.get("/api/admin/timing.csv")
    def a_timing_csv():
        if not _admin():
            return jsonify({"error": "ログインが必要です"}), 401
        rows = _rows()
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["participant"])
        w.writeheader()
        w.writerows(rows)
        stamp = db.now_iso()[:19].replace(":", "").replace("-", "")
        return Response("﻿" + buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=timing_{stamp}.csv"})

    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    print(f"▶️ {APP_VERSION}：設定 {os.environ['EXP_CONFIG']}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
