# ▶️ app.py
# - 実験アプリ（参加者画面・管理者画面・API）
# - 起動: python app.py  （EXP_ADMIN_PASSWORD を設定しておくこと）

import csv
import functools
import hmac
import io
import json
import os
import secrets
import zipfile
from datetime import datetime

from flask import (Flask, Response, abort, jsonify, redirect, render_template, request,
                   session, url_for)

import db
import stats
from experiment import Experiment, FlowError
from items import load_survey_items, load_test_items
from model_client import ModelClient
from ragcheck_runner import RagCheckRunner
from estimate_runner import EstimateRunner
from analysis_runner import AnalysisRunner
from turn_analysis import TURN_TYPES

BASE_DIR = db.BASE_DIR


def load_config(path: str | None = None) -> dict:
    with open(path or os.path.join(BASE_DIR, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def _secret_key() -> str:
    path = os.path.join(BASE_DIR, "instance", "secret_key")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
        os.chmod(path, 0o600)
    with open(path) as f:
        return f.read().strip()


def create_app(cfg: dict | None = None, model_client=None, admin_password: str | None = None) -> Flask:
    cfg = cfg or load_config()
    test_items = load_test_items(os.path.join(BASE_DIR, cfg["test_items_file"]))
    survey_items = load_survey_items(os.path.join(BASE_DIR, cfg["survey_items_file"]))
    model_client = model_client or ModelClient(cfg["model_server_url"], cfg["model_timeout_sec"])
    exp = Experiment(cfg, test_items, survey_items, model_client)
    admin_password = admin_password if admin_password is not None else os.getenv("EXP_ADMIN_PASSWORD", "")

    app = Flask(__name__)
    app.secret_key = _secret_key()
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
    app.extensions["experiment"] = exp
    ragcheck_runner = RagCheckRunner(exp)
    app.extensions["ragcheck_runner"] = ragcheck_runner
    estimate_runner = EstimateRunner(exp)
    app.extensions["estimate_runner"] = estimate_runner
    analysis_runner = AnalysisRunner(exp)
    app.extensions["analysis_runner"] = analysis_runner

    @app.errorhandler(FlowError)
    def flow_error(e):
        return jsonify({"error": str(e)}), e.status

    # ---------- 参加者 ----------

    def _token_exists(token: str) -> bool:
        conn = exp.conn()
        try:
            return conn.execute("SELECT 1 FROM participants WHERE token = ?", (token,)).fetchone() is not None
        finally:
            conn.close()

    @app.get("/")
    def index():
        return render_template("participant.html", token=None,
                               allow_new=cfg.get("allow_self_registration", False))

    @app.get("/c/<token>")
    def participant_page(token):
        if not _token_exists(token):
            # 削除されたチャットの URL：画面は出し（状態は 404）、ブラウザ側の一覧から消せるようにする
            return render_template("participant.html", token=None, missing_token=token,
                                   allow_new=cfg.get("allow_self_registration", False)), 404
        return render_template("participant.html", token=token, missing_token=None,
                               allow_new=cfg.get("allow_self_registration", False))

    @app.get("/p/<token>")
    def participant_page_legacy(token):
        return redirect(url_for("participant_page", token=token))

    @app.post("/api/new")
    def p_new():
        # 「新規チャット」：押すたびに新しい参加者を作る（前回の続きにはしない）
        if not cfg.get("allow_self_registration", False):
            return jsonify({"error": "新規参加は実験者から受け取った URL から行ってください"}), 403
        p = exp.create_participant(via="self")
        return jsonify({"token": p["token"], "code": p["code"]})

    @app.post("/api/sessions")
    def p_sessions():
        # サイドバーの一覧用：この端末で作ったセッションの段階だけを返す
        tokens = (request.get_json(silent=True) or {}).get("tokens") or []
        tokens = [t for t in tokens if isinstance(t, str)][:200]
        if not tokens:
            return jsonify({"sessions": []})
        conn = exp.conn()
        try:
            rows = conn.execute(
                f"SELECT token, code, display_name, phase, created_at FROM participants "
                f"WHERE token IN ({','.join('?' * len(tokens))})",
                tokens,
            ).fetchall()
        finally:
            conn.close()
        return jsonify({"sessions": [dict(r) for r in rows]})

    @app.get("/api/p/<token>/state")
    def p_state(token):
        return jsonify(exp.state(token))

    @app.post("/api/p/<token>/rename")
    def p_rename(token):
        body = request.get_json(silent=True) or {}
        return jsonify({"display_name": exp.rename(token, str(body.get("name", "")))})

    @app.post("/api/p/<token>/start")
    def p_start(token):
        exp.start(token)
        return jsonify({"ok": True})

    @app.post("/api/p/<token>/chat")
    def p_chat(token):
        body = request.get_json(silent=True) or {}
        return jsonify(exp.chat(token, body.get("text", "")))

    @app.post("/api/p/<token>/begin_chat")
    def p_begin_chat(token):
        return jsonify({"phase": exp.begin_chat(token)})

    @app.post("/api/p/<token>/finish_chat")
    def p_finish_chat(token):
        return jsonify({"phase": exp.finish_chat(token)})

    @app.post("/api/p/<token>/test")
    def p_test(token):
        body = request.get_json(silent=True) or {}
        return jsonify({"phase": exp.submit_test(token, body.get("answers"))})

    @app.post("/api/p/<token>/survey")
    def p_survey(token):
        body = request.get_json(silent=True) or {}
        return jsonify({"phase": exp.submit_survey(token, body.get("answers"))})

    # ---------- 管理者 ----------

    def admin_required(view):
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            if not session.get("admin"):
                if request.path.startswith("/api/"):
                    return jsonify({"error": "ログインが必要です"}), 401
                return redirect(url_for("admin_login"))
            return view(*args, **kwargs)
        return wrapper

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        error = None
        if not admin_password:
            error = "EXP_ADMIN_PASSWORD が設定されていないため、管理者画面は無効です。"
        elif request.method == "POST":
            if hmac.compare_digest(request.form.get("password", ""), admin_password):
                session["admin"] = True
                return redirect(url_for("admin_page"))
            error = "パスワードが違います"
        return render_template("admin_login.html", error=error)

    @app.post("/admin/logout")
    def admin_logout():
        session.clear()
        return redirect(url_for("admin_login"))

    @app.get("/admin")
    @admin_required
    def admin_page():
        return render_template("admin.html")

    def _ids_arg():
        raw = request.args.get("ids", "")
        try:
            return [int(x) for x in raw.split(",") if x.strip()]
        except ValueError:
            abort(400)

    def _details(ids):
        conn = exp.conn()
        try:
            if not ids:
                return []
            return [d for d in (stats.participant_detail(conn, i) for i in ids) if d]
        finally:
            conn.close()

    @app.get("/api/admin/overview")
    @admin_required
    def a_overview():
        conn = exp.conn()
        try:
            return jsonify({
                "participants": stats.list_participants(conn),
                "metrics": stats.METRICS,
                "survey_items": survey_items["items"],
                "test_items_sample": bool(test_items.get("is_sample")),
                "screen_marker": cfg["screen_marker"],
                "test_items_version": test_items["version"],
                "test_items_file": cfg["test_items_file"],
                "survey_items_version": survey_items["version"],
            })
        finally:
            conn.close()

    @app.post("/api/admin/participants")
    @admin_required
    def a_create():
        body = request.get_json(silent=True) or {}
        p = exp.create_participant(via="admin", is_test=bool(body.get("is_test")),
                                   condition=body.get("condition"), note=str(body.get("note", ""))[:200])
        return jsonify(p | {"url": url_for("participant_page", token=p["token"], _external=True)})

    @app.get("/api/admin/participants/<int:pid>")
    @admin_required
    def a_detail(pid):
        d = _details([pid])
        if not d:
            abort(404)
        return jsonify(d[0])

    @app.get("/api/admin/compare")
    @admin_required
    def a_compare():
        return jsonify({"participants": _details(_ids_arg())})

    @app.get("/api/admin/stats")
    @admin_required
    def a_stats():
        selected = _details(_ids_arg())
        details = [d for d in selected if not d["excluded"]]  # 除外した参加者は統計に入れない
        return jsonify({"stats": stats.condition_stats(details, survey_items["items"]),
                        "included": [stats.label(d) for d in details],
                        "excluded": [stats.label(d) for d in selected if d["excluded"]],
                        "incomplete": [stats.label(d) for d in details if d["phase"] != "done"],
                        "test_participants": [stats.label(d) for d in details if d["is_test"]]})

    @app.get("/api/admin/analysis")
    @admin_required
    def a_analysis():
        ids = _ids_arg()
        if ids:
            scope = "selected"
        else:
            # 何も選んでいなければ、本番参加者（動作確認用・除外中を除く）全員を対象にする
            conn = exp.conn()
            try:
                ids = [r[0] for r in conn.execute(
                    "SELECT id FROM participants WHERE is_test = 0 AND excluded = 0 ORDER BY id").fetchall()]
            finally:
                conn.close()
            scope = "all"
        selected = _details(ids)
        details = [d for d in selected if not d["excluded"]]
        return jsonify({
            "scope": scope,
            "analysis": stats.analysis(details, survey_items["items"]),
            "included": [stats.label(d) for d in details],
            "excluded": [stats.label(d) for d in selected if d["excluded"]],
            "incomplete": [stats.label(d) for d in details if d["phase"] != "done"],
            "test_participants": [stats.label(d) for d in details if d["is_test"]],
            "test_items_sample": bool(test_items.get("is_sample")),
            "generated_at": db.now_iso(),
        })

    @app.get("/api/admin/rag")
    @admin_required
    def a_rag():
        ids = _ids_arg()
        scope = "selected" if ids else "all"
        if not ids:  # 分析画面と同じく、未選択なら本番参加者全員（動作確認用・除外中を除く）
            conn = exp.conn()
            try:
                ids = [r[0] for r in conn.execute(
                    "SELECT id FROM participants WHERE is_test = 0 AND excluded = 0 ORDER BY id").fetchall()]
            finally:
                conn.close()
        selected = _details(ids)
        details = [d for d in selected if not d["excluded"]]
        return jsonify({
            "scope": scope,
            "rag": stats.rag_evaluation(details, survey_items["items"]),
            "included": [stats.label(d) for d in details],
            "excluded": [stats.label(d) for d in selected if d["excluded"]],
            "test_participants": [stats.label(d) for d in details if d["is_test"]],
            "generated_at": db.now_iso(),
        })

    # RAGChecker による評価（未評価の応答をまとめて評価する。ids 指定があればその参加者だけ）
    @app.get("/api/admin/ragcheck/status")
    @admin_required
    def a_ragcheck_status():
        return jsonify(ragcheck_runner.status(_ids_arg() or None))

    @app.post("/api/admin/ragcheck/run")
    @admin_required
    def a_ragcheck_run():
        body = request.get_json(silent=True) or {}
        ids = [int(i) for i in body.get("ids") or []]
        return jsonify(ragcheck_runner.start(ids or None))

    @app.post("/api/admin/ragcheck/stop")
    @admin_required
    def a_ragcheck_stop():
        return jsonify(ragcheck_runner.stop())

    # 推定を記録していない過去の発話を後から推定する（記録のみ。ids 指定があればその参加者だけ）
    @app.get("/api/admin/estimate/status")
    @admin_required
    def a_estimate_status():
        return jsonify(estimate_runner.status(_ids_arg() or None))

    @app.post("/api/admin/estimate/run")
    @admin_required
    def a_estimate_run():
        body = request.get_json(silent=True) or {}
        return jsonify(estimate_runner.start([int(i) for i in body.get("ids") or []] or None))

    @app.post("/api/admin/estimate/stop")
    @admin_required
    def a_estimate_stop():
        return jsonify(estimate_runner.stop())

    # 対話の分析（発話の種類・応答の難しさ）を、まだ分析していない発話について行う（ids 指定があればその参加者だけ）
    @app.get("/api/admin/analysis/status")
    @admin_required
    def a_analysis_status():
        return jsonify(analysis_runner.status(_ids_arg() or None))

    @app.post("/api/admin/analysis/run")
    @admin_required
    def a_analysis_run():
        body = request.get_json(silent=True) or {}
        return jsonify(analysis_runner.start([int(i) for i in body.get("ids") or []] or None))

    @app.post("/api/admin/analysis/stop")
    @admin_required
    def a_analysis_stop():
        return jsonify(analysis_runner.stop())

    # 発話の種類を人が直す（turn_type = null で自動の分類に戻す）
    @app.post("/api/admin/exchanges/<int:xid>/turn_type")
    @admin_required
    def a_turn_type(xid):
        body = request.get_json(silent=True) or {}
        exp.set_turn_type(xid, body.get("turn_type") or None)
        return jsonify({"ok": True})

    @app.post("/api/admin/participants/<int:pid>/exclude")
    @admin_required
    def a_exclude(pid):
        body = request.get_json(silent=True) or {}
        return jsonify(exp.set_excluded(pid, bool(body.get("excluded")), str(body.get("reason", ""))))

    @app.delete("/api/admin/participants/<int:pid>")
    @admin_required
    def a_delete(pid):
        body = request.get_json(silent=True) or {}
        return jsonify(exp.delete_participant(pid, str(body.get("confirm_code", ""))))

    EXPORT_KINDS = {  # 出力できる CSV（ファイル名 → 内容）
        "metrics": "参加者ごとの指標とアンケート",
        "exchanges": "対話ログ",
        "tests": "テスト回答",
        "survey": "アンケート回答（自由記述を含む）",
        "phases": "段階ごとの開始・終了時刻",
        "events": "操作ログ",
        "rag": "RAG の検索結果（質問ごと・候補ごと）",
        "ragchecker": "RAGChecker による応答ごとの評価（参照回答・指標）",
        "estimation": "理解度推定の過程（発話ごと・項目ごと：近い例文、専門語彙の語ごとの判定、式、LLM の判定）",
        "turn_analysis": "対話の分析（発話ごと：発話の種類・再質問か、応答の難しさ、ユーザの発話の難しさとのずれ）",
    }

    def _export_details():
        """ids 指定があればその参加者、なければ全員（動作確認用・除外中も含め、列で区別できるようにする）"""
        ids = _ids_arg()
        if not ids:
            conn = exp.conn()
            try:
                ids = [r[0] for r in conn.execute("SELECT id FROM participants ORDER BY id").fetchall()]
            finally:
                conn.close()
        return _details(ids)

    def _csv_text(kind: str, details: list[dict]) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        base = lambda d: [d["code"], d["display_name"], d["condition"]]
        if kind == "metrics":
            likert = [it["id"] for it in survey_items["items"]]
            w.writerow(["code", "display_name", "condition", "is_test", "excluded", "exclusion_reason", "phase"]
                       + [k for k, _ in stats.METRICS] + [f"survey_{i}" for i in likert])
            for d in details:
                w.writerow(base(d) + [int(d["is_test"]), int(d["excluded"]), d["exclusion_reason"], d["phase"]]
                           + [d["metrics"].get(k) for k, _ in stats.METRICS]
                           + [d["survey"].get(i, "") for i in likert])
        elif kind == "exchanges":
            w.writerow(["code", "display_name", "condition", "phase", "turn", "status", "user_sent_at", "user_text",
                        "assistant_text", "latency_ms", "comprehension", "vocab_score", "sentence_score",
                        "comprehension_applied", "estimation_source", "estimation_method", "specialized_terms",
                        "classification_raw", "clarified_query", "error"])
            for d in details:
                for ph in ("chat1", "chat2"):
                    turn = 0
                    for e in d["chats"][ph]["exchanges"]:
                        turn += e["status"] == "ok"
                        w.writerow(base(d) + [ph, turn if e["status"] == "ok" else "",
                                    e["status"], e["user_sent_at"], e["user_text"], e["assistant_text"],
                                    e["latency_ms"], e["comprehension"], e["vocab_score"],
                                    e["sentence_score"],
                                    "" if e["comprehension_applied"] is None else int(e["comprehension_applied"]),
                                    e["estimation_source"] or "", e["estimation_method"] or "", "、".join(e["specialized_terms"] or []),
                                    e["classification_raw"] or "", e["clarified_query"], e["error"]])
        elif kind == "tests":
            w.writerow(["code", "display_name", "condition", "test", "item_id", "item_version", "difficulty", "position",
                        "selected", "correct", "exact", "partial", "answered_at"])
            for d in details:
                for t in d["tests"]:
                    w.writerow(base(d) + [t["test_name"], t["item_id"], t["item_version"],
                                t["difficulty"], t["position"], json.dumps(t["selected"]), json.dumps(t["correct"]),
                                t["exact"], t["partial"], t["answered_at"]])
        elif kind == "survey":
            items = {it["id"]: it for it in survey_items["items"]}
            w.writerow(["code", "display_name", "condition", "item_id", "item_type", "item_text", "value", "value_label"])
            for d in details:
                for iid, v in d["survey"].items():
                    it = items.get(iid, {})
                    lab = it["labels"][int(v) - 1] if it.get("type") == "likert" and v.isdigit() \
                        and 0 < int(v) <= len(it["labels"]) else ""
                    w.writerow(base(d) + [iid, it.get("type", ""), it.get("text", ""), v, lab])
        elif kind == "phases":
            w.writerow(["code", "display_name", "condition", "phase", "time_limit_sec", "started_at", "ended_at",
                        "duration_sec", "end_reason"])
            for d in details:
                for name in ("intro", "guide", "chat1", "test1", "chat2", "test2", "survey"):
                    ph = d["phases"].get(name)
                    if not ph:
                        continue
                    dur = round((db.parse_iso(ph["ended_at"]) - db.parse_iso(ph["started_at"])).total_seconds(), 1) \
                        if ph["ended_at"] else ""
                    w.writerow(base(d) + [name, ph["time_limit_sec"], ph["started_at"], ph["ended_at"], dur, ph["end_reason"]])
        elif kind == "rag":
            w.writerow(["code", "display_name", "condition", "phase", "turn", "question", "clarified_query",
                        "hit", "top_similarity", "rank", "title", "pdf_name", "similarity", "used", "answer_chars"])
            for d in details:
                t = (d["config_snapshot"].get("model_server") or {}).get("similarity_threshold") or 0.6
                for r in stats.rag_exchanges(d, float(t)):
                    for cnd in r["candidates"] or [{"rank": "", "title": "", "pdf_name": "", "similarity": "", "used": ""}]:
                        w.writerow(base(d) + [r["phase"], r["turn"], r["question"], r["clarified_query"], int(r["hit"]),
                                    r["top_similarity"], cnd["rank"], cnd["title"], cnd["pdf_name"], cnd["similarity"],
                                    "" if cnd["used"] == "" else int(cnd["used"]), r["answer_chars"]])
        elif kind == "ragchecker":
            w.writerow(["code", "display_name", "condition", "phase", "turn", "question", "answer", "status"]
                       + stats.RAGCHECK_METRICS
                       + ["context_utilization", "noise_sensitivity_in_relevant", "noise_sensitivity_in_irrelevant",
                          "self_knowledge", "response_claims", "gt_answer_claims", "gt_answer", "gt_papers",
                          "context_doc_ids", "context_source", "evaluator_model", "gt_prompt_version",
                          "ragchecker_version", "error", "duration_sec", "evaluated_at"])
            for d in details:
                t = (d["config_snapshot"].get("model_server") or {}).get("similarity_threshold") or 0.6
                for r in stats.rag_exchanges(d, float(t)):
                    c = r["ragcheck"]
                    if not c:
                        w.writerow(base(d) + [r["phase"], r["turn"], r["question"], r["answer"], "not_evaluated"])
                        continue
                    det, ev = c["details"], c["evaluator"]
                    w.writerow(base(d) + [r["phase"], r["turn"], r["question"], r["answer"], c["status"]]
                               + [c["metrics"].get(k) for k in stats.RAGCHECK_METRICS]
                               + [c["extra_metrics"].get(k) for k in ("context_utilization", "noise_sensitivity_in_relevant",
                                                                     "noise_sensitivity_in_irrelevant", "self_knowledge")]
                               + [len(det.get("response_claims") or []) if det else "",
                                  len(det.get("gt_answer_claims") or []) if det else "",
                                  c["gt_answer"], " / ".join(p["title"] or "" for p in c["gt_papers"] or []),
                                  " ".join(str(x["doc_id"]) for x in c["contexts"] or []), c["context_source"],
                                  ev.get("model"), ev.get("gt_prompt_version"), ev.get("ragchecker"),
                                  c["error"], c["duration_sec"], c["evaluated_at"]])
        elif kind == "estimation":
            # 1 発話につき複数行：summary（結果と式）・sentence（近い例文）・term（専門語彙の語ごと）・classification（判定）
            w.writerow(["code", "display_name", "condition", "phase", "turn", "user_text", "comprehension", "applied",
                        "estimation_source", "row_type", "rank_or_term", "text_or_matched", "difficulty_or_level",
                        "distance_or_similarity", "general_vocab_level", "value", "result", "detail"])
            for d in details:
                for ph in ("chat1", "chat2"):
                    turn = 0
                    for e in d["chats"][ph]["exchanges"]:
                        if e["status"] != "ok":
                            continue
                        turn += 1
                        head = base(d) + [ph, turn, e["user_text"], e["comprehension"] or "",
                                          "" if e["comprehension_applied"] is None else int(e["comprehension_applied"]),
                                          e["estimation_source"] or ""]
                        t = e["estimation_trace"]
                        if not t:
                            w.writerow(head + ["summary", "", "", "", "", "", "", "", "過程の記録なし"])
                            continue
                        s, sp, c = t["sentence"], t["specialized"], t["classification"]
                        w.writerow(head + ["summary", "", "", "", "", "", s["score"], "sentence_score", s["formula"]])
                        w.writerow(head + ["summary", "", "", "", "", "", sp["score"], "specialized_score",
                                           sp["formula"] + ("（low-robust により全体を 0）" if sp["low_robust_applied"] else "")])
                        for n in s["neighbors"]:
                            w.writerow(head + ["sentence", n["rank"], n["text"], n["difficulty"], n["distance"], "", "", "",
                                               f"コサイン類似度 {n['similarity']}" if n.get("similarity") is not None else ""])
                        for r in sp["terms"]:
                            w.writerow(head + ["term", r["term"], r.get("matched", ""), r.get("freq_level", ""),
                                               r.get("similarity", ""), r.get("general_vocab_level", ""),
                                               "" if r.get("value") is None else r["value"], r["result"], r["note"]])
                        ref = c["reference"]
                        w.writerow(head + ["classification", "llm", c["raw"], "", "", "", "", c["result"], ""])
                        w.writerow(head + ["classification", "threshold_rule", "", "", "", "", "", ref["threshold_rule"],
                                           ref["threshold_detail"]])
                        w.writerow(head + ["classification", "weighted_rule", "", "", "", "", ref["weighted_value"],
                                           ref["weighted_rule"], ref["weighted_detail"]])
        elif kind == "turn_analysis":
            w.writerow(["code", "display_name", "condition", "phase", "turn", "user_text", "turn_type", "turn_type_label",
                        "turn_type_source", "turn_type_auto", "is_requestion", "user_comprehension", "user_sentence_score",
                        "user_vocab_score", "user_weighted", "resp_sentence_score", "resp_vocab_score", "resp_weighted",
                        "resp_level", "mismatch_signed", "mismatch_abs", "level_agree", "assistant_chars", "analysis_error"])
            for d in details:
                for ph in ("chat1", "chat2"):
                    turn = 0
                    for e in d["chats"][ph]["exchanges"]:
                        if e["status"] != "ok":
                            continue
                        turn += 1
                        rd = e["response_difficulty"] or {}
                        diff = (round(rd["weighted"] - e["user_weighted"], 3)
                                if rd and e["user_weighted"] is not None else None)
                        w.writerow(base(d) + [ph, turn, e["user_text"], e["turn_type"] or "",
                                              TURN_TYPES.get(e["turn_type"], ""), e["turn_type_source"] or "",
                                              e["turn_type_auto"] or "",
                                              "" if e["is_requestion"] is None else int(e["is_requestion"]),
                                              e["comprehension"] or "", e["sentence_score"], e["vocab_score"],
                                              e["user_weighted"], rd.get("sentence_score"), rd.get("vocab_score"),
                                              rd.get("weighted"), rd.get("level") or "",
                                              diff, None if diff is None else abs(diff),
                                              "" if not rd or not e["comprehension"] else int(rd.get("level") == e["comprehension"]),
                                              len(e["assistant_text"] or ""), e["analysis_error"] or ""])
        elif kind == "events":
            w.writerow(["code", "display_name", "condition", "type", "detail", "created_at"])
            conn = exp.conn()
            try:
                for d in details:
                    for e in conn.execute("SELECT type, detail, created_at FROM events WHERE participant_id = ? ORDER BY id",
                                          (d["id"],)).fetchall():
                        w.writerow(base(d) + [e["type"], e["detail"] or "", e["created_at"]])
            finally:
                conn.close()
        else:
            abort(404)
        # Excel で文字化けしないよう BOM 付き UTF-8
        return "\ufeff" + buf.getvalue()

    def _stamp():
        return datetime.now().strftime("%Y%m%d_%H%M")

    @app.get("/api/admin/export/<kind>.csv")
    @admin_required
    def a_export(kind):
        text = _csv_text(kind, _export_details())
        return Response(text, mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename={kind}_{_stamp()}.csv"})

    @app.get("/api/admin/export/all.zip")
    @admin_required
    def a_export_zip():
        details = _export_details()
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
            for kind, desc in EXPORT_KINDS.items():
                z.writestr(f"{kind}.csv", _csv_text(kind, details).encode("utf-8"))
            z.writestr("README.txt", "\ufeff" + "\n".join(
                [f"出力日時: {datetime.now().isoformat(timespec='seconds')}",
                 f"対象: {', '.join(stats.label(d) for d in details) or '（なし）'}", ""]
                + [f"{k}.csv : {v}" for k, v in EXPORT_KINDS.items()]
                + ["", "condition: with = 理解度推定あり / without = 理解度推定なし",
                   "is_test = 1 は動作確認用、excluded = 1 は統計から除外中の参加者"]))
        return Response(mem.getvalue(), mimetype="application/zip",
                        headers={"Content-Disposition": f"attachment; filename=experiment_data_{_stamp()}.zip"})

    return app


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    # 参加者が自分の端末から接続できるよう、全インターフェースで待ち受ける
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")),
                    threaded=True)
