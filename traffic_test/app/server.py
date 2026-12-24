# server.py
# 信号制御テスト（traffic_test）の実験サイト。Test_system とは独立して動く（このフォルダのファイルと traffic_test_db だけを使う）
#   流れ：開始（被験者 ID）→ 説明と禁止事項 → 操作説明（デモ）→ 本番 → アンケート → 終了
#   本番（2026-12-08〜）：連続正解フェーズ（4 択 27 問を順に。5 問続けて正解で終える。使い切ったら不正解の問題から再出題）
#     → 事後フェーズ（理解の確認として記述問題 1 問。対話システムは使わない。traffic.json の after_streak）。出題 1 回ずつを presentations に記録する
#   条件：with（推定あり：理解度に合わせて説明を変える）／without（推定なし）。理解度の推定は両条件で計算して記録する
#   記録：instance/traffic_test.sqlite（参加者・発話・回答・アンケート・操作の記録）
# 起動（traffic_test/app で）：TT_ADMIN_PASSWORD='…' ../../rakuten-env/bin/python server.py   → http://127.0.0.1:5080/
#   TT_PORT（既定 5080。5060・5061 はブラウザが開かない）・TT_HOST（既定 127.0.0.1）
#   TT_FAKE_LLM=1：LLM を呼ばない（決まった返事）／TT_FAKE_MODELS=1：埋め込みモデルも読み込まない（画面の確認用。推定・検索は形だけ）
import sys

sys.dont_write_bytecode = True

import csv
import io
import json
import os
import pathlib
import random
import secrets
import sqlite3
import threading
import time
import zipfile
from datetime import datetime
from functools import wraps
from statistics import mean

from flask import Flask, Response, abort, jsonify, make_response, redirect, render_template, request

APP_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import tt_prompts  # noqa: E402
import tt_chat_guard  # noqa: E402

CFG = json.load(open(APP_DIR / "config.json", encoding="utf-8"))
QUESTIONS_DOC = json.load(open((APP_DIR / CFG["questions"]).resolve(), encoding="utf-8"))
QUESTIONS = QUESTIONS_DOC["questions"]
QIDS = [q["id"] for q in QUESTIONS]
ITEM_VERSION = QUESTIONS_DOC.get("version")  # 回答ごとに記録する（問題を変えたときに、どの版への回答か分かるように）
QUESTIONS_BY_ID = {q["id"]: q for q in QUESTIONS}
# 出題の順番（traffic.json の administration）。連続正解フェーズは 4 択だけ、事後フェーズは決まった順
_ADMIN = QUESTIONS_DOC["administration"]
SEQUENCE = list(_ADMIN["streak_phase"]["sequence"])
STREAK_DIALOGUE = bool(_ADMIN["streak_phase"].get("dialogue_enabled", True))
AFTER = [dict(x) for x in _ADMIN["after_streak"]]
STREAK = {"length": _ADMIN["streak_phase"].get("streak_length", 5), **{k: v for k, v in CFG["streak"].items() if not k.startswith("_")}}
# 選択式の段階の形式（config の streak.format。2026-12-24 から本番は fixed）
#   fixed：正解・不正解に関係なく fixed_count 問で終える（被験者ごとの無作為な順の先頭から。再出題なし）
#   streak：length 問連続正解で終える（2026-12-08 の形式）
FORMAT = os.getenv("TT_FORMAT", CFG["streak"].get("format", "streak"))  # TT_FORMAT は動作確認用。本番では設定しない
if FORMAT == "fixed":
    STREAK["length"] = 10 ** 9  # 連続正解では終えない
    STREAK["max_presentations"] = int(CFG["streak"]["fixed_count"])
SEQUENCE = [q for q in SEQUENCE if q not in set(CFG["streak"].get("exclude_items", []))]
if os.getenv("TT_MAX_MINUTES"):  # 予備実験（エージェント）だけ：時間の上限を変える。本番では設定しない
    STREAK["max_minutes"] = float(os.getenv("TT_MAX_MINUTES"))
# 予備実験（エージェント）だけ：固定の出題数の形式にする。本番では設定しない
if os.getenv("TT_STREAK_LENGTH"):  # 連続正解で終える数（大きくすると連続正解では終わらない）
    STREAK["length"] = int(os.getenv("TT_STREAK_LENGTH"))
if os.getenv("TT_MAX_PRESENTATIONS"):  # 出題数の上限
    STREAK["max_presentations"] = int(os.getenv("TT_MAX_PRESENTATIONS"))
if os.getenv("TT_EXCLUDE_ITEMS"):  # 出さない問題（カンマ区切り）
    SEQUENCE = [q for q in SEQUENCE if q not in set(os.getenv("TT_EXCLUDE_ITEMS").split(","))]
assert all(QUESTIONS_BY_ID[q]["type"] == "choice" for q in SEQUENCE), "連続正解フェーズは選択式だけ"
assert all(x["id"] in QUESTIONS_BY_ID for x in AFTER)
END_REASONS = ("streak_reached", "max_presentations", "max_minutes", "no_candidates")
SURVEY = json.load(open(APP_DIR / "data" / "survey.json", encoding="utf-8"))
DEMO = json.load(open(APP_DIR / "data" / "demo.json", encoding="utf-8"))
DB_PATH = pathlib.Path(os.getenv("TT_DB", APP_DIR / "instance" / "traffic_test.sqlite"))
STAGES = ["instructions", "demo", "test", "survey", "end"]
FAKE_LLM = os.getenv("TT_FAKE_LLM") == "1"
FAKE_MODELS = os.getenv("TT_FAKE_MODELS") == "1"
ADMIN_PASSWORD = os.getenv("TT_ADMIN_PASSWORD", "")
SERVER_VERSION = "tt-server-2026-12-24a"  # 24a：10 問固定の形式（config の streak.format = fixed）・Q16 を出さない／08d：推定 tt-est-2026-12-08b（一般的な語の一覧・複数の語の意味の質問）／08c：問題文・選択肢に出てきた語を専門語彙から除く／d：スマホ対応／e：返事の後始末（元の返事は raw_content）／08a：5 問連続正解の形式と再出題／08b：出題順を被験者ごとに無作為に

app = Flask(__name__, template_folder=str(APP_DIR / "templates"), static_folder=str(APP_DIR / "static"))
app.config["JSON_AS_ASCII"] = False
app.jinja_env.filters["fromjson"] = json.loads

# ---------- データベース ----------
SCHEMA = """
CREATE TABLE IF NOT EXISTS participants (
  id INTEGER PRIMARY KEY, pid TEXT UNIQUE NOT NULL, token TEXT UNIQUE NOT NULL, condition TEXT NOT NULL,
  stage TEXT NOT NULL, q_index INTEGER NOT NULL DEFAULT 0, created_at TEXT, instructions_done_at TEXT,
  demo_done_at TEXT, test_end_at TEXT, survey_done_at TEXT, user_agent TEXT);
CREATE TABLE IF NOT EXISTS condition_plan (pid TEXT PRIMARY KEY, condition TEXT NOT NULL, created_at TEXT);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY, participant_id INTEGER NOT NULL, question_id TEXT, role TEXT NOT NULL, content TEXT NOT NULL,
  created_at TEXT, latency_ms INTEGER, level TEXT, used_level TEXT, estimation TEXT, retrieval TEXT, prompt_version TEXT,
  error TEXT, raw_content TEXT);
CREATE TABLE IF NOT EXISTS answers (
  id INTEGER PRIMARY KEY, participant_id INTEGER NOT NULL, question_id TEXT NOT NULL, answer TEXT NOT NULL,
  elapsed_sec REAL, n_user_messages INTEGER, created_at TEXT, UNIQUE(participant_id, question_id));
CREATE TABLE IF NOT EXISTS survey (
  participant_id INTEGER NOT NULL, item_id TEXT NOT NULL, value TEXT, created_at TEXT, PRIMARY KEY(participant_id, item_id));
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, participant_id INTEGER, type TEXT NOT NULL, question_id TEXT, detail TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS presentations (
  id INTEGER PRIMARY KEY, participant_id INTEGER NOT NULL, seq INTEGER NOT NULL, phase TEXT NOT NULL, question_id TEXT NOT NULL,
  presentation_index INTEGER NOT NULL, is_repeat INTEGER NOT NULL, option_order TEXT, correct_display INTEGER,
  dialogue_enabled INTEGER NOT NULL, shown_at TEXT, answer TEXT, answer_original TEXT, is_correct INTEGER, elapsed_sec REAL,
  n_user_messages INTEGER, answered_at TEXT, streak_after INTEGER, item_version TEXT, UNIQUE(participant_id, seq));
"""
_db_lock = threading.Lock()


def now():
    return datetime.now().isoformat(timespec="milliseconds")


def db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.executescript(SCHEMA)
        # 2026-12-07：回答に問題の版（traffic.json の version）を残す。前からある DB には列を足す（前の回答は空のまま）
        if "item_version" not in [r[1] for r in conn.execute("PRAGMA table_info(answers)")]:
            conn.execute("ALTER TABLE answers ADD COLUMN item_version TEXT")
        # 2026-12-07e：画面に出す前に記号などを取り除くので、LLM の元の返事を残す列を足す（前の返事は空のまま）
        if "raw_content" not in [r[1] for r in conn.execute("PRAGMA table_info(messages)")]:
            conn.execute("ALTER TABLE messages ADD COLUMN raw_content TEXT")
        # 2026-12-08：5 問連続正解の形式。発話に、そのとき出ていた出題（presentations.id）と何回目の出題かを残す。
        #   参加者には、どの形式で解いたか（flow）・今の連続正解数・連続正解フェーズを終えた理由と時刻を残す。前からの行は空のまま（10 問の形式）
        cols = [r[1] for r in conn.execute("PRAGMA table_info(messages)")]
        for c, t in (("presentation_id", "INTEGER"), ("presentation_index", "INTEGER")):
            if c not in cols:
                conn.execute(f"ALTER TABLE messages ADD COLUMN {c} {t}")
        cols = [r[1] for r in conn.execute("PRAGMA table_info(participants)")]
        for c, t in (("flow", "TEXT"), ("streak", "INTEGER NOT NULL DEFAULT 0"), ("streak_end_reason", "TEXT"),
                     ("streak_end_at", "TEXT")):
            if c not in cols:
                conn.execute(f"ALTER TABLE participants ADD COLUMN {c} {t}")


# ---------- モデル（埋め込み・検索・推定・LLM） ----------
class Models:
    def __init__(self):
        import tt_models
        self.embedder = tt_models.FakeEmbedder() if FAKE_MODELS else tt_models.PlamoEmbedder()
        self.retriever = None if FAKE_MODELS else tt_models.Retriever(
            CFG["rag_db"], self.embedder, CFG["search"]["top_k"], CFG["search"]["min_similarity"], CFG["search"]["neighbor_chunks"])
        import tt_estimation
        self.estimator = tt_estimation.Estimator(self.embedder)
        self.llm = tt_models.LLM(CFG["llm_model"], CFG["temperature"], CFG["max_tokens"], fake=FAKE_LLM)
        self.lock = threading.Lock()  # 埋め込み・推定は 1 つずつ


MODELS = None


# ---------- 参加者 ----------
def current_participant():
    tok = request.cookies.get("tt_token")
    if not tok:
        return None
    with db() as conn:
        return conn.execute("SELECT * FROM participants WHERE token = ?", (tok,)).fetchone()


def need_participant(f):
    @wraps(f)
    def wrap(*a, **kw):
        p = current_participant()
        if p is None:
            return jsonify({"error": "no_session"}), 401
        return f(p, *a, **kw)
    return wrap


def assign_condition(conn, pid):
    row = conn.execute("SELECT condition FROM condition_plan WHERE pid = ?", (pid,)).fetchone()
    if row:
        return row["condition"]
    counts = {c: 0 for c in CFG["conditions"]}
    for r in conn.execute("SELECT condition, COUNT(*) n FROM participants GROUP BY condition"):
        if r["condition"] in counts:
            counts[r["condition"]] = r["n"]
    least = min(counts.values())
    return random.choice([c for c, n in counts.items() if n == least])  # 人数の少ない条件へ（同じなら無作為）


def log_event(pid_row, type_, qid=None, detail=None):
    with _db_lock, db() as conn:
        conn.execute("INSERT INTO events (participant_id, type, question_id, detail, created_at) VALUES (?,?,?,?,?)",
                     (pid_row["id"] if pid_row else None, type_, qid, detail, now()))


def public_question(q, pres=None):
    """画面に送る問題。出題（pres）があれば、選択肢をその出題の順番に並べ、対話の可否も出題に合わせる"""
    out = {k: q.get(k) for k in ("id", "type", "dialogue_enabled", "text", "conditions", "options")}
    if pres:
        out["dialogue_enabled"] = bool(pres["dialogue_enabled"])
        if pres["option_order"]:
            out["options"] = [q["options"][i] for i in json.loads(pres["option_order"])]
    return out


# ---------- 出題（連続正解フェーズ → 事後フェーズ） ----------
# 連続正解フェーズ：SEQUENCE を 1 回ずつ（順番は被験者ごとに無作為。sequence_for）。使い切ったら再出題（間隔 min_gap 問以上・1 問 max_repeats 回まで。
#   優先順は ①最後に出したとき不正解だった問題 ②その中で最後に出したのが古いもの ③なければ正解した問題で最後に出したのが古いもの。
#   間隔を満たす問題がなければ、回数の上限内で最後に出したのが最も古い問題。それもなければ終える）
# 再出題では選択肢を並べ替える（シードは 被験者 ID・問題・何回目か。同じ被験者なら同じ並び）。再出題も連続正解に数え、is_repeat を記録する
EXCLUDED_LABEL = {"seen_user": "前の質問", "seen_assistant": "前の応答", "seen_question": "問題文", "asked": "意味を質問"}


def excluded_label(reasons: str) -> str:
    return "・".join(EXCLUDED_LABEL.get(r, r) for r in (reasons or "").split("+"))


def question_text_for_estimation(q) -> str:
    """専門語彙から除く語を探すための問題文（本文・条件・選択肢）。推定にだけ使い、LLM には渡さない"""
    parts = [q.get("text") or ""]
    for x in (q.get("conditions") or []) + (q.get("options") or []):
        parts.append(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False))
    return "\n".join(parts)


def presentations_of(conn, participant_id):
    return [dict(r) for r in conn.execute("SELECT * FROM presentations WHERE participant_id = ? ORDER BY seq", (participant_id,))]


def current_presentation(conn, participant_id):
    r = conn.execute("SELECT * FROM presentations WHERE participant_id = ? AND answered_at IS NULL ORDER BY seq DESC LIMIT 1",
                     (participant_id,)).fetchone()
    return dict(r) if r else None


def option_order_for(pid, qid, k, previous):
    """k 回目の出題の選択肢の順番（元の選択肢の 0 から始まる番号の並び）。初回は元の順番、再出題は前回と違う並びにする"""
    order = list(range(len(QUESTIONS_BY_ID[qid]["options"])))
    if k <= 1:
        return order
    rng = random.Random(f"{pid}|{qid}|{k}")
    for _ in range(50):
        rng.shuffle(order)
        if order != previous:
            break
    return order


def add_presentation(conn, p, qid, phase, is_repeat, dialogue):
    rows = presentations_of(conn, p["id"])
    k = 1 + sum(1 for r in rows if r["question_id"] == qid)
    order = correct_display = None
    if QUESTIONS_BY_ID[qid]["type"] == "choice":
        prev = next((json.loads(r["option_order"]) for r in reversed(rows) if r["question_id"] == qid and r["option_order"]), None)
        order = option_order_for(p["pid"], qid, k, prev)
        correct_display = order.index(int(answer_key()[qid]["correct"]) - 1) + 1
    conn.execute("""INSERT INTO presentations (participant_id, seq, phase, question_id, presentation_index, is_repeat, option_order,
                    correct_display, dialogue_enabled, shown_at, item_version) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                 (p["id"], len(rows) + 1, phase, qid, k, int(bool(is_repeat)), json.dumps(order) if order else None,
                  correct_display, int(bool(dialogue)), now(), ITEM_VERSION))
    conn.execute("UPDATE participants SET q_index = ? WHERE id = ?", (len(rows), p["id"]))


def current_streak(rows):
    n = 0
    for r in reversed([r for r in rows if r["phase"] == "streak" and r["answered_at"]]):
        if not r["is_correct"]:
            break
        n += 1
    return n


def sequence_for(pid):
    """連続正解フェーズで出す順番。config の streak.random_order が true なら、被験者 ID から決まる無作為な順（同じ ID なら同じ順）"""
    order = list(SEQUENCE)
    if STREAK.get("random_order"):
        random.Random(f"{order_key(pid)}|order").shuffle(order)
    return order


def order_key(pid):
    """出題順を決める鍵。予備実験（エージェント）だけ、環境変数 TT_ORDER_KEY_SEP を設定すると、ID のその文字より前を鍵にする
    （例：「-」なら P01-w と P01-o が同じ順になる。同じ人物設定を両条件で比べるため）。本番では設定しないので ID そのもの"""
    sep = os.getenv("TT_ORDER_KEY_SEP")
    return pid.split(sep)[0] if sep and sep in pid else pid


def next_streak_item(pid, test_start, rows):
    """連続正解フェーズで次に出す問題 (問題 ID, 再出題か)。終えるときは (None, 理由)"""
    st = [r for r in rows if r["phase"] == "streak"]
    if current_streak(rows) >= STREAK["length"]:
        return None, "streak_reached"
    if len(st) >= STREAK["max_presentations"]:
        return None, "max_presentations"
    if test_start and (datetime.now() - datetime.fromisoformat(test_start)).total_seconds() >= STREAK["max_minutes"] * 60:
        return None, "max_minutes"
    shown = {r["question_id"] for r in st}
    for qid in sequence_for(pid):
        if qid not in shown:
            return (qid, False), None
    n, info = len(st), {}
    for pos, r in enumerate(st, 1):
        info[r["question_id"]] = {"count": info.get(r["question_id"], {}).get("count", 0) + 1, "last": pos, "wrong": not r["is_correct"]}
    eligible = [q for q in SEQUENCE if info[q]["count"] < STREAK["max_repeats"]]
    gap_ok = [q for q in eligible if n - info[q]["last"] >= STREAK["min_gap"]]
    by_last = lambda qs: sorted(qs, key=lambda q: info[q]["last"])  # noqa: E731  最後に出したのが古い順
    for group in ([q for q in gap_ok if info[q]["wrong"]], [q for q in gap_ok if not info[q]["wrong"]],
                  [q for q in eligible if n - info[q]["last"] >= 1]):
        if group:
            return (by_last(group)[0], True), None
    return None, "no_candidates"


def advance_presentation(conn, p):
    """回答を記録したあとに呼ぶ（_db_lock の中）。次の出題を作り、移る画面（test か survey）を返す"""
    rows = presentations_of(conn, p["id"])
    if rows[-1]["phase"] == "streak":
        conn.execute("UPDATE participants SET streak = ? WHERE id = ?", (current_streak(rows), p["id"]))
        nxt, reason = next_streak_item(p["pid"], p["demo_done_at"], rows)
        if nxt:
            add_presentation(conn, p, nxt[0], "streak", nxt[1], STREAK_DIALOGUE)
            return "test"
        conn.execute("UPDATE participants SET streak_end_reason = ?, streak_end_at = ? WHERE id = ?", (reason, now(), p["id"]))
        conn.execute("INSERT INTO events (participant_id, type, question_id, detail, created_at) VALUES (?,?,?,?,?)",
                     (p["id"], "streak_end", rows[-1]["question_id"], reason, now()))
    done_after = sum(1 for r in rows if r["phase"] == "after")
    if done_after < len(AFTER):
        a = AFTER[done_after]
        add_presentation(conn, p, a["id"], "after", False, a.get("dialogue_enabled", QUESTIONS_BY_ID[a["id"]]["dialogue_enabled"]))
        return "test"
    conn.execute("UPDATE participants SET stage = 'survey', test_end_at = ? WHERE id = ?", (now(), p["id"]))
    return "survey"


def public_survey():
    return {"scale": SURVEY["scale"],
            "items": [{"id": i["id"], "text": i["text"]} for i in SURVEY["items"]],
            "choices": [{"id": i["id"], "text": i["text"], "options": i["options"]} for i in SURVEY["choices"]],
            "free": [{"id": i["id"], "text": i["text"], "required": i.get("required", False)} for i in SURVEY["free"]]}


# ---------- 画面 ----------
@app.get("/")
def index():
    return render_template("index.html", title=CFG["title"], start_controls="two", version=SERVER_VERSION)


@app.post("/api/start")
def api_start():
    body = request.json or {}
    pid = body.get("participant_id", "").strip()
    start_button = body.get("start_button")
    if start_button is not None and start_button not in ("left", "right"):
        return jsonify({"error": "開始ボタンを押してください"}), 400
    if not pid or len(pid) > 40 or any(c in pid for c in "<>\"'&"):
        return jsonify({"error": "被験者 ID を正しく入力してください（40 文字まで）"}), 400
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM participants WHERE pid = ?", (pid,)).fetchone()
        resumed = row is not None
        if row is None:
            condition = {"left": "without", "right": "with"}.get(start_button)
            if condition is None:
                condition = assign_condition(conn, pid)
            tok = secrets.token_urlsafe(24)
            conn.execute("""INSERT INTO participants (pid, token, condition, stage, created_at, user_agent, flow)
                            VALUES (?,?,?,?,?,?,?)""", (pid, tok, condition, "instructions", now(),
                                                         request.headers.get("User-Agent", "")[:300], FORMAT))
            row = conn.execute("SELECT * FROM participants WHERE pid = ?", (pid,)).fetchone()
    log_event(row, "resume" if resumed else "start", detail=start_button or "")
    resp = make_response(jsonify({"ok": True, "resumed": resumed, "stage": row["stage"]}))
    resp.set_cookie("tt_token", row["token"], httponly=True, samesite="Lax", max_age=60 * 60 * 12)
    return resp


@app.get("/api/state")
@need_participant
def api_state(p):
    out = {"participant_id": p["pid"], "stage": p["stage"], "instructions": QUESTIONS_DOC.get("instructions", {}),
           "format": FORMAT, "fixed_count": STREAK["max_presentations"] if FORMAT == "fixed" else None,
           "streak_length": STREAK["length"], "n_after": len(AFTER),
           "n_after_dialogue": sum(1 for a in AFTER if a.get("dialogue_enabled", QUESTIONS_BY_ID[a["id"]]["dialogue_enabled"])),
           "n_after_free": sum(1 for a in AFTER if QUESTIONS_BY_ID[a["id"]]["type"] == "free_text"),
           "show_feedback": bool(STREAK["show_feedback"])}
    if p["stage"] == "demo":
        out["demo"] = {k: DEMO[k] for k in ("question", "sample_question", "steps")}
    if p["stage"] == "test":
        with db() as conn:
            cur = current_presentation(conn, p["id"])
            out["messages"] = [dict(r) for r in conn.execute(
                """SELECT m.question_id, m.role, m.content, pr.seq FROM messages m LEFT JOIN presentations pr ON pr.id = m.presentation_id
                   WHERE m.participant_id = ? AND m.error IS NULL ORDER BY m.id""", (p["id"],))]
        if cur is None:
            return jsonify({"error": "no_presentation", "stage": p["stage"]}), 409
        out["index"] = cur["seq"] - 1
        out["presentation_id"] = cur["id"]
        out["phase"] = cur["phase"]
        out["question"] = public_question(QUESTIONS_BY_ID[cur["question_id"]], cur)
        after_pos = None
        if cur["phase"] == "after":
            after_pos = [a["id"] for a in AFTER].index(cur["question_id"])
        out["first_after"] = after_pos == 0
        out["is_last"] = after_pos == len(AFTER) - 1
        if STREAK["show_streak"]:
            out["streak"] = p["streak"]
    if p["stage"] == "survey":
        out["survey"] = public_survey()
    return jsonify(out)


@app.post("/api/advance")
@need_participant
def api_advance(p):
    """説明 → デモ → 本番 の順に進む（戻れない）"""
    to = (request.json or {}).get("to")
    allowed = {("instructions", "demo"): "instructions_done_at", ("demo", "test"): "demo_done_at"}
    col = allowed.get((p["stage"], to))
    if not col:
        return jsonify({"error": "bad_transition", "stage": p["stage"]}), 409
    with _db_lock, db() as conn:
        conn.execute(f"UPDATE participants SET stage = ?, {col} = ?, flow = ? WHERE id = ?", (to, now(), FORMAT, p["id"]))
        if to == "test" and not presentations_of(conn, p["id"]):  # 本番の最初の問題（連続正解フェーズの 1 問目）
            add_presentation(conn, p, sequence_for(p["pid"])[0], "streak", False, STREAK_DIALOGUE)
    log_event(p, "advance", detail=to)
    return jsonify({"ok": True, "stage": to})


@app.post("/api/demo_chat")
@need_participant
def api_demo_chat(p):
    if p["stage"] != "demo":
        return jsonify({"error": "bad_stage"}), 409
    msg = ((request.json or {}).get("message") or "").strip()[:CFG["max_message_chars"]]
    log_event(p, "demo_chat", "DEMO", msg)
    time.sleep(1.2)  # 返事を待つ感じをつかんでもらう
    return jsonify({"reply": DEMO["reply"]})


@app.post("/api/chat")
@need_participant
def api_chat(p):
    body = request.json or {}
    msg = (body.get("message") or "").strip()
    qid = body.get("question_id")
    with db() as conn:
        cur = current_presentation(conn, p["id"]) if p["stage"] == "test" else None
    if cur is None or qid != cur["question_id"]:
        return jsonify({"error": "bad_stage"}), 409
    q = QUESTIONS_BY_ID[qid]
    if not cur["dialogue_enabled"]:
        return jsonify({"error": "dialogue_disabled"}), 409
    if not msg:
        return jsonify({"error": "empty"}), 400
    if len(msg) > CFG["max_message_chars"]:
        return jsonify({"error": f"質問は {CFG['max_message_chars']} 文字までにしてください"}), 400
    reason = tt_chat_guard.rejection_reason(msg, q)
    if reason:
        log_event(p, "chat_rejected", qid, reason)
        return jsonify({"error": tt_chat_guard.HINTS[reason]}), 422
    t0 = time.time()
    with db() as conn:
        previous = conn.execute(
            "SELECT role, content, question_id FROM messages WHERE participant_id = ? AND error IS NULL ORDER BY id",
            (p["id"],)).fetchall()
    hist = []
    skip_turn = False
    for row in previous:
        if row["role"] == "user":
            old_question = QUESTIONS_BY_ID.get(row["question_id"])
            skip_turn = bool(old_question and tt_chat_guard.rejection_reason(row["content"], old_question))
        if not skip_turn and row["content"] != tt_chat_guard.LEGACY_CHOICE_HINT:
            hist.append(dict(row))
    prior_user = [h["content"] for h in hist if h["role"] == "user"]
    prior_asst = [h["content"] for h in hist if h["role"] == "assistant"]
    # 2026-12-08：これまでに出題された問題（今の問題を含む）の問題文・選択肢に出てきた語も、専門語彙から除く
    with db() as conn:
        shown_ids = list(dict.fromkeys(r["question_id"] for r in presentations_of(conn, p["id"]) if r["seq"] <= cur["seq"]))
    seen_questions = [question_text_for_estimation(QUESTIONS_BY_ID[i]) for i in shown_ids if i in QUESTIONS_BY_ID]
    with MODELS.lock:
        vec = MODELS.embedder.encode(msg)
        est = MODELS.estimator.estimate(msg, vec, prior_user, prior_asst, seen_questions)
    retrieval = {"hits": [], "papers": [], "top_similarity": 0}
    if MODELS.retriever:
        retrieval = MODELS.retriever.search(msg, vec)
    used_level = est["level"] if p["condition"] == "with" else None
    err, reply, raw = None, None, None
    try:
        messages = tt_prompts.build_messages(msg, hist, retrieval["papers"], used_level)
        raw = MODELS.llm.chat(messages)
        reply = tt_prompts.clean_reply(raw) or raw  # Markdown・LaTeX の記号と資料の番号を取り除いて画面に出す
    except Exception as e:  # 返事を作れなかったとき：記録して、参加者には送り直してもらう
        err = str(e)[:500]
    latency = int((time.time() - t0) * 1000)
    ret_log = {"top_similarity": retrieval["top_similarity"], "hits": retrieval["hits"],
               "papers": [{"pdf_name": x["pdf_name"], "chunk_ids": [c["id"] for c in x["chunks"]]} for x in retrieval["papers"]]}
    with _db_lock, db() as conn:
        conn.execute("""INSERT INTO messages (participant_id, question_id, role, content, created_at, level, used_level,
                        estimation, retrieval, prompt_version, error, presentation_id, presentation_index)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                     (p["id"], qid, "user", msg, now(), est["level"], used_level, json.dumps(est, ensure_ascii=False),
                      json.dumps(ret_log, ensure_ascii=False), tt_prompts.VERSION, err, cur["id"], cur["presentation_index"]))
        if reply is not None:
            conn.execute("""INSERT INTO messages (participant_id, question_id, role, content, created_at, latency_ms,
                            level, used_level, prompt_version, raw_content, presentation_id, presentation_index)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                         (p["id"], qid, "assistant", reply, now(), latency, est["level"], used_level, tt_prompts.VERSION,
                          raw if raw != reply else None, cur["id"], cur["presentation_index"]))
    if reply is None:
        return jsonify({"error": "返事を作れませんでした。少し待ってから、もう一度送ってください。"}), 503
    return jsonify({"reply": reply})


@app.post("/api/answer")
@need_participant
def api_answer(p):
    body = request.json or {}
    qid = body.get("question_id")
    with db() as conn:
        cur = current_presentation(conn, p["id"]) if p["stage"] == "test" else None
    if cur is None or qid != cur["question_id"] or body.get("presentation_id", cur["id"]) != cur["id"]:
        return jsonify({"error": "bad_stage"}), 409
    q = QUESTIONS_BY_ID[qid]
    ans = body.get("answer")
    original = is_correct = None
    if q["type"] == "choice":
        if not isinstance(ans, int) or isinstance(ans, bool) or not 1 <= ans <= len(q["options"]):
            return jsonify({"error": "選択肢を一つ選んでください"}), 400
        order = json.loads(cur["option_order"])
        original = order[ans - 1] + 1  # 画面の番号 → 元の選択肢の番号
        is_correct = int(original == int(answer_key()[qid]["correct"]))
        ans = str(ans)
    else:
        ans = (ans or "").strip() if isinstance(ans, str) else ""
        if not ans:
            return jsonify({"error": "回答を書いてください"}), 400
        ans = ans[:3000]
    elapsed = body.get("elapsed_sec")
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool):
        elapsed = (datetime.now() - datetime.fromisoformat(cur["shown_at"])).total_seconds()
    with _db_lock, db() as conn:
        done = conn.execute("UPDATE presentations SET answered_at = ? WHERE id = ? AND answered_at IS NULL", (now(), cur["id"])).rowcount
        if not done:  # 二重に送られたとき
            return jsonify({"error": "bad_stage"}), 409
        n = conn.execute("SELECT COUNT(*) FROM messages WHERE presentation_id = ? AND role = 'user'", (cur["id"],)).fetchone()[0]
        conn.execute("""UPDATE presentations SET answer = ?, answer_original = ?, is_correct = ?, elapsed_sec = ?, n_user_messages = ?
                        WHERE id = ?""", (ans, None if original is None else str(original), is_correct, float(elapsed), n, cur["id"]))
        if cur["phase"] == "streak":
            rows = presentations_of(conn, p["id"])
            conn.execute("UPDATE presentations SET streak_after = ? WHERE id = ?", (current_streak(rows), cur["id"]))
        fresh = conn.execute("SELECT * FROM participants WHERE id = ?", (p["id"],)).fetchone()
        stage = advance_presentation(conn, fresh)
    out = {"ok": True, "stage": stage}
    if STREAK["show_feedback"] and is_correct is not None:
        out["result"] = "correct" if is_correct else "incorrect"  # 正しい選択肢・解説は返さない
    if STREAK["show_streak"] and cur["phase"] == "streak":
        with db() as conn:
            out["streak"] = current_streak(presentations_of(conn, p["id"]))
    return jsonify(out)


@app.post("/api/survey")
@need_participant
def api_survey(p):
    if p["stage"] != "survey":
        return jsonify({"error": "bad_stage"}), 409
    resp = (request.json or {}).get("responses") or {}
    lo, hi = SURVEY["scale"]["min"], SURVEY["scale"]["max"]
    rows = []
    for it in SURVEY["items"]:
        v = resp.get(it["id"])
        if not isinstance(v, int) or not lo <= v <= hi:
            return jsonify({"error": "すべての項目に答えてください", "item": it["id"]}), 400
        rows.append((it["id"], str(v)))
    for it in SURVEY["choices"]:
        v = resp.get(it["id"])
        if v not in it["options"]:
            return jsonify({"error": "すべての項目に答えてください", "item": it["id"]}), 400
        rows.append((it["id"], v))
    for it in SURVEY["free"]:
        v = (resp.get(it["id"]) or "").strip()[:3000] if isinstance(resp.get(it["id"]), str) else ""
        if it.get("required") and not v:
            return jsonify({"error": "すべての項目に答えてください", "item": it["id"]}), 400
        rows.append((it["id"], v))
    with _db_lock, db() as conn:
        conn.executemany("INSERT OR REPLACE INTO survey (participant_id, item_id, value, created_at) VALUES (?,?,?,?)",
                         [(p["id"], i, v, now()) for i, v in rows])
        conn.execute("UPDATE participants SET stage = 'end', survey_done_at = ? WHERE id = ?", (now(), p["id"]))
    return jsonify({"ok": True, "stage": "end"})


EVENT_TYPES = {"question_shown", "paste", "copy_blocked", "hidden", "visible", "demo_step", "demo_choose", "demo_restart",
               "no_dialogue_notice", "confirm_cancel", "reload", "feedback_shown", "after_notice"}


@app.post("/api/event")
@need_participant
def api_event(p):
    b = request.json or {}
    t = b.get("type")
    if t not in EVENT_TYPES:
        return jsonify({"error": "bad_type"}), 400
    detail = "" if t == "paste" else str(b.get("detail") or "")[:1000]
    log_event(p, t, b.get("question_id"), detail)
    return jsonify({"ok": True})


# ---------- 管理者画面 ----------
def need_admin(f):
    @wraps(f)
    def wrap(*a, **kw):
        if not ADMIN_PASSWORD:
            abort(403, "TT_ADMIN_PASSWORD を設定して起動してください")
        auth = request.authorization
        if not auth or not secrets.compare_digest(auth.password or "", ADMIN_PASSWORD):
            return Response("管理者のパスワードが必要です", 401, {"WWW-Authenticate": 'Basic realm="traffic_test admin"'})
        return f(*a, **kw)
    return wrap


def answer_key():
    return json.load(open((APP_DIR / CFG["answer_key"]).resolve(), encoding="utf-8"))["answers"]


def participant_rows(conn):
    """参加者の一覧。flow が streak の参加者は出題（presentations）から、前からの 10 問の形式の参加者は answers から数える"""
    key = answer_key()
    ps = [dict(r) for r in conn.execute("SELECT * FROM participants ORDER BY id")]
    for p in ps:
        p["n_messages"] = conn.execute("SELECT COUNT(*) FROM messages WHERE participant_id = ? AND role = 'user'", (p["id"],)).fetchone()[0]
        pres = [r for r in presentations_of(conn, p["id"]) if r["answered_at"]]
        if p.get("flow") in ("streak", "fixed"):
            st = [r for r in pres if r["phase"] == "streak"]
            p["n_answers"] = len(pres)
            p["n_streak"] = len(st)
            p["n_correct"] = sum(1 for r in st if r["is_correct"])
            p["n_repeat"] = sum(1 for r in st if r["is_repeat"])
            p["progress"] = f"{len(pres) + 1} 問目" if p["stage"] == "test" else ""
        else:
            ans = {r["question_id"]: r["answer"] for r in conn.execute("SELECT * FROM answers WHERE participant_id = ?", (p["id"],))}
            p["n_answers"] = len(ans)
            p["n_streak"] = p["n_repeat"] = None
            p["n_correct"] = sum(1 for q in ans if QUESTIONS_BY_ID.get(q, {}).get("type") == "choice" and ans[q] == str(key[q]["correct"]))
            p["progress"] = f"{p['q_index'] + 1} 問目（10 問の形式）" if p["stage"] == "test" else "10 問の形式"
    return ps


def experiment_summary(conn, participants):
    """条件別・問題別の集計。5 問連続正解の形式（flow = streak）で、問題を最後まで解いた参加者が対象"""
    done = {p["id"]: p for p in participants if p.get("flow") in ("streak", "fixed") and p["test_end_at"]}
    groups, question_stats = [], []
    pres = [r for pid in done for r in presentations_of(conn, pid) if r["answered_at"]]
    for condition in CFG["conditions"]:
        group = [p for p in participants if p["condition"] == condition and p.get("flow") in ("streak", "fixed")]
        completed = [p for p in group if p["id"] in done]
        ids = {p["id"] for p in completed}
        rows = [r for r in pres if r["participant_id"] in ids]
        first = [r for r in rows if r["phase"] == "streak" and not r["is_repeat"]]
        d = conn.execute(f"""
            SELECT COUNT(CASE WHEN role = 'user' AND level = '低' THEN 1 END) AS low,
                   COUNT(CASE WHEN role = 'user' AND level = '中' THEN 1 END) AS medium,
                   COUNT(CASE WHEN role = 'user' AND level = '高' THEN 1 END) AS high,
                   COUNT(CASE WHEN role = 'user' AND error IS NOT NULL THEN 1 END) AS errors,
                   AVG(CASE WHEN role = 'assistant' THEN latency_ms END) AS mean_latency_ms
            FROM messages WHERE participant_id IN ({",".join("?" * len(ids)) or "NULL"})""", tuple(ids)).fetchone()
        groups.append({
            "condition": condition, "registered": len(group), "completed": len(completed),
            "survey_done": sum(bool(p["survey_done_at"]) for p in group),
            **{f"end_{r}": sum(1 for p in completed if p["streak_end_reason"] == r) for r in END_REASONS},
            "mean_streak_presentations": mean(p["n_streak"] for p in completed) if completed else None,
            "mean_repeats": mean(p["n_repeat"] for p in completed) if completed else None,
            "first_try_accuracy": (sum(1 for r in first if r["is_correct"]) / len(first)) if first else None,
            **dict(d),
        })
        for qid in SEQUENCE + [a["id"] for a in AFTER]:
            qr = [r for r in rows if r["question_id"] == qid]
            f1 = [r for r in qr if not r["is_repeat"]]
            rp = [r for r in qr if r["is_repeat"]]
            choice = QUESTIONS_BY_ID[qid]["type"] == "choice"
            question_stats.append({
                "condition": condition, "question": qid, "n": len(f1),
                "correct": sum(1 for r in f1 if r["is_correct"]) if choice else None,
                "n_repeat": len(rp), "correct_repeat": sum(1 for r in rp if r["is_correct"]) if choice else None,
                "mean_time": mean(r["elapsed_sec"] for r in f1) if f1 else None,
                "mean_messages": mean(r["n_user_messages"] for r in f1) if f1 else None,
            })
    return groups, question_stats


@app.get("/admin")
@need_admin
def admin():
    with db() as conn:
        conn.execute("BEGIN")
        plan = [dict(r) for r in conn.execute("SELECT * FROM condition_plan ORDER BY pid")]
        participants = participant_rows(conn)
        groups, question_stats = experiment_summary(conn, participants)
    selected = request.args.get("condition", "")
    visible = [p for p in participants if p["condition"] == selected] if selected in CFG["conditions"] else participants
    return render_template("admin.html", participants=visible, plan=plan, conditions=CFG["conditions"],
                           selected=selected, groups=groups, question_stats=question_stats,
                           streak=STREAK, fmt=FORMAT, n_items=len(SEQUENCE), end_reasons=END_REASONS, version=SERVER_VERSION,
                           fake={"llm": FAKE_LLM, "models": FAKE_MODELS})


@app.post("/admin/plan")
@need_admin
def admin_plan():
    pid, cond = request.form.get("pid", "").strip(), request.form.get("condition")
    if pid and cond in CFG["conditions"]:
        with _db_lock, db() as conn:
            conn.execute("INSERT OR REPLACE INTO condition_plan (pid, condition, created_at) VALUES (?,?,?)", (pid, cond, now()))
            # まだ本番を始めていない参加者は条件を替える
            conn.execute("UPDATE participants SET condition = ? WHERE pid = ? AND stage IN ('instructions', 'demo')", (cond, pid))
    elif pid and cond == "delete":
        with _db_lock, db() as conn:
            conn.execute("DELETE FROM condition_plan WHERE pid = ?", (pid,))
    return redirect("/admin")


@app.get("/admin/p/<pid>")
@need_admin
def admin_participant(pid):
    key = answer_key()
    with db() as conn:
        p = conn.execute("SELECT * FROM participants WHERE pid = ?", (pid,)).fetchone()
        if not p:
            abort(404)
        msgs = [dict(r) for r in conn.execute("SELECT * FROM messages WHERE participant_id = ? ORDER BY id", (p["id"],))]
        ans = {r["question_id"]: dict(r) for r in conn.execute("SELECT * FROM answers WHERE participant_id = ?", (p["id"],))}
        pres = presentations_of(conn, p["id"])
        sv = {r["item_id"]: r["value"] for r in conn.execute("SELECT * FROM survey WHERE participant_id = ?", (p["id"],))}
        evs = [dict(r) for r in conn.execute("SELECT * FROM events WHERE participant_id = ? ORDER BY id", (p["id"],))]
    for r in pres:  # 画面に出した順の選択肢と、選んだ選択肢の文
        q = QUESTIONS_BY_ID[r["question_id"]]
        r["type"] = q["type"]
        r["correct_original"] = key[r["question_id"]].get("correct")
        if r["option_order"] and r["answer"]:
            r["answer_text"] = q["options"][int(r["answer_original"]) - 1]
    for m in msgs:
        if m["estimation"]:
            e = json.loads(m["estimation"])
            mk = e["sentence"].get("mask") or {}
            masked = (f"（文章難易度は「{mk['masked_input']}」で計算。伏せる前 {mk['score_without_mask']:.2f}）"
                      if mk.get("replaced") else "")
            m["est_summary"] = (f"文章 {e['sentence']['score']:.2f}{masked}・専門語彙 {e['vocab']['score']:.2f} → {e['level']}　語："
                                + "、".join(f"{t['term']}={t['value']}" + (f"（除外：{excluded_label(t['excluded'])}）" if t.get("excluded") else "") for t in e["vocab"]["terms"]))
        if m["retrieval"]:
            r = json.loads(m["retrieval"])
            m["ret_summary"] = f"最大類似度 {r['top_similarity']}・" + "、".join(x["pdf_name"] for x in r["papers"])
    items = SURVEY["items"] + SURVEY["choices"] + SURVEY["free"]
    legacy_questions = [q for q in QUESTIONS if q["id"] in ans]  # 10 問の形式の参加者は、答えた問題だけ並べる
    return render_template("admin_participant.html", p=dict(p), msgs=msgs, questions=legacy_questions, ans=ans, key=key, pres=pres,
                           survey=[(i, sv.get(i["id"])) for i in items], events=evs, conditions=CFG["conditions"])


def csv_response(name, header, rows):
    buf = io.StringIO()
    buf.write("﻿")
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=traffic_test_{name}_{datetime.now():%Y%m%d_%H%M}.csv"})


@app.get("/admin/export/<name>.csv")
@need_admin
def admin_export(name):
    with db() as conn:
        conn.execute("BEGIN")
        return export_csv(conn, name)


@app.get("/admin/export/all.zip")
@need_admin
def admin_export_all():
    buf = io.BytesIO()
    with db() as conn, zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        conn.execute("BEGIN")
        for name in ("participants", "presentations", "answers", "messages", "survey", "events", "condition_summary", "question_summary"):
            archive.writestr(f"{name}.csv", export_csv(conn, name).get_data())
    return Response(buf.getvalue(), mimetype="application/zip", headers={
        "Content-Disposition": f"attachment; filename=traffic_test_{datetime.now():%Y%m%d_%H%M}.zip",
    })


def export_csv(conn, name):
    key = answer_key()
    if name in ("condition_summary", "question_summary"):
        groups, questions = experiment_summary(conn, participant_rows(conn))
        if name == "condition_summary":
            rows = groups
            cols = ["condition", "registered", "completed", "survey_done", *[f"end_{r}" for r in END_REASONS],
                    "mean_streak_presentations", "mean_repeats", "first_try_accuracy",
                    "low", "medium", "high", "errors", "mean_latency_ms"]
        else:
            rows = questions
            cols = ["condition", "question", "n", "correct", "n_repeat", "correct_repeat", "mean_time", "mean_messages"]
        return csv_response(name, cols, [[r[c] for c in cols] for r in rows])
    if name == "participants":
        ps = participant_rows(conn)
        cols = ["pid", "condition", "flow", "stage", "q_index", "created_at", "instructions_done_at", "demo_done_at", "streak_end_at",
                "streak_end_reason", "streak", "test_end_at", "survey_done_at", "n_answers", "n_streak", "n_repeat", "n_correct", "n_messages"]
        return csv_response(name, cols, [[p[c] for c in cols] for p in ps])
    if name == "presentations":
        rows = conn.execute("""SELECT p.pid, p.condition, r.* FROM presentations r JOIN participants p ON p.id = r.participant_id
                               ORDER BY p.id, r.seq""").fetchall()
        cols = ["pid", "condition", "seq", "phase", "question_id", "type", "presentation_index", "is_repeat", "dialogue_enabled",
                "option_order", "answer", "answer_original", "correct_display", "correct_original", "is_correct", "streak_after",
                "elapsed_sec", "n_user_messages", "shown_at", "answered_at", "item_version", "presentation_id"]
        out = []
        for r in rows:
            q = QUESTIONS_BY_ID[r["question_id"]]
            order = json.loads(r["option_order"]) if r["option_order"] else None
            out.append([r["pid"], r["condition"], r["seq"], r["phase"], r["question_id"], q["type"], r["presentation_index"],
                        r["is_repeat"], r["dialogue_enabled"], " ".join(str(i + 1) for i in order) if order else "",
                        r["answer"] or "", r["answer_original"] or "", r["correct_display"] or "",
                        key[r["question_id"]].get("correct") or "", "" if r["is_correct"] is None else bool(r["is_correct"]),
                        "" if r["streak_after"] is None else r["streak_after"], r["elapsed_sec"], r["n_user_messages"],
                        r["shown_at"], r["answered_at"] or "", r["item_version"] or "", r["id"]])
        return csv_response(name, cols, out)
    if name == "answers":  # 10 問の形式（2026-12-07 まで）の回答
        rows = conn.execute("""SELECT p.pid, p.condition, a.* FROM answers a JOIN participants p ON p.id = a.participant_id
                               ORDER BY p.id, a.id""").fetchall()
        qtype = {q["id"]: q["type"] for q in QUESTIONS}
        out = []
        for r in rows:
            correct = key[r["question_id"]]["correct"]
            ok = (r["answer"] == str(correct)) if qtype[r["question_id"]] == "choice" else ""
            out.append([r["pid"], r["condition"], r["question_id"], qtype[r["question_id"]], r["answer"],
                        correct if qtype[r["question_id"]] == "choice" else "", ok, r["elapsed_sec"], r["n_user_messages"], r["created_at"],
                        r["item_version"] or ""])
        return csv_response(name, ["pid", "condition", "question_id", "type", "answer", "correct", "is_correct", "elapsed_sec",
                                   "n_user_messages", "created_at", "item_version"], out)
    if name == "messages":
        rows = conn.execute("""SELECT p.pid, p.condition, m.*, pr.seq FROM messages m JOIN participants p ON p.id = m.participant_id
                               LEFT JOIN presentations pr ON pr.id = m.presentation_id ORDER BY m.id""").fetchall()
        out = []
        for r in rows:
            e = json.loads(r["estimation"]) if r["estimation"] else None
            ret = json.loads(r["retrieval"]) if r["retrieval"] else None
            out.append([r["pid"], r["condition"], r["question_id"], r["role"], r["content"], r["created_at"], r["latency_ms"],
                        r["level"], r["used_level"], e["sentence"]["score"] if e else "", e["vocab"]["score"] if e else "",
                        e["weighted"] if e else "",
                        " ".join(f"{t['term']}:{t['value']}{'(除外)' if t.get('excluded') else ''}" for t in e["vocab"]["terms"]) if e else "",
                        ret["top_similarity"] if ret else "", " ".join(x["pdf_name"] for x in ret["papers"]) if ret else "",
                        r["prompt_version"], r["error"] or "", r["estimation"] or "", r["id"], r["retrieval"] or "",
                        r["raw_content"] or "", r["presentation_id"] or "", r["presentation_index"] or "", r["seq"] or ""])
        return csv_response(name, ["pid", "condition", "question_id", "role", "content", "created_at", "latency_ms", "level",
                                   "used_level", "sentence_score", "vocab_score", "weighted", "vocab_terms", "top_similarity",
                                   "papers", "prompt_version", "error", "estimation_json", "message_id", "retrieval_json",
                                   "raw_content", "presentation_id", "presentation_index", "seq"], out)
    if name == "survey":
        meta = {i["id"]: i for i in SURVEY["items"] + SURVEY["choices"] + SURVEY["free"]}
        rows = conn.execute("""SELECT p.pid, p.condition, s.* FROM survey s JOIN participants p ON p.id = s.participant_id
                               ORDER BY p.id, s.item_id""").fetchall()
        return csv_response(name, ["pid", "condition", "item_id", "role", "reverse", "text", "value", "created_at"],
                            [[r["pid"], r["condition"], r["item_id"], meta[r["item_id"]]["role"],
                              meta[r["item_id"]].get("reverse", False), meta[r["item_id"]]["text"], r["value"], r["created_at"]] for r in rows])
    if name == "events":
        rows = conn.execute("""SELECT p.pid, e.* FROM events e LEFT JOIN participants p ON p.id = e.participant_id
                               ORDER BY e.id""").fetchall()
        return csv_response(name, ["pid", "type", "question_id", "detail", "created_at"],
                            [[r["pid"], r["type"], r["question_id"], r["detail"], r["created_at"]] for r in rows])
    abort(404)


def create_app(load_models=True):
    global MODELS
    init_db()
    tt_prompts.snapshot(DB_PATH.parent / "prompt_versions")  # 使う指示文の写し（prompts/ の中身。版の名前は中身から決まる）
    if load_models and MODELS is None:
        MODELS = Models()
    return app


if __name__ == "__main__":
    t = time.time()
    create_app()
    print(f"準備完了（{time.time() - t:.0f} 秒）。LLM={'偽' if FAKE_LLM else CFG['llm_model']}・モデル={'偽' if FAKE_MODELS else 'PLaMo'}", flush=True)
    app.run(host=os.getenv("TT_HOST", "127.0.0.1"), port=int(os.getenv("TT_PORT", "5080")), threaded=True)
