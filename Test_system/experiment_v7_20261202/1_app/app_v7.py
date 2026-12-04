# ▶️ app_v7.py
# - 次の実験の起動用ファイル（2026-12-02）。既存の app*.py・templates*・static*・config*.json は変更しない。
#   app_v6.create_app（流れ・アンケート・時間の記録・残り時間の表示・あいさつ文は v6 と同じ）をそのまま使い、次だけを足す
#   流れ：はじめに → 質問のしかた → 質問1回目（10分）→ テスト1 → 質問2回目（自分で終了）→ テスト2 → アンケート → 終了（v6 と同じ）
#   1. 設定：config_v7.json（テスト問題 = ../3_test_items/test_items_traffic_v7.json、DB = ../instance/experiment.db、2回目のあいさつ文）
#      テスト1 = 練習（デモンストレーション）5問：低3・中2、テスト2 = 15問：低8・中5・高2。全員同じ問題で、出題順だけ参加者ごとにランダム
#   2. 参加者画面：templates_v7/participant.html → static_v7/participant_v7.js（テストの問題数を回ごとに表示、テスト1に「練習です」の一文）
#      画面に回ごとの問題数を出すため、状態（/state）に test_counts を足す
#   3. 一度出てきた専門語彙を推定から除くため、モデルサーバーへの質問に seen_history（その参加者のそれまでの全発話。chat1・chat2 を通して）を足す。
#      LLM に渡す履歴（history）は v6 と同じ（その回の発話だけ）。seen_history は推定にだけ使われる（model_server_v10.py）
#   4. 起動時に、モデルサーバーが model_server_v12.py（v10 ＋ main_level_2 の方式の推定）かを確かめ、違えば警告を出す
#      （2026-12-04 から model_server_v15.py・混合・低の境 1.2 かも確かめる）
#   5. 最初の画面を学籍番号の入力にする（2026-12-02b。1 人が複数のチャットを作らないように）
#      - 同じ学籍番号なら、同じ参加者（同じチャット）に戻る。初めての番号なら確認してから参加者を作る
#      - 「新規チャット」（/api/new）は使わない（config の allow_self_registration = false）。サイドバーには今のチャットだけを出す
#      - 学籍番号は表 student_ids（この DB にだけ作る）と、参加者のメモ（管理者画面に出る）に残す
#   6. 質問は各回 3 回以上（2026-12-02b。config の min_questions_per_chat。参加者には知らせない）
#      - 回数 = その回で回答まで届いた質問の数（エラーになったものは数えない）
#      - 1回目（10分）：10分たっても 3 回に届いていなければ、時間の表示を消してそのまま続ける。3 回目の回答が届いたら、
#        いつもと同じ「質問時間が終了しました」を出してテストへ進む（終了時刻は 3 回目の回答の時刻）
#      - 2回目（時間制限なし）：「質問を終了」のボタンと、その案内の文は、3 回目の回答が届くまで出さない
#      - サーバー側でも、3 回に届くまでは終了・時間切れで次へ進めない（state・/chat の can_finish で画面に伝える）
#   7. 管理者の「削除」：client_timings（app_v3 で追加）と student_ids の行も先に消す
#      （app_v3 以降、質問を送った参加者は外部キーのため削除できなかった）
# - 置き場所：Test_system/experiment_v7_20261202/1_app/（今回の改修をまとめたフォルダ。既存の app_v6.py などは Test_system から読み込む）
# - 起動: ../start_v7.sh（モデルサーバーと一緒に起動）。アプリだけなら Test_system で
#         EXP_ADMIN_PASSWORD=... ../rakuten-env/bin/python experiment_v7_20261202/1_app/app_v7.py   （ポートは EXP_PORT、既定 5050）
import json
import os
import re
import sys
import threading
import unicodedata
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))                 # …/experiment_v7_20261202/1_app
TS = os.path.dirname(os.path.dirname(HERE))                        # …/Test_system（app_v6.py・experiment.py などがある）
sys.path.insert(0, TS)
os.environ.setdefault("EXP_CONFIG", os.path.join(HERE, "config_v7.json"))

import requests  # noqa: E402
from flask import jsonify, request, send_from_directory  # noqa: E402
from jinja2 import ChoiceLoader, FileSystemLoader  # noqa: E402

import app_v6  # noqa: E402
import db  # noqa: E402
import experiment  # noqa: E402
from experiment import CHAT_PHASES, FlowError  # noqa: E402
from model_client import ModelClient, ModelError  # noqa: E402

APP_VERSION = "app-v7-2026-12-02b"
TEMPLATES_V7 = os.path.join(HERE, "templates_v7")
STATIC_V7 = os.path.join(HERE, "static_v7")

# ---------- 2. 回ごとの問題数 ----------
_orig_state = experiment.Experiment.state


def _state(self, token):
    out = _orig_state(self, token)  # 中で _check_timeout（6. 回数が足りなければ進めない）を通る
    out["test_counts"] = {name: len(experiment.ordered_test_items(self.test_items, name, "count"))
                          for name in ("test1", "test2")}
    if out["phase"] in CHAT_PHASES:
        conn = self.conn()
        try:
            p = self._participant(conn, token)
            out["can_finish"] = _enough(self, conn, p["id"], out["phase"])  # 6. 画面には回数を送らず、終われるかだけを送る
        finally:
            conn.close()
    return out


experiment.Experiment.state = _state

# ---------- 3. seen_history ----------
_t7 = threading.local()
_orig_history = experiment.Experiment._history_for_model


def _history_for_model(self, conn, pid, phase):
    """LLM に渡す履歴は元のまま。推定用に、その参加者のそれまでの全発話（全段階）も覚えておく（同じスレッドの model.query で送る）"""
    hist = _orig_history(self, conn, pid, phase)
    seen = []
    for r in conn.execute("SELECT user_text, assistant_text FROM exchanges WHERE participant_id = ? AND status = 'ok' ORDER BY id",
                          (pid,)).fetchall():
        seen.append({"role": "user", "content": r["user_text"]})
        seen.append({"role": "assistant", "content": r["assistant_text"]})
    _t7.seen = seen
    return hist


experiment.Experiment._history_for_model = _history_for_model


def _query_with_seen(client: ModelClient, history: list, condition: str) -> dict:
    """model_client.ModelClient.query と同じ（エラーの扱いも同じ）。送る JSON に seen_history を足すだけ"""
    seen, _t7.seen = getattr(_t7, "seen", None), None
    payload = {"history": history, "condition": condition}
    if seen is not None and history:
        payload["seen_history"] = seen + [history[-1]]  # 最後は今回の発話
    try:
        resp = requests.post(f"{client.base_url}/query", json=payload, timeout=client.timeout_sec)
    except requests.Timeout as e:
        raise ModelError(f"モデルサーバーが {client.timeout_sec} 秒以内に応答しませんでした") from e
    except requests.RequestException as e:
        raise ModelError(f"モデルサーバーに接続できません: {e}") from e
    try:
        data = resp.json()
    except ValueError:
        raise ModelError(f"モデルサーバーの応答が JSON ではありません (HTTP {resp.status_code})")
    if resp.status_code != 200:
        raise ModelError(f"HTTP {resp.status_code}: {data.get('error', '')}")
    if not isinstance(data.get("response"), str) or not data["response"].strip():
        raise ModelError("モデルサーバーの応答本文が空です")
    return data


# ---------- 6. 質問は各回 MIN 回以上（参加者には知らせない） ----------
def min_questions(self) -> int:
    return int(self.cfg.get("min_questions_per_chat") or 0)


def _enough(self, conn, pid: int, phase: str) -> bool:
    n = conn.execute("SELECT COUNT(*) FROM exchanges WHERE participant_id = ? AND phase = ? AND status = 'ok'",
                     (pid, phase)).fetchone()[0]
    return n >= min_questions(self)


_orig_check_timeout = experiment.Experiment._check_timeout


def _check_timeout(self, conn, p):
    """時間切れでも、回数が足りなければ次へ進めない（足りたあとの state で、いつもどおり進む）"""
    if p["phase"] in CHAT_PHASES and not _enough(self, conn, p["id"], p["phase"]):
        return p
    return _orig_check_timeout(self, conn, p)


experiment.Experiment._check_timeout = _check_timeout

_orig_time_limit = experiment.Experiment.time_limit


def _time_limit(self, phase):
    if getattr(_t7, "no_limit", False):  # 回数が足りない参加者の /chat の間だけ、時間切れの判定をしない
        return None
    return _orig_time_limit(self, phase)


experiment.Experiment.time_limit = _time_limit
_orig_chat = experiment.Experiment.chat


def _chat(self, token, text):
    conn = self.conn()
    try:
        p = self._participant(conn, token)
        phase = p["phase"]
        short = phase in CHAT_PHASES and not _enough(self, conn, p["id"], phase)
    finally:
        conn.close()
    _t7.no_limit = short  # chat() の中で time_limit を使うのは時間切れの判定だけ
    try:
        out = _orig_chat(self, token, text)
    finally:
        _t7.no_limit = False
    conn = self.conn()
    try:
        out["can_finish"] = _enough(self, conn, self._participant(conn, token)["id"], phase)
    finally:
        conn.close()
    return out


experiment.Experiment.chat = _chat
_orig_finish_chat = experiment.Experiment.finish_chat


def _finish_chat(self, token):
    conn = self.conn()
    try:
        p = self._participant(conn, token)
        if p["phase"] in CHAT_PHASES and not _enough(self, conn, p["id"], p["phase"]):
            raise FlowError("もう少し質問を続けてください。")  # 画面はこの場合に終了を送らない（念のため）
    finally:
        conn.close()
    return _orig_finish_chat(self, token)


experiment.Experiment.finish_chat = _finish_chat

# ---------- 7. 削除：app_v3 の client_timings と 5. の student_ids も消す ----------
_orig_delete = experiment.Experiment.delete_participant


def _delete_participant(self, pid, confirm_code):
    conn = self.conn()
    try:
        p = conn.execute("SELECT code FROM participants WHERE id = ?", (pid,)).fetchone()
        if p and (confirm_code or "").strip().upper() == p["code"]:  # 確認の番号が合うときだけ（合わなければ元の処理がエラーを返す）
            for table in ("client_timings", "student_ids"):
                if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
                    conn.execute(f"DELETE FROM {table} WHERE participant_id = ?", (pid,))
    finally:
        conn.close()
    return _orig_delete(self, pid, confirm_code)


experiment.Experiment.delete_participant = _delete_participant

# ---------- 5. 学籍番号 ----------
STUDENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS student_ids (
    student_id     TEXT PRIMARY KEY,          -- 正規化した学籍番号（全角→半角、小文字）
    participant_id INTEGER NOT NULL UNIQUE,   -- participants.id
    created_at     TEXT NOT NULL,
    last_login_at  TEXT,
    logins         INTEGER NOT NULL DEFAULT 1
)"""
STUDENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{3,31}$")
_login_lock = threading.Lock()


def normalize_student_id(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").strip().replace(" ", "").lower()


def login(exp, raw: str, create: bool) -> dict:
    sid = normalize_student_id(raw)
    if not STUDENT_RE.match(sid):
        raise FlowError("学籍番号を半角の英数字で入力してください。", 400)
    with _login_lock:  # 同じ番号で同時に押されても、参加者を 2 人作らない
        conn = exp.conn()
        try:
            row = conn.execute("SELECT s.participant_id, p.token FROM student_ids s JOIN participants p ON p.id = s.participant_id "
                               "WHERE s.student_id = ?", (sid,)).fetchone()
            if row:
                conn.execute("UPDATE student_ids SET last_login_at = ?, logins = logins + 1 WHERE student_id = ?", (db.now_iso(), sid))
                db.log_event(conn, row["participant_id"], "student_login", {"resumed": True})
                return {"token": row["token"], "resumed": True, "student_id": sid}
            if not create:
                return {"exists": False, "student_id": sid}
        finally:
            conn.close()
        p = exp.create_participant(via="student_id", note=f"学籍番号: {sid}")
        conn = exp.conn()
        try:
            conn.execute("INSERT INTO student_ids (student_id, participant_id, created_at, last_login_at) VALUES (?, ?, ?, ?)",
                         (sid, p["id"], db.now_iso(), db.now_iso()))
        finally:
            conn.close()
        return {"token": p["token"], "resumed": False, "student_id": sid}


# ---------- 4. モデルサーバーの確認 ----------
def check_model_server(url: str) -> str:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/info", timeout=5) as r:
            info = json.load(r)
    except Exception as e:  # noqa: BLE001
        return f"⚠️ モデルサーバー {url} に接続できません（{type(e).__name__}）"
    if "v10" not in info:
        return (f"⚠️ モデルサーバー {url} は model_server_v12.py ではありません（{info.get('server')}）。"
                "作り話の防止、一度出てきた専門語彙の除外、main_level_2 の方式の推定は使われません")
    if "v12" not in info:
        which = "model_server_v11.py（ragdb の辞書・例文 ＋ LLM の分類）" if "v11" in info else "model_server_v10.py（jReadability ＋ ルール）"
        return f"⚠️ モデルサーバー {url} は {which} です。今回の実験の推定は model_server_v12.py です"
    v12 = info["v12"]
    msg = (f"モデルサーバー：{v12.get('version')}（推定 {v12.get('estimation')}：例文 {v12.get('examples')} 文・辞書 {v12.get('terms')} 語・"
           f"統合 {v12.get('integrate')}、{info['v10'].get('version')}、prompt {info['v10'].get('prompt')}）")
    # 2026-12-04：start_v7.sh は model_server_v15.py（混合・低の境 1.2）を起動する
    v15 = info.get("v15")
    if not v15:
        return f"⚠️ {msg}。今回の実験の推定は model_server_v15.py（混合・低の境 1.2）です"
    setting = f"統合 {v15.get('mode')}・低の境 {v15.get('low_max')}"
    if v15.get("mode") != "mixed" or float(v15.get("low_max") or 0) != 1.2:
        return f"⚠️ {msg}、{v15.get('version')}（{setting}）。今回の実験は 混合（mixed）・低の境 1.2 です"
    return f"✅ {msg}、{v15.get('version')}（{setting}）"


def create_app():
    application = app_v6.create_app()
    application.jinja_loader = ChoiceLoader([FileSystemLoader(TEMPLATES_V7), application.jinja_loader])
    application.config["EXP_APP_VERSION"] = APP_VERSION
    exp = application.extensions["experiment"]
    if isinstance(exp.model, ModelClient):
        client = exp.model
        exp.model.query = lambda history, condition: _query_with_seen(client, history, condition)

    @application.get("/static_v7/<path:filename>")
    def static_v7(filename):
        return send_from_directory(STATIC_V7, filename)

    # 5. 学籍番号
    conn = exp.conn()
    try:
        conn.execute(STUDENT_SCHEMA)
    finally:
        conn.close()

    @application.post("/api/login")
    def p_login():
        body = request.get_json(silent=True) or {}
        return jsonify(login(exp, str(body.get("student_id", ""))[:100], bool(body.get("create"))))

    return application


if __name__ == "__main__":
    application = create_app()
    if not os.getenv("EXP_ADMIN_PASSWORD"):
        print("⚠️ EXP_ADMIN_PASSWORD が未設定のため、管理者画面は使えません")
    with open(os.environ["EXP_CONFIG"], encoding="utf-8") as f:
        cfg = json.load(f)
    print(check_model_server(cfg["model_server_url"]))
    print(f"▶️ {APP_VERSION}：設定 {os.environ['EXP_CONFIG']}：問題 {cfg['test_items_file']}：あいさつ文 {app_v6.load_greeting()}")
    application.run(host=os.getenv("EXP_HOST", "0.0.0.0"), port=int(os.getenv("EXP_PORT", "5050")), threaded=True)
