# ▶️ flow_v5.py（2026-11-18）：v5 の実験フロー（app_v5.py が使う）。experiment.py・items.py は変更せず、読み込んだあとに差し替える
# 1. 段階：intro → guide → chat1 → survey1（1 回目のアンケート）→ test1 → chat2 → test2 → survey（2 回目のアンケート）→ done
#    本実験ではアンケートがテストの後だけで、テストの出来に引きずられた。chat1 の直後・テスト1 の前に短いアンケートを入れる
# 2. 課題：chat1・chat2 の画面に「答えを見つける 3 つの問い」（items_v5/tasks_v5.json）を出す。/state の task
# 3. 研究をしぼる：モデルサーバー（model_server_v9.py）へ、その段階の論文名（papers）を送る
# 4. テストの答えを聞く質問：テストの問題文・選択肢の貼り付け（課題の文にない 12 字以上の一致）や、「テストの答え」「選択肢」「正解は」などを
#    含む質問に test_seeking を付けて送る（モデルサーバーは決まった文で返す）。本実験では 12 人がテストの答えを聞いていた
import re
import threading

import db
import items

PHASES_V5 = ["intro", "guide", "chat1", "survey1", "test1", "chat2", "test2", "survey", "done"]
SURVEY_PHASES = ("survey1", "survey")
NGRAM = 12
ASK_RE = re.compile(r"(テスト|試験)[^。？?]{0,12}(問題|答え|正解|選択肢|解き|出る|出題)|選択肢|正解(は|を|って|どれ)|何番|(問|問題)\s*[0-9０-９一二三四五六七八九]")
_t = threading.local()


def _ngrams(s: str, n: int = NGRAM) -> set:
    s = re.sub(r"\s+", "", s or "")
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def build_detector(test_items: dict, tasks: dict):
    task_text = "".join([t["title"] + "".join(t["questions"]) for k, t in tasks.items() if k in ("chat1", "chat2")])
    allowed = _ngrams(task_text)
    grams = set()
    for its in test_items["tests"].values():
        for it in its:
            for s in [it["question"], *it["options"]]:
                grams |= _ngrams(s)
    grams -= allowed

    def detect(text: str):
        t = re.sub(r"\s+", "", text or "")
        if any(t[i:i + NGRAM] in grams for i in range(len(t) - NGRAM + 1)):
            return "テストの問題文・選択肢と同じ文"
        m = ASK_RE.search(t)
        if m:
            return f"テストの答えを聞く言い方（{m.group(0)}）"
        return None
    return detect


def install(experiment_module, exp, survey1: dict, survey2: dict, tasks: dict) -> None:
    experiment_module.PHASES = PHASES_V5  # _advance・state が使う（モジュールの値を差し替える）
    detect = build_detector(exp.test_items, tasks)

    # ---- /state：survey1 の項目、課題、正解 1 つの印 ----
    orig_state = exp.state

    def state(token: str) -> dict:
        out = orig_state(token)
        ph = out["phase"]
        if ph == "survey1":
            out["items"] = items.public_survey_items(survey1["items"])
        if ph in SURVEY_PHASES:
            out["lead"] = (survey1 if ph == "survey1" else survey2).get("lead")
        if ph in ("chat1", "chat2"):
            t = tasks[ph]
            out["task"] = {"title": t["title"], "questions": t["questions"]}
        out["single_answer"] = bool(exp.test_items.get("single_answer"))
        return out
    exp.state = state

    # ---- アンケート：survey1 は survey1_v5.json、survey は survey2_v5.json ----
    orig_submit = exp.submit_survey

    def submit_survey(token: str, answers: dict) -> str:
        conn = exp.conn()
        try:
            phase = exp._participant(conn, token)["phase"]
        finally:
            conn.close()
        if phase != "survey1":
            return orig_submit(token, answers)
        return _submit(exp, token, answers, survey1, "survey1")
    exp.submit_survey = submit_survey

    # ---- チャット：段階の論文と、テストの答えを聞く質問の印をモデルサーバーへ ----
    orig_chat = exp.chat

    def chat(token: str, text: str) -> dict:
        conn = exp.conn()
        try:
            phase = exp._participant(conn, token)["phase"]
        finally:
            conn.close()
        _t.papers = [tasks[phase]["paper"]] if phase in ("chat1", "chat2") else None
        _t.test_seeking = detect(text)
        try:
            return orig_chat(token, text)
        finally:
            _t.papers = _t.test_seeking = None
    exp.chat = chat

    model = exp.model
    orig_query = model.query

    def query(history, condition):
        papers, seeking = getattr(_t, "papers", None), getattr(_t, "test_seeking", None)
        if not papers and not seeking:
            return orig_query(history, condition)
        import requests
        from model_client import ModelError
        payload = {"history": history, "condition": condition, "papers": papers, "test_seeking": seeking}
        try:
            resp = requests.post(f"{model.base_url}/query", json=payload, timeout=model.timeout_sec)
        except requests.Timeout as e:
            raise ModelError(f"モデルサーバーが {model.timeout_sec} 秒以内に応答しませんでした") from e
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
    model.query = query


def _submit(exp, token: str, answers: dict, survey: dict, phase: str) -> str:
    """experiment.submit_survey と同じ規則（phase の確認と項目ファイルだけが違う）"""
    from experiment import FlowError
    conn = exp.conn()
    try:
        conn.execute("BEGIN IMMEDIATE")
        p = exp._participant(conn, token)
        if p["phase"] != phase:
            raise FlowError("現在はアンケートの段階ではありません")
        if not isinstance(answers, dict):
            raise FlowError("回答の形式が不正です", 400)
        now = db.now_iso()
        rows = []
        for it in survey["items"]:
            v = answers.get(it["id"])
            v = "" if v is None else str(v).strip()
            if it["type"] == "likert" and v and v not in {str(i) for i in range(1, len(it["labels"]) + 1)}:
                raise FlowError(f"「{it['text']}」の回答が不正です", 400)
            if it["type"] == "choice" and v and v not in it["options"]:
                raise FlowError(f"「{it['text']}」の回答が不正です", 400)
            if it.get("required") and not v:
                raise FlowError("未回答の項目があります", 400)
            rows.append((p["id"], it["id"], survey["version"], v[:4000], now))
        conn.executemany("INSERT INTO survey_answers (participant_id, item_id, item_version, value, answered_at) "
                         "VALUES (?,?,?,?,?)", rows)
        nxt = exp._advance(conn, p, "complete_button")
        conn.execute("COMMIT")
        return nxt
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
