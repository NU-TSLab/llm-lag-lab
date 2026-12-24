# check_fixed.py
# 2026-12-25：問題 v5（C01〜C30）に合わせた
# 2026-12-24：本番の 10 問固定の形式（config の streak.format = fixed）を、最初から最後まで通して確かめる
#   （Flask の test_client。LLM・埋め込みモデルは偽物、DB は一時ファイル。config.json はそのまま使う）
# 実行（traffic_test/app で）：../../rakuten-env/bin/python checks/check_fixed.py
import sys

sys.dont_write_bytecode = True

import base64
import csv
import io
import json
import os
import pathlib
import tempfile
from datetime import datetime, timedelta

APP_DIR = pathlib.Path(__file__).resolve().parent.parent
tmp = tempfile.mkdtemp(prefix="tt_check_fixed_")
for k in ("TT_FORMAT", "TT_STREAK_LENGTH", "TT_MAX_PRESENTATIONS", "TT_EXCLUDE_ITEMS", "TT_MAX_MINUTES", "TT_ORDER_KEY_SEP"):
    os.environ.pop(k, None)  # 予備実験用の設定は使わない（本番と同じ）
os.environ.update({"TT_FAKE_LLM": "1", "TT_FAKE_MODELS": "1", "TT_DB": f"{tmp}/check.sqlite", "TT_ADMIN_PASSWORD": "check"})
sys.path.insert(0, str(APP_DIR))
import server  # noqa: E402

app = server.create_app()
CFG = json.load(open(APP_DIR / "config.json", encoding="utf-8"))
KEY = json.load(open(APP_DIR.parent / "traffic_answer_key.json", encoding="utf-8"))["answers"]
N = CFG["streak"]["fixed_count"]
SEQ, AFTER = server.SEQUENCE, [a["id"] for a in server.AFTER]
ok = 0


def check(cond, what):
    global ok
    if not cond:
        raise SystemExit(f"NG: {what}")
    ok += 1
    print("OK:", what)


def start(pid):
    c = app.test_client()
    assert c.post("/api/start", json={"participant_id": pid}).status_code == 200
    c.post("/api/advance", json={"to": "demo"})
    c.post("/api/advance", json={"to": "test"})
    return c


def answer(c, right, chat=False):
    st = c.get("/api/state").json
    q = st["question"]
    if chat and q["dialogue_enabled"]:
        assert c.post("/api/chat", json={"question_id": q["id"], "message": "サイクル長って何ですか？"}).status_code == 200
    if q["type"] == "choice":
        text = server.QUESTIONS_BY_ID[q["id"]]["options"][int(KEY[q["id"]]["correct"]) - 1]
        a = q["options"].index(text) + 1
        a = a if right else a % len(q["options"]) + 1
    else:
        a = "損失時間が…（確認用の回答）"
    r = c.post("/api/answer", json={"question_id": q["id"], "presentation_id": st["presentation_id"], "answer": a, "elapsed_sec": 10})
    assert r.status_code == 200, r.json
    return st, r.json


def rows_of(pid):
    with server.db() as conn:
        p = conn.execute("SELECT * FROM participants WHERE pid = ?", (pid,)).fetchone()
        return dict(p), server.presentations_of(conn, p["id"])


# ---------- 設定 ----------
check(server.FORMAT == "fixed" and N == 10, "本番の設定は 10 問固定の形式")
NEW = [f"C{n:02d}" for n in range(1, 31)]  # 2026-12-25（問題 v5）：仕組みを問う 30 問
check(SEQ == NEW and server.ITEM_VERSION == "2026-12-25-v5", "出題するのは C01〜C30 の 30 問（問題 v5）")
check(all(KEY[q]["type"] == "仕組み" and 1 <= KEY[q]["correct"] <= 4 for q in NEW), "正答キーに 30 問すべての正答がある")
check(all(server.QUESTIONS_BY_ID[q]["type"] == "choice" for q in SEQ) and AFTER == ["Q31"], "選択式 30 問から出し、最後は記述の Q31")
ids = [f"P{i:03d}" for i in range(300)]
check(all(set(server.sequence_for(i)[:N]) <= set(NEW) for i in ids), "300 人分の順番は C01〜C30 だけ（旧 Q1〜Q30 は出ない）")
check(len({tuple(server.sequence_for(i)[:N]) for i in ids}) > 250, "出す 10 問の組み合わせは被験者ごとに違う（無作為）")

# ---------- 説明の画面 ----------
c = app.test_client()
c.post("/api/start", json={"participant_id": "F001"})
st = c.get("/api/state").json
check(st["format"] == "fixed" and st["fixed_count"] == N, "説明の画面に形式と問題数（10）を送る")
js = (APP_DIR / "static" / "app.js").read_text(encoding="utf-8")
check("正解・不正解に関係なく、${STATE.fixed_count} 問答えると、この段階は終わりです。" in js, "説明の文：10 問答えると終わる")
check('STATE.format === "fixed" ? null : h("li", {}, "間違えた問題は' in js, "10 問固定では「もう一度出る」の説明を出さない")

# ---------- 1. 全問正解：5 問では終わらず、10 問で Q31 へ ----------
c.post("/api/advance", json={"to": "demo"})
c.post("/api/advance", json={"to": "test"})
O = server.sequence_for("F001")
for i in range(N):
    st, r = answer(c, True, chat=(i < 3))
    check(st["question"]["id"] == O[i] and st["phase"] == "streak" and r["result"] == "correct", f"全問正解 {i + 1} 問目は {O[i]}（正解）") if i in (0, 4, 5, 9) else None
p, rows = rows_of("F001")
check(len([x for x in rows if x["phase"] == "streak"]) == N, "5 問続けて正解しても終わらず、10 問出す")
check(p["streak_end_reason"] == "max_presentations" and p["flow"] == "fixed", "10 問で選択式の段階を終える（理由 max_presentations、形式 fixed を記録）")
st = c.get("/api/state").json
check(st["question"]["id"] == "Q31" and st["phase"] == "after" and not st["question"]["dialogue_enabled"], "そのあと記述の Q31（対話なし）")
check(c.post("/api/chat", json={"question_id": "Q31", "message": "損失時間って何ですか？"}).status_code == 409, "Q31 では質問できない")
_, r = answer(c, True)
check(r["stage"] == "survey", "Q31 のあとはアンケート")
resp = {i["id"]: 4 for i in server.SURVEY["items"]}
resp.update({i["id"]: i["options"][0] for i in server.SURVEY["choices"]})
check(c.post("/api/survey", json={"responses": resp}).json["stage"] == "end", "アンケートを送ると終了")

# ---------- 2. 全問不正解：再出題せず 10 問で終える ----------
c = start("F002")
for _ in range(N):
    answer(c, False)
p, rows = rows_of("F002")
st_rows = [x for x in rows if x["phase"] == "streak"]
check(len(st_rows) == N and not any(x["is_repeat"] for x in st_rows) and len({x["question_id"] for x in st_rows}) == N,
      "全問不正解でも 10 問で終える（同じ問題は出さない）")
check([x["question_id"] for x in st_rows] == server.sequence_for("F002")[:N], "出す問題は、その被験者の順番の先頭 10 問")
check(all(x["option_order"] == json.dumps(list(range(len(server.QUESTIONS_BY_ID[x["question_id"]]["options"])))) for x in st_rows),
      "選択肢は元の並び")
check(c.get("/api/state").json["question"]["id"] == "Q31", "全問不正解でも Q31 へ")
answer(c, False)  # Q31 に答えて、問題を最後まで解いた人にする

# ---------- 3. 正解と不正解がまじる ----------
c = start("F003")
for i in range(N):
    answer(c, i % 2 == 0)
p, rows = rows_of("F003")
st_rows = [x for x in rows if x["phase"] == "streak"]
check(len(st_rows) == N and sum(x["is_correct"] for x in st_rows) == 5, "正解 5・不正解 5 でも 10 問")
answer(c, True)  # Q31

# ---------- 4. 時間の上限は残る ----------
c = start("F004")
answer(c, True)
with server.db() as conn:
    conn.execute("UPDATE participants SET demo_done_at = ? WHERE pid = 'F004'",
                 ((datetime.now() - timedelta(minutes=server.STREAK["max_minutes"] + 1)).isoformat(),))
answer(c, True)
p, _ = rows_of("F004")
check(p["streak_end_reason"] == "max_minutes", f"{server.STREAK['max_minutes']} 分を過ぎたら 10 問の途中でも Q31 へ（理由 max_minutes）")

# ---------- 5. 管理者画面・CSV ----------
a = app.test_client()
auth = {"Authorization": "Basic " + base64.b64encode(b"admin:check").decode()}
page = a.get("/admin", headers=auth)
check(page.status_code == 200 and "10 問固定の形式" in page.get_data(as_text=True) and "30 問から出題" in page.get_data(as_text=True),
      "管理者画面に 10 問固定の形式と、30 問から出すことを表示")
check(a.get("/admin/p/F001", headers=auth).status_code == 200, "参加者の詳細")
for name in ("participants", "presentations", "messages", "condition_summary", "question_summary"):
    check(a.get(f"/admin/export/{name}.csv", headers=auth).status_code == 200, f"CSV {name}")
summ = list(csv.DictReader(io.StringIO(a.get("/admin/export/condition_summary.csv", headers=auth).data.decode("utf-8-sig"))))
check(sum(int(r["completed"]) for r in summ) == 3 and sum(int(r["end_max_presentations"]) for r in summ) == 3,
      "条件別の集計：10 問を解き終えた 3 人（F001〜F003）を max_presentations で数える")
parts = list(csv.DictReader(io.StringIO(a.get("/admin/export/participants.csv", headers=auth).data.decode("utf-8-sig"))))
check({r["pid"]: r["flow"] for r in parts}["F001"] == "fixed", "participants.csv に形式（fixed）")
print(f"\nすべて OK（{ok} 件）。一時 DB：{tmp}")
