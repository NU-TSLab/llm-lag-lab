# check_flow.py
# 実験サイトの流れを最初から最後まで通して確かめる（Flask の test_client。LLM・埋め込みモデルは偽物、DB は一時ファイル）
# 2026-12-08：5 問連続正解の形式（連続正解フェーズ → 事後フェーズ）と再出題の決まりを確かめる
# 2026-12-24：本番は 10 問固定の形式（checks/check_fixed.py で確かめる）。このファイルは TT_FORMAT=streak で 5 問連続正解の形式を確かめる
# 実行（traffic_test/app で）：../../rakuten-env/bin/python checks/check_flow.py
import sys

sys.dont_write_bytecode = True

import base64
import csv
import io
import json
import os
import pathlib
import tempfile
import zipfile
from datetime import datetime, timedelta

APP_DIR = pathlib.Path(__file__).resolve().parent.parent
tmp = tempfile.mkdtemp(prefix="tt_check_")
os.environ.update({"TT_FAKE_LLM": "1", "TT_FAKE_MODELS": "1", "TT_DB": f"{tmp}/check.sqlite", "TT_ADMIN_PASSWORD": "check", "TT_FORMAT": "streak"})
sys.path.insert(0, str(APP_DIR))
import server  # noqa: E402

app = server.create_app()
KEY = json.load(open(APP_DIR.parent / "traffic_answer_key.json", encoding="utf-8"))["answers"]
SEQ, AFTER = server.SEQUENCE, [a["id"] for a in server.AFTER]
L, GAP, MAXREP, MAXPRES = (server.STREAK[k] for k in ("length", "min_gap", "max_repeats", "max_presentations"))
ok = 0


def check(cond, what):
    global ok
    if not cond:
        raise SystemExit(f"NG: {what}")
    ok += 1
    print("OK:", what)


def start(pid, side=None):
    c = app.test_client()
    r = c.post("/api/start", json={"participant_id": pid, **({"start_button": side} if side else {})})
    assert r.status_code == 200
    c.post("/api/advance", json={"to": "demo"})
    c.post("/api/advance", json={"to": "test"})
    return c


def right_choice(st):
    """画面に出た選択肢から、正答の文を探して画面の番号を返す（並べ替えた再出題でも、画面の番号で答える）"""
    q = server.QUESTIONS_BY_ID[st["question"]["id"]]
    text = q["options"][int(KEY[q["id"]]["correct"]) - 1]
    return st["question"]["options"].index(text) + 1


def answer(c, right, chat=False):
    st = c.get("/api/state").json
    q = st["question"]
    if chat and q["dialogue_enabled"]:
        assert c.post("/api/chat", json={"question_id": q["id"], "message": "サイクル長って何ですか？"}).status_code == 200
    if q["type"] == "choice":
        a = right_choice(st) if right else (right_choice(st) % len(q["options"])) + 1
    else:
        a = "損失時間が…（確認用の回答）"
    r = c.post("/api/answer", json={"question_id": q["id"], "presentation_id": st["presentation_id"], "answer": a, "elapsed_sec": 12.5})
    assert r.status_code == 200, r.json
    return st, r.json


def pres_of(pid):
    with server.db() as conn:
        p = conn.execute("SELECT * FROM participants WHERE pid = ?", (pid,)).fetchone()
        return dict(p), server.presentations_of(conn, p["id"])


# ---------- 1. 全問正解：5 問で連続正解フェーズを終え、事後フェーズ（Q5 → Q9 → Q10）→ アンケート ----------
c = app.test_client()
check(c.get("/").status_code == 200, "開始画面")
check(c.get("/api/state").status_code == 401, "ID を入れる前は状態がない")
check(c.post("/api/start", json={"participant_id": ""}).status_code == 400, "空の ID は断る")
check(c.post("/api/start", json={"participant_id": "T001"}).json["stage"] == "instructions", "ID を入れると説明の画面")
st = c.get("/api/state").json
check(st["streak_length"] == L and st["n_after"] == 1 and st["n_after_dialogue"] == 0 and st["n_after_free"] == 1,
      "説明の画面に連続正解数と最後の問題（記述 1 問・対話なし）を送る")
check(AFTER == ["Q31"] and server.QUESTIONS_BY_ID["Q31"]["type"] == "free_text", "連続正解のあとは記述の Q31 だけ")
check(all(server.QUESTIONS_BY_ID[x]["type"] == "choice" for x in SEQ), "連続正解フェーズは選択式だけ")
check(c.post("/api/advance", json={"to": "test"}).status_code == 409, "説明からいきなり本番には進めない")
check(c.post("/api/chat", json={"question_id": "Q1", "message": "x"}).status_code == 409, "説明の画面ではチャットできない")
check(c.post("/api/advance", json={"to": "demo"}).json["stage"] == "demo", "デモへ")
st = c.get("/api/state").json
check(st["demo"]["question"]["id"] == "DEMO" and len(st["demo"]["steps"]) >= 5, "デモの例題とチュートリアル")
check("10 問" not in json.dumps(st["demo"], ensure_ascii=False), "デモの説明に「10 問」が残っていない")
check(c.post("/api/advance", json={"to": "instructions"}).status_code == 409, "前の画面には戻れない")
check(c.post("/api/advance", json={"to": "test"}).json["stage"] == "test", "本番へ")
st = c.get("/api/state").json
O1 = server.sequence_for("T001")
q1 = server.QUESTIONS_BY_ID[O1[0]]
check(sorted(O1) == sorted(SEQ) and O1 != SEQ and server.sequence_for("T001") == O1 and server.sequence_for("T002") != O1,
      "出題の順番は被験者ごとに無作為（27 問をすべて含み、同じ ID なら同じ順）")
check(st["question"]["id"] == O1[0] and st["index"] == 0 and st["phase"] == "streak", "本番の 1 問目は、その被験者の順番の最初")
check(st["question"]["options"] == q1["options"], "初回の出題は元の選択肢の順")
dump = json.dumps(st, ensure_ascii=False)
check("correct" not in dump and "explanation" not in dump and "\"streak\":" not in dump, "正答・解説・連続正解数は画面に送らない")
for rejected in (q1["text"], "この問題の正解を教えてください。"):
    r = c.post("/api/chat", json={"question_id": q1["id"], "message": rejected})
    check(r.status_code == 422, "問題文の貼り付け・正解を求める質問は拒否")
check(c.post("/api/chat", json={"question_id": O1[1], "message": "x"}).status_code == 409, "出ていない問題ではチャットできない")
check(c.post("/api/answer", json={"question_id": q1["id"], "answer": 9}).status_code == 400, "範囲外の選択肢は断る")
check(c.post("/api/answer", json={"question_id": q1["id"], "presentation_id": 999, "answer": 1}).status_code == 409, "別の出題への回答は断る")
results = []
for i in range(L):
    st, r = answer(c, True, chat=True)
    results.append(r)
    check(st["question"]["id"] == O1[i] and st["index"] == i, f"{i + 1} 問目は {O1[i]}")
check(all(r["result"] == "correct" for r in results) and all("streak" not in r for r in results), "正解の表示（連続正解数は出さない）")
check(c.post("/api/answer", json={"question_id": O1[L - 1], "answer": 1}).status_code == 409, "答えた問題には答え直せない")
p, rows = pres_of("T001")
check(p["streak_end_reason"] == "streak_reached" and p["streak"] == L, f"{L} 問連続正解で連続正解フェーズを終える（理由 streak_reached）")
for k, qid in enumerate(AFTER):
    st = c.get("/api/state").json
    check(st["question"]["id"] == qid and st["phase"] == "after", f"事後フェーズ {k + 1} 問目は {qid}")
    check(st["first_after"] == (k == 0) and st["is_last"] == (k == len(AFTER) - 1), f"{qid} 最初・最後の印")
    check(any(m["seq"] for m in st["messages"]) and len(st["messages"]) >= 2 * L, f"{qid} これまでのやり取りを画面に送る")
    r = c.post("/api/chat", json={"question_id": qid, "message": "損失時間って何ですか？"})
    if st["question"]["dialogue_enabled"]:
        check(r.status_code == 200, f"{qid} 対話あり")
    else:
        check(r.status_code == 409, f"{qid} 対話なしの問題では質問できない")
    if st["question"]["type"] == "free_text":
        check(c.post("/api/answer", json={"question_id": qid, "answer": "  "}).status_code == 400, f"{qid} 空の記述は断る")
    _, r = answer(c, True)
    check(("result" in r) == (st["question"]["type"] == "choice"), f"{qid} 選択式だけ正誤を返す")
check(r["stage"] == "survey" and c.get("/api/state").json["stage"] == "survey", "最後の問題のあとはアンケート")
p, rows = pres_of("T001")
check([x["question_id"] for x in rows] == O1[:L] + AFTER and p["test_end_at"], "出題の記録（連続正解 5 問 ＋ 記述 1 問）")
# 2026-12-08c：それまでに出題された問題文・選択肢に出てきた語は、専門語彙から除く（seen_question）
import tt_estimation  # noqa: E402
est = server.MODELS.estimator.estimate("サイクル長と青時間の関係を知りたい", server.MODELS.embedder.encode("x"), [], [],
                                       ["交差点のサイクル長を長くすることにしました。"])
ex = {t["term"]: t.get("excluded") for t in est["vocab"]["terms"]}
check(ex.get("サイクル長") == "seen_question" and ex.get("青時間") is None and "サイクル長" not in est["sentence"]["mask"]["masked_input"],
      "問題文に出てきた語は専門語彙から除き、文章難易度の計算では伏せる（問題文にない語は残す）")
with server.db() as conn:
    msgs = conn.execute("SELECT m.estimation, pr.seq FROM messages m JOIN presentations pr ON pr.id = m.presentation_id "
                        "WHERE m.participant_id = ? AND m.role = 'user'", (p["id"],)).fetchall()
n_terms, bad = 0, []
for m in msgs:
    shown = [tt_estimation.norm_key(server.question_text_for_estimation(server.QUESTIONS_BY_ID[x["question_id"]]))
             for x in rows if x["seq"] <= m["seq"]]
    for t in json.loads(m["estimation"])["vocab"]["terms"]:
        k = tt_estimation.norm_key(t["term"])
        if t["value"] > 0 and len(k) >= 2:
            n_terms += 1
            if any(k in s for s in shown) != ("seen_question" in (t.get("excluded") or "")):
                bad.append(t)
check(n_terms > 0 and not bad, f"チャットの推定：出題済みの問題文にある語だけ seen_question で除く（{n_terms} 語を確認）")
with server.db() as conn:
    m = conn.execute("SELECT COUNT(*) n, COUNT(presentation_id) k FROM messages WHERE participant_id = ?", (p["id"],)).fetchone()
check(m["n"] > 0 and m["n"] == m["k"], "発話に出題 ID を記録")
check(rows[0]["n_user_messages"] == 1 and rows[0]["elapsed_sec"] == 12.5, "出題ごとの質問数・回答時間")
resp = {i["id"]: 4 for i in server.SURVEY["items"]}
resp.update({i["id"]: i["options"][0] for i in server.SURVEY["choices"]})
check(c.post("/api/survey", json={"responses": {"S01": 3}}).status_code == 400, "答えていない項目があると断る")
check(c.post("/api/survey", json={"responses": resp}).json["stage"] == "end", "アンケートを送ると終了")
check(c.post("/api/start", json={"participant_id": "T001"}).json["resumed"], "同じ ID で入り直すと続きから")

# ---------- 2. 全問不正解：sequence を使い切ってから再出題。上限 45 問で終える ----------
c = start("T002")
seen = []
while True:
    st = c.get("/api/state").json
    if st.get("phase") != "streak":
        break
    _, r = answer(c, False)
    check(r["result"] == "incorrect", f"{len(seen) + 1} 問目 不正解の表示（正しい選択肢は返さない）") if len(seen) < 2 else None
    check("correct_display" not in json.dumps(r), "正答の番号は返さない") if len(seen) < 1 else None
    seen.append(st["question"]["id"])
p, rows = pres_of("T002")
st_rows = [x for x in rows if x["phase"] == "streak"]
check(len(st_rows) == MAXPRES and p["streak_end_reason"] == "max_presentations", f"上限 {MAXPRES} 問で終える（理由 max_presentations）")
O2 = server.sequence_for("T002")
check([x["question_id"] for x in st_rows[:len(SEQ)]] == O2 and not any(x["is_repeat"] for x in st_rows[:len(SEQ)]),
      "sequence を 1 回ずつ出し終えるまでは再出題しない")
check(all(x["is_repeat"] for x in st_rows[len(SEQ):]), "使い切ったあとは再出題（is_repeat を記録）")
check([x["question_id"] for x in st_rows[len(SEQ):len(SEQ) + 3]] == O2[:3], "再出題は不正解の問題のうち、最後に出したのが古い順")
pos = {}
gap_ok = True
for k, x in enumerate(st_rows, 1):
    if x["question_id"] in pos and k - pos[x["question_id"]] - 1 < GAP:
        gap_ok = False
    pos[x["question_id"]] = k
check(gap_ok, f"同じ問題の間には、ほかの問題を {GAP} 問以上はさむ")
counts = {}
for x in st_rows:
    counts[x["question_id"]] = counts.get(x["question_id"], 0) + 1
check(max(counts.values()) <= MAXREP, f"1 問を出すのは {MAXREP} 回まで")
rep = [x for x in st_rows if x["is_repeat"]]
first = {x["question_id"]: x["option_order"] for x in st_rows if not x["is_repeat"]}
check(all(x["option_order"] != first[x["question_id"]] for x in rep), "再出題では選択肢を並べ替える")
check(all(json.loads(x["option_order"]).index(int(KEY[x["question_id"]]["correct"]) - 1) + 1 == x["correct_display"] for x in rep),
      "並べ替えに合わせて正答の番号も変える")
check(all(x["answer_original"] != str(KEY[x["question_id"]]["correct"]) and x["is_correct"] == 0 for x in st_rows),
      "画面の番号 → 元の番号に直して採点")
r0 = st_rows[len(SEQ)]
ident = list(range(len(server.QUESTIONS_BY_ID[r0["question_id"]]["options"])))
check(server.option_order_for("T002", r0["question_id"], 2, ident) == server.option_order_for("T002", r0["question_id"], 2, ident)
      == json.loads(r0["option_order"]),
      "並べ替えは被験者 ID から決まり、同じ被験者なら同じ並び")
check(st["question"]["id"] == AFTER[0] and st["first_after"], "上限に達したら事後フェーズへ")
for _ in AFTER:
    _, r = answer(c, False)
check(r["stage"] == "survey", "事後フェーズのあとはアンケート（上限で終えた場合も）")

# ---------- 3. はじめの 27 問は不正解、再出題で 5 問連続正解 ----------
c = start("T003")
for _ in SEQ:
    answer(c, False)
for _ in range(L):
    _, r = answer(c, True)
    check(r["result"] == "correct", "再出題の問題に正解")
p, rows = pres_of("T003")
check(p["streak_end_reason"] == "streak_reached" and sum(x["is_repeat"] for x in rows) == L, "再出題の問題も連続正解に数える")
check(c.get("/api/state").json["question"]["id"] == AFTER[0], "そのあと事後フェーズへ")

# ---------- 4. 時間の上限（60 分）：次の回答で事後フェーズへ ----------
c = start("T004")
answer(c, True)
with server.db() as conn:
    conn.execute("UPDATE participants SET demo_done_at = ? WHERE pid = 'T004'",
                 ((datetime.now() - timedelta(minutes=server.STREAK["max_minutes"] + 1)).isoformat(),))
answer(c, False)
p, _ = pres_of("T004")
check(p["streak_end_reason"] == "max_minutes" and c.get("/api/state").json["question"]["id"] == AFTER[0],
      f"{server.STREAK['max_minutes']} 分を過ぎたら事後フェーズへ（理由 max_minutes）")
check("max_minutes" not in json.dumps(c.get("/api/state").json), "時間の上限は画面に送らない")

# ---------- 5. 候補がない（1 問 1 回まで）：sequence を使い切ったら終える ----------
saved = server.STREAK["max_repeats"]
server.STREAK["max_repeats"] = 1
c = start("T005")
for _ in SEQ:
    answer(c, False)
server.STREAK["max_repeats"] = saved
p, rows = pres_of("T005")
check(p["streak_end_reason"] == "no_candidates" and len(rows) == len(SEQ) + 1, "再出題できる問題がなければ終える（理由 no_candidates）")

# ---------- 6. 回答時間を送らなかったときは、サーバーで表示からの時間を使う ----------
c = start("T006")
st = c.get("/api/state").json
c.post("/api/answer", json={"question_id": st["question"]["id"], "answer": 1})
_, rows = pres_of("T006")
check(rows[0]["elapsed_sec"] is not None and rows[0]["elapsed_sec"] >= 0, "回答時間の補い")

# ---------- 7. 管理者画面・CSV・条件 ----------
a = app.test_client()
check(a.get("/admin").status_code == 401, "管理者画面はパスワードが要る")
auth = {"Authorization": "Basic " + base64.b64encode(b"admin:check").decode()}
check(a.get("/admin", headers=auth).status_code == 200, "管理者画面")
for pid in ("T001", "T002"):
    page = a.get(f"/admin/p/{pid}", headers=auth)
    check(page.status_code == 200 and "出題と回答" in page.get_data(as_text=True), f"参加者の詳細 {pid}")
for name in ("participants", "presentations", "answers", "messages", "survey", "events", "condition_summary", "question_summary"):
    r = a.get(f"/admin/export/{name}.csv", headers=auth)
    check(r.status_code == 200, f"CSV {name}")
pres_csv = list(csv.DictReader(io.StringIO(a.get("/admin/export/presentations.csv", headers=auth).data.decode("utf-8-sig"))))
t1 = [r for r in pres_csv if r["pid"] == "T001"]
check(len(t1) == L + len(AFTER) and all(r["is_correct"] == "True" for r in t1 if r["type"] == "choice"), "presentations.csv（T001）")
check(sum(r["is_repeat"] == "1" for r in pres_csv if r["pid"] == "T002") == MAXPRES - len(SEQ), "presentations.csv（再出題）")
msg_csv = list(csv.DictReader(io.StringIO(a.get("/admin/export/messages.csv", headers=auth).data.decode("utf-8-sig"))))
check(all(r["presentation_id"] and r["seq"] for r in msg_csv), "messages.csv に出題 ID と何問目か")
check(a.post("/admin/plan", data={"pid": "T009", "condition": "with"}, headers=auth).status_code == 302, "条件の登録")
app.test_client().post("/api/start", json={"participant_id": "T009"})
for side, opposite, condition in (("left", "right", "without"), ("right", "left", "with")):
    pid = f"button-{side}"
    cc = app.test_client()
    started = cc.post("/api/start", json={"participant_id": pid, "start_button": side})
    check(started.status_code == 200 and "condition" not in started.json, f"{side} の開始条件は画面に返さない")
    resumed = cc.post("/api/start", json={"participant_id": pid, "start_button": opposite})
    with server.db() as conn:
        assigned = conn.execute("SELECT condition FROM participants WHERE pid = ?", (pid,)).fetchone()[0]
    check(resumed.json["resumed"] and assigned == condition, f"{side} で割り当て、再開時は維持")
with server.db() as conn:
    check(conn.execute("SELECT condition FROM participants WHERE pid = 'T009'").fetchone()[0] == "with", "登録した条件になる")
    m = conn.execute("SELECT estimation, used_level, p.condition FROM messages JOIN participants p ON p.id = participant_id WHERE role='user' LIMIT 1").fetchone()
check(json.loads(m["estimation"])["level"] in ("低", "中", "高") and (m["used_level"] is None) == (m["condition"] == "without"),
      "推定は両条件で記録し、応答に使うのは推定ありだけ")
bundle = a.get("/admin/export/all.zip", headers=auth)
check(bundle.status_code == 200 and a.get("/admin/export/all.zip").status_code == 401, "ZIP の管理者認証")
with zipfile.ZipFile(io.BytesIO(bundle.data)) as archive:
    expected = {"participants", "presentations", "answers", "messages", "survey", "events", "condition_summary", "question_summary"}
    check(set(archive.namelist()) == {f"{n}.csv" for n in expected}, "ZIP に元データと集計を収録")
    rows = list(csv.DictReader(io.StringIO(archive.read("condition_summary.csv").decode("utf-8-sig"))))
    done = sum(int(r["completed"]) for r in rows)
    check(done == 2 and sum(int(r["end_streak_reached"]) for r in rows) == 1 and sum(int(r["end_max_presentations"]) for r in rows) == 1,
          "条件別の集計は問題を最後まで解いた参加者（T001・T002）")
    rows = list(csv.DictReader(io.StringIO(archive.read("question_summary.csv").decode("utf-8-sig"))))
    check(len(rows) == 2 * (len(SEQ) + len(AFTER)), "条件・問題別の集計（28 問 × 2 条件）")
print(f"\nすべて OK（{ok} 件）。一時 DB：{tmp}")
