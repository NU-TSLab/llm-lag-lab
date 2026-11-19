# ▶️ ragcheck_pooled/run_ragcheck_pooled.py（2026-11-19 新規）
# - 前回（instance_v3）と今回（instance_v6）の応答を RAGChecker で評価する。評価の中身は管理画面のボタンと同じ
#   （model_server.ragcheck → rag_eval.py。参照回答の作り方・指標・LLM も同じ）
# - 違い：既存の DB（rag_checks テーブル）には書かない。DB は読み取り専用で開き、結果は out/results.jsonl に追記する
# - 参加者への影響を抑えるため、LLM を呼ぶ前に毎回、本番の DB を読み、直近 IDLE_MIN 分に参加者の動き
#   （画面の切り替え・質問・参加者の作成）があれば、動きがなくなるまで待つ。本番のモデルサーバー（3101）とは別のプロセス
# - 途中で止めても、記録済みの分は残る。もう一度起動すると、続きから評価する（エラーになった分はやり直す）
# - 起動：PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 ../rakuten-env/bin/python ragcheck_pooled/run_ragcheck_pooled.py
import datetime as dt
import json
import os
import random
import sqlite3
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
sys.path.insert(0, TS)
os.chdir(TS)
DBS = {"v3": os.path.join(TS, "instance_v3/experiment.db"), "v6": os.path.join(TS, "instance_v6/experiment.db")}
WATCH = [os.path.join(TS, p) for p in ("instance_v6/experiment.db", "instance_v6_1/experiment.db")]  # 本番で使う DB
OUT = os.path.join(HERE, "out", "results.jsonl")
IDLE_MIN = float(os.getenv("RAGCHECK_IDLE_MIN", "15"))
STATUS = os.path.join(HERE, "out", "status.json")


def ro(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def last_activity():
    """本番の DB から、参加者の最後の動きの時刻（UTC）と、応答待ちの質問があるかを返す"""
    latest, pending = None, False
    for p in WATCH:
        if not os.path.exists(p):
            continue
        con = ro(p)
        try:
            for q in ("SELECT max(created_at) FROM events", "SELECT max(user_sent_at) FROM exchanges",
                      "SELECT max(received_at) FROM client_timings", "SELECT max(started_at) FROM phases",
                      "SELECT max(ended_at) FROM phases"):
                v = con.execute(q).fetchone()[0]
                if v and (latest is None or v > latest):
                    latest = v
            pending |= con.execute("SELECT count(*) FROM exchanges WHERE status = 'pending'").fetchone()[0] > 0
        finally:
            con.close()
    return (dt.datetime.fromisoformat(latest) if latest else None), pending


def write_status(**kw):
    with open(STATUS, "w", encoding="utf-8") as f:
        json.dump({"updated_at": dt.datetime.now(dt.timezone.utc).isoformat(), **kw}, f, ensure_ascii=False)


_state = {}


def wait_until_idle():
    waited = 0
    while True:
        latest, pending = last_activity()
        now = dt.datetime.now(dt.timezone.utc)
        busy = pending or (latest is not None and (now - latest).total_seconds() < IDLE_MIN * 60)
        if not busy:
            if waited:
                print(f"[{now:%H:%M:%S}] 参加者の動きがなくなったので再開（{waited} 秒待った）", flush=True)
            return
        if waited == 0:
            print(f"[{now:%H:%M:%S}] 参加者の動きあり（最後 {latest}、応答待ち {pending}）→ 待つ", flush=True)
            write_status(**_state, paused=True, last_activity=str(latest))
        time.sleep(30)
        waited += 30


def targets():
    rows = []
    for ver, path in DBS.items():
        con = ro(path)
        try:
            for e in con.execute("""SELECT e.*, p.code, p.condition FROM exchanges e JOIN participants p ON p.id = e.participant_id
                                    WHERE e.status = 'ok' AND p.is_test = 0 ORDER BY e.id"""):
                hist = []
                for h in con.execute("""SELECT user_text, assistant_text FROM exchanges WHERE participant_id = ? AND id < ?
                                        AND phase = ? AND status = 'ok' ORDER BY id""", (e["participant_id"], e["id"], e["phase"])):
                    hist += [{"role": "user", "content": h["user_text"]}, {"role": "assistant", "content": h["assistant_text"]}]
                rows.append({"key": f"{ver}:{e['id']}", "ver": ver, "exchange_id": e["id"], "code": e["code"],
                             "condition": e["condition"], "phase": e["phase"],
                             "payload": {"question": e["user_text"], "response": e["assistant_text"],
                                         "clarified_query": e["clarified_query"],
                                         "retrieved": json.loads(e["retrieved"]) if e["retrieved"] else None,
                                         "history": hist}})
        finally:
            con.close()
    # 途中で止めても偏らないように、版 × 条件 × 段階を順番に回す（各グループの中はランダムな順）
    groups = {}
    for r in rows:
        groups.setdefault((r["ver"], r["condition"], r["phase"]), []).append(r)
    rng = random.Random(0)
    for g in groups.values():
        rng.shuffle(g)
    order, keys = [], sorted(groups)
    while any(groups.values()):
        for k in keys:
            if groups[k]:
                order.append(groups[k].pop())
    return order


def done_keys():
    keys = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("status") in ("ok", "no_reference"):
                    keys.add(r["key"])
    return keys


def main():
    wait_until_idle()
    import model_server as ms  # 埋め込みモデルなどを読み込む（本番のサーバーとは別のプロセス）
    import rag_eval
    _orig = rag_eval.llm_call

    def llm_call(*a, **kw):  # LLM を呼ぶ前に、参加者が動いていないか確かめる
        wait_until_idle()
        return _orig(*a, **kw)

    rag_eval.llm_call = llm_call
    todo = targets()
    done = done_keys()
    todo = [t for t in todo if t["key"] not in done]
    print(f"対象 {len(todo) + len(done)} 件、評価済み {len(done)} 件、残り {len(todo)} 件", flush=True)
    for i, t in enumerate(todo, 1):
        _state.update(total=len(todo) + len(done), done=len(done) + i - 1, current=t["key"])
        write_status(**_state, paused=False)
        t0 = time.time()
        rec = {k: t[k] for k in ("key", "ver", "exchange_id", "code", "condition", "phase")}
        rec["question"], rec["response"] = t["payload"]["question"], t["payload"]["response"]
        try:
            r = ms.ragcheck(t["payload"])
            rec.update(r)
            rec.setdefault("status", "ok")
        except Exception as ex:
            rec.update(status="error", error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc()[-2000:])
        rec["wall_sec"] = round(time.time() - t0, 1)
        rec["evaluated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        m = rec.get("metrics") or {}
        print(f"[{i}/{len(todo)}] {rec['key']} {rec['condition']} {rec['phase']} {rec['status']} "
              f"{rec['wall_sec']}s faith={m.get('faithfulness')} hallu={m.get('hallucination')} f1={m.get('f1')}", flush=True)
    _state.update(done=_state.get("total"), current=None)
    write_status(**_state, paused=False, finished=True)
    print("終了", flush=True)


if __name__ == "__main__":
    main()
