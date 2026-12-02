"""同時に使う人数と応答時間（2026-12-02）。確認用ポート 3102 の model_server_v12 に直接送る（本番には触れない）
- モデルサーバーは /query 全体を 1 つのロック（model_server._lock）の中で処理するので、同時に来た質問は 1 つずつ順番に処理される
- burst：N 人が同時に 1 問ずつ送る（いちばん重い瞬間）。最初の質問（履歴なし）と、2 問目以降（履歴あり → 話の流れの整理で LLM を 2 回多く呼ぶ）の 2 通り
- session：M 人が、それぞれ「質問 → 回答を待つ → 読んで次を書く → 質問 …」を DURATION 秒くり返す（実際の使い方）
  読んで次を書く時間は、11/19 の参加者の記録（client_timings の think_ms + type_ms、172 件、中央値 45 秒）から無作為に選ぶ
- 結果：burst.jsonl・session.jsonl（1 問 1 行）
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/2_load_test/load_test.py burst|session"""
import json
import os
import random
import sqlite3
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
URL = os.getenv("EXP_TEST_MODEL_URL", "http://127.0.0.1:3102")
CASES = json.load(open(os.path.join(os.path.dirname(HERE), "1_single_shot", "cases.json"), encoding="utf-8"))["cases"]
POOL = [c["q"] for c in CASES if c["id"][0] in "LMHD"]  # 交通の質問
FOLLOW = ["それってどういうこと？", "もう少し詳しく教えて", "その結果はどうなったの？", "なんでそうなるの？"]
lock = threading.Lock()


def query(history, condition):
    req = urllib.request.Request(URL + "/query", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"history": history, "seen_history": history, "condition": condition}).encode())
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            res = json.load(r)
        return res, round(time.time() - t, 2), None
    except Exception as e:  # noqa: BLE001
        return None, round(time.time() - t, 2), f"{type(e).__name__}: {e}"


def llm_probe() -> float | None:
    """LLM サーバー（研究室で共有）そのものの速さ：短い問いを 1 回直接送った時間（秒）。こちらのロック待ちとは別に、混み具合を見る"""
    sys.path.insert(0, os.path.dirname(TS))
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.path.dirname(TS), ".env"), override=True)
        from openwebui_client import OpenWebUIClient
        t = time.time()
        OpenWebUIClient().chat_completion(model="openai/gpt-oss-120b", messages=[{"role": "user", "content": "1+1は？数字だけ答えて"}],
                                          max_tokens=200, temperature=0, reasoning_effort="low")
        return round(time.time() - t, 2)
    except Exception:  # noqa: BLE001
        return None


def write(f, row):
    with lock:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def burst():
    prev = [{"role": "user", "content": "信号の研究ってどんなことをしているの？"},
            {"role": "assistant", "content": "交通信号の研究では、信号の青になる時間やとなりの信号とのタイミングのずれを工夫して、車が止まらずに通れるようにする方法を調べています。"}]
    with open(os.path.join(HERE, "burst.jsonl"), "w", encoding="utf-8") as f:
        for kind in ("first", "later"):
            for n in (1, 2, 3, 4, 5, 6, 8, 10):
                probe = llm_probe()
                barrier = threading.Barrier(n)
                rows = []

                def user(i):
                    q = POOL[(i * 3 + n) % len(POOL)]
                    hist = ([] if kind == "first" else prev) + [{"role": "user", "content": q}]
                    barrier.wait()
                    res, sec, err = query(hist, "with" if i % 2 == 0 else "without")
                    rows.append(sec)
                    write(f, {"kind": kind, "n": n, "user": i, "sec": sec, "error": err, "llm_probe_before": probe,
                              "server_total": ((res or {}).get("timings_sec") or {}).get("total")})

                ts = [threading.Thread(target=user, args=(i,)) for i in range(n)]
                [t.start() for t in ts]
                [t.join() for t in ts]
                print(f"burst {kind} n={n}: 最長 {max(rows):.1f}s 平均 {sum(rows) / n:.1f}s  1分超 {sum(s > 60 for s in rows)}/{n}"
                      f"（直前の LLM 1 回 {probe}s）", flush=True)


def gaps():
    c = sqlite3.connect(f"file:{os.path.join(TS, 'instance_v6', 'experiment.db')}?immutable=1", uri=True)
    out = []
    for (tm,) in c.execute("SELECT t.timing FROM client_timings t JOIN participants p ON p.id = t.participant_id WHERE p.is_test = 0"):
        d = json.loads(tm)
        if d.get("think_ms") is not None and d.get("type_ms") is not None:
            out.append((d["think_ms"] + d["type_ms"]) / 1000)
    return out


def session(ms=(2, 4, 6, 8), duration=300):
    G = gaps()
    with open(os.path.join(HERE, "session.jsonl"), "w", encoding="utf-8") as f:
        for m in ms:
            probe = llm_probe()
            t_end = time.time() + duration
            rows = []
            rnd = random.Random(m)

            def user(i):
                time.sleep(rnd.uniform(0, 20))  # 始める時刻を少しずらす
                hist, k = [], 0
                while time.time() < t_end:
                    q = POOL[(i * 5 + k) % len(POOL)] if k % 3 == 0 else FOLLOW[(i + k) % len(FOLLOW)]
                    res, sec, err = query(hist + [{"role": "user", "content": q}], "with" if i % 2 == 0 else "without")
                    rows.append(sec)
                    write(f, {"m": m, "user": i, "turn": k + 1, "sec": sec, "error": err, "llm_probe_before": probe,
                              "server_total": ((res or {}).get("timings_sec") or {}).get("total")})
                    if res:
                        hist += [{"role": "user", "content": q}, {"role": "assistant", "content": res["response"]}]
                    k += 1
                    time.sleep(rnd.choice(G))

            ts = [threading.Thread(target=user, args=(i,)) for i in range(m)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            s = sorted(rows)
            print(f"session m={m}: {len(s)} 問、中央値 {s[len(s) // 2]:.1f}s、最長 {s[-1]:.1f}s、1分超 {sum(x > 60 for x in s)}/{len(s)}"
                  f"（始める前の LLM 1 回 {probe}s、終わったあと {llm_probe()}s）", flush=True)


if __name__ == "__main__":
    what = sys.argv[1:] or ["burst", "session"]
    if "burst" in what:
        burst()
    if "session" in what:
        session()
