"""cases.json を、テスト用サーバー（3102、model_server_v10）に1件ずつ送る。
Test_system で ../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/run_cases.py。同時には送らない。
結果は results.jsonl に1件ずつ追記（途中で止まっても、続きから再開できる）"""
import json, os, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "http://127.0.0.1:3102/query"
C = json.load(open(os.path.join(HERE, "cases.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "results.jsonl")
done = set()
if os.path.exists(OUT):
    for line in open(OUT, encoding="utf-8"):
        r = json.loads(line); done.add((r["id"], r["condition"], r.get("turn", 1)))


def ask(history, cond):
    body = json.dumps({"history": history, "condition": cond}).encode()
    req = urllib.request.Request(URL, data=body, method="POST", headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read()), None, round(time.time() - t0, 1)
    except Exception as e:
        return {}, f"{type(e).__name__}: {e}", round(time.time() - t0, 1)


def save(rec):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(rec["id"], rec["condition"], rec.get("turn", 1), rec["sec"], "ERR" if rec["error"] else "ok", flush=True)


for c in C["single"]:
    for cond in ("without", "with"):
        if (c["id"], cond, 1) in done:
            continue
        res, err, sec = ask([{"role": "user", "content": c["q"]}], cond)
        save({"id": c["id"], "cat": c["cat"], "expect": c["expect"], "q": c["q"], "condition": cond, "turn": 1,
              "sec": sec, "error": err or res.get("error"), "result": res})

for s in C["multi"]:
    for cond in ("without", "with"):
        hist = []
        for i, (q, ex) in enumerate(zip(s["turns"], s["expect"]), start=1):
            hist.append({"role": "user", "content": q})
            if (s["id"], cond, i) in done:
                break  # 会話の途中からの再開はしない（やり直すときは、その会話の行を消してから）
            res, err, sec = ask(hist, cond)
            save({"id": s["id"], "cat": s["cat"], "expect": ex, "q": q, "condition": cond, "turn": i,
                  "sec": sec, "error": err or res.get("error"), "result": res})
            hist.append({"role": "assistant", "content": res.get("response") or ""})
print("done")
