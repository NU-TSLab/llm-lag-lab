"""範囲の確認：関連はあるが資料では答えられない質問を、テスト用のモデルサーバー（3102、本番と同じ model_server_v8）に送る。
- 1問ずつ、履歴なしの最初の質問として送る（要約・明確化の LLM 呼び出しは起きない）。同時には送らない
- 推定あり・推定なしの両方。結果は results.jsonl に1件ずつ追記（このフォルダの新しいファイルだけに書く）
使い方: python run_probe.py
"""
import json, os, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "http://127.0.0.1:3102/query"
qs = json.load(open(os.path.join(HERE, "questions.json"), encoding="utf-8"))
out = os.path.join(HERE, "results.jsonl")
done = set()
if os.path.exists(out):
    for line in open(out, encoding="utf-8"):
        r = json.loads(line); done.add((r["id"], r["condition"]))

for q in qs:
    for cond in ("without", "with"):
        if (q["id"], cond) in done:
            continue
        body = json.dumps({"history": [{"role": "user", "content": q["q"]}], "condition": cond}).encode()
        req = urllib.request.Request(URL, data=body, method="POST", headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                res = json.loads(r.read())
            err = None
        except Exception as e:
            res, err = {}, f"{type(e).__name__}: {e}"
        rec = {"id": q["id"], "cat": q["cat"], "q": q["q"], "condition": cond, "sec": round(time.time() - t0, 1),
               "error": err or res.get("error"), "result": res}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(q["id"], cond, rec["sec"], "ERR" if rec["error"] else "ok", flush=True)
print("done")
