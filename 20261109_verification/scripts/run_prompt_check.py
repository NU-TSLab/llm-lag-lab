# 問題点 6・8・9 の検査と、問題点 3（「高」）の推定の確認。確認用ポート 3102 だけを使う（3101・5050 には触れない）
#   1. EXP_PROMPT_SET=v3 で起動：確認用データ全問を /estimate（実際の LLM 分類）→ 推定の分布
#      16 問 × {推定あり・低に固定, 推定あり・中に固定, 推定なし} の応答
#   2. EXP_PROMPT_SET=base：16 問 × 推定あり・中に固定（前の「中」のプロンプト）
#   3. EXP_PROMPT_SET=low0：16 問 × 推定あり・低に固定（前回の「低」のプロンプト）
import json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
TS = "/home/ts-lab/LLM/LLM_Main/Test_system"; PY = "/home/ts-lab/LLM/LLM_Main/rakuten-env/bin/python"
PORT = 3102
Q = json.load(open(os.path.join(HERE, "..", "data", "check_questions.json"), encoding="utf-8"))
SIXTEEN = [Q["低"][i] for i in (0, 1, 3, 4, 9, 12, 15, 20)] + [Q["中"][i] for i in (0, 2, 3, 6, 8, 13, 20, 24)]
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/20261109_difficulty_rebuild/scripts")
import eval_sets  # noqa: E402

def post(path, body, timeout=900):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))

def start(mode):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
               EXP_MODEL_PORT=str(PORT), EXP_PROMPT_SET=mode, EXP_ALLOW_FORCE_LEVEL="1")
    log = open(os.path.join(OUT, f"server_{mode}.log"), "w")
    p = subprocess.Popen([PY, "model_server_v3.py"], cwd=TS, env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(400):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception:
            if p.poll() is not None: raise RuntimeError(f"server {mode} exited")
            time.sleep(1)
    info = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/info"))
    print("started", mode, info["server"], info["prompt_version"], flush=True)
    return p

def stop(p):
    p.terminate(); p.wait(timeout=60)

def gen(f, mode, cond, level):
    for q in SIXTEEN:
        t = time.time()
        try:
            body = {"history": [{"role": "user", "content": q}], "condition": cond}
            if level: body["force_level"] = level
            r = post("/query", body); err = None
        except Exception as e:
            r, err = {}, f"{type(e).__name__}: {e}"
        rec = {"mode": mode, "cond": cond, "level": level, "q": q, "sec": round(time.time() - t, 1), "error": err,
               "response": r.get("response"), "comprehension": r.get("comprehension"), "v3_check": r.get("v3_check"),
               "prompt_version": r.get("prompt_version"), "estimated": ((r.get("estimation_trace") or {}).get("forced_level") or {}).get("estimated")}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(mode, cond, level, rec["sec"], "s", (rec["response"] or err or "")[:40].replace("\n", " "), flush=True)

if __name__ == "__main__":
    f = open(os.path.join(OUT, "prompt_check.jsonl"), "a", encoding="utf-8")
    p = start("v3")
    try:
        items = [(lv, q, "新しい確認用データ") for lv in ("低", "中", "高") for q in Q[lv]]
        items += [("低", q, "前の評価用 A") for q in eval_sets.A_BASIC] + [("中", q, "前の評価用 B") for q in eval_sets.B_MID] \
               + [("高", q, "前の評価用 C") for q in eval_sets.C_EXPERT]
        with open(os.path.join(OUT, "estimate_all.jsonl"), "w", encoding="utf-8") as g:
            for lv, q, src in items:
                e = post("/estimate", {"text": q})
                g.write(json.dumps({"level": lv, "q": q, "src": src, "comprehension": e["comprehension"],
                                    "s": e["sentence_score"], "v": e["vocab_score"], "raw": e["classification_raw"],
                                    "ref": e["trace"]["classification"]["reference"],
                                    "jr": e["trace"]["sentence"]["jreadability"]}, ensure_ascii=False) + "\n")
        print("estimate done", flush=True)
        gen(f, "v3", "with", "低"); gen(f, "v3", "with", "中"); gen(f, "v3", "without", None)
    finally:
        stop(p)
    p = start("base")
    try:
        gen(f, "base", "with", "中")
    finally:
        stop(p)
    p = start("low0")
    try:
        gen(f, "low0", "with", "低")
    finally:
        stop(p)
    print("ALL DONE", flush=True)
