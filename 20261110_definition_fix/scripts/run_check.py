# 用語の質問への対応（model_server_v4.py）の検査。確認用ポート 3102 だけを使う（3101・5050 には触れない）
#   v3（前）：12 問 × {推定なし, 推定あり・中に固定}
#   v4（修正版）：12 問 × {推定なし, 推定あり・低／中／高に固定}
import json, os, subprocess, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
TS = "/home/ts-lab/LLM/LLM_Main/Test_system"; PY = "/home/ts-lab/LLM/LLM_Main/rakuten-env/bin/python"; PORT = 3102
DEF = ["ロバストとは何ですか？", "プローブデータとは何ですか？", "オフセットとは何ですか？", "強化学習とは何ですか？",
       "ニューラルネットワークって何ですか？", "交通シミュレータとは何ですか？", "滞留長とは何ですか？", "ヒューリスティックとは何ですか？"]
CTRL_OUT = ["この研究では GPU を何台使って実験しましたか？", "鉄道の踏切で列車の向きを検知する研究の結果を教えてください。"]
CTRL_IN = ["遺伝的アルゴリズムでオフセットを探索すると、どんな結果になりましたか？", "赤信号待ち車両の滞留長は、どうやって予測していますか？"]
QS = [("def", q) for q in DEF] + [("ctrl_out", q) for q in CTRL_OUT] + [("ctrl_in", q) for q in CTRL_IN]


def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))


def start(script):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
               EXP_MODEL_PORT=str(PORT), EXP_ALLOW_FORCE_LEVEL="1")
    p = subprocess.Popen([PY, script], cwd=TS, env=env, stdout=open(os.path.join(OUT, f"server_{script}.log"), "w"),
                         stderr=subprocess.STDOUT)
    for _ in range(400):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception:
            if p.poll() is not None: raise RuntimeError(script + " exited")
            time.sleep(1)
    print("started", json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/info"))["prompt_version"], flush=True)
    return p


def run(f, tag, settings):
    for kind, q in QS:
        for cond, lv in settings:
            t = time.time()
            body = {"history": [{"role": "user", "content": q}], "condition": cond}
            if lv: body["force_level"] = lv
            try:
                r = post("/query", body); err = None
            except Exception as e:
                r, err = {}, repr(e)
            rec = {"server": tag, "kind": kind, "q": q, "cond": cond, "level": lv, "sec": round(time.time() - t, 1), "error": err,
                   "response": r.get("response"), "definition_check": r.get("definition_check"),
                   "first_response": (r.get("v3_check") or {}).get("first_response"), "prompt_version": r.get("prompt_version")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(tag, cond, lv, rec["sec"], q[:15], "→", (rec["response"] or err or "")[:50].replace("\n", " "), flush=True)


if __name__ == "__main__":
    f = open(os.path.join(OUT, "check.jsonl"), "w", encoding="utf-8")
    for script, tag, settings in [("model_server_v3.py", "v3", [("without", None), ("with", "中")]),
                                  ("model_server_v4.py", "v4", [("without", None), ("with", "低"), ("with", "中"), ("with", "高")])]:
        p = start(script)
        try:
            run(f, tag, settings)
        finally:
            p.terminate(); p.wait(timeout=60)
    print("ALL DONE", flush=True)
