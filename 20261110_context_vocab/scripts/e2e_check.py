# model_server_v5.py の配線の確認（確認用ポート 3102 だけ。本番の 3101・5050 の負荷を増やさないよう、少ない回数で）
#   1. /query（推定あり）：「交通の研究について教えて」→ 応答 → 「遺伝的アルゴリズムとは何ですか？」（応答を履歴に入れて）
#   2. /estimate：同じ質問を、履歴あり・なしで
import json, os, subprocess, time, urllib.request
OUT = "/home/ts-lab/LLM/LLM_Main/20261110_context_vocab/out"; TS = "/home/ts-lab/LLM/LLM_Main/Test_system"
PY = "/home/ts-lab/LLM/LLM_Main/rakuten-env/bin/python"; PORT = 3102
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", EXP_MODEL_PORT=str(PORT))
p = subprocess.Popen([PY, "model_server_v5.py"], cwd=TS, env=env, stdout=open(f"{OUT}/server_v5.log", "w"), stderr=subprocess.STDOUT)
try:
    for _ in range(400):
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception:
            if p.poll() is not None: raise RuntimeError("exited")
            time.sleep(1)
    info = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/info"))
    print("info:", info["server"], info["context_exclude"], info["prompt_version"])
    h = [{"role": "user", "content": "交通の研究について教えて"}]
    r1 = post("/query", {"history": h, "condition": "with"})
    print("1回目:", r1["comprehension"], "|", r1["response"][:120])
    h += [{"role": "assistant", "content": r1["response"]}, {"role": "user", "content": "遺伝的アルゴリズムとは何ですか？"}]
    if "遺伝的アルゴリズム" not in r1["response"]:
        print("（1回目の応答に「遺伝的アルゴリズム」が出なかったので、例の応答に置き換える）")
        h[1]["content"] = "遺伝的アルゴリズムを用いた交通制御や、深層学習によって滞留時間を減らす信号制御などを行っています。"
    r2 = post("/query", {"history": h, "condition": "with"})
    c = r2["estimation_trace"]["specialized"]["context"]
    print("2回目:", r2["comprehension"], "s", r2["sentence_score"], "v", r2["vocab_score"], "補正前 v", c["score_without_context"], "除いた語", c["excluded"],
          "| trace", r2["estimation_trace"]["version"], "\n   ", r2["response"][:150])
    for name, body in [("履歴あり", {"text": "遺伝的アルゴリズムの交叉率はどう設定しましたか？", "history": h[:2] + [{"role": "user", "content": "遺伝的アルゴリズムの交叉率はどう設定しましたか？"}]}),
                       ("履歴なし", {"text": "遺伝的アルゴリズムの交叉率はどう設定しましたか？"})]:
        e = post("/estimate", body); c = e["trace"]["specialized"]["context"]
        print(f"/estimate {name}:", e["comprehension"], "s", e["sentence_score"], "v", e["vocab_score"], "補正前", c["score_without_context"], "除いた語", c["excluded"], "履歴", c["history_available"])
    json.dump({"r1": r1, "r2": r2}, open(f"{OUT}/e2e.json", "w"), ensure_ascii=False, indent=1)
finally:
    p.terminate(); p.wait(timeout=60)
print("DONE")
