# generate.py
# 想定質問（anticipated_questions_traffic.json の 102 文）を、実験サイトと同じ組み立てで LLM に送り、
# 推定あり（推定した理解度の指示を入れる）と推定なし（共通の指示だけ）の応答を作る。
#   - 各文を「その問題で最初にした質問」として扱う（前の会話なし）。推定は問題文の語を除く（サイトと同じ）
#   - 検索は条件によらず同じなので 1 回だけ行い、両条件で同じ資料を使う
#   - 途中経過は progress.jsonl に 1 行ずつ残す（止まっても、もう一度動かせば続きから）
#   - 実験の DB には書き込まない
# 実行（traffic_test/app で）：../../rakuten-env/bin/python ../reports/anticipated_responses_20261210/generate.py
import sys

sys.dont_write_bytecode = True
import json
import os
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
TT = HERE.parents[1]
APP = TT / "app"
sys.path.insert(0, str(APP))
os.environ.setdefault("TT_DB", "/tmp/claude-1000/s/181711303561/scratchpad/unused.sqlite")  # server は問題文の組み立てにだけ使う（起動しない）
import server  # noqa: E402
import tt_estimation  # noqa: E402
import tt_models  # noqa: E402
import tt_prompts  # noqa: E402

CFG = json.load(open(APP / "config.json", encoding="utf-8"))
items = json.load(open(TT / "anticipated_questions_traffic.json", encoding="utf-8"))
QS = {q["id"]: q for q in json.load(open(TT / "traffic.json", encoding="utf-8"))["questions"]}
PROG = HERE / "progress.jsonl"
done = {}
if PROG.exists():
    for line in PROG.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        done[r["id"]] = r

emb = tt_models.PlamoEmbedder()
est = tt_estimation.Estimator(emb)
ret = tt_models.Retriever(CFG["rag_db"], emb, CFG["search"]["top_k"], CFG["search"]["min_similarity"], CFG["search"]["neighbor_chunks"])
llm = tt_models.LLM(CFG["llm_model"], CFG["temperature"], CFG["max_tokens"])
lock = threading.Lock()


def ask(msg, papers, level):
    t0 = time.time()
    try:
        raw = llm.chat(tt_prompts.build_messages(msg, [], papers, level))
        return {"reply": tt_prompts.clean_reply(raw) or raw, "raw": raw, "latency_s": round(time.time() - t0, 1), "error": None}
    except Exception as e:
        return {"reply": None, "raw": None, "latency_s": round(time.time() - t0, 1), "error": str(e)[:300]}


def run(x):
    q = QS.get(x["question"])
    msg = x["utterance"]
    with lock:  # 埋め込み・推定・検索は 1 つずつ
        vec = emb.encode(msg)
        e = est.estimate(msg, vec, [], [], [server.question_text_for_estimation(q)] if q else [])
        r = ret.search(msg, vec)
    with ThreadPoolExecutor(2) as ex:
        fw, fo = ex.submit(ask, msg, r["papers"], e["level"]), ex.submit(ask, msg, r["papers"], None)
        w, o = fw.result(), fo.result()
    row = {**x, "level": e["level"], "sentence": e["sentence"]["score"], "vocab": e["vocab"]["score"],
           "papers": [p["pdf_name"] for p in r["papers"]], "top_similarity": r["top_similarity"],
           "with": w, "without": o, "prompt_version": tt_prompts.VERSION, "estimation_version": tt_estimation.VERSION}
    with lock:
        with open(PROG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(x["id"], e["level"], w["latency_s"], o["latency_s"], w["error"] or "", o["error"] or "", flush=True)


todo = [x for x in items if x["id"] not in done or done[x["id"]]["with"]["error"] or done[x["id"]]["without"]["error"]]
print(f"{len(todo)} 文を作る（済み {len(items) - len(todo)}）", flush=True)
with ThreadPoolExecutor(3) as ex:  # 同時に 3 文（LLM へは最大 6 本）
    list(ex.map(run, todo))
print("done", flush=True)
