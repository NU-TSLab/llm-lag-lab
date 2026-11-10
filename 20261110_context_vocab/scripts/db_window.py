# 応答の語のくり返しを「直前 N 回の応答」だけに限ったときの 6:4 の判定（実験 DB、読み取り専用・immutable。LLM は使わない）
import sys, sqlite3, collections, statistics as st
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
from embedding_utils import PlamoEmbedder
import estimation_v2 as ev, estimation_context as ec
V = ev.VocabScorer(PlamoEmbedder())
c = sqlite3.connect("file:/home/ts-lab/LLM/LLM_Main/Test_system/instance/experiment.db?mode=ro&immutable=1", uri=True)
rows = c.execute("SELECT participant_id, phase, user_text, assistant_text FROM exchanges ORDER BY participant_id, phase, id").fetchall()
w = lambda s, v: "低" if 0.6 * s + 0.4 * v < 1 else ("中" if 0.6 * s + 0.4 * v < 2 else "高")
th = lambda s, v: "低" if s <= 1.5 and v <= 1 else ("高" if s > 2.4 or v >= 2 else "中")
hist = collections.defaultdict(list); res = collections.defaultdict(list)
for pid, phase, u, a in rows:
    s = ev.sentence_trace(u)["score"]; _, sp = V.trace(u)
    prior = hist[(pid, phase)]
    for name, n in [("off", None), ("asked", 0), ("直前1回", 1), ("直前2回", 2), ("all", 999)]:
        if name == "off": v = sp["score"]
        else:
            h = [x for p in prior[-n:] for x in p] if n else []
            v = ec.apply(sp, u, h + [{"role": "user", "content": u}], exclude_echo=bool(n))["score"]
        res[name].append((w(s, v), th(s, v), v))
    hist[(pid, phase)].append([{"role": "user", "content": u}, {"role": "assistant", "content": a or ""}])
for k, xs in res.items():
    print(f"{k}: 専門語彙 平均 {st.mean(x[2] for x in xs):.2f}／6:4 {dict(collections.Counter(x[0] for x in xs))}／しきい値 {dict(collections.Counter(x[1] for x in xs))}")
