# 実験 DB（読み取り専用・immutable）の発話で、補正のモード（off / asked / all）ごとの専門語彙と 6:4 の判定（LLM は使わない）
import sys, json, sqlite3, collections, statistics as st
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
from embedding_utils import PlamoEmbedder
import estimation_v2 as ev, estimation_context as ec
V = ev.VocabScorer(PlamoEmbedder())
c = sqlite3.connect("file:/home/ts-lab/LLM/LLM_Main/Test_system/instance/experiment.db?mode=ro&immutable=1", uri=True)
rows = c.execute("SELECT id, participant_id, phase, user_text, assistant_text FROM exchanges ORDER BY participant_id, phase, id").fetchall()
def w(s, v):
    x = 0.6 * s + 0.4 * v
    return "低" if x < 1 else ("中" if x < 2 else "高")
hist = collections.defaultdict(list); out = []
for i, pid, phase, u, a in rows:
    h = hist[(pid, phase)] + [{"role": "user", "content": u}]
    s = ev.sentence_trace(u)["score"]; _, sp = V.trace(u)
    r = {"q": u, "phase": phase, "s": s, "off": sp["score"],
         "asked": ec.apply(sp, u, h, exclude_echo=False)["score"], "all": ec.apply(sp, u, h, exclude_echo=True)["score"]}
    for m in ("off", "asked", "all"): r["lv_" + m] = w(s, r[m])
    out.append(r)
    hist[(pid, phase)] += [{"role": "user", "content": u}, {"role": "assistant", "content": a or ""}]
json.dump(out, open("/home/ts-lab/LLM/LLM_Main/20261110_context_vocab/out/db_modes.json", "w"), ensure_ascii=False, indent=1)
print("発話", len(out))
for m in ("off", "asked", "all"):
    print(f"{m}: 専門語彙の平均 {st.mean(r[m] for r in out):.2f}、6:4 の判定 {dict(collections.Counter(r['lv_' + m] for r in out))}")
print("off と all で判定が変わった発話:")
for r in out:
    if r["lv_off"] != r["lv_all"]:
        print(f"  {r['lv_off']}→{r['lv_all']}（asked {r['lv_asked']}） s={r['s']:g} v {r['off']}→{r['all']}  {r['q'][:55]}")
