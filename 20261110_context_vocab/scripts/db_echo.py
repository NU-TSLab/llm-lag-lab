# 実験 DB（読み取り専用・immutable）の発話で、応答の語のくり返し・意味を尋ねる語がどれくらいあるか（専門語彙の値だけ。LLM は使わない）
import sys, json, sqlite3, collections
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
from embedding_utils import PlamoEmbedder
import estimation_v2 as ev, estimation_context as ec
V = ev.VocabScorer(PlamoEmbedder())
c = sqlite3.connect("file:/home/ts-lab/LLM/LLM_Main/Test_system/instance/experiment.db?mode=ro&immutable=1", uri=True)
rows = c.execute("SELECT id, participant_id, phase, user_text, assistant_text FROM exchanges ORDER BY participant_id, phase, id").fetchall()
hist = collections.defaultdict(list); out = []
for i, pid, phase, u, a in rows:
    h = hist[(pid, phase)] + [{"role": "user", "content": u}]
    _, sp = V.trace(u); r = ec.apply(sp, u, h)
    out.append({"id": i, "pid": pid, "phase": phase, "q": u, "before": sp["score"], "after": r["score"], "excluded": r["context"]["excluded"],
                "terms": [(t["term"], t.get("value")) for t in sp["terms"] if (t.get("value") or 0) > 0]})
    hist[(pid, phase)] += [{"role": "user", "content": u}, {"role": "assistant", "content": a or ""}]
json.dump(out, open("/home/ts-lab/LLM/LLM_Main/20261110_context_vocab/out/db_echo.json", "w"), ensure_ascii=False, indent=1)
n = len(out); with_terms = [o for o in out if o["terms"]]
ech = [o for o in out if any(e["reason"] == "echo" for e in o["excluded"])]
ask = [o for o in out if any(e["reason"] == "asked" for e in o["excluded"])]
print(f"発話 {n}、専門用語（値>0）を含む {len(with_terms)}、応答の語のくり返しあり {len(ech)}、意味を尋ねる語あり {len(ask)}")
for o in out:
    if o["excluded"]:
        print(f"  [{o['phase']}] {o['q']}\n     語 {o['terms']}  専門語彙 {o['before']} → {o['after']}  除く {[(e['term'], e['reason']) for e in o['excluded']]}")
print("専門用語があるのに除かなかった発話の例:")
for o in with_terms:
    if not o["excluded"]: print(f"  [{o['phase']}] {o['q'][:60]}  {o['terms']}")
