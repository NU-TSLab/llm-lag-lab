# アルファベットの略語を、論文中の使われ方（その語を含む一文）を添えて判定し直す → out/abbrev_ratings.jsonl
import sys, os, json, re, psycopg2
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import specialized_utils as su, rag_eval, rate_terms_prompt as P
MODEL = json.load(open("/home/ts-lab/LLM/LLM_Main/Test_system/model_config.json"))["llm_model"]
cur = psycopg2.connect(su.PGVECTOR_CONNECTION_STRING).cursor()
cur.execute("select content from documents"); text = "\n".join(r[0] for r in cur.fetchall()).replace("\n", " ")
cands = [r for r in json.load(open("out/candidates_raw.json", encoding="utf-8"))
         if re.fullmatch(r"[A-Za-z][A-Za-z\-]{1,15}", r["term"]) and r["freq"] >= 2]
def ctx(t):
    m = [x.group(0) for x in re.finditer(r"[^．。]{0,60}(?<![A-Za-z])" + re.escape(t) + r"(?![A-Za-z])[^．。]{0,60}", text)]
    return " ／ ".join(m[:2])
def rate(batch):
    items = "\n".join(f"{i}: {t}（論文での使われ方：{ctx(t)}）" for i, t in batch)
    for _ in range(3):
        try:
            raw = rag_eval.llm_call(MODEL, P.PROMPT.format(items=items), max_tokens=3000) or ""
            got = {int(a["i"]): a for a in json.loads(re.search(r"\[.*\]", raw, re.S).group(0))}
            if all(i in got for i, _ in batch):
                return [{"term": t, "valid": got[i].get("valid"), "level": got[i].get("level"), "context": True} for i, t in batch]
        except Exception:
            continue
    return [{"term": t, "error": "parse"} for i, t in batch]
batches = [list(enumerate([r["term"] for r in cands[k:k + 10]])) for k in range(0, len(cands), 10)]
with ThreadPoolExecutor(4) as pool, open("out/abbrev_ratings.jsonl", "w", encoding="utf-8") as f:
    for res in pool.map(rate, batches):
        for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("略語", len(cands))
