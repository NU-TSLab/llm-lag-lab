# 従来の例文（ragdb.sentence_difficulty、読むだけ）を jReadability で判定し直す
import sys, os, csv, psycopg2, collections as C
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import specialized_utils as su, jread
cur = psycopg2.connect(su.PGVECTOR_CONNECTION_STRING).cursor()
cur.execute("select id, text, difficulty from sentence_difficulty order by id")
rows = cur.fetchall(); m = C.Counter(); out = []
for i, t, d in rows:
    x = jread.score(t); lv = jread.level(x); m[(d, lv)] += 1
    out.append({"id": i, "text": t, "old_difficulty": d, "jread_score": x, "jread_band": jread.band(x), "jread_level": lv, "agree": d == lv})
w = csv.DictWriter(open(sys.argv[1], "w", encoding="utf-8-sig", newline=""), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("一致", sum(r["agree"] for r in out), "/", len(out))
for d in (1, 2, 3): print(f"従来{d} →", {lv: m[(d, lv)] for lv in (1, 2, 3)})
