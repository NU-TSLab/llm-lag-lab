# 実験の記録（読むだけ）のユーザの入力を jReadability で判定し、従来の文章難易度と比べる
import sys, os, sqlite3, csv, json
sys.path.insert(0, os.path.dirname(__file__)); import jread
c = sqlite3.connect("file:/home/ts-lab/LLM/LLM_Main/Test_system/instance/experiment.db?mode=ro", uri=True); c.row_factory = sqlite3.Row
rows = c.execute("select id, user_text, comprehension, sentence_score, vocab_score from exchanges where status='ok' and estimation_trace is not null order by id").fetchall()
out = []
for r in rows:
    x = jread.score(r["user_text"]); out.append({"exchange_id": r["id"], "user_text": r["user_text"], "jread_score": x, "jread_band": jread.band(x),
        "jread_level": jread.level(x), "old_sentence_score": r["sentence_score"], "old_vocab_score": r["vocab_score"], "old_comprehension": r["comprehension"]})
w = csv.DictWriter(open(sys.argv[1], "w", encoding="utf-8-sig", newline=""), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
import collections as C, numpy as np
print("jReadability の3段階", C.Counter(o["jread_level"] for o in out))
print("相関（jReadability の段階 vs 従来の文章難易度）", round(np.corrcoef([o["jread_level"] for o in out],[o["old_sentence_score"] for o in out])[0,1],2))
for o in out: print(o["jread_level"], o["jread_score"], o["old_sentence_score"], o["user_text"][:45].replace("\n"," "))
