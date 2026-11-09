# 専門語彙難易度の評価：従来（Test_system/estimation_trace.py と ragdb.technical_terms、読むだけ）と新しい辞書を比べる
import sys, os, json, csv, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import embed_texts, eval_sets, new_vocab
E = embed_texts.embedder()
NEW = new_vocab.VocabScorer(E)
def old_score(text):
    import estimation_trace as et
    ex = et.term_extraction_trace(text)
    sp = et.specialized_trace(ex["terms"], E)
    return sp["score"], [(s["clean"], s.get("matched"), s.get("value_before_low_robust", s.get("value"))) for s in sp["terms"]], sp["low_robust_applied"]
groups = {"A 基本的な質問": eval_sets.A_BASIC, "B やや専門的": eval_sets.B_MID, "C 専門用語": eval_sets.C_EXPERT}
u = list(csv.DictReader(open("out/user_inputs_jreadability.csv", encoding="utf-8-sig")))
groups["実験の入力39件"] = [r["user_text"] for r in u]
rows = []
for g, texts in groups.items():
    for t in texts:
        o, oterms, lr = old_score(t); n = NEW.score(t)
        rows.append({"group": g, "text": t, "old": o, "old_low_robust": lr, "new": n["score"],
                     "old_terms": oterms, "new_terms": [(s["term"], s["result"], s.get("matched"), s["value"]) for s in n["terms"]]})
json.dump(rows, open("out/eval_vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("グループ  件数  従来の平均（範囲）  新しい平均（範囲）  0のままの割合（従来→新）")
for g in groups:
    rs = [r for r in rows if r["group"] == g]
    f = lambda k: f"{st.mean(r[k] for r in rs):.2f}（{min(r[k] for r in rs):.2f}〜{max(r[k] for r in rs):.2f}）"
    z = lambda k: sum(r[k] == 0 for r in rs) / len(rs)
    print(g, len(rs), f("old"), f("new"), f"{z('old'):.0%}→{z('new'):.0%}")
print("\n語ごと（期待の段階 → 従来の値 / 新しい値）")
term_rows = []
for exp, ws in eval_sets.TERMS.items():
    for w in ws:
        o, ot, _ = old_score(w + "とは何ですか？"); n = NEW.score(w + "とは何ですか？")
        ov = next((v for c, m, v in ot if c and w in c), None); nv = next((s["value"] for s in n["terms"] if w in s["term"]), None)
        term_rows.append({"expected": exp, "term": w, "old": ov, "old_matched": next((m for c, m, v in ot if c and w in c), None),
                          "new": nv, "new_detail": next((s for s in n["terms"] if w in s["term"]), None)})
json.dump(term_rows, open("out/eval_terms.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in term_rows: print(r["expected"], r["term"], "従来", r["old"], f"（{r['old_matched']}）", "新", r["new"])
