# 理解度の段階（分類プロンプトの 6:4 加重平均と閾値の基準）を、従来と新しい組み合わせで比べる
import sys, os, json, collections as C, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main")
import eval_sentence as ES, embed_texts, eval_sets
def rule(s, v):
    th = "低" if s <= 1.5 and v <= 1 else ("高" if s > 2.4 or v >= 2 else "中")
    w = 0.6 * s + 0.4 * v; return th, ("低" if w < 1 else "中" if w < 2 else "高")
vocab = json.load(open("out/eval_vocab.json", encoding="utf-8"))
OT, OD, OV = ES.old_set(); NT, ND, NV = ES.new_set(sys.argv[1])
Q = embed_texts.embed([r["text"] for r in vocab])
so, _ = ES.knn(OV, OD, Q); sn, _ = ES.knn(NV, ND, Q)
out = []
for r, a, b in zip(vocab, so, sn):
    out.append({**{k: r[k] for k in ("group", "text")}, "old_sentence": float(a), "old_vocab": r["old"], "new_sentence": float(b), "new_vocab": r["new"],
                "old_level_weighted": rule(a, r["old"])[1], "old_level_threshold": rule(a, r["old"])[0],
                "new_level_weighted": rule(b, r["new"])[1], "new_level_threshold": rule(b, r["new"])[0],
                "newvocab_oldsent_weighted": rule(a, r["new"])[1]})
json.dump(out, open("out/eval_combined.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for g in ("A 基本的な質問", "B やや専門的", "C 専門用語", "実験の入力39件"):
    rs = [x for x in out if x["group"] == g]
    f = lambda k: dict(sorted(C.Counter(x[k] for x in rs).items(), key=lambda kv: "低中高".index(kv[0])))
    print(g, len(rs), "| 6:4 従来", f("old_level_weighted"), "→ 辞書だけ新", f("newvocab_oldsent_weighted"), "→ 両方新", f("new_level_weighted"),
          "| 閾値 従来", f("old_level_threshold"), "→ 両方新", f("new_level_threshold"))
