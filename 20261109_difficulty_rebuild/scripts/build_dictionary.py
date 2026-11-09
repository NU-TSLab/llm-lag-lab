# 新しい専門用語辞書を作る（out/new_technical_terms.json / .csv / _emb.npy）
# 難易度の決め方：
#   1. BCCWJ（一般の書き言葉）で段階1〜2（100万語あたり 14 回以上）の語 → 0（一般語）
#   2. それ以外 → LLM の判定（初学者にとっての難しさ 0〜3、論文での意味で判定）
#   3. LLM が「語として成り立たない」とした語（切れ端・文字化け・人名など）は入れない
#   4. アルファベットの略語は、論文中の使われ方を添えて判定し直した結果を使う
import sys, os, json, csv, collections as C, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
cands = json.load(open("out/candidates_raw.json", encoding="utf-8"))
rat = {}
for l in open("out/term_ratings.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if "error" not in r: rat[r["term"]] = r
# 略語は、論文中の使われ方を添えて判定し直した結果を優先する（文脈なしでは「ATT」などが語として成り立たないと判定されたため）
if os.path.exists("out/abbrev_ratings.jsonl"):
    for l in open("out/abbrev_ratings.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if "error" not in r: rat[r["term"]] = r
rows, dropped, unrated = [], C.Counter(), []
for c in cands:
    t = c["term"]
    if c["bccwj_band"] in (1, 2):
        rows.append({**c, "level": 0, "level_source": "BCCWJ（段階1〜2の一般語）", "llm_level": rat.get(t, {}).get("level")}); continue
    r = rat.get(t)
    if r is None:
        dropped["LLM に聞いていない（1回だけの2語以上の連結）" if c["freq"] == 1 else "判定に失敗"] += 1; unrated.append(t); continue
    if r["valid"] != 1 or r["level"] not in (0, 1, 2, 3):
        dropped["語として成り立たない（LLM）"] += 1; continue
    rows.append({**c, "level": int(r["level"]), "level_source": "LLM（初学者にとっての難しさ）", "llm_level": r["level"]})
rows.sort(key=lambda r: (-r["level"], -r["freq"]))
json.dump(rows, open("out/new_technical_terms.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
with open("out/new_technical_terms.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["term", "level", "level_source", "llm_level", "freq", "n_pdfs", "bccwj_pmw", "bccwj_band", "has_unknown_token"])
    w.writeheader(); [w.writerow({k: r.get(k) for k in w.fieldnames}) for r in rows]
print("辞書", len(rows), "語 ／ 難易度", dict(sorted(C.Counter(r["level"] for r in rows).items())), "／ 入れなかった語", dict(dropped))
if "--embed" in sys.argv:
    sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main")
    from embedding_utils import PlamoEmbedder
    torch.set_num_threads(24)
    e = PlamoEmbedder()
    E = np.array([e.encode(r["term"]) for r in rows], dtype=np.float32)
    np.save("out/new_technical_terms_emb.npy", E); print("埋め込み", E.shape)
