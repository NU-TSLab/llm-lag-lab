# run_prompt_check.py の結果をまとめる（応答の専門用語・文の長さ・jReadability・Markdown・資料番号・時間、推定の分布）
import sys, os, json, re, statistics as st, collections
sys.dont_write_bytecode = True
TS = "/home/ts-lab/LLM/LLM_Main/Test_system"
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, TS)
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import estimation_v2 as ev, prompts_v3
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")

class CachedEmb:
    def __init__(s):
        from embedding_utils import PlamoEmbedder
        s.e = PlamoEmbedder(); s.c = {}
    def encode(s, t):
        if t not in s.c: s.c[t] = s.e.encode(t)
        return s.c[t]
V = ev.VocabScorer(CachedEmb())

MD = re.compile(r"\*\*|^\s{0,3}#{1,6}\s|^\s*[-*+]\s|\|.*\|", re.M)
REF = re.compile(r"資料\s*\d+")

def metrics(text):
    _, sp = V.trace(text)
    t1 = [r["term"] for r in sp["terms"] if (r.get("value") or 0) >= 1]
    t2 = [r["term"] for r in sp["terms"] if (r.get("value") or 0) >= 2]
    sents = prompts_v3.sentences(text)
    jr = ev.sentence_trace(text)["jreadability"]["score"]
    return {"terms1": len(set(t1)), "terms2": len(set(t2)), "terms1_list": sorted(set(t1)), "alpha": len(set(re.findall(r"[A-Za-z][A-Za-z\-]+", text))),
            "n_sent": len(sents), "max_sent": max((len(s) for s in sents), default=0),
            "mean_sent": round(st.mean(len(s) for s in sents), 1) if sents else 0, "chars": len(text), "jr": jr,
            "md": bool(MD.search(text)), "ref": bool(REF.search(text)), "digits": len(re.findall(r"\d+(?:\.\d+)?", text))}

recs = [json.loads(l) for l in open(os.path.join(OUT, "prompt_check.jsonl"), encoding="utf-8")]
rows = []
for r in recs:
    if not r["response"]: rows.append({**r, "m": None}); continue
    m = metrics(r["response"])
    first = (r.get("v3_check") or {}).get("first_response")
    rows.append({**r, "m": m, "m_first": metrics(first) if first and first != r["response"] else None})
json.dump(rows, open(os.path.join(OUT, "prompt_check_metrics.json"), "w"), ensure_ascii=False, indent=1)

def summ(sel, label):
    ms = [x["m"] for x in sel if x["m"]]
    if not ms: return
    f = lambda k: round(st.mean(m[k] for m in ms), 2)
    rew = sum(bool((x.get("v3_check") or {}).get("rewritten")) for x in sel)
    print(f"{label}（{len(ms)}件、失敗 {len(sel) - len(ms)}）: 専門用語(難易度1以上) 平均 {f('terms1')}・0語 {sum(m['terms1']==0 for m in ms)}件／"
          f"難易度2以上 平均 {f('terms2')}／英字語 {f('alpha')}／文の数 {f('n_sent')}（3〜5文 {sum(3<=m['n_sent']<=5 for m in ms)}件）／"
          f"最長の文 {f('max_sent')}字・平均の文 {f('mean_sent')}字／jReadability {f('jr')}（中級後半以上 = 2.5以上 {sum(m['jr']>=2.5 for m in ms)}件）／"
          f"数値 {f('digits')}／Markdown {sum(m['md'] for m in ms)}件・資料番号 {sum(m['ref'] for m in ms)}件／"
          f"書き直し {rew}件／時間 平均 {round(st.mean(x['sec'] for x in sel),1)}秒（最大 {max(x['sec'] for x in sel)}）")

print("■ 応答（同じ16問）")
for key, label in [(("low0", "with", "低"), "低・前回（low0）"), (("v3", "with", "低"), "低・修正版（v3）"),
                   (("base", "with", "中"), "中・前（prompts.py）"), (("v3", "with", "中"), "中・修正版（v3）"),
                   (("v3", "without", None), "推定なし（v3：後処理だけ）")]:
    summ([x for x in rows if (x["mode"], x["cond"], x["level"]) == key], label)

print("\n■ 後処理（問題点9）：後処理前の応答に Markdown・資料番号があった件数 → 後処理後")
for key in [("v3", "with", "低"), ("v3", "with", "中"), ("v3", "without", None)]:
    sel = [x for x in rows if (x["mode"], x["cond"], x["level"]) == key and x.get("v3_check")]
    before = [x["v3_check"]["first_response"] for x in sel]
    fx = collections.Counter(f for x in sel for f in x["v3_check"].get("clean_fixes", []))
    print(key, "前：Markdown", sum(bool(MD.search(b or "")) for b in before), "資料番号", sum(bool(REF.search(b or "")) for b in before),
          "→ 後：Markdown", sum(x["m"]["md"] for x in sel if x["m"]), "資料番号", sum(x["m"]["ref"] for x in sel if x["m"]), dict(fx))

print("\n■ 低・修正版：書き直す前 → 後")
for x in rows:
    if (x["mode"], x["level"]) == ("v3", "低") and x.get("m_first"):
        a, b = x["m_first"], x["m"]
        print(f"  {x['q']}：専門用語 {a['terms1_list']}→{b['terms1_list']}、最長の文 {a['max_sent']}→{b['max_sent']}字、文 {a['n_sent']}→{b['n_sent']}")

p = os.path.join(OUT, "estimate_all.jsonl")
if os.path.exists(p):
    es = [json.loads(l) for l in open(p, encoding="utf-8")]
    print("\n■ 推定（実際の LLM 分類、今の方式）")
    for src in ("新しい確認用データ", "前の評価用 A/B/C"):
        sel = [e for e in es if (e["src"] == src) or (src.startswith("前") and e["src"].startswith("前"))]
        for lv in ("低", "中", "高"):
            c = collections.Counter(e["comprehension"] for e in sel if e["level"] == lv)
            n = sum(c.values())
            if n: print(f"  {src} 想定{lv}（{n}問）: 低 {c['低']}・中 {c['中']}・高 {c['高']}（一致 {c[lv]/n:.0%}）")
    hi = [e for e in es if e["level"] == "高"]
    print("  想定高の文章難易度の内訳:", collections.Counter(e["s"] for e in hi), "専門語彙の平均", round(st.mean(e["v"] for e in hi), 2))
    print("  LLM としきい値の基準・6:4 の基準の一致:",
          f"しきい値 {st.mean(e['comprehension']==e['ref']['threshold_rule'] for e in es):.0%}・6:4 {st.mean(e['comprehension']==e['ref']['weighted_rule'] for e in es):.0%}")
