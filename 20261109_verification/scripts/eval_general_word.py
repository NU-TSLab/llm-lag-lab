# 問題点5の検証：一般語の扱いをどれにするのがよいか（専門語彙難易度の計算だけを変えて比べる）
#   判定のしかた（辞書にない語が一般語か）
#     A  = ユーザの語そのものを BCCWJ で引き、段階 3 以下なら一般語（今の新方式）
#     B  = ユーザの語そのものを vocab_difficulty（ragdb、読むだけ）で引き、難易度 2 以下なら一般語（前の表を使う）
#     C  = 前の計算どおり：辞書で最も近い語を vocab_difficulty で引き、難易度 2 以下なら一般語
#   平均のしかた
#     含める = 一般語の 0 も平均に入れる（前と同じ）／除く = 0 の語は平均に入れない（専門用語だけの平均）
# 辞書（difficulty_v2/new_technical_terms.json）に一致した語は、どの案でも辞書の難易度を使う
import sys, os, json, statistics as st
sys.dont_write_bytecode = True
TS = "/home/ts-lab/LLM/LLM_Main/Test_system"
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, TS)
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/20261109_difficulty_rebuild/scripts")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
import psycopg2, numpy as np
import estimation_v2 as ev
import eval_sets
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out")
Q = json.load(open(os.path.join(HERE, "..", "data", "check_questions.json"), encoding="utf-8"))

class CachedEmb:
    def __init__(s):
        from embedding_utils import PlamoEmbedder
        s.e = PlamoEmbedder(); s.c = {}
    def encode(s, t):
        if t not in s.c: s.c[t] = s.e.encode(t)
        return s.c[t]
E = CachedEmb()
V = ev.VocabScorer(E)

conn = psycopg2.connect(os.environ["PGVECTOR_CONNECTION_STRING"].rsplit("/", 1)[0] + "/ragdb"); conn.set_session(readonly=True)
cur = conn.cursor(); _vd = {}
def vocab_difficulty(lemma):
    """前の計算と同じ引き方（WHERE lemma = %s LIMIT 1）"""
    if lemma not in _vd:
        cur.execute("SELECT difficulty FROM public.vocab_difficulty WHERE lemma = %s LIMIT 1", (lemma,))
        r = cur.fetchone(); _vd[lemma] = int(r[0]) if r and r[0] is not None else None
    return _vd[lemma]

def values(text, judge):
    vals = []
    for x in V.extract(text)["items"]:
        s = x["term"]
        if x["kind"] == "dict":
            vals.append((s, V.level[s], "dict")); continue
        lem = x.get("lemma") or s
        if judge == "A":
            _, band = V.bccwj.get(lem, V.bccwj.get(s, (0.0, None)))
            if band is not None and band <= ev.GENERAL_BAND_MAX: vals.append((s, 0, "general")); continue
        elif judge == "B":
            g = vocab_difficulty(lem)
            if g is None: g = vocab_difficulty(s)
            if g is not None and g <= 2: vals.append((s, 0, "general")); continue
        near, sim = V._nn(s); L = V.level[near]
        if judge == "C":
            g = vocab_difficulty(near)
            if g is not None and g <= 2: vals.append((s, 0, f"general(近い語 {near})")); continue
        if sim >= ev.NN_MIN:
            vals.append((s, 0.0 if L == 0 else round(1 + (L - 1) * sim, 2), f"similar {near}"))
        else:
            vals.append((s, 0, f"low_sim {near}"))
    return vals

def mean(vals, include_zero):
    vs = [v for _, v, _ in vals] if include_zero else [v for _, v, _ in vals if v > 0]
    if not vs: return 0.0
    w = [(v + 1) ** ev.WEIGHT_GAMMA for v in vs]
    return round(sum(v * k for v, k in zip(vs, w)) / sum(w), 2)

def weighted_rule(s, v):
    w = 0.6 * s + 0.4 * v
    return "低" if w < 1 else ("中" if w < 2 else "高")
def threshold_rule(s, v):
    if s <= 1.5 and v <= 1: return "低"
    if s > 2.4 or v >= 2: return "高"
    return "中"

items = [(lv, q, "新しい確認用データ") for lv in ("低", "中", "高") for q in Q[lv]]
items += [("低", q, "前の評価用 A") for q in eval_sets.A_BASIC] + [("中", q, "前の評価用 B") for q in eval_sets.B_MID] \
       + [("高", q, "前の評価用 C") for q in eval_sets.C_EXPERT]
S = {q: ev.sentence_trace(q)["score"] for _, q, _ in items}

VARIANTS = [(j, inc) for j in ("A", "B", "C") for inc in (True, False)]
name = lambda j, inc: f"{j}・{'含める' if inc else '除く'}"
rows = []
for lv, q, src in items:
    r = {"level": lv, "q": q, "src": src, "s": S[q]}
    for j in ("A", "B", "C"):
        vals = values(q, j); r[f"terms_{j}"] = vals
        for inc in (True, False):
            v = mean(vals, inc); r[name(j, inc)] = v
    rows.append(r)
json.dump(rows, open(os.path.join(OUT, "general_word_rows.json"), "w"), ensure_ascii=False, indent=1)

# 語ごとの確認（TERMS：期待の段階 0〜3）
term_res = {}
for j in ("A", "B", "C"):
    ok = near1 = 0; by = {}
    for exp, ws in eval_sets.TERMS.items():
        for w in ws:
            vals = values(w + "とは何ですか？", j)
            v = next((x[1] for x in vals if w in x[0]), 0)
            by.setdefault(exp, []).append(v); ok += round(v) == exp; near1 += abs(v - exp) <= 1
    term_res[j] = {"一致": ok, "差1以内": near1, "期待の段階ごとの平均": {k: round(st.mean(v), 2) for k, v in by.items()}}

LV = {"低": 0, "中": 1, "高": 2}
print("■ 語ごと（43語、期待の段階 0〜3）")
for j, t in term_res.items(): print(f"  {j}: 一致 {t['一致']}/43、差1以内 {t['差1以内']}/43、平均 {t['期待の段階ごとの平均']}")
print("\n■ 質問ごと（想定の理解度ごとの専門語彙の平均、想定との順位相関、最終判定の一致率）")
summary = {}
for j, inc in VARIANTS:
    k = name(j, inc)
    m = {lv: round(st.mean(r[k] for r in rows if r["level"] == lv), 2) for lv in LV}
    rho = spearmanr([LV[r["level"]] for r in rows], [r[k] for r in rows]).correlation
    zero_low = sum(r[k] == 0 for r in rows if r["level"] == "低") / sum(r["level"] == "低" for r in rows)
    acc_w = st.mean(weighted_rule(r["s"], r[k]) == r["level"] for r in rows)
    acc_t = st.mean(threshold_rule(r["s"], r[k]) == r["level"] for r in rows)
    per = {lv: {p: sum(weighted_rule(r["s"], r[k]) == p for r in rows if r["level"] == lv) for p in LV} for lv in LV}
    summary[k] = {"mean": m, "rho": round(rho, 3), "zero_low": round(zero_low, 3), "acc_weighted": round(acc_w, 3),
                  "acc_threshold": round(acc_t, 3), "weighted_confusion": per}
    print(f"  {k}: 平均 低{m['低']} 中{m['中']} 高{m['高']}／相関 {rho:.3f}／低で0の割合 {zero_low:.0%}／"
          f"6:4一致 {acc_w:.0%}／しきい値一致 {acc_t:.0%}／6:4の内訳 {per}")
json.dump({"terms": term_res, "questions": summary, "n": {lv: sum(r['level'] == lv for r in rows) for lv in LV}},
          open(os.path.join(OUT, "general_word_summary.json"), "w"), ensure_ascii=False, indent=1)
# 案で値が変わった語
print("\n■ A と B で一般語の判定が分かれた語")
diff = {}
for r in rows:
    a = {t: v for t, v, _ in r["terms_A"]}; b = {t: v for t, v, _ in r["terms_B"]}
    for t in a:
        if t in b and (a[t] == 0) != (b[t] == 0): diff[t] = (a[t], b[t])
print("  ", diff)
