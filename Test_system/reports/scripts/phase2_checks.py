"""フェーズ2：問題点の確認に使う集計（読むだけ）。結果は reports/out/phase2_checks.json"""
import json, math, re, statistics as st, sys
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
from scipy import stats
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import load, save_json, TS

sys.path.insert(0, TS)
import estimation_v2  # 応答文の専門語の数を数えるため（辞書の最長一致。埋め込みは使わない）
from jreadability import compute_readability

P, X, T, S, PH = load()
R = {}
inc = [p for p in P if p["included"]]
keys = {p["key"] for p in inc}
cond = {p["key"]: p["condition"] for p in P}
dayof = {p["key"]: p["day"] for p in P}
LV = {"低": 1, "中": 2, "高": 3}


def desc(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(st.fmean(xs), 3), "sd": round(st.stdev(xs), 3) if len(xs) > 1 else None,
            "median": round(st.median(xs), 3)}


def by_cond(f):
    return {k: desc([f(p) for p in inc if p["condition"] == k]) for k in ("with", "without")}


def mwu(a, b):
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        return None
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"U": float(u), "p": round(float(p), 4), "delta": round(2 * u / (len(a) * len(b)) - 1, 3)}


def cmp(f):
    a = [f(p) for p in inc if p["condition"] == "with"]
    b = [f(p) for p in inc if p["condition"] == "without"]
    return {"with": desc(a), "without": desc(b), "mwu": mwu(a, b)}


# ---------- 0. 分析対象 ----------
started_chat1 = {x["key"] for x in PH if x["name"] == "chat1"}
R["sample"] = {
    "created": dict(Counter(f"{p['day']}:{p['condition']}" for p in P)),
    "included": dict(Counter(f"{p['day']}:{p['condition']}" for p in inc)),
    "included_total": dict(Counter(p["condition"] for p in inc)),
    "excluded_by_final_phase": dict(Counter(f"{p['condition']}:{p['phase']}" for p in P if not p["included"])),
    "dropout_after_starting_chat1": {k: f"{sum(1 for p in P if p['condition']==k and p['key'] in started_chat1 and not p['included'] and p['code']!='P001' or False)}"
                                         f"/{sum(1 for p in P if p['condition']==k and p['key'] in started_chat1 and not (p['day']=='v3_20261117' and p['code']=='P001'))}"
                                     for k in ("with", "without")},
}
a = [sum(1 for p in P if p['condition'] == k and p['key'] in started_chat1 and not p['included'] and not (p['day'] == 'v3_20261117' and p['code'] == 'P001')) for k in ("with", "without")]
n = [sum(1 for p in P if p['condition'] == k and p['key'] in started_chat1 and not (p['day'] == 'v3_20261117' and p['code'] == 'P001')) for k in ("with", "without")]
R["sample"]["dropout_fisher_p"] = round(float(stats.fisher_exact([[a[0], n[0] - a[0]], [a[1], n[1] - a[1]]])[1]), 3)

# ---------- 1. 発話（分析対象のみ） ----------
XI = [x for x in X if x["included"] and x["status"] == "ok"]
for x in XI:
    x["meta"] = json.loads(x["model_meta"]); x["trace"] = json.loads(x["estimation_trace"])
turns = defaultdict(Counter)
for x in XI:
    turns[x["key"]][x["phase"]] += 1
R["turns"] = {ph: cmp(lambda p, ph=ph: turns[p["key"]][ph]) for ph in ("chat1", "chat2")}
R["turns_by_day"] = {f"{d}:{ph}": {k: desc([turns[p['key']][ph] for p in inc if p['day'] == d and p['condition'] == k]) for k in ("with", "without")}
                     for d in ("v3_20261117", "v6_20261119") for ph in ("chat1", "chat2")}
R["chat2_zero_turns"] = {k: sum(1 for p in inc if p["condition"] == k and turns[p["key"]]["chat2"] == 0) for k in ("with", "without")}

# 待ち時間（生成時間）：参加者ごとの中央値
lat = defaultdict(list)
for x in XI:
    lat[x["key"]].append(x["latency_ms"] / 1000)
R["latency_participant_median"] = {d: {k: desc([st.median(lat[p["key"]]) for p in inc if p["day"] == d and p["condition"] == k and lat[p["key"]]])
                                       for k in ("with", "without")} for d in ("v3_20261117", "v6_20261119")}
# 1回目（10 分）の発話の数と待ち時間の関係
pairs = [(st.median(lat[p["key"]]), turns[p["key"]]["chat1"]) for p in inc if lat[p["key"]]]
rho = stats.spearmanr([a for a, _ in pairs], [b for _, b in pairs])
R["chat1_turns_vs_latency_spearman"] = {"rho": round(float(rho.statistic), 3), "p": round(float(rho.pvalue), 4), "n": len(pairs)}

# 推定値の分布・参加者の中・参加者の間
R["levels_by_condition"] = {k: dict(Counter(x["comprehension"] for x in XI if x["condition"] == k)) for k in ("with", "without")}
per = defaultdict(list)
for x in XI:
    per[x["key"]].append(x)
R["participants_level_variety"] = {k: dict(Counter(len({x["comprehension"] for x in per[p["key"]]}) for p in inc if p["condition"] == k and per[p["key"]]))
                                   for k in ("with", "without")}
R["participants_all_low"] = {k: sum(1 for p in inc if p["condition"] == k and per[p["key"]] and all(x["comprehension"] == "低" for x in per[p["key"]]))
                             for k in ("with", "without")}
pm = [st.fmean(LV[x["comprehension"]] for x in per[p["key"]]) for p in inc if per[p["key"]]]
R["participant_mean_level"] = {"desc": desc(pm), "range": [round(min(pm), 2), round(max(pm), 2)]}
# 推定が直前と変わった割合（同じ段階の中で、2 つ目以降の発話）
chg, tot = 0, 0
for p in inc:
    for ph in ("chat1", "chat2"):
        seq = [x["comprehension"] for x in per[p["key"]] if x["phase"] == ph]
        chg += sum(a != b for a, b in zip(seq, seq[1:])); tot += max(len(seq) - 1, 0)
R["level_change_rate"] = {"changed": chg, "transitions": tot, "rate": round(chg / tot, 3) if tot else None}
# 段階が決まった規則
R["level_rule"] = dict(Counter(f"{x['comprehension']}:{(x['trace'].get('classification') or {}).get('rule', {}).get('rule')}" for x in XI))

# ---------- 2. 応答の難しさ（操作の確認） ----------
scorer = estimation_v2.VocabScorer.__new__(estimation_v2.VocabScorer)
rows = json.load(open(f"{estimation_v2.DATA_DIR}/new_technical_terms.json", encoding="utf-8"))
scorer.level = {r["term"]: int(r["level"]) for r in rows}


def resp_feats(t):
    ex = scorer.extract(t)
    terms = [i["term"] for i in ex["items"] if i["kind"] == "dict" and scorer.level[i["term"]] >= 2]
    try:
        jr = float(compute_readability(t, estimation_v2.TAGGER))
    except Exception:
        jr = None
    return {"chars": len(t), "terms_lv2plus": len(terms), "jread": jr}


for x in XI:
    x["rf"] = resp_feats(x["assistant_text"] or "")
grp = defaultdict(list)
for x in XI:
    grp[(x["condition"], x["comprehension"])].append(x["rf"])
R["response_by_condition_level"] = {f"{k[0]}:{k[1]}": {f: desc([r[f] for r in v]) for f in ("chars", "terms_lv2plus", "jread")}
                                    for k, v in sorted(grp.items())}
pr = {p["key"]: [x["rf"] for x in per[p["key"]]] for p in inc if per[p["key"]]}
R["response_participant_mean"] = {f: cmp(lambda p, f=f: st.fmean(r[f] for r in pr[p["key"]] if r[f] is not None) if p["key"] in pr else None)
                                  for f in ("chars", "terms_lv2plus", "jread")}
# 推定あり条件の中で、低と中・高の応答の差（「いつも易しくすれば同じ」への答えの材料）
R["with_low_vs_midhigh_terms"] = mwu([r["terms_lv2plus"] for r in grp[("with", "低")]],
                                     [r["terms_lv2plus"] for r in grp[("with", "中")] + grp[("with", "高")]])

# ---------- 3. 再質問の機械的な目安 ----------
TERM_Q = re.compile(r"って(どういう|何|なに|なん)|(?<!こ)とは|の意味")
EASY = re.compile(r"(簡単に|かんたんに|やさしく|易しく|わかりやすく|分かりやすく|わからない|分からない|わかりません|分かりません|難しい|むずかしい)")
for name, rx in (("term_question", TERM_Q), ("easy_request", EASY)):
    R[f"{name}_rate"] = {ph: cmp(lambda p, ph=ph, rx=rx: (sum(bool(rx.search(x["user_text"])) for x in per[p["key"]] if x["phase"] == ph) / turns[p["key"]][ph])
                                  if turns[p["key"]][ph] else None) for ph in ("chat1", "chat2")}
TESTSEEK = re.compile(r"(テストの|選択肢|正解は|何番|問題の答え|テストに出)")
R["test_seeking_utterances"] = {k: {"utterances": sum(1 for x in XI if x["condition"] == k and TESTSEEK.search(x["user_text"])),
                                    "participants": len({x["key"] for x in XI if x["condition"] == k and TESTSEEK.search(x["user_text"])})}
                                for k in ("with", "without")}

# ---------- 4. テスト ----------
TI = [t for t in T if t["included"]]
ex = defaultdict(lambda: defaultdict(list))
for t in TI:
    ex[t["key"]][t["test_name"]].append(t["exact"])
R["test_exact"] = {tn: cmp(lambda p, tn=tn: sum(ex[p["key"]][tn]) if ex[p["key"]][tn] else None) for tn in ("test1", "test2")}
R["test_ceiling_floor"] = {tn: dict(Counter(sum(ex[p["key"]][tn]) for p in inc)) for tn in ("test1", "test2")}
# 2 回目の発話の数とテスト2 の関係（「諦め」と「理解」の区別の材料）
R["chat2_turns_vs_test2"] = (lambda r: {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4)})(
    stats.spearmanr([turns[p["key"]]["chat2"] for p in inc], [sum(ex[p["key"]]["test2"]) for p in inc]))
# 2 回目の時間
dur = {}
for x in PH:
    if x["included"] and x["name"] == "chat2" and x["ended_at"]:
        dur[x["key"]] = (datetime.fromisoformat(x["ended_at"]) - datetime.fromisoformat(x["started_at"])).total_seconds() / 60
R["chat2_minutes"] = cmp(lambda p: dur.get(p["key"]))

# ---------- 5. アンケート ----------
SI = [s for s in S if s["included"]]
sv = defaultdict(dict)
for s in SI:
    sv[s["key"]][s["item_id"]] = s["value"]
R["survey_versions"] = dict(Counter(s["item_version"] for s in SI))
likert = ["sat_overall", "rag_quality", "level_fit", "term_burden", "need_reask", "redundancy", "response_wait", "ui_ease", "topic_useful"]
R["survey_items"] = {i: cmp(lambda p, i=i: int(sv[p["key"]][i]) if sv[p["key"]].get(i) else None) for i in likert}
R["survey_distribution"] = {i: dict(sorted(Counter(sv[p["key"]].get(i) for p in inc).items(), key=lambda z: str(z[0]))) for i in ("level_fit", "term_burden", "prior_knowledge", "ai_usage")}


def alpha(items, rev=()):
    M = []
    for p in inc:
        v = [int(sv[p["key"]][i]) for i in items if sv[p["key"]].get(i)]
        if len(v) == len(items):
            M.append([6 - x if i in rev else x for x, i in zip(v, items)])
    M = np.array(M, dtype=float)
    k = M.shape[1]
    return {"alpha": round(float(k / (k - 1) * (1 - M.var(axis=0, ddof=1).sum() / M.sum(axis=1).var(ddof=1))), 3), "n": len(M),
            "r": round(float(np.corrcoef(M[:, 0], M[:, 1])[0, 1]), 3)}


R["survey_alpha"] = {"satisfaction": alpha(["sat_overall", "rag_quality"]), "fit": alpha(["level_fit", "term_burden"], rev=("term_burden",)),
                     "burden": alpha(["need_reask", "redundancy"])}
R["free_noticed_nonempty"] = {k: sum(1 for p in inc if p["condition"] == k and (sv[p["key"]].get("free_noticed") or "").strip()) for k in ("with", "without")}

# ---------- 6. 検出力（2 群・両側 α = .05・t 検定の近似） ----------
def power(d, n1, n2, a=0.05):
    df = n1 + n2 - 2; nc = d * math.sqrt(n1 * n2 / (n1 + n2)); tc = stats.t.ppf(1 - a / 2, df)
    return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def n_for(d, pw=0.8):
    n = 4
    while power(d, n, n) < pw:
        n += 1
    return n


n1, n2 = R["sample"]["included_total"]["with"], R["sample"]["included_total"]["without"]
lo, hi = 0.05, 3.0
while hi - lo > 0.001:
    m = (lo + hi) / 2
    lo, hi = (m, hi) if power(m, n1, n2) < 0.8 else (lo, m)
R["power"] = {"n_with": n1, "n_without": n2, "min_detectable_d_80pct": round(hi, 2),
              "n_per_group_for_d": {d: n_for(d) for d in (0.3, 0.5, 0.8)},
              "power_now_for_d": {d: round(power(d, n1, n2), 2) for d in (0.3, 0.5, 0.8)}}

save_json("phase2_checks.json", R)
print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
