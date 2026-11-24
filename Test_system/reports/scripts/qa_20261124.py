"""研究者の質問（2026-11-24）に答えるための集計（読むだけ）。結果は reports/out/qa_20261124.json"""
import json, os, re, statistics as st, sys
from collections import Counter, defaultdict
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from common import load, save_json, connect, DAYS

P, X, T, S, PH = load()
inc = [p for p in P if p["included"]]
K = {p["key"]: p for p in inc}
XI = [x for x in X if x["included"] and x["status"] == "ok"]
R = {}


def cmp(vals):
    a = [v for k, v in vals.items() if K[k]["condition"] == "with"]
    b = [v for k, v in vals.items() if K[k]["condition"] == "without"]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"with_mean": round(st.fmean(a), 2), "with_median": st.median(a), "without_mean": round(st.fmean(b), 2),
            "without_median": st.median(b), "p": round(float(p), 3), "delta": round(2 * u / (len(a) * len(b)) - 1, 2)}


# 1. 単純な対話回数
tot = Counter(x["key"] for x in XI)
R["total_turns"] = cmp({k: tot[k] for k in K})
R["total_turns_by_day"] = {d: {c: round(st.fmean([tot[k] for k in K if K[k]["day"] == d and K[k]["condition"] == c]), 2) for c in ("with", "without")} for d in DAYS}

# 2. 関係のない質問：検索で資料が一つもしきい値を超えなかった発話（類似度 < 0.5）と、その例
def maxsim(x):
    s = [r["similarity"] for r in json.loads(x["retrieved"]) if r.get("similarity") is not None]
    return max(s) if s else 0
low = [x for x in XI if maxsim(x) < 0.5]
R["no_hit"] = {"n": len(low), "of": len(XI), "by_condition": dict(Counter(x["condition"] for x in low))}
R["no_hit_examples"] = [x["user_text"][:60] for x in sorted(low, key=maxsim)][:40]
GREET = re.compile(r"^(こんにちは|ありがとう|はい|了解|なるほど|OK|ok|わかりました|分かりました|よろしく)")
R["greeting_like"] = sum(bool(GREET.search(x["user_text"].strip())) for x in XI)

# 3. 最新の内容・実用化などを聞く発話
LATEST = re.compile(r"(最新|最近|今後|将来|実用|実際に(使|導入|運用)|導入され|現在|今は|今の|どこで使われ|実装され|社会実装)")
lat = [x for x in XI if LATEST.search(x["user_text"])]
R["latest_like"] = {"n": len(lat), "by_condition": dict(Counter(x["condition"] for x in lat)), "examples": [(x["condition"], x["user_text"][:70], x["assistant_text"][:120]) for x in lat[:25]]}
# 貼り付け（画面側の記録 pastes）
tm = {}
for day in DAYS:
    c = connect(day)
    for r in c.execute("select exchange_id, timing from client_timings"):
        tm[(day, r[0])] = json.loads(r[1]) if r[1] else {}
pasted = [x for x in XI if (tm.get((x["day"], x["id"])) or {}).get("pastes")]
R["pasted"] = {"utterances": len(pasted), "participants": len({x["key"] for x in pasted}), "by_condition": dict(Counter(x["condition"] for x in pasted)),
               "examples": [x["user_text"][:70] for x in pasted[:25]]}
save_json("qa_20261124.json", R)
print(json.dumps(R, ensure_ascii=False, indent=1))
