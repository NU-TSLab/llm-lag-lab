"""フェーズ4：予備データの効果量から、必要な参加者数を計算する（読むだけ）。
- 効果量：参加者単位の Cohen の d（プールした SD）と Cliff の δ
- 必要人数：2 群・両側・t 検定（非心 t 分布）で検出力 80%。主な指標を 2 つにして Holm で補正する場合の α = .025 も出す
- Mann–Whitney で検定する場合は、漸近相対効率 0.864 で割って人数を増やす（正規分布の場合の下限の目安）
- 途中でやめる人の割合は、予備データの「1回目を始めてから完了しなかった人」20/76 = 26% を使う
"""
import json, math, os, re, statistics as st, sys
from collections import defaultdict
from datetime import datetime
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from common import load, save_json

P, X, T, S, PH = load()
inc = [p for p in P if p["included"]]
K = {p["key"]: p for p in inc}
XI = [x for x in X if x["included"] and x["status"] == "ok"]
per = defaultdict(list)
for x in XI:
    per[(x["key"], x["phase"])].append(x)
TERM_Q = re.compile(r"って(どういう|何|なに|なん)|(?<!こ)とは|の意味")
REQ = re.compile(r"って(どういう|何|なに|なん)|(?<!こ)とは|の意味|簡単に|かんたんに|やさしく|易しく|わかりやすく|分かりやすく|具体的に|わからない|分からない|難しい|ってこと|ということ(です)?か|つまり")
sv = defaultdict(dict)
for s in S:
    if s["included"]:
        sv[s["key"]][s["item_id"]] = s["value"]
tm = {}
from common import connect, DAYS
for day in DAYS:
    c = connect(day)
    for r in c.execute("select exchange_id, timing from client_timings"):
        tm[(day, r[0])] = json.loads(r[1]) if r[1] else {}


def rate(k, rx, ph="chat1"):
    xs = per[(k, ph)]
    return sum(bool(rx.search(x["user_text"])) for x in xs) / len(xs) if xs else None


def think(k):
    v = []
    for ph in ("chat1", "chat2"):
        xs = sorted(per[(k, ph)], key=lambda x: x["id"])
        v += [tm.get((x["day"], x["id"]), {}).get("think_ms") for x in xs[1:]]
    v = [a / 1000 for a in v if a is not None]
    return st.median(v) if v else None


tests = defaultdict(lambda: defaultdict(list))
for t in T:
    if t["included"]:
        tests[t["key"]][t["test_name"]].append(t["partial"])
METRICS = {
    "1回目 再質問らしき割合（表現で判定）": lambda k: rate(k, REQ),
    "1回目 用語の聞き返しの割合（表現で判定）": lambda k: rate(k, TERM_Q),
    "応答を読んで次を書き始めるまでの時間（秒、中央値）": think,
    "2回目の発話の数": lambda k: len(per[(k, "chat2")]),
    "満足度（sat_overall・rag_quality の平均）": lambda k: (int(sv[k]["sat_overall"]) + int(sv[k]["rag_quality"])) / 2,
    "難しさが合っていた（level_fit）": lambda k: int(sv[k]["level_fit"]),
    "テスト1 の部分点": lambda k: st.fmean(tests[k]["test1"]),
}


def cohen_d(a, b):
    sp = math.sqrt(((len(a) - 1) * st.variance(a) + (len(b) - 1) * st.variance(b)) / (len(a) + len(b) - 2))
    return (st.fmean(a) - st.fmean(b)) / sp


def power(d, n, a):
    df = 2 * n - 2; nc = abs(d) * math.sqrt(n / 2); tc = stats.t.ppf(1 - a / 2, df)
    return 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)


def n_for(d, a=0.05, pw=0.8):
    if abs(d) < 0.05:
        return None
    n = 4
    while power(d, n, a) < pw:
        n += 1
    return n


DROP = 20 / 76
R = {"dropout_rate": round(DROP, 3), "metrics": {}}
for name, f in METRICS.items():
    a = [f(k) for k in K if K[k]["condition"] == "with"]
    b = [f(k) for k in K if K[k]["condition"] == "without"]
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    d = cohen_d(a, b)
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    row = {"with_mean": round(st.fmean(a), 3), "without_mean": round(st.fmean(b), 3), "d": round(d, 2),
           "cliff_delta": round(2 * u / (len(a) * len(b)) - 1, 2), "p_mwu": round(float(p), 4)}
    for lab, al in (("a05", 0.05), ("a025", 0.025)):
        n = n_for(d, al)
        row[f"n_per_group_{lab}"] = n
        row[f"n_per_group_{lab}_mwu_dropout"] = math.ceil(n / 0.864 / (1 - DROP)) if n else None
    R["metrics"][name] = row
# 効果量を控えめに見積もった場合（予備の効果量は小さい標本で大きめに出やすい）
R["conservative"] = {str(d): {"n_a05": n_for(d), "n_a025": n_for(d, 0.025),
                              "n_a025_mwu_dropout": math.ceil(n_for(d, 0.025) / 0.864 / (1 - DROP))} for d in (0.5, 0.6, 0.7, 0.8)}
save_json("phase4_power.json", R)
print(json.dumps(R, ensure_ascii=False, indent=1))
