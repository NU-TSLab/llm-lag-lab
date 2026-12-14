# compare_formats.py
# 10 問固定（r4）と 5 問連続正解（r5）の形式の比較（protocol_r5.md）。summary_r4.json と summary_r5.json を読むだけ
# 使い方：../../rakuten-env/bin/python compare_formats.py > comparison_r4_r5.md
import itertools
import json
import pathlib
import statistics as st

from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
FORMATS = {"10 問固定（r4）": "r4", "5 問連続正解（r5）": "r5"}


def load(rnd):
    rows = json.load(open(HERE / f"summary_{rnd}.json", encoding="utf-8"))
    key = lambda pid: pid.rsplit("-", 1)[0].replace(".S", "")  # noqa: E731  R4IZ1.S-w も R4IZ1-w も R4IZ1
    pairs = {}
    for pid, r in rows.items():
        pairs.setdefault(key(pid), {})[pid.rsplit("-", 1)[1]] = r
    return {k: v for k, v in sorted(pairs.items()) if set(v) == {"w", "o"}}


def perm_p(d):
    if not any(d):
        return 1.0
    obs = abs(sum(d))
    exact = [abs(sum(s * x for s, x in zip(signs, d))) for signs in itertools.product((1, -1), repeat=len(d))]
    return sum(1 for e in exact if e >= obs - 1e-12) / len(exact)


def dz(d):
    sd = st.stdev(d) if len(d) > 1 else 0.0
    return st.mean(d) / sd if sd > 0 else float("nan")


def n_needed(d_z, alpha=0.05, power=0.8):
    """対応のある t 検定（両側）で、検出力 80% に必要な組の数"""
    if not d_z == d_z or d_z == 0:
        return None
    for n in range(3, 5000):
        df, nc = n - 1, abs(d_z) * n ** 0.5
        t = stats.t.ppf(1 - alpha / 2, df)
        if 1 - stats.nct.cdf(t, df, nc) + stats.nct.cdf(-t, df, nc) >= power:
            return n
    return None


def line(name, d, better):
    z = dz(d)
    n = n_needed(z)
    neg, pos = sum(x < 0 for x in d), sum(x > 0 for x in d)
    return (f"| {name} | {st.mean(d):+.3f} | {st.stdev(d):.3f} | {z:+.2f} | {perm_p(d):.3f} | "
            f"{neg} / {pos} / {len(d) - neg - pos} | {n if n else '—'} | {better} |")


DATA = {name: load(rnd) for name, rnd in FORMATS.items()}
print("# 形式の比較：10 問固定（r4）と 5 問連続正解（r5）\n")
print("計画は protocol_r5.md。どちらも 12 組（同じペルソナ・同じ出題順・Q16 なし・同じ指示文）。差はすべて「推定あり − 推定なし」。\n")

print("## 1. 負担と全体のようす（平均）\n")
print("| 形式 | 組 | 出題数（なし / あり） | 質問数（なし / あり） | 1 問あたりの質問数（なし / あり） | 正解率（なし / あり） | 最初の 5 問で終わった人 |")
print("|---|---|---|---|---|---|---|")
for name, P in DATA.items():
    m = lambda c, f: st.mean(f(p[c]) for p in P.values())  # noqa: E731
    quick = sum(1 for p in P.values() for c in "wo" if p[c]["n_pres"] == 5 and p[c]["end"] == "streak_reached")
    print(f"| {name} | {len(P)} | {m('o', lambda r: r['n_pres']):.2f} / {m('w', lambda r: r['n_pres']):.2f} | "
          f"{m('o', lambda r: r['n_chat']):.2f} / {m('w', lambda r: r['n_chat']):.2f} | "
          f"{m('o', lambda r: r['n_chat'] / r['n_pres']):.2f} / {m('w', lambda r: r['n_chat'] / r['n_pres']):.2f} | "
          f"{m('o', lambda r: r['n_correct'] / r['n_pres']):.2f} / {m('w', lambda r: r['n_correct'] / r['n_pres']):.2f} | "
          f"{quick} / {2 * len(P)} 人 |")

print("\n## 2. 推定の効果の見えやすさ（対の差）\n")
print("d_z は差の平均 ÷ 差の標準偏差（大きいほど差が安定して見える）。必要な組の数は、d_z が人でも同じだった場合の目安（両側 α=0.05、検出力 80%）。\n")
print("| 指標 | 差の平均 | 差の標準偏差 | d_z | 並べ替え p | 向き（− / + / 0 の組） | 必要な組の数 | 見方 |")
print("|---|---|---|---|---|---|---|---|")
METRICS = [
    ("1 問あたりの質問数（一番重く見る指標）", lambda r: r["n_chat"] / r["n_pres"], "負なら推定ありが少ない"),
    ("合計の質問数", lambda r: r["n_chat"], "負なら推定ありが少ない"),
    ("初出の正答率", lambda r: r["first_acc"], "正なら推定ありが高い"),
    ("正解率（正解数 ÷ 出題数）", lambda r: r["n_correct"] / r["n_pres"], "正なら推定ありが高い"),
    ("S05 知らない言葉が多かった", lambda r: r["S05"], "負なら推定ありがよい"),
    ("出題数", lambda r: r["n_pres"], "負なら推定ありが早く終わる"),
]
for mname, f, better in METRICS:
    for name, P in DATA.items():
        d = [f(p["w"]) - f(p["o"]) for p in P.values()]
        if mname == "出題数" and len(set(r["n_pres"] for p in P.values() for r in p.values())) == 1:
            continue  # 10 問固定では出題数は全員同じ
        print(line(f"{mname}：{name}", d, better))

print("\n## 3. 同じ問題どうしの比較（参考）\n")
print("組ごとに、r4・r5 の推定あり・推定なしの 4 人すべてに出た問題（初回の出題）だけで、1 問あたりの質問数の差を比べる。\n")
print("| 組 | 共通の問題数 | r4 の差 | r5 の差 |")
print("|---|---|---|---|")
r4, r5 = DATA["10 問固定（r4）"], DATA["5 問連続正解（r5）"]
d4, d5 = [], []
for k in r4:
    if k not in r5:
        continue
    first = lambda r: {q: n for q, _, n in reversed(r["seq"])}  # noqa: E731  同じ問題が複数回出たら初回
    f = {(rnd, c): first(P[k][c]) for rnd, P in (("r4", r4), ("r5", r5)) for c in "wo"}
    common = set.intersection(*(set(x) for x in f.values()))
    if not common:
        print(f"| {k} | 0 | — | — |")
        continue
    a = st.mean(f[("r4", "w")][q] - f[("r4", "o")][q] for q in common)
    b = st.mean(f[("r5", "w")][q] - f[("r5", "o")][q] for q in common)
    d4.append(a)
    d5.append(b)
    print(f"| {k} | {len(common)} | {a:+.2f} | {b:+.2f} |")
if d4:
    print(f"\n- 共通の問題での差の平均：r4 {st.mean(d4):+.2f}（並べ替え p={perm_p(d4):.3f}）、r5 {st.mean(d5):+.2f}（並べ替え p={perm_p(d5):.3f}）")
