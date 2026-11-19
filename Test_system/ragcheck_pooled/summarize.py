# ▶️ ragcheck_pooled/summarize.py（2026-11-19 新規）
# out/results.jsonl（RAGChecker の結果）をまとめ、out/results.csv（応答ごと）と out/summary.md（比較の表）を作る。
# 評価の途中でも使える。参加者ごとに平均してから比べる（同じ人の応答を独立に数えないため）
import csv, json, os
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, CSV, MD = (os.path.join(HERE, "out", f) for f in ("results.jsonl", "results.csv", "summary.md"))
METRICS = [("faithfulness", "Faithfulness（資料で裏付けられる割合）↑"), ("hallucination", "Hallucination（誤りの割合）↓"),
           ("precision", "Precision ↑"), ("recall", "Recall ↑"), ("f1", "F1 ↑"),
           ("claim_recall", "Claim Recall（検索の網羅性）↑"), ("context_precision", "Context Precision（検索の正確さ）↑")]
latest = {}
for line in open(SRC, encoding="utf-8"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    latest[r["key"]] = r  # やり直した分は新しい結果を使う
rows = list(latest.values())
with open(CSV, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key", "ver", "code", "condition", "phase", "status"] + [k for k, _ in METRICS] + ["context_source", "wall_sec", "error"])
    for r in sorted(rows, key=lambda r: r["key"]):
        m = r.get("metrics") or {}
        w.writerow([r["key"], r["ver"], r["code"], r["condition"], r["phase"], r["status"]] + [m.get(k) for k, _ in METRICS]
                   + [r.get("context_source"), r.get("wall_sec"), r.get("error")])

ok = [r for r in rows if r["status"] == "ok"]
L = ["# RAGChecker の結果（前回 v3 ＋ 今回 v6）", "",
     f"評価済み {len(rows)} 件 / 全 549 件（指標あり {len(ok)}、正解なし {sum(r['status']=='no_reference' for r in rows)}、"
     f"エラー {sum(r['status']=='error' for r in rows)}）", "",
     "値は応答ごとの平均（%）。p 値は、参加者ごとに平均した値で、版（v3・v6）ごとに分けて比べた van Elteren 検定。", ""]


def per_participant(rs, k):
    d = {}
    for r in rs:
        v = (r.get("metrics") or {}).get(k)
        if v is not None:
            d.setdefault((r["ver"], r["code"], r["condition"]), []).append(v)
    return {key: float(np.mean(v)) for key, v in d.items()}


def van_elteren(pp):
    T = E = V = 0.0
    for ver in ("v3", "v6"):
        a = [v for (vr, _, c), v in pp.items() if vr == ver and c == "with"]
        b = [v for (vr, _, c), v in pp.items() if vr == ver and c == "without"]
        if not a or not b:
            continue
        x = np.array(a + b); n, m = len(x), len(a); rk = stats.rankdata(x); w = 1 / (n + 1)
        _, cnt = np.unique(x, return_counts=True); tie = 1 - (cnt**3 - cnt).sum() / (n**3 - n) if n > 1 else 1
        T += w * rk[:m].sum(); E += w * m * (n + 1) / 2; V += w * w * m * (n - m) * (n + 1) / 12 * tie
    return None if V <= 0 else 2 * stats.norm.sf(abs((T - E) / np.sqrt(V)))


def cell(rs, k):
    v = [(r.get("metrics") or {}).get(k) for r in rs]
    v = [x for x in v if x is not None]
    return f"{100*np.mean(v):.1f}±{100*np.std(v):.1f} (n={len(v)})" if v else "—"


groups = [("v3", "chat1"), ("v3", "chat2"), ("v6", "chat1"), ("v6", "chat2"), ("全体", None)]
for k, name in METRICS:
    L += [f"## {name}", "", "| 版・段階 | 推定あり | 推定なし |", "|---|---|---|"]
    for ver, ph in groups:
        rs = [r for r in ok if (ver == "全体" or r["ver"] == ver) and (ph is None or r["phase"] == ph)]
        L.append(f"| {ver} {ph or ''} | {cell([r for r in rs if r['condition']=='with'], k)} | {cell([r for r in rs if r['condition']=='without'], k)} |")
    p = van_elteren(per_participant(ok, k))
    L += ["", f"推定あり・なしの差（参加者ごと、版で層別）：p = {p:.3f}" if p is not None else "（人数が足りず検定できない）", ""]
open(MD, "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L[:4])); print(f"→ {MD}\n→ {CSV}")
