# ▶️ ragcheck_pooled/summarize_v2.py（2026-11-23 新規。summarize.py は変更しない）
# RAGChecker の結果（results.jsonl）をまとめる。summarize.py の表に、次を足した版
#   - Context Precision（当たったチャンクだけ）：検索で当たったチャンク（前後のチャンクを除く）のうち、参照回答の主張を 1 つ以上含む割合。
#     RAGChecker の判定の内訳（retrieved2answer）と、DB に記録した検索結果（どのチャンクが前後のチャンクか）から計算する。LLM は使わない
#   - 参照回答の根拠の論文が、システムの検索対象（交通の 9 本）の外にある件数
# 使い方：その評価のフォルダで  ../../rakuten-env/bin/python ../ragcheck_pooled/summarize_v2.py [results.jsonl]
#   （既定は、今いるフォルダの out/results.jsonl。出力は同じ out/ に summary_v2.md・results_v2.csv）
import csv, json, os, sqlite3, sys
import numpy as np
from scipy import stats
TS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join("out", "results.jsonl"))
OUTDIR = os.path.dirname(SRC)
MD, CSV = os.path.join(OUTDIR, "summary_v2.md"), os.path.join(OUTDIR, "results_v2.csv")
METRICS = [("faithfulness", "Faithfulness（資料で裏付けられる割合）↑"), ("hallucination", "Hallucination（誤りの割合）↓"),
           ("precision", "Precision ↑"), ("recall", "Recall ↑"), ("f1", "F1 ↑"),
           ("claim_recall", "Claim Recall（検索の網羅性）↑"), ("context_precision", "Context Precision（検索の正確さ、前後のチャンクを含む）↑"),
           ("context_precision_hit", "Context Precision（当たったチャンクだけ）↑")]

latest = {}
for line in open(SRC, encoding="utf-8"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    latest[r["key"]] = r
rows = list(latest.values())

# 検索の記録（どのチャンクが前後のチャンクか）と検索対象の論文
retrieved, traffic = {}, set()
for ver in ("v3", "v6"):
    con = sqlite3.connect(f"file:{os.path.join(TS, f'instance_{ver}/experiment.db')}?mode=ro", uri=True)
    for xid, ret in con.execute("SELECT id, retrieved FROM exchanges WHERE retrieved IS NOT NULL"):
        retrieved[f"{ver}:{xid}"] = json.loads(ret)
        traffic |= {x["metadata_id"] for x in retrieved[f"{ver}:{xid}"] if x.get("metadata_id") is not None}
    con.close()

n_unaligned = 0
for r in rows:
    m = r.get("metrics") or {}
    r["metrics"] = m
    r["gt_out"] = sum(p["metadata_id"] not in traffic for p in r.get("gt_papers") or [])
    if r["status"] != "ok":
        continue
    used = [x for x in retrieved.get(r["key"], []) if x.get("used")]
    ra = (r.get("details") or {}).get("retrieved2answer") or []
    ids = [c["doc_id"] for c in r.get("contexts") or []]
    if not ra or len(ra[0]) != len(used) or ids != [x.get("doc_id") for x in used]:
        n_unaligned += 1  # 評価に使った資料と記録の並びが合わない（本文が見つからなかったチャンクがある）
        m["context_precision_hit"] = None
        continue
    hit = [any(c[j] == "Entailment" for c in ra) for j, x in enumerate(used) if x.get("kind") != "neighbor"]
    m["context_precision_hit"] = round(float(np.mean(hit)), 4) if hit else None

with open(CSV, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key", "ver", "code", "condition", "phase", "status", "gt_papers_outside_search"] + [k for k, _ in METRICS]
               + ["reused_from_pooled", "error"])
    for r in sorted(rows, key=lambda r: r["key"]):
        w.writerow([r["key"], r["ver"], r["code"], r["condition"], r["phase"], r["status"], r["gt_out"]]
                   + [r["metrics"].get(k) for k, _ in METRICS] + [r.get("reused_from_pooled"), r.get("error")])

ok = [r for r in rows if r["status"] == "ok"]
cnt = lambda s: sum(r["status"] == s for r in rows)
L = [f"# RAGChecker の結果（{os.path.relpath(SRC, TS)}）", "",
     f"評価済み {len(rows)} 件 / 全 549 件（指標あり {cnt('ok')}、正解なし {cnt('no_reference')}、エラー {cnt('error')}）", "",
     f"参照回答の根拠の論文（3 本）のうち、検索対象（交通の {len(traffic)} 本）の外にある論文の数："
     + "、".join(f"{n} 本 {sum(r['gt_out'] == n for r in rows if r['status'] in ('ok', 'no_reference'))} 件" for n in range(4)), "",
     f"Context Precision（当たったチャンクだけ）は、評価に使った資料と記録の並びが合わない {n_unaligned} 件を除いて計算。", "",
     "値は応答ごとの平均（%）。p 値は、参加者ごとに平均した値で、版（v3・v6）ごとに分けて比べた van Elteren 検定。", ""]


def per_participant(rs, k):
    d = {}
    for r in rs:
        v = r["metrics"].get(k)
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
        _, c = np.unique(x, return_counts=True); tie = 1 - (c**3 - c).sum() / (n**3 - n) if n > 1 else 1
        T += w * rk[:m].sum(); E += w * m * (n + 1) / 2; V += w * w * m * (n - m) * (n + 1) / 12 * tie
    return None if V <= 0 else 2 * stats.norm.sf(abs((T - E) / np.sqrt(V)))


def cell(rs, k):
    v = [r["metrics"].get(k) for r in rs]
    v = [x for x in v if x is not None]
    return f"{100*np.mean(v):.1f}±{100*np.std(v):.1f} (n={len(v)})" if v else "—"


L += ["## 一覧（全体）", "", "| 指標 | 推定あり | 推定なし | p |", "|---|---|---|---|"]
for k, name in METRICS:
    p = van_elteren(per_participant(ok, k))
    L.append(f"| {name} | {cell([r for r in ok if r['condition']=='with'], k)} | {cell([r for r in ok if r['condition']=='without'], k)} | "
             + (f"{p:.3f}" if p is not None else "—") + " |")
L.append("")
for k, name in METRICS:
    L += [f"## {name}", "", "| 版・段階 | 推定あり | 推定なし |", "|---|---|---|"]
    for ver, ph in [("v3", "chat1"), ("v3", "chat2"), ("v6", "chat1"), ("v6", "chat2"), ("全体", None)]:
        rs = [r for r in ok if (ver == "全体" or r["ver"] == ver) and (ph is None or r["phase"] == ph)]
        L.append(f"| {ver} {ph or ''} | {cell([r for r in rs if r['condition']=='with'], k)} | {cell([r for r in rs if r['condition']=='without'], k)} |")
    L.append("")
open(MD, "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L[:20])); print(f"→ {MD}\n→ {CSV}")
