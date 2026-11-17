#!/usr/bin/env python3
# ▶️ analysis_v3/analyze_v3.py（2026-11-17）：本実験（app_v3・instance_v3）の分析。完了者（phase = done）だけ
# - DB：analysis_v3/out/snapshot_20261117.db（実験中の DB を読み取り専用で写したもの）。--db で変えられる
# - 既存のファイルは変えない。analysis_v2/metrics.py の検定の関数・応答の難しさの数え方を読み込んで使う
# - 発話の種類：turn_labels_claude.py（Claude による判定。基準は analysis_v2/README.md）
# - 主な分析の対象：完了者のうち P001 を除く（P001 は実験開始前の動作確認とみられる：ほかの参加者より 40 分早い登録、
#   テスト2 を 14 秒、旧版アンケート 31 項目）。--include-p001 で含める
# - 検定：参加者を単位に、Mann–Whitney の U 検定（両側）・並べ替え検定（平均の差）・Cliff の δ・平均の差の 95% ブートストラップ信頼区間
#   テストは、問題 1 問ごとの正誤を、参加者の条件の並べ替えで検定（参加者内の相関を保つ）
# - 出力：analysis_v3/out/ に participants.csv・turns.csv・test_rows.csv・results.json
import argparse
import collections
import csv
import json
import os
import random
import statistics
import sqlite3
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TS, "analysis_v2"))
sys.path.insert(0, TS)
sys.path.insert(0, HERE)

from scipy import stats  # noqa: E402

import metrics as m2  # noqa: E402  （analysis_v2/metrics.py：perm_p・cliffs_delta・boot_ci・cronbach・response_difficulty）
from turn_labels_claude import LABELS, REQUESTION  # noqa: E402

OUT = os.path.join(HERE, "out")
SURVEY = json.load(open(os.path.join(TS, "items_v4", "survey_items_v3.json")))
ITEMS = {it["id"]: it for t in json.load(open(os.path.join(TS, "items_v4", "test_items_traffic_v4.json")))["tests"].values() for it in t}
LEVELS = ["低", "中", "高"]
CATS = ["背景・目的", "方法", "結果", "考察"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def compare(a, b):
    """a = 推定あり、b = 推定なし（None を除く）"""
    a = [x for x in a if x is not None]
    b = [x for x in b if x is not None]
    out = {"n_with": len(a), "n_without": len(b), "mean_with": mean(a), "mean_without": mean(b),
           "median_with": median(a), "median_without": median(b),
           "sd_with": statistics.stdev(a) if len(a) > 1 else None, "sd_without": statistics.stdev(b) if len(b) > 1 else None}
    if len(a) >= 2 and len(b) >= 2 and len(set(a + b)) > 1:
        out["mwu_p"] = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        out["perm_p"] = m2.perm_p(a, b)
        out["cliffs_delta"] = m2.cliffs_delta(a, b)
        out["ci95_diff"] = m2.boot_ci(a, b)
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(OUT, "snapshot_20261117.db"))
    ap.add_argument("--include-p001", action="store_true")
    args = ap.parse_args()
    c = sqlite3.connect(f"file:{os.path.abspath(args.db)}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    parts = [dict(r) for r in c.execute("SELECT * FROM participants WHERE phase = 'done' AND is_test = 0 AND excluded = 0 ORDER BY id")]
    if not args.include_p001:
        parts = [p for p in parts if p["code"] != "P001"]

    rows, turns, test_rows = [], [], []
    for p in parts:
        pid = p["id"]
        exs = [dict(r) for r in c.execute("SELECT * FROM exchanges WHERE participant_id = ? AND status = 'ok' ORDER BY id", (pid,))]
        tim = {r["exchange_id"]: (json.loads(r["timing"]), json.loads(r["shown"]) if r["shown"] else {})
               for r in c.execute("SELECT * FROM client_timings WHERE participant_id = ? AND exchange_id IS NOT NULL", (pid,))}
        phs = {r["name"]: dict(r) for r in c.execute("SELECT * FROM phases WHERE participant_id = ?", (pid,))}
        sv = {r["item_id"]: r["value"] for r in c.execute("SELECT item_id, value FROM survey_answers WHERE participant_id = ?", (pid,))}
        sv_ver = {r[0] for r in c.execute("SELECT DISTINCT item_version FROM survey_answers WHERE participant_id = ?", (pid,))}
        row = {"code": p["code"], "condition": p["condition"], "survey_version": "|".join(sorted(sv_ver))}

        def dur(name):
            ph = phs.get(name)
            if not ph or not ph["ended_at"]:
                return None
            return (m2.common.parse_iso(ph["ended_at"]) - m2.common.parse_iso(ph["started_at"])).total_seconds() / 60

        for ph in ("chat1", "chat2"):
            tt = []
            for i, e in enumerate([e for e in exs if e["phase"] == ph], 1):
                lab, defq = LABELS[e["id"]]
                rd = m2.response_difficulty(e["assistant_text"])
                t, s = tim.get(e["id"], ({}, {}))
                tr = {"code": p["code"], "condition": p["condition"], "phase": ph, "turn": i, "exchange_id": e["id"],
                      "label": lab, "is_requestion": lab in REQUESTION, "def_q": defq, "estimated": e["comprehension"],
                      "user_chars": len(e["user_text"]), "resp_chars": rd["chars"], "resp_terms_lv1": rd["terms_lv1"],
                      "resp_terms_lv2": rd["terms_lv2"], "resp_jread": rd["jread"], "latency_s": (e["latency_ms"] or 0) / 1000,
                      "think_s": None if t.get("think_ms") is None else t["think_ms"] / 1000,
                      "type_s": None if t.get("type_ms") is None else t["type_ms"] / 1000,
                      "wait_s": None if s.get("client_wait_ms") is None else s["client_wait_ms"] / 1000,
                      "user_text": e["user_text"]}
                tt.append(tr)
            turns += tt
            n = len(tt)
            content = [t for t in tt if t["label"] not in ("test", "other", "repeat")]
            req = sum(t["is_requestion"] for t in tt)
            new = sum(t["label"] == "new" for t in tt)
            row.update({
                f"{ph}_minutes": dur(ph), f"{ph}_turns": n, f"{ph}_content_turns": len(content),
                f"{ph}_requestions": req, f"{ph}_requestion_rate": req / n if n else None,
                f"{ph}_requestion_rate_content": req / len(content) if content else None,
                f"{ph}_requestions_per_new": req / new if new else None,
                f"{ph}_def_q": sum(t["def_q"] for t in tt), f"{ph}_test_q": sum(t["label"] == "test" for t in tt),
                f"{ph}_offtopic": sum(t["label"] in ("other", "repeat") for t in tt),
                **{f"{ph}_{k}": sum(t["label"] == k for t in tt) for k in ("new", "term", "rephrase", "deepen")},
                f"{ph}_resp_terms_lv1": mean([t["resp_terms_lv1"] for t in tt]),
                f"{ph}_resp_chars": mean([t["resp_chars"] for t in tt]),
                f"{ph}_resp_jread": mean([t["resp_jread"] for t in tt]),
                f"{ph}_latency_s": mean([t["latency_s"] for t in tt]),
                f"{ph}_think_s": median([t["think_s"] for t in tt]), f"{ph}_type_s": median([t["type_s"] for t in tt]),
                f"{ph}_wait_s": median([t["wait_s"] for t in tt]),
            })
        allt = [t for t in turns if t["code"] == p["code"]]
        row["all_turns"] = len(allt)
        row["all_requestions"] = sum(t["is_requestion"] for t in allt)
        row["all_requestion_rate"] = row["all_requestions"] / len(allt) if allt else None
        row["all_test_q"] = sum(t["label"] == "test" for t in allt)
        row["test_seeker"] = row["all_test_q"] > 0
        est = [t["estimated"] for t in allt if t["estimated"]]
        row.update({"est_low": est.count("低"), "est_mid": est.count("中"), "est_high": est.count("高")})

        # アンケート
        for it in SURVEY["items"]:
            v = sv.get(it["id"])
            if it["type"] == "likert":
                row[f"sv_{it['id']}"] = int(v) if v and str(v).isdigit() else None
            elif it["type"] == "choice":
                row[f"sv_{it['id']}"] = (it["options"].index(v) if v in it["options"] else (int(v) if v and str(v).isdigit() else v))
            else:
                row[f"sv_{it['id']}"] = v or ""
        for sc in SURVEY["scales"]:
            vals = []
            for it in SURVEY["items"]:
                if it.get("scale") == sc and row.get(f"sv_{it['id']}") is not None:
                    v = row[f"sv_{it['id']}"]
                    vals.append(6 - v if it.get("reverse") else v)
            row[f"scale_{sc}"] = mean(vals)

        # テスト
        for name in ("test1", "test2"):
            row[f"{name}_minutes"] = dur(name)
            ta = [dict(r) for r in c.execute("SELECT * FROM test_answers WHERE participant_id = ? AND test_name = ?", (pid, name))]
            for t in ta:
                it = ITEMS[t["item_id"]]
                test_rows.append({"code": p["code"], "condition": p["condition"], "test": name, "item": t["item_id"],
                                  "level": it["difficulty"], "category": it["category"], "exact": t["exact"], "partial": t["partial"],
                                  "test_minutes": dur(name), "test_seeker": None})
            row[f"{name}_exact"] = mean([t["exact"] for t in ta])
            row[f"{name}_partial"] = mean([t["partial"] for t in ta])
            for lv in LEVELS:
                row[f"{name}_exact_{lv}"] = mean([t["exact"] for t in ta if ITEMS[t["item_id"]]["difficulty"] == lv])
        for lv in LEVELS:
            row[f"both_exact_{lv}"] = mean([r["exact"] for r in test_rows if r["code"] == p["code"] and r["level"] == lv])
        row["both_exact"] = mean([r["exact"] for r in test_rows if r["code"] == p["code"]])
        row["test_fast"] = any((row[f"{n}_minutes"] or 0) < 1.0 for n in ("test1", "test2"))  # 9 問を 1 分未満
        rows.append(row)
    seek = {r["code"]: r["test_seeker"] for r in rows}
    for t in test_rows:
        t["test_seeker"] = seek[t["code"]]

    W = [r for r in rows if r["condition"] == "with"]
    WO = [r for r in rows if r["condition"] == "without"]
    res = {"n": {"with": len(W), "without": len(WO)}, "codes": {"with": [r["code"] for r in W], "without": [r["code"] for r in WO]},
           "compare": {}}

    def cmp(key, subset=None):
        a = [r[key] for r in W if subset is None or subset(r)]
        b = [r[key] for r in WO if subset is None or subset(r)]
        return compare(a, b)

    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)
            and k not in ("est_low", "est_mid", "est_high")]
    for k in keys:
        res["compare"][k] = cmp(k)
    # 主な結果の Holm 補正（対話：1回目の再質問の割合・全体の再質問の割合、アンケート：満足度・合い方・負担）
    prim = ["chat1_requestion_rate", "all_requestion_rate", "scale_satisfaction", "scale_fit", "scale_burden"]
    ps = [res["compare"][k].get("mwu_p", 1) for k in prim]
    res["holm_primary"] = dict(zip(prim, holm(ps)))

    # 応答（発話を単位）：条件ごとの専門語・文字数。推定ありは段階ごと
    def turn_stats(tt):
        return {"n": len(tt), "terms_lv1_mean": mean([t["resp_terms_lv1"] for t in tt]), "chars_mean": mean([t["resp_chars"] for t in tt]),
                "jread_mean": mean([t["resp_jread"] for t in tt]), "latency_mean": mean([t["latency_s"] for t in tt])}
    res["responses"] = {"with": turn_stats([t for t in turns if t["condition"] == "with"]),
                        "without": turn_stats([t for t in turns if t["condition"] == "without"]),
                        **{f"with_{lv}": turn_stats([t for t in turns if t["condition"] == "with" and t["estimated"] == lv]) for lv in LEVELS}}
    res["labels"] = {cond: collections.Counter(t["label"] for t in turns if t["condition"] == cond) for cond in ("with", "without")}
    # 発話単位の再質問：Fisher（参考。参加者内の相関を無視）
    a = [sum(t["is_requestion"] for t in turns if t["condition"] == cd) for cd in ("with", "without")]
    n = [sum(1 for t in turns if t["condition"] == cd) for cd in ("with", "without")]
    res["turn_level_requestion"] = {"with": [a[0], n[0]], "without": [a[1], n[1]],
                                    "fisher_p": float(stats.fisher_exact([[a[0], n[0] - a[0]], [a[1], n[1] - a[1]]])[1])}
    # 再質問のうち用語の聞き返し（term）
    tm = [sum(t["label"] == "term" for t in turns if t["condition"] == cd) for cd in ("with", "without")]
    res["turn_level_term"] = {"with": [tm[0], n[0]], "without": [tm[1], n[1]],
                              "fisher_p": float(stats.fisher_exact([[tm[0], n[0] - tm[0]], [tm[1], n[1] - tm[1]]])[1])}

    # テスト：問題ごとの正誤、条件の並べ替え（参加者単位）
    def perm_item(rows_, n_perm=20000, seed=1):
        codes = sorted({r["code"] for r in rows_})
        cond = {r["code"]: r["condition"] for r in rows_}
        by = collections.defaultdict(list)
        for r in rows_:
            by[r["code"]].append(r["exact"])

        def diff(cmap):
            w = [x for cd in codes if cmap[cd] == "with" for x in by[cd]]
            wo = [x for cd in codes if cmap[cd] == "without" for x in by[cd]]
            return (statistics.fmean(w) - statistics.fmean(wo)) if w and wo else 0
        obs = diff(cond)
        labs = [cond[cd] for cd in codes]
        rng = random.Random(seed)
        hits = 0
        for _ in range(n_perm):
            rng.shuffle(labs)
            hits += abs(diff(dict(zip(codes, labs)))) >= abs(obs) - 1e-12
        w = [r["exact"] for r in rows_ if r["condition"] == "with"]
        wo = [r["exact"] for r in rows_ if r["condition"] == "without"]
        return {"with": [sum(w), len(w)], "without": [sum(wo), len(wo)], "diff": obs, "perm_p": (hits + 1) / (n_perm + 1)}

    res["test_item_level"] = {}
    for label, f in (("全体", lambda r: True), *((lv, (lambda lv: lambda r: r["level"] == lv)(lv)) for lv in LEVELS),
                     *((cat, (lambda cat: lambda r: r["category"] == cat)(cat)) for cat in CATS),
                     *((f"{t}・{lv}", (lambda t, lv: lambda r: r["test"] == t and r["level"] == lv)(t, lv)) for t in ("test1", "test2") for lv in LEVELS),
                     ("test1", lambda r: r["test"] == "test1"), ("test2", lambda r: r["test"] == "test2")):
        rs = [r for r in test_rows if f(r)]
        res["test_item_level"][label] = perm_item(rs)
    # 感度分析：テストを 1 分未満で終えた人を除く／テストを狙った質問をした人を除く
    fast = {r["code"] for r in rows if r["test_fast"]}
    res["test_fast_codes"] = sorted(fast)
    res["test_seeker_codes"] = sorted(r["code"] for r in rows if r["test_seeker"])
    res["test_item_level_sens"] = {}
    for sname, keep in (("1分未満を除く", lambda r: r["code"] not in fast), ("テスト狙いの質問をした人を除く", lambda r: not r["test_seeker"])):
        res["test_item_level_sens"][sname] = {lv: perm_item([r for r in test_rows if keep(r) and (lv == "全体" or r["level"] == lv)])
                                              for lv in ["全体", *LEVELS]}
    # 問題ごとの正答率
    per_item = collections.defaultdict(lambda: {"with": [0, 0], "without": [0, 0]})
    for r in test_rows:
        per_item[r["item"]][r["condition"]][0] += r["exact"]
        per_item[r["item"]][r["condition"]][1] += 1
    res["per_item"] = per_item
    # アンケートの信頼性
    res["cronbach"] = {}
    for sc in SURVEY["scales"]:
        its = [it for it in SURVEY["items"] if it.get("scale") == sc]
        mat = [[(6 - r[f"sv_{it['id']}"]) if it.get("reverse") else r[f"sv_{it['id']}"] for it in its] for r in rows]
        res["cronbach"][sc] = m2.cronbach(mat)
    # 共変量のかたより
    for cov in ("sv_prior_knowledge", "sv_ai_usage"):
        res["compare"][cov] = compare([r[cov] for r in W if isinstance(r[cov], int)], [r[cov] for r in WO if isinstance(r[cov], int)])
    # 相関（全員、Spearman）
    res["spearman"] = {}
    for x, y in (("chat1_requestion_rate", "scale_satisfaction"), ("chat1_requestion_rate", "scale_fit"),
                 ("chat1_resp_terms_lv1", "scale_fit"), ("chat1_resp_terms_lv1", "sv_term_burden"),
                 ("chat1_resp_terms_lv1", "chat1_requestion_rate"), ("chat1_resp_terms_lv1", "test1_exact"),
                 ("sv_prior_knowledge", "both_exact"), ("chat1_turns", "test1_exact")):
        xs = [(r[x], r[y]) for r in rows if isinstance(r.get(x), (int, float)) and isinstance(r.get(y), (int, float))]
        rho, pv = stats.spearmanr([a for a, _ in xs], [b for _, b in xs])
        res["spearman"][f"{x}~{y}"] = {"n": len(xs), "rho": float(rho), "p": float(pv)}
    # テスト1→2 の変化（参加者内、Wilcoxon）
    res["within_change"] = {}
    for cd, grp in (("with", W), ("without", WO)):
        d = [(r["test1_exact"], r["test2_exact"]) for r in grp]
        try:
            p = float(stats.wilcoxon([a for a, _ in d], [b for _, b in d]).pvalue)
        except ValueError:
            p = None
        res["within_change"][cd] = {"t1": mean([a for a, _ in d]), "t2": mean([b for _, b in d]), "wilcoxon_p": p}
    res["free_noticed"] = {r["code"]: (r["condition"], r["sv_free_noticed"]) for r in rows if r["sv_free_noticed"]}

    os.makedirs(OUT, exist_ok=True)
    suf = "_with_p001" if args.include_p001 else ""
    for name, data in (("participants", rows), ("turns", turns), ("test_rows", test_rows)):
        with open(os.path.join(OUT, f"{name}{suf}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    json.dump(res, open(os.path.join(OUT, f"results{suf}.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print("✅", OUT, res["n"])


if __name__ == "__main__":
    main()
