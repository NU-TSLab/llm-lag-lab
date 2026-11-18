#!/usr/bin/env python3
# ▶️ analysis_v5/analyze_v5.py（2026-11-18）：v5（app_v5・model_server_v9）の分析。完了者（phase = done）だけ。DB は読み取り専用で開く
# - 既存のファイルは変えない。analysis_v2/metrics.py の検定（perm_p・cliffs_delta・boot_ci・cronbach）と応答の難しさの数え方を使う
# - 主な結果（データを見る前に決めた 5 つ。Holm で補正）
#   1. test_acc：テストの正答率（テスト1・2 の 18 問）
#   2. not_understood_rate：回答ごとの「分からなかった」の割合（ボタンを押した回答のうち）
#   3. clarity：分かりやすさ（アンケート 1・2 回目の 3 項目 × 2 の平均）
#   4. term_burden：言葉の負担（同、高いほど負担）
#   5. requestion_rate：再質問の割合（規則で判定：それまでの回答に出た語の意味を尋ねた発話 ＋ 言い換え・分からないことを伝えた発話）
# - 操作の確認：回答の専門語の数・文字数・待ち時間（推定ありで専門語が少なく、待ち時間が同じか）
# - 比較：Mann–Whitney の U 検定（両側）・並べ替え検定・Cliff の δ・平均の差の 95% CI。
#   --pairs を付けると、同じ人物設定の 2 人（登録順に 2 人ずつ）で Wilcoxon の符号順位検定も行う（予備実験のエージェント用）
#   使い方: ../rakuten-env/bin/python analysis_v5/analyze_v5.py --db DB [--pairs] [--out 出力フォルダ]
import argparse
import collections
import csv
import json
import os
import re
import sqlite3
import statistics
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TS, "analysis_v2"))
sys.path.insert(0, TS)

from scipy import stats  # noqa: E402

import estimation_context  # noqa: E402
import metrics as m2  # noqa: E402

I5 = os.path.join(TS, "items_v5")
TESTS = json.load(open(os.path.join(I5, "test_items_v5.json")))["tests"]
ITEMS = {it["id"]: it for t in TESTS.values() for it in t}
S1 = json.load(open(os.path.join(I5, "survey1_v5.json")))
S2 = json.load(open(os.path.join(I5, "survey2_v5.json")))
SCALES = ["clarity", "term_burden", "fit", "explain_conf"]
REPHRASE = re.compile(r"(もう少し|もっと|もうちょっと)[^。？?]{0,8}(簡単|かんたん|やさしく|易しく|分かりやすく|わかりやすく|かみくだ)|"
                      r"(簡単|かんたん|やさしく|易しく|分かりやすく|わかりやすく)[^。？?]{0,4}(言|説明|教え|お願い)|"
                      r"(よく|ちょっと|全然|あまり)?(分から|わから|わかん|分かん)(ない|なかった|ん|なく)|意味が(分から|わから)|"
                      r"どういう(こと|意味)|横文字|カタカナ(が|ばかり)|難しくて")
PRIMARY = ["test_acc", "not_understood_rate", "clarity", "term_burden", "requestion_rate"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def compare(a, b):
    a = [x for x in a if x is not None]
    b = [x for x in b if x is not None]
    out = {"n_with": len(a), "n_without": len(b), "mean_with": mean(a), "mean_without": mean(b),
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


def turn_kind(q: str, prior_responses: str):
    term = estimation_context.asked_term(q)
    if term and term in prior_responses:
        return "term"
    if REPHRASE.search(q or ""):
        return "rephrase"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    parts = [dict(r) for r in conn.execute("SELECT * FROM participants WHERE phase = 'done' AND is_test = 0 ORDER BY id")]
    fb = {r["exchange_id"]: r["value"] for r in conn.execute("SELECT exchange_id, value FROM response_feedback")}
    rows, turns = [], []
    for p in parts:
        r = {"code": p["code"], "condition": p["condition"]}
        ex = [dict(e) for e in conn.execute("SELECT * FROM exchanges WHERE participant_id = ? AND status = 'ok' ORDER BY id", (p["id"],))]
        for ph in ("chat1", "chat2"):
            es = [e for e in ex if e["phase"] == ph]
            prior, kinds, nu, pressed, terms, chars, lat, seek = "", [], 0, 0, [], [], [], 0
            for e in es:
                tr = json.loads(e["estimation_trace"] or "{}")
                is_seek = bool((tr.get("v9") or {}).get("test_seeking"))
                seek += is_seek
                k = "test_seeking" if is_seek else turn_kind(e["user_text"], prior)
                kinds.append(k)
                v = fb.get(e["id"])
                pressed += v is not None
                nu += v == "not_understood"
                if not is_seek:
                    rd = m2.response_difficulty(e["assistant_text"])
                    terms.append(rd["terms_lv1"])
                    chars.append(rd["chars"])
                    lat.append((e["latency_ms"] or 0) / 1000)
                turns.append({"code": p["code"], "condition": p["condition"], "phase": ph, "exchange_id": e["id"], "kind": k,
                              "feedback": v, "comprehension": e["comprehension"], "user_text": e["user_text"],
                              "resp_terms": rd["terms_lv1"] if not is_seek else None})
                prior += e["assistant_text"] or ""
            n = len([k for k in kinds if k != "test_seeking"])
            rq = sum(k in ("term", "rephrase") for k in kinds)
            r.update({f"{ph}_turns": n, f"{ph}_requestion": rq, f"{ph}_requestion_rate": rq / n if n else None,
                      f"{ph}_not_understood": nu, f"{ph}_feedback_pressed": pressed,
                      f"{ph}_not_understood_rate": nu / pressed if pressed else None, f"{ph}_test_seeking": seek,
                      f"{ph}_resp_terms": mean(terms), f"{ph}_resp_chars": mean(chars), f"{ph}_latency": mean(lat)})
        n_all = r["chat1_turns"] + r["chat2_turns"]
        r["requestion_rate"] = (r["chat1_requestion"] + r["chat2_requestion"]) / n_all if n_all else None
        pr = r["chat1_feedback_pressed"] + r["chat2_feedback_pressed"]
        r["not_understood_rate"] = (r["chat1_not_understood"] + r["chat2_not_understood"]) / pr if pr else None
        r["resp_terms"] = mean([r["chat1_resp_terms"], r["chat2_resp_terms"]])
        # テスト
        ta = [dict(a) for a in conn.execute("SELECT * FROM test_answers WHERE participant_id = ?", (p["id"],))]
        for t in ("test1", "test2"):
            xs = [a["exact"] for a in ta if a["test_name"] == t]
            r[f"{t}_acc"] = mean(xs)
            for lv in ("低", "中", "高"):
                r[f"{t}_{lv}"] = mean([a["exact"] for a in ta if a["test_name"] == t and a["difficulty"] == lv])
        r["test_acc"] = mean([a["exact"] for a in ta])
        for lv in ("低", "中", "高"):
            r[f"test_{lv}"] = mean([a["exact"] for a in ta if a["difficulty"] == lv])
        # アンケート
        sv = {a["item_id"]: a["value"] for a in conn.execute("SELECT item_id, value FROM survey_answers WHERE participant_id = ?", (p["id"],))}
        for pre, sdef in (("s1", S1), ("s2", S2)):
            for sc in SCALES:
                vals = [int(sv[it["id"]]) for it in sdef["items"] if it.get("scale") == sc and sv.get(it["id"], "").isdigit()]
                r[f"{pre}_{sc}"] = mean(vals)
            d = sv.get(f"{pre}_difficulty")
            r[f"{pre}_difficulty"] = int(d) if d and d.isdigit() else None
            r[f"{pre}_attention_ok"] = sv.get(f"{pre}_attention") == "2"
        for sc in SCALES + ["difficulty"]:
            r[sc] = mean([r[f"s1_{sc}"], r[f"s2_{sc}"]])
        r["difficulty_gap"] = mean([abs(r[f"s1_difficulty"] - 3) if r["s1_difficulty"] else None,
                                    abs(r[f"s2_difficulty"] - 3) if r["s2_difficulty"] else None])
        r["sat_overall"] = int(sv["sat_overall"]) if sv.get("sat_overall", "").isdigit() else None
        r["prior_knowledge"] = sv.get("prior_knowledge")
        rows.append(r)

    W = [r for r in rows if r["condition"] == "with"]
    O = [r for r in rows if r["condition"] == "without"]
    keys = PRIMARY + ["test1_acc", "test2_acc", "test_低", "test_中", "test_高", "test1_低", "test1_中", "test1_高", "test2_低", "test2_中",
                      "test2_高", "fit", "difficulty", "difficulty_gap", "explain_conf", "s1_clarity", "s1_term_burden", "s1_fit",
                      "s2_clarity", "s2_term_burden", "s2_fit", "sat_overall", "chat1_turns", "chat2_turns", "chat1_requestion_rate",
                      "chat2_requestion_rate", "chat1_not_understood_rate", "chat2_not_understood_rate", "resp_terms",
                      "chat1_resp_terms", "chat2_resp_terms", "chat1_resp_chars", "chat2_resp_chars", "chat1_latency", "chat2_latency",
                      "chat1_test_seeking", "chat2_test_seeking"]
    res = {"n": {"with": len(W), "without": len(O)}, "compare": {}, "paired": {}}
    for k in keys:
        res["compare"][k] = compare([r[k] for r in W], [r[k] for r in O])
    ps = [res["compare"][k].get("mwu_p", 1.0) for k in PRIMARY]
    for k, a in zip(PRIMARY, holm(ps)):
        res["compare"][k]["holm_p"] = a
    if args.pairs:
        for k in keys:
            d = []
            for i in range(0, len(rows) - 1, 2):
                a, b = rows[i], rows[i + 1]
                if {a["condition"], b["condition"]} == {"with", "without"} and a[k] is not None and b[k] is not None:
                    w, o = (a, b) if a["condition"] == "with" else (b, a)
                    d.append(w[k] - o[k])
            out = {"n_pairs": len(d), "mean_diff": mean(d), "with_better_or_higher": sum(x > 0 for x in d), "ties": sum(x == 0 for x in d)}
            nz = [x for x in d if x != 0]
            if len(nz) >= 2:
                out["wilcoxon_p"] = float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
            res["paired"][k] = out
        pp = [res["paired"][k].get("wilcoxon_p", 1.0) for k in PRIMARY]
        for k, a in zip(PRIMARY, holm(pp)):
            res["paired"][k]["holm_p"] = a
    # 尺度の信頼性
    res["cronbach"] = {}
    for pre, sdef in (("s1", S1), ("s2", S2)):
        for sc in ("clarity", "term_burden", "fit"):
            ids = [it["id"] for it in sdef["items"] if it.get("scale") == sc]
            mat = []
            for p in parts:
                sv = {a["item_id"]: a["value"] for a in conn.execute("SELECT item_id, value FROM survey_answers WHERE participant_id = ?", (p["id"],))}
                if all(sv.get(i, "").isdigit() for i in ids):
                    mat.append([int(sv[i]) for i in ids])
            res["cronbach"][f"{pre}_{sc}"] = m2.cronbach(mat) if len(mat) > 2 else None
    # 問題ごとの正答率
    res["items"] = {}
    for iid, it in ITEMS.items():
        acc = {c: mean([a["exact"] for a in conn.execute(
            "SELECT t.exact FROM test_answers t JOIN participants p ON p.id = t.participant_id WHERE p.phase = 'done' AND t.item_id = ? AND p.condition = ?",
            (iid, c))]) for c in ("with", "without")}
        res["items"][iid] = {"difficulty": it["difficulty"], "goal": it["goal"], **acc}
    with open(os.path.join(args.out, "participants.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "turns.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(turns[0].keys()))
        w.writeheader()
        w.writerows(turns)
    json.dump(res, open(os.path.join(args.out, "results.json"), "w"), ensure_ascii=False, indent=1)

    def f(x, nd=2):
        return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))
    print(f"完了者：推定あり {len(W)} 人・推定なし {len(O)} 人")
    print(f"{'指標':28s} {'あり':>6s} {'なし':>6s} {'p(MWU)':>7s} {'Holm':>6s} {'δ':>6s}" + ("  組p  あり>なし/組" if args.pairs else ""))
    for k in keys:
        c = res["compare"][k]
        line = f"{k:28s} {f(c['mean_with']):>6s} {f(c['mean_without']):>6s} {f(c.get('mwu_p'), 3):>7s} {f(c.get('holm_p'), 3):>6s} {f(c.get('cliffs_delta')):>6s}"
        if args.pairs:
            pr = res["paired"][k]
            line += f"  {f(pr.get('wilcoxon_p'), 3):>5s} {pr['with_better_or_higher']}/{pr['n_pairs']}"
        print(("★ " if k in PRIMARY else "  ") + line)
    print("α:", {k: f(v) for k, v in res["cronbach"].items()})
    print("問題ごとの正答率（あり/なし）:", {k: f"{f(v['with'])}/{f(v['without'])}" for k, v in res["items"].items()})


if __name__ == "__main__":
    main()
