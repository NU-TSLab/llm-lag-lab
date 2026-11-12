# ▶️ analysis_v2/metrics.py
# - 推定あり・なしの比較に使う値を、参加者ごとにまとめる（2026-11-12）。DB は読み取りだけ。LLM は使わない（CPU だけ、数十秒）
# - 主な結果（研究の目的：無駄な対話の削減）
#   1. 対話：質問の時間ごとの発話の数・時間、再質問（用語の聞き返し + 言い換えの依頼）の数と割合、新しい質問 1 つあたりの再質問の数
#      発話の種類は analysis_v2/out/coding/final_labels.csv（人と LLM の判定）→ なければ DB の exchange_analysis（管理画面の分析。人が直した値を優先）
#   2. アンケート：満足度・理解度との合い方・やり取りの負担・目標の達成感（survey_items_v2.json の scale。逆の項目は 6 − 値）
# - 結果を読むための確認（足りなかった分析）
#   a. 待ち時間：推定ありの方が回答が遅い。質問の時間から待ち時間を引いた「自分で使えた時間」あたりの発話の数を出す
#   b. 操作の確認：推定ありの応答が本当に易しかったか（応答の jReadability・辞書の専門語の数。推定と同じ新しい辞書の完全一致だけで数える）
#   c. 推定の様子：推定あり条件の 低/中/高 の数と、続く発話で理解度が入れ替わった回数
#   d. ラベルなしでも分かる再質問の目安：直前までの応答に出てきた語の意味を「〜とは何ですか」で尋ねた発話（estimation_context.asked_term）
#   e. テスト由来の質問：2回目の発話のうち、テスト1の問題文・選択肢に出てきた専門語を、それまでの応答に出ていないのに尋ねたもの
#      （応答が分からなかったからではなく、テストを見て生まれた質問。再質問の比較を読むときに分けて見る）
#   f. 版：参加者ごとの prompt_version。版が混ざった参加者に印を付ける（--version-prefix で絞れる）
#   g. テスト（副次）：部分点を難易度ごとに。でたらめに答えたときの点（0.5）を差し引いた値も出す
# - 推定あり・なしの比較：平均・中央値、並べ替え検定の p 値（両側、平均の差）、Cliff の δ、平均の差のブートストラップ 95% 信頼区間
#   人数が少ないうちは p 値より、差の大きさと信頼区間を見る
# - 出力（analysis_v2/out/）：participants.csv（参加者ごと）、turns.csv（発話ごと）、summary.md（比較の表）
# - 使い方: ../rakuten-env/bin/python analysis_v2/metrics.py [--db instance_v2/experiment.db] [--version-prefix ...]

import argparse
import collections
import itertools
import json
import math
import os
import random
import re
import statistics

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import common
import estimation_context
import estimation_v2
import items as items_mod
from turn_analysis import REQUESTION_TYPES

SURVEY_PATH = os.path.join(common.TS, "items", "survey_items_v2.json")
TERM_MIN_LEVEL = 1  # 専門語として数える辞書の難易度（1 以上）
_vocab = None


def vocab():
    global _vocab
    if _vocab is None:
        _vocab = estimation_v2.VocabScorer(embedder=None)  # 辞書との完全一致だけ使う（埋め込みは使わない）
    return _vocab


def dict_terms(text: str) -> list[tuple[str, int]]:
    v = vocab()
    return [(x["term"], v.level[x["term"]]) for x in v.extract(text or "")["items"] if x["kind"] == "dict"]


def response_difficulty(text: str) -> dict:
    j = estimation_v2.sentence_trace(text)["jreadability"].get("score")
    terms = dict_terms(text)
    return {"jread": j, "terms_lv1": sum(lv >= 1 for _, lv in terms), "terms_lv2": sum(lv >= 2 for _, lv in terms),
            "chars": len(text or "")}


def load_labels(conn) -> dict:
    path = os.path.join(common.CODING, "final_labels.csv")
    if os.path.exists(path):
        return {int(r["exchange_id"]): (r["label"], "final_" + r["source"]) for r in common.read_csv(path)}, "final_labels.csv"
    out = {}
    for r in conn.execute("SELECT exchange_id, turn_type_auto, turn_type_manual FROM exchange_analysis WHERE status = 'ok'"):
        lab = r["turn_type_manual"] or r["turn_type_auto"]
        if lab:
            out[r["exchange_id"]] = (lab, "db_manual" if r["turn_type_manual"] else "db_llm")
    return out, "DB の exchange_analysis"


def minutes(ph: dict | None):
    if not ph or not ph.get("ended_at"):
        return None
    return (common.parse_iso(ph["ended_at"]) - common.parse_iso(ph["started_at"])).total_seconds() / 60


def safe_div(a, b):
    return None if a is None or not b else a / b


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def test1_terms(p: dict) -> set:
    path = p["config"].get("test_items_file")
    if not path:
        return set()
    try:
        ti = items_mod.load_test_items(os.path.join(common.TS, path))
    except Exception:
        return set()
    out = set()
    for it in items_mod.ordered_test_items(ti, "test1", p["token"]):
        for t, lv in dict_terms(it["question"] + "\n" + "\n".join(it["options"])):
            if lv >= TERM_MIN_LEVEL and len(t) >= 2:
                out.add(t)
    return out


def survey_scales(sv: dict, survey_items: dict) -> dict:
    out = {}
    by_scale = collections.defaultdict(list)
    for it in survey_items["items"]:
        if it.get("scale") and it["type"] == "likert" and sv.get(it["id"]):
            v = int(sv[it["id"]])
            by_scale[it["scale"]].append(len(it["labels"]) + 1 - v if it.get("reverse") else v)
    for s in survey_items.get("scales", {}):
        out[f"survey_{s}"] = mean(by_scale.get(s, []))
    return out


def participant_row(conn, p, labels, survey_items):
    exs = common.with_prev(common.exchanges(conn, p["id"]), p["config"].get("carry_history_to_chat2", False))
    phs, sv, ts = common.phases(conn, p["id"]), common.survey(conn, p["id"]), common.tests(conn, p["id"])
    t1 = test1_terms(p)
    row = {"participant_id": p["id"], "code": p["code"], "condition": p["condition"],
           "versions": " | ".join(sorted({e["prompt_version"] or "?" for e in exs})),
           "mixed_version": len({e["prompt_version"] for e in exs}) > 1}
    turns = []
    for e in exs:
        lab, src = labels.get(e["id"], (None, None))
        asked = estimation_context.asked_term(e["user_text"])
        prior = "\n".join(e["prior_assistant"])
        echo_q = bool(asked and asked in prior)
        user_terms = {t for t, lv in dict_terms(e["user_text"]) if lv >= TERM_MIN_LEVEL and len(t) >= 2}
        all_prior = "\n".join(x["assistant_text"] or "" for x in exs if x["id"] < e["id"])
        test_derived = e["phase"] == "chat2" and any(t in t1 and t not in all_prior for t in user_terms)
        rd = response_difficulty(e["assistant_text"])
        turns.append({"participant_id": p["id"], "condition": p["condition"], "phase": e["phase"], "turn_no": e["turn_no"],
                      "exchange_id": e["id"], "user_text": e["user_text"], "label": lab, "label_source": src,
                      "is_requestion": None if lab is None else lab in REQUESTION_TYPES,
                      "echo_definition_q": echo_q, "test_derived_q": test_derived,
                      "estimated": e["comprehension"] if p["condition"] == "with" else None,
                      "latency_s": round((e["latency_ms"] or 0) / 1000, 1), "prompt_version": e["prompt_version"],
                      "resp_jread": rd["jread"], "resp_terms_lv1": rd["terms_lv1"], "resp_terms_lv2": rd["terms_lv2"],
                      "resp_chars": rd["chars"]})
    for ph in common.CHAT_PHASES:
        tt = [t for t in turns if t["phase"] == ph]
        n = len(tt)
        dur = minutes(phs.get(ph))
        wait = sum(t["latency_s"] for t in tt) / 60
        labeled = [t for t in tt if t["label"]]
        req = sum(t["is_requestion"] for t in labeled) if labeled else None
        new = sum(t["label"] == "new" for t in labeled) if labeled else None
        active = None if dur is None else max(dur - wait, 0.01)
        row.update({
            f"{ph}_turns": n, f"{ph}_minutes": None if dur is None else round(dur, 2),
            f"{ph}_wait_minutes": round(wait, 2), f"{ph}_active_minutes": None if active is None else round(active, 2),
            f"{ph}_turns_per_active_min": None if active is None else round(n / active, 3),
            f"{ph}_mean_latency_s": round(mean([t["latency_s"] for t in tt]), 1) if tt else None,
            f"{ph}_labeled": len(labeled),
            f"{ph}_requestions": req, f"{ph}_requestion_rate": safe_div(req, len(labeled)),
            f"{ph}_requestions_per_new": safe_div(req, new),
            **{f"{ph}_{k}": (sum(t["label"] == k for t in labeled) if labeled else None) for k in ("new", "term", "rephrase", "deepen", "other")},
            f"{ph}_echo_definition_q": sum(t["echo_definition_q"] for t in tt),
            f"{ph}_resp_jread": mean([t["resp_jread"] for t in tt]),
            f"{ph}_resp_terms_lv1": mean([t["resp_terms_lv1"] for t in tt]),
            f"{ph}_resp_terms_lv2": mean([t["resp_terms_lv2"] for t in tt]),
        })
    row["chat2_test_derived_q"] = sum(t["test_derived_q"] for t in turns)
    lab_all = [t for t in turns if t["label"]]
    row["all_requestion_rate"] = safe_div(sum(t["is_requestion"] for t in lab_all), len(lab_all)) if lab_all else None
    row["requestion_rate_change"] = (None if row["chat1_requestion_rate"] is None or row["chat2_requestion_rate"] is None
                                     else row["chat2_requestion_rate"] - row["chat1_requestion_rate"])
    est = [t["estimated"] for t in turns if t["estimated"]]
    row.update({"est_low": est.count("低"), "est_mid": est.count("中"), "est_high": est.count("高"),
                "est_switches": sum(a != b for a, b in zip(est, est[1:])) if est else None})
    row.update(survey_scales(sv, survey_items))
    for k in ("too_easy", "response_wait", "engagement", "length_fit", "clarity"):
        row[f"survey_{k}"] = int(sv[k]) if sv.get(k, "").isdigit() else None
    row["prior_knowledge"] = sv.get("prior_knowledge")
    row["ai_usage"] = sv.get("ai_usage")
    row["free_noticed"] = sv.get("free_noticed")
    for name in ("test1", "test2"):
        tx = [t for t in ts if t["test_name"] == name]
        row[f"{name}_partial"] = mean([t["partial"] for t in tx])
        row[f"{name}_partial_chance_corrected"] = None if row[f"{name}_partial"] is None else (row[f"{name}_partial"] - 0.5) / 0.5
        for d, en in (("低", "low"), ("中", "mid"), ("高", "high")):
            row[f"{name}_partial_{en}"] = mean([t["partial"] for t in tx if t["difficulty"] == d])
    return row, turns


# ---------- 比較 ----------

def cliffs_delta(a, b):
    if not a or not b:
        return None
    gt = sum(x > y for x in a for y in b)
    lt = sum(x < y for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def perm_p(a, b, n_perm=20000, seed=0):
    """平均の差の並べ替え検定（両側）。組み合わせが少なければすべて調べる"""
    if len(a) < 2 or len(b) < 2:
        return None
    pool, na = a + b, len(a)
    obs = abs(statistics.fmean(a) - statistics.fmean(b))
    total = math.comb(len(pool), na)
    if total <= 50000:
        hits = 0
        for idx in itertools.combinations(range(len(pool)), na):
            s = set(idx)
            x = [pool[i] for i in s]
            y = [pool[i] for i in range(len(pool)) if i not in s]
            hits += abs(statistics.fmean(x) - statistics.fmean(y)) >= obs - 1e-12
        return hits / total
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        hits += abs(statistics.fmean(pool[:na]) - statistics.fmean(pool[na:])) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


def boot_ci(a, b, n=5000, seed=0):
    if len(a) < 2 or len(b) < 2:
        return None
    rng = random.Random(seed)
    ds = sorted(statistics.fmean(rng.choices(a, k=len(a))) - statistics.fmean(rng.choices(b, k=len(b))) for _ in range(n))
    return ds[int(0.025 * n)], ds[int(0.975 * n) - 1]


def cronbach(rows: list[list[int]]):
    rows = [r for r in rows if all(v is not None for v in r)]
    if len(rows) < 3 or len(rows[0]) < 2:
        return None
    k = len(rows[0])
    item_var = sum(statistics.pvariance([r[i] for r in rows]) for i in range(k))
    tot_var = statistics.pvariance([sum(r) for r in rows])
    return None if tot_var == 0 else k / (k - 1) * (1 - item_var / tot_var)


METRICS = [
    ("主な結果：対話", [
        ("chat1_requestion_rate", "1回目 再質問の割合"), ("chat2_requestion_rate", "2回目 再質問の割合"),
        ("all_requestion_rate", "全体 再質問の割合"), ("requestion_rate_change", "再質問の割合の変化（2回目 − 1回目）"),
        ("chat1_requestions", "1回目 再質問の数"), ("chat2_requestions", "2回目 再質問の数"),
        ("chat1_requestions_per_new", "1回目 新しい質問 1 つあたりの再質問"), ("chat2_requestions_per_new", "2回目 新しい質問 1 つあたりの再質問"),
        ("chat1_turns", "1回目 発話の数"), ("chat2_turns", "2回目 発話の数（目標に届くまで）"), ("chat2_minutes", "2回目 時間（分）"),
        ("chat1_turns_per_active_min", "1回目 待ち時間を除いた 1 分あたりの発話"),
        ("chat1_echo_definition_q", "1回目 応答の語の意味を尋ねた発話（ラベルなしの目安）"),
        ("chat2_echo_definition_q", "2回目 応答の語の意味を尋ねた発話（ラベルなしの目安）"),
        ("chat2_test_derived_q", "2回目 テスト由来の質問")]),
    ("主な結果：アンケート", [
        ("survey_satisfaction", "満足度"), ("survey_fit", "理解度との合い方"), ("survey_too_easy", "易しすぎた"),
        ("survey_burden", "やり取りの負担（高いほど負担）"), ("survey_goal", "目標の達成感")]),
    ("確認：操作・交絡", [
        ("chat1_resp_terms_lv1", "1回目 応答 1 つあたりの専門語"), ("chat2_resp_terms_lv1", "2回目 応答 1 つあたりの専門語"),
        ("chat1_resp_jread", "1回目 応答の jReadability（高いほど易しい）"), ("chat2_resp_jread", "2回目 応答の jReadability"),
        ("chat1_mean_latency_s", "1回目 回答の待ち時間（秒）"), ("chat2_mean_latency_s", "2回目 回答の待ち時間（秒）"),
        ("survey_response_wait", "待ち時間は気にならなかった"), ("survey_engagement", "集中して取り組めた"),
        ("survey_clarity", "質問のしかたの説明は分かりやすかった")]),
    ("副次：テスト（部分点、でたらめに答えると 0.5）", [
        ("test1_partial", "テスト1"), ("test2_partial", "テスト2"),
        ("test1_partial_low", "テスト1 低"), ("test1_partial_mid", "テスト1 中"), ("test1_partial_high", "テスト1 高"),
        ("test2_partial_low", "テスト2 低"), ("test2_partial_mid", "テスト2 中"), ("test2_partial_high", "テスト2 高")]),
]


def fmt(x, nd=2):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def summary(rows, turns, label_src, survey_items, args) -> str:
    g = {c: [r for r in rows if r["condition"] == c] for c in ("with", "without")}
    L = ["# 推定あり・なしの比較（analysis_v2/metrics.py）", "",
         f"- DB：{args.db}", f"- 参加者：推定あり {len(g['with'])} 人、推定なし {len(g['without'])} 人"
         f"（版が混ざった参加者 {sum(r['mixed_version'] for r in rows)} 人）",
         f"- 発話の種類：{label_src}。種類が付いた発話 {sum(1 for t in turns if t['label'])} / {len(turns)}",
         "- p 値は並べ替え検定（両側、平均の差）。δ は Cliff の δ（推定あり − なし。±0.15 小、±0.33 中、±0.47 大）。"
         "CI は平均の差（あり − なし）のブートストラップ 95% 信頼区間。人数が少ないうちは差の大きさと CI を見る", ""]
    for title, ms in METRICS:
        L += [f"## {title}", "", "| 指標 | あり 平均（中央値） n | なし 平均（中央値） n | 差 | δ | 95% CI | p |", "|---|---|---|---|---|---|---|"]
        for key, name in ms:
            a = [r[key] for r in g["with"] if r.get(key) is not None]
            b = [r[key] for r in g["without"] if r.get(key) is not None]
            ma, mb = mean(a), mean(b)
            ci = boot_ci(a, b)
            L.append(f"| {name} | {fmt(ma)}（{fmt(statistics.median(a)) if a else '—'}） {len(a)} | "
                     f"{fmt(mb)}（{fmt(statistics.median(b)) if b else '—'}） {len(b)} | "
                     f"{fmt(None if ma is None or mb is None else ma - mb)} | {fmt(cliffs_delta(a, b))} | "
                     f"{'—' if not ci else f'[{ci[0]:.2f}, {ci[1]:.2f}]'} | {fmt(perm_p(a, b), 3)} |")
        L.append("")
    # 推定の様子
    w = g["with"]
    L += ["## 推定あり条件の推定の様子", "",
          f"- 低 {sum(r['est_low'] for r in w)}・中 {sum(r['est_mid'] for r in w)}・高 {sum(r['est_high'] for r in w)}"
          f"（参加者は全員初学者なので、低が多いほど推定が働いている）",
          f"- 続く発話で理解度が入れ替わった回数：平均 {fmt(mean([r['est_switches'] for r in w]))} 回 / 人", ""]
    # 応答の難しさを推定の結果ごとに
    by_est = collections.defaultdict(list)
    for t in turns:
        by_est[t["estimated"] or f"なし（{t['condition']}）"].append(t)
    L += ["## 応答の難しさ（操作の確認）", "", "| 推定 | 応答の数 | 専門語（1 以上） | 専門語（2 以上） | jReadability | 文字数 |", "|---|---|---|---|---|---|"]
    for k in ("低", "中", "高", "なし（without）"):
        ts = by_est.get(k, [])
        L.append(f"| {k} | {len(ts)} | {fmt(mean([t['resp_terms_lv1'] for t in ts]))} | {fmt(mean([t['resp_terms_lv2'] for t in ts]))} | "
                 f"{fmt(mean([t['resp_jread'] for t in ts]))} | {fmt(mean([t['resp_chars'] for t in ts]), 0)} |")
    L.append("")
    # アンケート尺度の信頼性
    L += ["## アンケートの尺度のまとまり（Cronbach の α、全員）", ""]
    svs = {r["participant_id"]: None for r in rows}
    conn = common.connect(args.db)
    for s in survey_items.get("scales", {}):
        its = [it for it in survey_items["items"] if it.get("scale") == s]
        data = []
        for pid in svs:
            sv = common.survey(conn, pid)
            vals = []
            for it in its:
                v = sv.get(it["id"])
                vals.append(None if not (v or "").isdigit() else (len(it["labels"]) + 1 - int(v) if it.get("reverse") else int(v)))
            data.append(vals)
        a = cronbach(data)
        L.append(f"- {s}（{'・'.join(it['id'] for it in its)}）：α = {fmt(a)}（0.7 以上が目安。人数 3 人未満は —）")
    L += ["", "## 狙いに気づいたかの確認（free_noticed）", ""]
    for r in rows:
        if r.get("free_noticed"):
            L.append(f"- {r['code']}（{r['condition']}）：{r['free_noticed']}")
    return "\n".join(L) + "\n"


def main():
    ap = common.db_arg(argparse.ArgumentParser())
    args = ap.parse_args()
    with open(SURVEY_PATH, encoding="utf-8") as f:
        survey_items = json.load(f)
    conn = common.connect(args.db)
    labels, label_src = load_labels(conn)
    rows, turns = [], []
    for p in common.select(conn, args):
        r, t = participant_row(conn, p, labels, survey_items)
        rows.append(r)
        turns += t
    if not rows:
        raise SystemExit("対象の参加者がいません（--include-unfinished で終えていない人も含められます）")
    common.write_csv(os.path.join(common.OUT, "participants.csv"), rows)
    common.write_csv(os.path.join(common.OUT, "turns.csv"), turns)
    txt = summary(rows, turns, label_src, survey_items, args)
    with open(os.path.join(common.OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print(f"✅ {common.OUT}/participants.csv・turns.csv・summary.md")


if __name__ == "__main__":
    main()
