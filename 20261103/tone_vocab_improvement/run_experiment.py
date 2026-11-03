# ▶️ run_experiment.py（2026-11-03）
# - 39文（13内容×3口調）で改善策を1つずつ足していき、効果を比較する
# - 出力：results/<条件>.csv（文ごと）、results/summary.csv（条件ごとの指標）

import csv
import io
import contextlib
import re
from collections import defaultdict

import numpy as np

from lib import WD, load_cases, rule_level, llm_chat
from sentence_difficulty_v2 import SentenceDifficulty
from specialized_v2 import SpecializedScorer

RES = WD / "results"
LEVEL_NUM = {"低": 1, "中": 2, "高": 3}

# ------------------------------------------------------------
# 既存の専門語彙算出（specialized_utils.py をそのまま呼ぶ）
# ------------------------------------------------------------
_old_embedder = None


def old_vocab(text):
    global _old_embedder
    from specialized_utils import extract_named_entities, get_specialized_difficulty_for_terms
    if _old_embedder is None:
        from embedding_utils import PlamoEmbedder
        _old_embedder = PlamoEmbedder()
    with contextlib.redirect_stdout(io.StringIO()):
        terms = extract_named_entities(text)
        v = get_specialized_difficulty_for_terms(terms, _old_embedder)
    return float(v), terms


# ------------------------------------------------------------
# 質問の種類（C5のみ）
# ------------------------------------------------------------
QTYPE_PROMPT = (
    "次の質問が「何を尋ねているか」を、口調や言葉づかいの丁寧さは無視して、内容だけで1つに分類してください。\n"
    "A: 用語の意味・概要を尋ねる（〜とは何か、どんな研究か）\n"
    "B: 身近な現象の素朴な理由や事実を尋ねる（なぜ遅れるのか、なぜ機械なのか）\n"
    "C: 手法の仕組み・利点・評価方法・課題・影響を尋ねる\n"
    "D: 実験結果の解釈、設計上の選択の影響、手法間の比較検証、条件の妥当性を尋ねる\n"
    "出力はA/B/C/Dの1文字のみ。\n\n質問："
)
QTYPE_LEVEL = {"A": 1.0, "B": 1.0, "C": 2.0, "D": 3.0}


def question_type(text):
    out = llm_chat(QTYPE_PROMPT + text, max_tokens=300, cache_name="qtype")
    m = re.search(r"[ABCD]", out)
    return m.group(0) if m else "C"


# ------------------------------------------------------------
def metrics(rows):
    acc = sum(r["level"] == r["expected"] for r in rows)
    g = defaultdict(list)
    for r in rows:
        g[r["no"]].append(r)
    stable = sum(len({r["level"] for r in rs}) == 1 for rs in g.values())
    s_rng = np.mean([max(r["sent"] for r in rs) - min(r["sent"] for r in rs) for rs in g.values()])
    v_rng = np.mean([max(r["vocab"] for r in rs) - min(r["vocab"] for r in rs) for rs in g.values()])
    by_tone = {t: sum(r["level"] == r["expected"] for r in rows if r["tone"] == t) for t in "ABC"}
    return {
        "一致数(/39)": acc,
        "口調で判定が変わらない番号(/13)": stable,
        "同番号内の文章難易度の差(平均)": round(float(s_rng), 3),
        "同番号内の専門語彙難易度の差(平均)": round(float(v_rng), 3),
        "一致数_A依頼(/13)": by_tone["A"],
        "一致数_B丁寧(/13)": by_tone["B"],
        "一致数_Cくだけた(/13)": by_tone["C"],
    }


def save(name, rows):
    keys = ["no", "expected", "tone", "text", "sent", "vocab", "combined", "level",
            "sent_input", "terms", "neighbors", "extra"]
    with open(RES / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def build(cases, sent_fn, vocab_fn, extra_fn=None):
    rows = []
    for c in cases:
        s, s_input, nb = sent_fn(c["text"])
        v, terms = vocab_fn(c["text"])
        level, comb = rule_level(s, v)
        extra = ""
        if extra_fn:
            level, comb, extra = extra_fn(c["text"], comb)
        rows.append({
            "no": c["no"], "expected": c["expected"], "tone": c["tone"], "text": c["text"],
            "sent": round(s, 3), "vocab": v, "combined": round(comb, 3), "level": level,
            "sent_input": s_input, "terms": "/".join(terms),
            "neighbors": " | ".join(f"#{i}({d}) sim={sm}" for i, _, d, sm in nb), "extra": extra,
        })
    return rows


def main():
    cases = load_cases()
    summary = []

    # C0：既存のLLM判定（2026-10-29実行分をそのまま使う）
    with open(RES / "C0_baseline_llm_20261029.csv", encoding="utf-8-sig") as f:
        c0 = []
        for r in csv.DictReader(f):
            c0.append({"no": r["No"], "expected": r["想定"], "tone": r["口調"], "level": r["判定1"],
                       "sent": float(r["文章難易度"]), "vocab": float(r["専門語彙難易度"])})
    summary.append({"条件": "C0 既存そのまま（LLMで判定）", **metrics(c0)})

    sd_base = SentenceDifficulty(k=5, weighted=False, normalize=False)
    sd_w = SentenceDifficulty(k=10, weighted=True, normalize=False)
    sd_norm = SentenceDifficulty(k=5, weighted=False, normalize=True)
    sd_norm_w = SentenceDifficulty(k=10, weighted=True, normalize=True)
    sp = SpecializedScorer()

    # 既存の専門語彙は結果が揺れるため、3回呼んで記録し、1回目を使う
    old_runs = {}
    with open(WD / "evidence" / "old_vocab_repeats.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["no", "tone", "text", "run1", "run2", "run3", "異なる値の数"])
        for c in cases:
            vals = [old_vocab(c["text"]) for _ in range(3)]
            old_runs[c["text"]] = vals[0]
            nums = [v for v, _ in vals]
            w.writerow([c["no"], c["tone"], c["text"], *nums, len(set(nums))])
            print("old vocab", c["no"], c["tone"], nums, flush=True)

    old_v = lambda t: old_runs[t]
    new_v_cache = {}

    def new_v(t):
        if t not in new_v_cache:
            v, terms, trace = sp.score(t)
            new_v_cache[t] = (v, terms, trace)
        v, terms, _ = new_v_cache[t]
        return v, terms

    conds = [
        ("C1_rule_only", "C1 判定をPythonの計算に置き換え", sd_base.score, old_v),
        ("C2_vocab_v2", "C2 C1＋専門語彙の抽出・照合を改善", sd_base.score, new_v),
        ("C3_norm_only", "C3 C1＋文体の統一のみ（専門語彙は既存）", sd_norm.score, old_v),
        ("C4_weighted_v2", "C4 C2＋近傍10件の類似度重み付け（文体統一なし）", sd_w.score, new_v),
        ("C5_norm_v2", "C5 C2＋文体の統一", sd_norm.score, new_v),
        ("C6_norm_w_v2", "C6 C5＋近傍10件の類似度重み付け", sd_norm_w.score, new_v),
    ]
    for key, label, sfn, vfn in conds:
        rows = build(cases, sfn, vfn)
        save(key, rows)
        summary.append({"条件": label, **metrics(rows)})
        print(label, metrics(rows), flush=True)

    # C7：C5＋質問の種類
    def with_qtype(text, comb):
        qt = question_type(text)
        # 質問の種類（1〜3）と既存スコアの平均を、最も近い段階に丸める
        score = 0.5 * QTYPE_LEVEL[qt] + 0.5 * comb
        lvl = "低" if score < 1.5 else ("中" if score < 2.5 else "高")
        return lvl, score, f"質問の種類={qt}"

    rows = build(cases, sd_norm.score, new_v, with_qtype)
    save("C7_norm_v2_qtype", rows)
    summary.append({"条件": "C7 C5＋質問の種類（参考）", **metrics(rows)})
    print("C7", metrics(rows), flush=True)

    with open(RES / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # 専門語彙（改善版）の判定経路
    with open(WD / "evidence" / "vocab_v2_trace.txt", "w", encoding="utf-8") as f:
        for c in cases:
            v, terms, trace = new_v_cache[c["text"]]
            f.write(f"### {c['no']}{c['tone']} {c['text']}  → {v}\n")
            for t in trace:
                f.write(f"    {t}\n")
            f.write("\n")


if __name__ == "__main__":
    main()
