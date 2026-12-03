"""これまで試した理解度推定の方式を、同じ 318 問（想定の理解度つき）でそろえて比べる表を作る（2026-12-03）
- 318 問 = 単発 38（1_single_shot）・確認用 100（20261109_verification）・例文とは別の 180 文（held180）。どれも履歴なし
- 11/19 の参加者 166 件（想定なし）は、推定の割合だけ（値があるものだけ）
- 値の出どころ：../4_mask_check/compare_mask.jsonl・../6_combo_check/held180_mask.jsonl（v12・v13 の文章・語彙）、
  ../10_thesis_rule/old_dict.jsonl（古い例文・辞書）、v10_v11.jsonl ＋ ../../5_verification_20261202/estimation_main_level_2/compare.jsonl（v10・v11）
- 出力：methods.json（方式ごとの一致）・confusion.json（方式×想定×推定の件数）。どちらも {rows, meta}
- 使い方（Test_system で）：python3 experiment_v7_20261202/6_pilot_20261202/11_method_compare/build_compare.py"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
V7 = os.path.dirname(PILOT)
L = ("低", "中", "高")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def threshold(s, v):
    return "低" if s <= 1.5 and v <= 1 else ("高" if s > 2.4 or v >= 2 else "中")


def weighted(b):
    return lambda s, v: "低" if round(0.6 * s + 0.4 * v, 3) <= b else ("高" if round(0.6 * s + 0.4 * v, 3) >= 2.0 else "中")


def mixed(b):
    return lambda s, v: "高" if s > 2.4 or v >= 2 else ("低" if round(0.6 * s + 0.4 * v, 3) <= b else "中")


def thesis(s, v):
    if 0 <= v < 1 and s < 1.5:
        return "低"
    if 1 <= v < 2 and 1.5 <= s < 2.4:
        return "中"
    if v >= 2 and s >= 2.4:
        return "高"
    return "低" if v < 1 else ("中" if v < 2 else "高")


NEW_EX, OLD_EX = "新しい例文 341 文・近い 5 件の平均", "古い例文 75 文・近い 5 件の平均"
OLD_NN1 = "古い例文 75 文・最も近い 1 件"
NEW_D, OLD_D = "新しい辞書（4,035 語）", "古い辞書（67,165 語）"
# (id, 方式, 版, 文章難易度, 専門語彙, 統合, 伏せる, 値の取り方)
METHODS = [
    ("v10", "jReadability ＋ ルール", "v10", "jReadability（入力文そのもの）", NEW_D, "v10 のルール", "なし", ("lv", "v10")),
    ("v11", "main_level_2 そのまま", "v11", OLD_EX, OLD_D, "LLM が分類", "なし", ("lv", "v11")),
    ("old_thr", "古いデータ ＋ 基準", "—", OLD_EX, OLD_D, "基準（高：文章>2.4 か 語彙≥2／低：文章≤1.5 かつ 語彙≤1）", "なし", ("old", "s5", threshold)),
    ("thesis_old", "論文の方針（古い辞書）", "—", OLD_NN1, OLD_D, "3 条件 ＋ 当てはまらなければ語彙優先", "なし", ("old", "nn1", thesis)),
    ("thesis_new", "論文の方針（新しい辞書）", "—", NEW_EX, NEW_D, "3 条件 ＋ 当てはまらなければ語彙優先", "なし", ("new", "s", thesis)),
    ("mix_thr", "古い例文 ＋ 新しい辞書 ＋ 基準", "—", OLD_EX, NEW_D, "基準", "なし", ("mixdata", "s5", threshold)),
    ("mix_mixed", "古い例文 ＋ 新しい辞書 ＋ 混合 1.0", "—", OLD_EX, NEW_D, "混合 1.0", "なし", ("mixdata", "s5", mixed(1.0))),
    ("v12", "新しいデータ ＋ 基準（今の版）", "v12", NEW_EX, NEW_D, "基準", "なし", ("new", "s", threshold)),
    ("v13", "④ 伏せる", "v13", NEW_EX, NEW_D, "基準", "あり", ("new", "m", threshold)),
    ("w10", "③ 加重平均 境 1.0", "v14", NEW_EX, NEW_D, "0.6×文章＋0.4×語彙：≤1.0 低／≥2.0 高", "なし", ("new", "s", weighted(1.0))),
    ("w10m", "③ 加重平均 境 1.0 ＋ ④", "—", NEW_EX, NEW_D, "0.6×文章＋0.4×語彙：≤1.0 低／≥2.0 高", "あり", ("new", "m", weighted(1.0))),
    ("w12", "③ 加重平均 境 1.2", "v14", NEW_EX, NEW_D, "0.6×文章＋0.4×語彙：≤1.2 低／≥2.0 高", "なし", ("new", "s", weighted(1.2))),
    ("w12m", "③ 加重平均 境 1.2 ＋ ④", "—", NEW_EX, NEW_D, "0.6×文章＋0.4×語彙：≤1.2 低／≥2.0 高", "あり", ("new", "m", weighted(1.2))),
    ("x10", "混合 境 1.0", "—", NEW_EX, NEW_D, "混合（高は基準、低は加重平均 ≤1.0）", "なし", ("new", "s", mixed(1.0))),
    ("v15", "混合 境 1.0 ＋ ④", "v15", NEW_EX, NEW_D, "混合（高は基準、低は加重平均 ≤1.0）", "あり", ("new", "m", mixed(1.0))),
    ("x12", "混合 境 1.2", "—", NEW_EX, NEW_D, "混合（高は基準、低は加重平均 ≤1.2）", "なし", ("new", "s", mixed(1.2))),
    ("x12m", "混合 境 1.2 ＋ ④", "—", NEW_EX, NEW_D, "混合（高は基準、低は加重平均 ≤1.2）", "あり", ("new", "m", mixed(1.2))),
]


def pct(a, n):
    """割合（%、小数 1 桁）。分母が 0 なら None"""
    return round(100 * a / n, 1) if n else None


def main():
    base = jl(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl")) + jl(os.path.join(PILOT, "6_combo_check", "held180_mask.jsonl"))
    old = {(r["set"], r["text"]): r["old"] for r in jl(os.path.join(PILOT, "10_thesis_rule", "old_dict.jsonl"))}
    lv = {}
    for r in jl(os.path.join(V7, "5_verification_20261202", "estimation_main_level_2", "compare.jsonl")) + jl(os.path.join(HERE, "v10_v11.jsonl")):
        s = "p1119" if r["set"] == "participants_1119" else r["set"]
        lv.setdefault((s, r["text"]), {"v10": r["current"]["level"], "v11": r["ml2"]["level"]})

    def level(r, how):
        k = (r["set"], r["text"])
        if how[0] == "lv":
            x = lv.get(k)
            return x[how[1]] if x else None
        if how[0] == "old":
            o = old.get(k)
            return how[2](o["sentence_avg5" if how[1] == "s5" else "sentence_nn1"], o["vocab"]) if o else None
        if how[0] == "mixdata":
            o = old.get(k)
            return how[2](o["sentence_avg5"], r["v12"]["vocab"]) if o else None
        return how[2](r["v13" if how[1] == "m" else "v12"]["sentence"], r["v12"]["vocab"])

    labeled = [r for r in base if r.get("expected") in L]
    part = [r for r in base if r["set"] == "p1119"]
    mrows, crows = [], []
    for i, (mid, name, ver, sent, vocab, integ, mask, how) in enumerate(METHODS, 1):
        got = [(r, level(r, how)) for r in labeled]
        got = [(r, x) for r, x in got if x]
        cm = collections.Counter((r["expected"], x) for r, x in got)
        hit = sum(x == r["expected"] for r, x in got)
        row = {"順": i, "id": mid, "方式": name, "版": ver, "文章難易度": sent, "専門語彙": vocab, "統合": integ, "伏せる": mask,
               "問数": len(got), "一致": hit, "一致率": pct(hit, len(got))}
        for x in L:
            n = sum(1 for r, _ in got if r["expected"] == x)
            row[f"{x}の再現率"] = pct(cm[(x, x)], n)
        for s, lab in (("single", "単発38"), ("check", "確認用100"), ("held180", "別180")):
            g = [(r, x) for r, x in got if r["set"] == s]
            row[lab] = pct(sum(x == r["expected"] for r, x in g), len(g))
        pl = [level(r, how) for r in part]
        pl = [x for x in pl if x]
        for x in L:
            row[f"参加者_{x}"] = pct(sum(1 for y in pl if y == x), len(pl))
        mrows.append(row)
        for e in L:
            n = sum(1 for r, _ in got if r["expected"] == e)
            for p in L:
                crows.append({"id": mid, "方式": name, "想定": e, "推定": p, "件数": cm[(e, p)], "割合": pct(cm[(e, p)], n)})
    code = open(os.path.abspath(__file__), encoding="utf-8").read()
    meta = [{"label": "build_compare.py", "value": code, "type": "code", "lang": "python"},
            {"label": "質問", "value": f"想定の理解度がある {len(labeled)} 問（単発 38・確認用 100・例文とは別の 180）。履歴なし。参加者の割合は 11/19 の {len(part)} 件"}]
    json.dump({"rows": mrows, "meta": meta}, open(os.path.join(HERE, "methods.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"rows": crows, "meta": meta}, open(os.path.join(HERE, "confusion.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in mrows:
        print(f"{r['順']:>2} {r['方式']:<28} {r['一致']}/{r['問数']} {r['一致率']}%  低{r['低の再現率']} 中{r['中の再現率']} 高{r['高の再現率']}"
              f"  参加者低 {r['参加者_低']}")


if __name__ == "__main__":
    main()
