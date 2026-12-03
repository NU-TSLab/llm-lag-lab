"""論文に書いた方針（文章難易度 = 最近傍 1 件、統合 = 3 条件 ＋ 当てはまらなければ専門語彙を優先）を、古い辞書・例文で試す（2026-12-03）
- 古いデータ：ragdb.technical_terms（67,165 語）・ragdb.sentence_difficulty（75 文）。main_level_2 そのまま（v11）と同じ
- 新しいデータ（11/9 の辞書 4,035 語・例文 341 文）の値は、../4_mask_check/compare_mask.jsonl・../6_combo_check/held180_mask.jsonl にある
- 質問：想定の理解度がある 318 問（単発 38・確認用 100・例文とは別の 180）。どれも履歴なし
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/10_thesis_rule/run_old_dict.py values
                           ../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/10_thesis_rule/run_old_dict.py report"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
V7 = os.path.dirname(PILOT)
OUT = os.path.join(HERE, "old_dict.jsonl")
L = "低中高"


def questions():
    rows = [json.loads(l) for l in open(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl"), encoding="utf-8")]
    rows += [json.loads(l) for l in open(os.path.join(PILOT, "6_combo_check", "held180_mask.jsonl"), encoding="utf-8")]
    return [r for r in rows if r.get("expected") in ("低", "中", "高")]


def values():
    sys.path.insert(0, os.path.join(V7, "2_model_server"))
    import model_server_v10 as v10
    import estimation_main_level_2 as ml2
    ms = v10.ms
    done = set()
    if os.path.exists(OUT):
        done = {(json.loads(l)["set"], json.loads(l)["text"]) for l in open(OUT, encoding="utf-8")}
    qs = questions()
    with open(OUT, "a", encoding="utf-8") as f:
        for i, r in enumerate(qs, 1):
            if (r["set"], r["text"]) in done:
                continue
            e = ml2.estimate(r["text"], None, embedder=ms.embedder, db_url=ms.DIFFICULTY_DB_URL, integrate="rule")
            tr = e["trace"]
            nb = tr["sentence"]["neighbors"]
            row = {"set": r["set"], "expected": r["expected"], "text": r["text"],
                   "old": {"vocab": e["vocab_score"], "sentence_avg5": e["sentence_score"],
                           "sentence_nn1": float(nb[0]["difficulty"]) if nb else 0.0,
                           "neighbors": [(n["difficulty"], n["distance"], n["text"]) for n in nb],
                           "terms": [(t["term"], t.get("value"), t.get("result")) for t in tr["specialized"]["terms"]]},
                   "new": {"vocab": r["v12"]["vocab"], "sentence_avg5": r["v12"]["sentence"]}}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(i, len(qs), r["text"][:30], row["old"]["vocab"], row["old"]["sentence_nn1"], flush=True)


def thesis(s, v):
    """論文の方針：3 条件。どれにも当てはまらなければ専門語彙の区分"""
    if 0 <= v < 1 and s < 1.5:
        return "低"
    if 1 <= v < 2 and 1.5 <= s < 2.4:
        return "中"
    if v >= 2 and s >= 2.4:
        return "高"
    return "低" if v < 1 else ("中" if v < 2 else "高")


def threshold(s, v):
    """v12 の基準（main_level_2 の分類プロンプトの箇条書き）"""
    return "低" if s <= 1.5 and v <= 1 else ("高" if s > 2.4 or v >= 2 else "中")


def mixed(s, v):
    """v15 の統合（混合・境 1.0）。高は基準どおり、低は 0.6×文章＋0.4×語彙 ≤ 1.0"""
    if s > 2.4 or v >= 2:
        return "高"
    return "低" if round(0.6 * s + 0.4 * v, 3) <= 1.0 else "中"


def report():
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    for r in rows:  # 文章 = 古い例文（75 文）、専門語彙 = 新しい辞書（4,035 語）
        r["mix"] = {"vocab": r["new"]["vocab"], "sentence_avg5": r["old"]["sentence_avg5"], "sentence_nn1": r["old"]["sentence_nn1"]}
    combos = [("論文の方針・古い辞書（最近傍 1 件）", "old", "sentence_nn1", thesis),
              ("論文の方針・新しい辞書", "new", "sentence_avg5", thesis),
              ("v12 の基準・古い辞書（5 件平均）", "old", "sentence_avg5", threshold),
              ("v12 の基準・古い辞書（最近傍 1 件）", "old", "sentence_nn1", threshold),
              ("v12（新しい辞書・5 件平均）", "new", "sentence_avg5", threshold),
              ("v12 の基準・文章は古い例文（5 件平均）・語彙は新しい辞書", "mix", "sentence_avg5", threshold),
              ("v12 の基準・文章は古い例文（最近傍 1 件）・語彙は新しい辞書", "mix", "sentence_nn1", threshold),
              ("混合 1.0・文章は古い例文（5 件平均）・語彙は新しい辞書", "mix", "sentence_avg5", mixed),
              ("混合 1.0・文章は新しい例文（5 件平均）・語彙は新しい辞書（v15 の ④ なし）", "new", "sentence_avg5", mixed)]
    out = [f"想定の理解度がある {len(rows)} 問（{dict(collections.Counter(r['set'] for r in rows))}）。どれも履歴なし", ""]
    for name, d, sk, f in combos:
        lv = [f(r[d][sk], r[d]["vocab"]) for r in rows]
        hit = sum(a == r["expected"] for a, r in zip(lv, rows))
        cm = collections.Counter((r["expected"], a) for a, r in zip(lv, rows))
        sets = "・".join(f"{s} {sum(1 for a, r in zip(lv, rows) if r['set'] == s and a == r['expected'])}/"
                        f"{sum(1 for r in rows if r['set'] == s)}" for s in ("single", "check", "held180"))
        out.append(f"■ {name}：{hit}/{len(rows)}（{hit * 100 / len(rows):.0f}%）　{sets}")
        for x in L:
            out.append(f"   想定 {x} → " + "・".join(f"{y} {cm[(x, y)]}" for y in L))
        out.append("")
    same = sum(thesis(r["old"]["sentence_nn1"], r["old"]["vocab"]) == ("低" if r["old"]["vocab"] < 1 else "中" if r["old"]["vocab"] < 2 else "高")
               for r in rows)
    out.append(f"論文の方針が「専門語彙だけで区分」と同じになった問：{same}/{len(rows)}")
    for x in L:
        vs = [r["old"]["vocab"] for r in rows if r["expected"] == x]
        ss = [r["old"]["sentence_nn1"] for r in rows if r["expected"] == x]
        out.append(f"想定 {x}：古い辞書の専門語彙 平均 {sum(vs) / len(vs):.2f}・最近傍 1 件の文章 平均 {sum(ss) / len(ss):.2f}")
    txt = "\n".join(out)
    open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    {"values": values, "report": report}[sys.argv[1]]()
