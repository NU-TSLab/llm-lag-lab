"""③（統合を 6:4 の加重平均に）と ④（一度出てきた語・意味を尋ねている語を文章難易度からも伏せる）を組み合わせると、推定がどう変わるか（2026-12-03）
- 値は計算し直さずに使う：
  - 単発 38 問・確認用 100 問・エージェント 269 件・11/19 の参加者 166 件：../4_mask_check/compare_mask.jsonl
    （v12 = 伏せる前の文章難易度、v13 = 伏せた後の文章難易度。専門語彙難易度はどちらも同じ）
  - 例文とは別の 180 文：../5_weighted_check/held180.jsonl に伏せる前の値がある。伏せた後の値はここで計算する（values）
- 比べる決め方（文章難易度は「伏せる前」か「伏せた後（④）」）：
  今（v12 の箇条書きの基準）／③ 加重平均（境 1.0・1.2）／混合（「高」は今の基準、「低」は加重平均。境 1.0・1.2）
- 使い方（Test_system で）：
    ../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/6_combo_check/compare_combo.py values   （180 文の伏せた後の値。数分）
    python3 experiment_v7_20261202/6_pilot_20261202/6_combo_check/compare_combo.py report                       （→ summary.txt）"""
import collections
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.dirname(HERE)
V7 = os.path.dirname(PILOT)
TS = os.path.dirname(V7)
ROOT = os.path.dirname(TS)
L = ("低", "中", "高")


def values():
    sys.path.insert(0, os.path.join(V7, "2_model_server"))
    sys.path.insert(0, TS)
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from dotenv import load_dotenv
    load_dotenv(".env", override=True)
    import spacy
    _load, _cache = spacy.load, {}
    spacy.load = lambda name, *a, **k: _cache.setdefault(name, _load(name))
    import estimation_main_level_2 as ml2
    import estimation_mask
    from embedding_utils import PlamoEmbedder
    emb = PlamoEmbedder()
    data = ml2.DataV2(emb)
    rows = [json.loads(l) for l in open(os.path.join(PILOT, "5_weighted_check", "held180.jsonl"), encoding="utf-8")]
    with open(os.path.join(HERE, "held180_mask.jsonl"), "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            e = estimation_mask.estimate(r["text"], None, embedder=emb, data=data)
            m = e["trace"]["sentence"]["mask"]
            assert abs(m["score_without_mask"] - r["v12"]["sentence"]) < 1e-9, r["text"]
            r.update(v13={"level": e["comprehension"], "sentence": e["sentence_score"], "vocab": e["vocab_score"]},
                     masked=m["masked_input"], replaced=m["replaced"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 30 == 0:
                print(f"{i}/180", flush=True)


def threshold(s, v):
    return "低" if s <= 1.5 and v <= 1 else ("高" if s > 2.4 or v >= 2 else "中")


def weighted(b):
    def f(s, v):
        w = round(0.6 * s + 0.4 * v, 3)
        return "低" if w <= b else ("高" if w >= 2.0 else "中")
    return f


def mixed(b):
    def f(s, v):
        if s > 2.4 or v >= 2:
            return "高"
        return "低" if round(0.6 * s + 0.4 * v, 3) <= b else "中"
    return f


RULES = [("今（v12）", threshold, False), ("④ だけ（v13）", threshold, True),
         ("③ 境 1.0", weighted(1.0), False), ("③ 境 1.0 ＋ ④", weighted(1.0), True),
         ("③ 境 1.2", weighted(1.2), False), ("③ 境 1.2 ＋ ④", weighted(1.2), True),
         ("混合 境 1.0", mixed(1.0), False), ("混合 境 1.0 ＋ ④", mixed(1.0), True),
         ("混合 境 1.2", mixed(1.2), False), ("混合 境 1.2 ＋ ④", mixed(1.2), True)]
ASK = re.compile(r"(って|とは|というのは)(何|なに|なん)")


def levels(rs, f, mask):
    return [f(r["v13"]["sentence"] if mask else r["v12"]["sentence"], r["v12"]["vocab"]) for r in rs]


def exact_p(a_hit, b_hit):
    b = sum(1 for x, y in zip(a_hit, b_hit) if x and not y)
    c = sum(1 for x, y in zip(a_hit, b_hit) if y and not x)
    n = b + c
    if n == 0:
        return b, c, 1.0
    return b, c, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def dist(lv):
    c, n = collections.Counter(lv), len(lv) or 1
    return "・".join(f"{x}{c[x] * 100 / n:.0f}" for x in L) + "%"


def report():
    rows = [json.loads(l) for l in open(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl"), encoding="utf-8")]
    rows += [json.loads(l) for l in open(os.path.join(HERE, "held180_mask.jsonl"), encoding="utf-8")]
    out = []
    p = out.append
    for s, name in (("single", "単発の質問 38 問（境 1.2 を決めるのに使った）"), ("check", "確認用の質問 100 問（境を決めるのに使っていない）"),
                    ("held180", "例文とは別の 180 文（境を決めるのに使っていない。履歴なし）")):
        rs = [r for r in rows if r["set"] == s]
        tot = collections.Counter(r["expected"] for r in rs)
        p(f"■ {name}　伏せた文 {sum(1 for r in rs if r['replaced'])} 件")
        base = [threshold(r["v12"]["sentence"], r["v12"]["vocab"]) == r["expected"] for r in rs]
        for rname, f, mask in RULES:
            lv = levels(rs, f, mask)
            hit = [x == r["expected"] for x, r in zip(lv, rs)]
            h = collections.Counter(r["expected"] for x, r in zip(hit, rs) if x)
            severe = sum(1 for x, r in zip(lv, rs) if {x, r["expected"]} == {"低", "高"})
            b, c, pv = exact_p(base, hit)
            p(f"  {rname:14s} 一致 {sum(hit):3d}/{len(rs)}（低 {h['低']}/{tot['低']}・中 {h['中']}/{tot['中']}・高 {h['高']}/{tot['高']}）"
              f" 低と高の取り違え {severe}" + ("" if rname.startswith("今") else f"  ［今との差 {c - b:+d}、p = {pv:.3f}］"))
        p("")
    for s, name in (("pilot", "12/02 エージェント 10 人（全員初学者の大学生）269 件"), ("p1119", "11/19 の本番参加者 166 件")):
        rs = [r for r in rows if r["set"] == s]
        tq = [r for r in rs if ASK.search(r["text"])]
        p(f"■ {name}：推定の内訳（低・中・高）　「〇〇って何」の発話 {len(tq)} 件")
        for rname, f, mask in RULES:
            lv = levels(rs, f, mask)
            p(f"  {rname:14s} 全体 {dist(lv)}　推定あり {dist([x for x, r in zip(lv, rs) if r['condition'] == 'with'])}"
              f"　「〇〇って何」{dist(levels(tq, f, mask))}")
        p("")
    # 組み合わせで変わった例（エージェント）：混合 境 1.0 と、それに ④ を足したもの
    rs = [r for r in rows if r["set"] == "pilot"]
    for rname, f in (("③ 境 1.0", weighted(1.0)), ("混合 境 1.0", mixed(1.0))):
        a, b = levels(rs, f, False), levels(rs, f, True)
        ch = collections.Counter(f"{x}→{y}" for x, y in zip(a, b) if x != y)
        p(f"■ エージェント：{rname} に ④ を足して変わった発話 " + "、".join(f"{k} {v}" for k, v in ch.most_common()))
        shown = collections.Counter()
        for x, y, r in zip(a, b, rs):
            if x != y and shown[f"{x}→{y}"] < 3:
                shown[f"{x}→{y}"] += 1
                p(f"    {x}→{y}（文章 {r['v12']['sentence']:.2f}→{r['v13']['sentence']:.2f}・専門 {r['v12']['vocab']:.2f}）「{r['text'][:45]}」")
        p("")
    rs = [r for r in rows if r["set"] == "pilot"]
    lv = levels(rs, mixed(1.0), True)
    hi = [r for x, r in zip(lv, rs) if x == "高"]
    p(f"■ エージェント：混合 境 1.0 ＋ ④ でも「高」の発話（{len(hi)} 件）")
    for r in hi:
        p(f"    文章 {r['v13']['sentence']:.2f}・専門 {r['v12']['vocab']:.2f}「{r['text'][:55]}」")
    text = "\n".join(out)
    open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    {"values": values, "report": report}[sys.argv[1]]()
