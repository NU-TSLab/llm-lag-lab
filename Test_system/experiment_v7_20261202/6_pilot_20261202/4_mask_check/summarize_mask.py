"""compare_mask.jsonl のまとめ → summary.txt（使い方：python summarize_mask.py）"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, TS)
import estimation_context  # noqa: E402

rows = [json.loads(l) for l in open(os.path.join(HERE, "compare_mask.jsonl"), encoding="utf-8")]
out = []
p = out.append
L = ("低", "中", "高")


def dist(rs, ver):
    c = collections.Counter(r[ver]["level"] for r in rs)
    n = len(rs) or 1
    return "・".join(f"{lv} {c[lv]}（{c[lv] * 100 / n:.0f}%）" for lv in L)


for s, name in (("pilot", "12/02 エージェント 10 人（初学者の大学生）"), ("p1119", "11/19 の本番参加者"),
                ("single", "12/02 単発の質問 38 問"), ("check", "確認用の質問 100 問")):
    rs = [r for r in rows if r["set"] == s]
    if not rs:
        continue
    p(f"■ {name}：{len(rs)} 件")
    if rs[0].get("recorded") is not None and s in ("pilot", "single"):
        same = sum(r["recorded"] == r["v12"]["level"] for r in rs)
        p(f"  （確かめ）記録された推定と、ここで計算し直した v12 の一致：{same}/{len(rs)}")
    p(f"  v12（伏せない）：{dist(rs, 'v12')}")
    p(f"  v13（伏せる）  ：{dist(rs, 'v13')}")
    masked = [r for r in rs if r["replaced"]]
    ch = [r for r in rs if r["v12"]["level"] != r["v13"]["level"]]
    tr = collections.Counter(f"{r['v12']['level']}→{r['v13']['level']}" for r in ch)
    p(f"  語を伏せた発話 {len(masked)} 件、推定が変わった {len(ch)} 件：" + "、".join(f"{k} {v}" for k, v in tr.most_common()))
    if masked:
        d = [r["v13"]["sentence"] - r["v12"]["sentence"] for r in masked]
        p(f"  伏せた発話の文章難易度の変化：平均 {sum(d) / len(d):+.2f}（下がった {sum(x < 0 for x in d)}・同じ {sum(x == 0 for x in d)}・上がった {sum(x > 0 for x in d)}）")
    if rs[0].get("expected"):
        for ver in ("v12", "v13"):
            hit = collections.Counter(r["expected"] for r in rs if r[ver]["level"] == r["expected"])
            tot = collections.Counter(r["expected"] for r in rs)
            p(f"  想定との一致 {ver}：{sum(hit.values())}/{len(rs)}（" + "・".join(f"{lv} {hit[lv]}/{tot[lv]}" for lv in L) + "）")
    if s in ("pilot", "p1119"):
        tq = [r for r in rs if estimation_context.asked_term(r["text"])]
        p(f"  「〇〇って何？」のような語の意味を尋ねる発話 {len(tq)} 件：v12 {dist(tq, 'v12')} → v13 {dist(tq, 'v13')}")
        for cond in ("with", "without"):
            cr = [r for r in rs if r.get("condition") == cond]
            if cr:
                p(f"  条件 {cond}（{len(cr)} 件）：v12 {dist(cr, 'v12')} → v13 {dist(cr, 'v13')}")
    p("  推定が変わった例：")
    for r in ch[:25]:
        p(f"    {r['v12']['level']}→{r['v13']['level']}（文章 {r['v12']['sentence']:.2f}→{r['v13']['sentence']:.2f}、専門 {r['v12']['vocab']:.2f}）"
          f"「{r['text'][:45]}」 ⇒ 「{r['masked'][:45]}」")
    up = [r for r in masked if r["v13"]["sentence"] > r["v12"]["sentence"]]
    if up:
        p("  伏せて文章難易度が上がった例：")
        for r in up[:8]:
            p(f"    {r['v12']['level']}→{r['v13']['level']}（文章 {r['v12']['sentence']:.2f}→{r['v13']['sentence']:.2f}）「{r['text'][:45]}」 ⇒ 「{r['masked'][:45]}」")
    hi = [r for r in rs if r["v13"]["level"] == "高"]
    if s == "pilot" and hi:
        p(f"  v13 でも「高」の発話（{len(hi)} 件）：")
        for r in hi[:15]:
            p(f"    文章 {r['v13']['sentence']:.2f} 専門 {r['v13']['vocab']:.2f}「{r['text'][:50]}」")
    p("")

text = "\n".join(out)
open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
print(text)
