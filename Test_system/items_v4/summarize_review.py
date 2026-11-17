#!/usr/bin/env python3
# ▶️ items_v4/summarize_review.py：review_items.py の結果を 1 問 1 行にまとめ、直すべき問題に印を付ける
#   使い方: python summarize_review.py review/traffic-v4.0.json [review/追加.json ...]（後のファイルが同じ id を上書き）
import json, sys

rows = {}
for p in sys.argv[1:]:
    for r in json.load(open(p)):
        rows[r["id"]] = r


def flags(r):
    f = []
    key = sorted(r["correct"])
    wp = r.get("with_paper", {}).get("selected")
    wp = sorted(int(x) for x in wp) if isinstance(wp, list) else None
    if wp is None or wp != key:
        f.append(f"論文を読んで解いても不一致 {wp}")
    cs = r.get("commonsense", {})
    if sorted(int(x) for x in (cs.get("selected") or [])) == key:
        f.append(f"常識だけで正答（確信 {cs.get('confidence')}）")
    c = r.get("critique", {})
    if c.get("severity") in ("major", "minor") or c.get("fact_ok") is False or c.get("alt_correct") or c.get("ambiguous") \
            or c.get("style_ok") is False or c.get("guessable") or c.get("category_ok") is False:
        f.append(f"批評 {c.get('severity')}：" + " / ".join(c.get("issues") or []))
    st = r.get("style", {})
    if st.get("jargon"):
        f.append(f"低に専門語 {st['jargon']}")
    if st.get("gloss_missing"):
        f.append(f"中で説明なし {st['gloss_missing']}")
    if st.get("correct_is_uniquely_longest"):
        f.append("正答だけが目立って長い")
    eq = r.get("estimate_question", {})
    eo = r.get("estimate_options") or []
    lv = r["difficulty"]
    levels = [eq.get("comprehension")] + [e.get("comprehension") for e in eo]
    if lv == "低" and any(x == "高" for x in levels):
        f.append(f"推定に高が混じる {levels}")
    if lv == "高" and eq.get("comprehension") == "低":
        f.append(f"高なのに問題文の推定が低 {levels}")
    return f, levels


for i, r in sorted(rows.items()):
    f, levels = flags(r)
    print(f"{'⚠' if f else '✓'} {i}（{r['difficulty']}・{r['category']}）推定 問題文/選択肢 = {levels}")
    for x in f:
        print("   -", x)
    sug = r.get("critique", {}).get("suggestion")
    if f and sug:
        print("   → 提案:", sug)
