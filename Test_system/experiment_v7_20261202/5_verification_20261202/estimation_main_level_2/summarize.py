"""compare.jsonl（compare_estimation.py の出力）を集計して summary.txt に書く（2026-12-02）
使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/5_verification_20261202/estimation_main_level_2/summarize.py"""
import collections
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "compare.jsonl"), encoding="utf-8")]
# 2026-12-02c：v12（main_level_2 の方式 ＋ 11/9 の辞書・例文 ＋ 基準の計算）があれば並べる
V12 = os.path.join(HERE, "compare_v12.jsonl")
if os.path.exists(V12):
    v12 = {(r["set"], r["text"]): r["v12"] for r in (json.loads(l) for l in open(V12, encoding="utf-8"))}
    for r in rows:
        if (r["set"], r["text"]) in v12:
            r["v12"] = v12[(r["set"], r["text"])]
    rows = [r for r in rows if "v12" in r] if len(v12) == len(rows) else rows
HAS12 = all("v12" in r for r in rows)
L = ("低", "中", "高")
out = []


def table(rs, key):
    m = collections.Counter((r["expected"], r[key]["level"]) for r in rs)
    hit = sum(m[(lv, lv)] for lv in L)
    out.append(f"  想定＼推定   低   中   高   （一致 {hit}/{len(rs)} = {hit / len(rs):.0%}）")
    for e in L:
        out.append(f"  想定 {e}    " + "  ".join(f"{m[(e, p)]:3d}" for p in L))


chk = [r for r in rows if r["set"] == "check"]
out.append(f"■ 確認用の質問（{len(chk)} 問、作成者が想定した理解度つき。履歴なし）")
out.append("今の方式（v10：jReadability ＋ 新しい辞書 ＋ ルール）")
table(chk, "current")
out.append("main_level_2 の方式（v11：近い例文 ＋ technical_terms ＋ LLM の分類）")
table(chk, "ml2")
if HAS12:
    out.append("v12（main_level_2 の方式 ＋ 11/9 の辞書・例文 ＋ 分類プロンプトの基準を計算で当てはめる）")
    table(chk, "v12")
    m = collections.Counter((r["expected"], r["v12"]["rule_weighted"]) for r in chk)
    out.append(f"  参考：v12 の 2 つの値に 6:4 の加重平均を当てはめた場合の一致 {sum(m[(lv, lv)] for lv in L)}/{len(chk)}")
for rule in ("rule_threshold", "rule_weighted"):
    m = collections.Counter((r["expected"], r["ml2"][rule]) for r in chk)
    hit = sum(m[(lv, lv)] for lv in L)
    out.append(f"  参考：同じ 2 つの値に、分類プロンプトの{'しきい値の基準' if rule == 'rule_threshold' else '6:4 の加重平均'}をそのまま当てはめた場合の一致 {hit}/{len(chk)}")
for e in L:
    rs = [r for r in chk if r["expected"] == e]
    out.append(f"  想定 {e}：文章難易度の平均 {statistics.mean(r['ml2']['sentence'] for r in rs):.2f}、"
               f"専門語彙の平均 {statistics.mean(r['ml2']['vocab'] for r in rs):.2f}（今の方式：文章 {statistics.mean(r['current']['sentence'] for r in rs):.2f}、"
               f"専門語彙 {statistics.mean(r['current']['vocab'] for r in rs):.2f}"
               + (f"、v12：文章 {statistics.mean(r['v12']['sentence'] for r in rs):.2f}、専門語彙 {statistics.mean(r['v12']['vocab'] for r in rs):.2f}" if HAS12 else "") + "）")

par = [r for r in rows if r["set"] == "participants_1119"]
if par:
    out.append(f"\n■ 11/19 の参加者が実際に送った質問（{len(par)} 件。参加者は全員初学者。履歴なし）")
    for key, name in (("current", "今の方式"), ("ml2", "main_level_2 の方式"), ("v12", "v12")) if HAS12 else (("current", "今の方式"), ("ml2", "main_level_2 の方式")):
        c = collections.Counter(r[key]["level"] for r in par)
        out.append(f"  {name}：" + "、".join(f"{lv} {c[lv]}（{c[lv] / len(par):.0%}）" for lv in L))
    m = collections.Counter((r["current"]["level"], r["ml2"]["level"]) for r in par)
    out.append("  今の方式＼main_level_2   低   中   高")
    for e in L:
        out.append(f"  今 {e}                 " + "  ".join(f"{m[(e, p)]:3d}" for p in L))

out.append(f"\n■ LLM の出力を読み取れず「中」にしたもの：{sum(1 for r in rows if not r['ml2']['parsed'])}/{len(rows)}")
for k in ("sentence", "vocab", "classification"):
    v = [r["ml2"]["times"][k] for r in rows]
    out.append(f"  時間 {k}：中央値 {statistics.median(v):.2f} 秒、最大 {max(v):.2f} 秒")
bad = [r for r in chk if r["expected"] == "低" and r["ml2"]["level"] != "低"]
out.append(f"\n■ 想定「低」を「低」以外にした例（main_level_2 の方式、{len(bad)} 件のうち最初の 8 件）")
for r in bad[:8]:
    out.append(f"  [{r['ml2']['level']}] 文章 {r['ml2']['sentence']:.2f} 専門 {r['ml2']['vocab']}  {r['text']}  語 {[(t[0], t[1]) for t in r['ml2']['terms']]}")
if HAS12:
    bad = [r for r in chk if r["expected"] == "低" and r["v12"]["level"] != "低"]
    out.append(f"\n■ 想定「低」を「低」以外にした例（v12、{len(bad)} 件）")
    for r in bad:
        out.append(f"  [{r['v12']['level']}] 文章 {r['v12']['sentence']:.2f} 専門 {r['v12']['vocab']}  {r['text']}  語 {[(t[0], t[1], t[3]) for t in r['v12']['terms']]}")
    bad = [r for r in chk if r["expected"] == "高" and r["v12"]["level"] != "高"]
    out.append(f"\n■ 想定「高」を「高」以外にした例（v12、{len(bad)} 件のうち最初の 8 件）")
    for r in bad[:8]:
        out.append(f"  [{r['v12']['level']}] 文章 {r['v12']['sentence']:.2f} 専門 {r['v12']['vocab']}  {r['text']}  語 {[(t[0], t[1], t[3]) for t in r['v12']['terms']]}")
    v = [r["v12"]["times"]["sentence"] + r["v12"]["times"]["vocab"] for r in rows]
    out.append(f"  v12 の推定にかかった時間：中央値 {statistics.median(v):.2f} 秒、最大 {max(v):.2f} 秒（LLM は呼ばない）")
text = "\n".join(out)
open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
print(text)
