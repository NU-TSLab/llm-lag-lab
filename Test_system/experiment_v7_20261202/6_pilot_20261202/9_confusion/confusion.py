"""試した推定の決め方ごとの混合行列（2026-12-03）。行 = 想定、列 = 推定。値は前回までの計算結果をそのまま使う
  python3 experiment_v7_20261202/6_pilot_20261202/9_confusion/confusion.py  （→ confusion.txt）"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PILOT, "6_combo_check"))
from compare_combo import RULES, levels  # noqa: E402
L = ("低", "中", "高")
rows = [json.loads(l) for l in open(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl"), encoding="utf-8")]
rows += [json.loads(l) for l in open(os.path.join(PILOT, "6_combo_check", "held180_mask.jsonl"), encoding="utf-8")]
NAMES = {"今（v12）": "v12（今の起動版）", "④ だけ（v13）": "v13（④）", "③ 境 1.0": "v14 境1.0（③）", "③ 境 1.2": "v14 境1.2（③）",
         "混合 境 1.0 ＋ ④": "v15（混合 境1.0＋④）※v16 も同じ", "混合 境 1.2 ＋ ④": "混合 境1.2＋④"}
out = []
for s, name in (("single", "単発 38 問（境 1.2 を決めるのに使った）"), ("check", "確認用 100 問"), ("held180", "例文とは別の 180 文"),
                ("all", "3 つを合わせた 318 問")):
    rs = [r for r in rows if r["set"] in (("single", "check", "held180") if s == "all" else (s,))]
    out.append(f"■ {name}")
    for rname, f, mask in RULES:
        if rname not in NAMES:
            continue
        lv = levels(rs, f, mask)
        m = collections.Counter((r["expected"], x) for r, x in zip(rs, lv))
        hit = sum(m[(x, x)] for x in L)
        out.append(f"  {NAMES[rname]}　一致 {hit}/{len(rs)}（{hit * 100 / len(rs):.0f}%）")
        out.append("    想定＼推定   低   中   高  | 当たり")
        for e in L:
            n = sum(m[(e, x)] for x in L)
            out.append(f"    {e}        {m[(e, '低')]:4d} {m[(e, '中')]:4d} {m[(e, '高')]:4d}  | {m[(e, e)]}/{n}（{m[(e, e)] * 100 / max(n, 1):.0f}%）")
        out.append("")
open(os.path.join(HERE, "confusion.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
