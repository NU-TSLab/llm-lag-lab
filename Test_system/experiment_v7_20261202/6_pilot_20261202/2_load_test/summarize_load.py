"""負荷の確認の集計（2026-12-02）→ summary.txt。burst.jsonl・session.jsonl を読む
- sec = 送ってから回答が返るまで（参加者の待ち時間）、server_total = サーバーが実際に処理した時間。差がロック待ち（順番待ち）"""
import json, os, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
out = []
def line(label, rows):
    s = sorted(r["sec"] for r in rows); p = [r["server_total"] or 0 for r in rows]
    out.append(f"  {label}: {len(s)} 問  待ち 中央値 {statistics.median(s):.0f}s 最長 {s[-1]:.0f}s  1分超 {sum(x > 60 for x in s)}/{len(s)}"
               f"  （処理そのもの 中央値 {statistics.median(p):.0f}s、順番待ち 平均 {statistics.mean(r['sec'] - (r['server_total'] or 0) for r in rows):.0f}s）")
B = [json.loads(l) for l in open(os.path.join(HERE, "burst.jsonl"))]
S = [json.loads(l) for l in open(os.path.join(HERE, "session.jsonl"))]
out.append("■ burst：N 人が同時に 1 問ずつ送る")
for kind, name in (("first", "最初の質問（履歴なし）"), ("later", "2問目以降（履歴あり）")):
    out.append(f" {name}")
    for n in sorted({r["n"] for r in B}):
        line(f"N={n:2d}", [r for r in B if r["kind"] == kind and r["n"] == n])
out.append("■ session：M 人が 5 分間、質問→回答→読む・書く（11/19 の実測から無作為）をくり返す")
for m in sorted({r["m"] for r in S}):
    line(f"M={m}", [r for r in S if r["m"] == m])
later1 = [r["server_total"] for r in B + S if (r.get("kind") == "later" or (r.get("turn") or 1) > 1) and r["server_total"]]
out.append(f"■ 2問目以降の処理そのもの（順番待ちを除く）：中央値 {statistics.median(later1):.0f}s、最長 {max(later1):.0f}s、1分超 {sum(x > 60 for x in later1)}/{len(later1)}")
text = "\n".join(out); open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text + "\n"); print(text)
