#!/usr/bin/env python3
# ▶️ items_v4/make_item_list.py：確定した問題（test_items_traffic_v4.json）と最後の添削結果を、人が読む一覧（item_list_v4.md）にする
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "test_items_traffic_v4.json")))
review = {}
for p in ("review/traffic-v4.1.json", "review/traffic-v4.2_V4-A-BG-M_V4-B-BG-L_V4-B-RE-M.json"):
    for r in json.load(open(os.path.join(HERE, p))):
        review[r["id"]] = r
summary = subprocess.run([sys.executable, os.path.join(HERE, "summarize_review.py"), *[os.path.join(HERE, p) for p in
                         ("review/traffic-v4.1.json", "review/traffic-v4.2_V4-A-BG-M_V4-B-BG-L_V4-B-RE-M.json")]],
                         capture_output=True, text=True).stdout
flagged = {line.split()[1].split("（")[0]: line for line in summary.splitlines() if line.startswith(("⚠", "✓"))}

L = [f"# テスト問題 {d['version']}（一覧）", "", d["description"], "",
     "- テスト1 = A 版、テスト2 = B 版。各 12 問（背景・目的／方法／結果／考察 × 低・中・高）。◎ = 正答",
     "- 添削：✓ = 自動の確認をすべて通過、⚠ = 指摘が残る（下に内容）。「常識だけで正答」は、LLM が論文を読まずに解いて正答したもの。LLM は交通の知識を持つため、人の常識より厳しい目安", ""]
for name, form in (("test1", "A"), ("test2", "B")):
    L += [f"## {'テスト1' if name == 'test1' else 'テスト2'}（{form} 版）", ""]
    for it in d["tests"][name]:
        r = review.get(it["id"], {})
        eq = r.get("estimate_question", {}).get("comprehension")
        mark = flagged.get(it["id"], "")[:1] or "？"
        L.append(f"### {mark} {it['id']}　{it['category']} × {it['difficulty']}（問題文の推定：{eq}）")
        L.append("")
        L.append(it["question"])
        L.append("")
        for i, o in enumerate(it["options"]):
            L.append(f"{'ABCD'[i]}. {'◎ ' if i in it['correct'] else ''}{o}")
        L.append("")
        L.append(f"- 根拠（{', '.join(it['sources'])}）：{it['explanation']}")
        if mark == "⚠":
            notes = []
            for x in summary.split(it["id"] + "（", 1)[1].split("\n")[1:]:
                if not x.startswith("   "):
                    break
                if x.strip().startswith("- "):
                    notes.append(x.strip()[2:])
            L.append(f"- 残る指摘：{' / '.join(notes)}")
        L.append("")
open(os.path.join(HERE, "item_list_v4.md"), "w").write("\n".join(L))
print("ok")
