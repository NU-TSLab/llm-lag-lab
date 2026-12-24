"""確定した 30 問を traffic.json / traffic_answer_key.json の形に書き出す（out/ に出力。本番への反映は別に行う）。
- 新しい問題の ID は C01〜C30。旧 Q1〜Q30 は過去の参加者の記録を表示するために questions に残す（出題はしない）
- 正答の位置は 1〜4 がほぼ同数になるように並べる（7・8・7・8 回）
使い方: python3 build_v5.py patch3"""
import sys, json, random, importlib, pathlib, copy
ROOT = pathlib.Path(__file__).resolve().parents[2]
ITEMS = importlib.import_module(sys.argv[1]).ITEMS
assert len(ITEMS) == 30
doc = json.load(open(ROOT / "traffic.json", encoding="utf-8"))
key = json.load(open(ROOT / "traffic_answer_key.json", encoding="utf-8"))
positions = [1, 2, 3, 4] * 7 + [2, 4]
random.Random(20261225).shuffle(positions)
new_q, new_k = [], {}
for n, (it, pos) in enumerate(zip(ITEMS, positions), 1):
    qid = f"C{n:02d}"
    wrong = it["options"][1:]
    order = wrong[:]                       # 誤答の並びもばらす
    random.Random(n).shuffle(order)
    opts = order[:pos - 1] + [it["options"][0]] + order[pos - 1:]
    new_q.append({"id": qid, "type": "choice", "dialogue_enabled": True, "text": it["text"], "conditions": [], "options": opts})
    new_k[qid] = {"correct": pos, "type": "仕組み", "point": it["point"], "explanation": it["explanation"],
                  "distractor_intent": {str(opts.index(w) + 1): d for w, d in zip(wrong, it["distractors"])},
                  "key_terms": it["terms"]}
old = [q for q in doc["questions"] if q["id"] != "Q31"]
for q in old: q["retired"] = "v4 まで出題していた問題。過去の参加者の記録を表示するためだけに残す（出題しない）"
q31 = next(q for q in doc["questions"] if q["id"] == "Q31")
doc["questions"] = new_q + [q31] + old
doc["version"] = "2026-12-25-v5"
doc["administration"]["streak_phase"]["sequence"] = [q["id"] for q in new_q]
doc["administration"]["streak_phase"]["stop_rule"] = "本番は 10 問固定（config の streak.format = fixed）。30 問から無作為に 10 問を出し、正誤に関係なく 10 問で終わる。"
doc["note"] = doc["note"].split("　v5:")[0] + "　v5: 出題するのは C01〜C30（仕組みを問う 30 問）と最後の Q31。Q1〜Q30 は旧版（retired）。"
key["version"] = "2026-12-25-v5"
key["answers"] = {**new_k, **key["answers"]}
out = pathlib.Path(__file__).parent / "out"; out.mkdir(exist_ok=True)
json.dump(doc, open(out / "traffic.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(key, open(out / "traffic_answer_key.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
from collections import Counter
print("correct positions:", sorted(Counter(positions).items()))
