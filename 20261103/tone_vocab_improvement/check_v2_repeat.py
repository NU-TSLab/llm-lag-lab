# ▶️ check_v2_repeat.py（2026-11-03）
# - 改善版の専門語彙が同じ入力で同じ値になるかを確認する（接続を毎回作り直して2回実行）
import csv
from lib import WD, load_cases
from specialized_v2 import SpecializedScorer

cases = load_cases()
runs = []
for _ in range(2):
    sc = SpecializedScorer()          # 一般語キャッシュも作り直す
    runs.append([sc.score(c["text"])[0] for c in cases])
diff = [(c["no"] + c["tone"], a, b) for c, a, b in zip(cases, *runs) if a != b]
with open(WD / "evidence" / "vocab_v2_repeats.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["no", "tone", "run1", "run2"])
    for c, a, b in zip(cases, *runs):
        w.writerow([c["no"], c["tone"], a, b])
print("値が変わった文:", len(diff), diff)
