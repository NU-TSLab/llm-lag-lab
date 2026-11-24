"""フェーズ1：同じ人が複数のチャット（参加者）を作っていないか、11/17 と 11/19 で重なりがないかを、
チャット名（学生番号）の一致で数える。名前そのものは出力しない。読み取り専用。"""
import os, sqlite3, json
from collections import Counter
TS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SNAP = os.path.join(TS, "raw_data", "snapshot_20261124_1334", "db")
names, res = {}, {}
for n in ("v3_20261117", "v6_20261119"):
    c = sqlite3.connect(f"file:{SNAP}/{n}/experiment.db?mode=ro", uri=True)
    rows = c.execute("select id, trim(coalesce(display_name,'')), phase from participants").fetchall()
    named = [r for r in rows if r[1]]
    cnt = Counter(r[1].upper() for r in named)
    names[n] = set(cnt)
    res[n] = {"participants": len(rows), "named": len(named), "distinct_names": len(cnt),
              "names_used_by_2plus_participants": sum(v > 1 for v in cnt.values()),
              "unnamed_by_final_phase": dict(Counter(r[2] for r in rows if not r[1])),
              "named_by_final_phase": dict(Counter(r[2] for r in named))}
    # 参加者画面がチャット一覧を端末に保存するため、名前を付けなかった人は区別できない
res["names_in_both_days"] = len(names["v3_20261117"] & names["v6_20261119"])
print(json.dumps(res, ensure_ascii=False, indent=1))
with open(os.path.join(TS, "reports", "out", "phase1_overlap.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
