"""reports 用の共通処理：スナップショットの読み込みと、分析対象（アンケートまで終えた人、11/17 の P001 を除く）の決定。
DB は読み取り専用で開く。"""
import json, os, sqlite3

TS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SNAP = os.path.join(TS, "raw_data", "snapshot_20261124_1334", "db")
DAYS = {"v3_20261117": "11/17", "v6_20261119": "11/19"}
EXCLUDE_CODES = {"v3_20261117": {"P001"}}   # 研究者の指示（2026-11-24）：11/17 の P001 は除く
OUT = os.path.join(TS, "reports", "out")
FIG = os.path.join(TS, "reports", "figures")


def connect(day):
    c = sqlite3.connect(f"file:{os.path.join(SNAP, day, 'experiment.db')}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def load():
    """参加者・発話・テスト・アンケート・段階を、両日分まとめて返す。参加者の key は 'day:code'"""
    P, X, T, S, PH = [], [], [], [], []
    for day in DAYS:
        c = connect(day)
        pmap = {}
        for r in c.execute("select * from participants"):
            p = dict(r)
            p["day"], p["key"] = day, f"{DAYS[day]}:{p['code']}"
            p["included"] = p["phase"] == "done" and p["code"] not in EXCLUDE_CODES.get(day, set())
            p.pop("config_snapshot", None); p.pop("token", None); p.pop("display_name", None)  # 個人情報・不要な列は持たない
            pmap[p["id"]] = p
            P.append(p)
        for tbl, dst in (("exchanges", X), ("test_answers", T), ("survey_answers", S), ("phases", PH)):
            for r in c.execute(f"select * from {tbl} order by id"):
                x = dict(r)
                p = pmap[x["participant_id"]]
                x.update(day=day, key=p["key"], condition=p["condition"], included=p["included"])
                dst.append(x)
        c.close()
    return P, X, T, S, PH


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
