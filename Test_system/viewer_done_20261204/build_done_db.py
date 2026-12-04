"""完了した参加者（phase = done）だけを、本実験の写し（raw_data/snapshot_20261124_1334）から集めて、新しい DB を1つ作る（2026-12-04）。
- 元の DB（写し・instance_*）は読み取り専用で開くだけ。書き換えない
- 出力：data/done_<日時>.db（毎回新しいファイル。前に作ったものは上書きしない）と、data/done_<日時>_participants.csv（対応表）
- 入れるもの：11/17（v3）と 11/19（v6）の、phase = done かつ is_test = 0 の参加者と、その人の全部の行
  （phases・exchanges・test_answers・survey_answers・events・client_timings・exchange_analysis・rag_checks・allocation）
- 変えるもの（新しい DB の中だけ）：
  1. 参加者の番号：2日分で P003 などが重なるため、code を「1117-P003」「1119-P003」にする。id・発話の id は振り直す（対応表に残す）
  2. display_name（チャットの名前）は空にする。学生番号の一部とみられる値が入っているため（学生番号は集めない、という決定）
  3. 11/17 の P001 は excluded = 1 にする（古い版のアンケートに答えた動作確認とみなし、これまでの分析でも除いている）。
     管理者画面で除外を外せば、統計に入れられる
- それ以外の値は変えない
使い方：Test_system で ../rakuten-env/bin/python viewer_done_20261204/build_done_db.py
"""
import csv
import datetime
import json
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
SNAP = os.path.join(TS, "raw_data", "snapshot_20261124_1334", "db")
SOURCES = [("1117", os.path.join(SNAP, "v3_20261117", "experiment.db")),
           ("1119", os.path.join(SNAP, "v6_20261119", "experiment.db"))]
EXCLUDE = {("1117", "P001"): "動作確認とみなす（古い版のアンケート31項目に回答。これまでの分析でも除外）"}

stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
OUT = os.path.join(HERE, "data", f"done_{stamp}.db")
MAP = os.path.join(HERE, "data", f"done_{stamp}_participants.csv")
assert not os.path.exists(OUT), OUT


def ro(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def cols(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def insert(dst, table, row: dict):
    keys = list(row)
    cur = dst.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' * len(keys))})", [row[k] for k in keys])
    return cur.lastrowid


# 表の作りは、元の DB と同じにする
schema_src = ro(SOURCES[0][1])
schemas = [tuple(ro(p).execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name").fetchall()) for _, p in SOURCES]
assert all([tuple(r) for r in s] == [tuple(r) for r in schemas[0]] for s in schemas), "2つの DB の表の作りが違います"
dst = sqlite3.connect(OUT)
for typ, name, sql in schema_src.execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type DESC, rowid"):
    if name != "sqlite_sequence":
        dst.execute(sql)

mapping, counts = [], {}
seq = 0
for label, path in SOURCES:
    src = ro(path)
    pids = [r["id"] for r in src.execute("SELECT id FROM participants WHERE phase = 'done' AND is_test = 0 ORDER BY id")]
    pmap, xmap = {}, {}
    c = counts.setdefault(label, {})
    for pid in pids:
        p = dict(src.execute("SELECT * FROM participants WHERE id = ?", (pid,)).fetchone())
        orig_code = p["code"]
        p.pop("id")
        p["code"] = f"{label}-{orig_code}"
        p["display_name"] = ""
        if (label, orig_code) in EXCLUDE:
            p["excluded"], p["exclusion_reason"] = 1, EXCLUDE[(label, orig_code)]
        new = insert(dst, "participants", p)
        pmap[pid] = new
        mapping.append({"new_id": new, "code": p["code"], "source": label, "source_db": os.path.relpath(path, TS),
                        "original_id": pid, "original_code": orig_code, "condition": p["condition"],
                        "excluded": p["excluded"], "exclusion_reason": p["exclusion_reason"]})
    c["participants"] = len(pids)
    q = ",".join("?" * len(pids))
    for table in ("phases", "exchanges", "test_answers", "survey_answers", "events", "client_timings", "exchange_analysis", "rag_checks", "allocation"):
        order = "rowid" if table not in ("exchange_analysis", "rag_checks") else "exchange_id"
        rows = [dict(r) for r in src.execute(f"SELECT * FROM {table} WHERE participant_id IN ({q}) ORDER BY {order}", pids)]
        for r in rows:
            old_id = r.get("id")
            r["participant_id"] = pmap[r["participant_id"]]
            if table in ("exchange_analysis", "rag_checks"):
                r["exchange_id"] = xmap[r["exchange_id"]]
            if table == "client_timings" and r.get("exchange_id") is not None:
                r["exchange_id"] = xmap[r["exchange_id"]]
            if table == "allocation":
                seq += 1
                r["seq"] = seq
            if "id" in r:
                r.pop("id")
            new = insert(dst, table, r)
            if table == "exchanges":
                xmap[old_id] = new
        c[table] = len(rows)

now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")
dst.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", [
    ("created_at", now),
    ("built_by", "viewer_done_20261204/build_done_db.py"),
    ("built_from", json.dumps({l: os.path.relpath(p, TS) for l, p in SOURCES}, ensure_ascii=False)),
    ("rule", "phase = done かつ is_test = 0 の参加者だけ。code に日付を付け、display_name を空に、11/17 P001 を excluded = 1 にした"),
])
dst.commit()

# 確かめる：行の数が元と同じか、全部の参加者が done か
chk = sqlite3.connect(f"file:{OUT}?mode=ro", uri=True)
total = {t: chk.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in counts["1117"]}
for t, n in total.items():
    assert n == sum(counts[l][t] for l, _ in SOURCES), (t, n)
assert chk.execute("SELECT COUNT(*) FROM participants WHERE phase != 'done'").fetchone()[0] == 0
assert chk.execute("PRAGMA foreign_key_check").fetchall() == []
assert chk.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
by = chk.execute("SELECT substr(code,1,4), condition, excluded, COUNT(*) FROM participants GROUP BY 1,2,3 ORDER BY 1,2,3").fetchall()
chk.close()

with open(MAP, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(mapping[0]))
    w.writeheader()
    w.writerows(mapping)
print("作成:", OUT)
print("対応表:", MAP)
print("元の DB ごとの行数:", json.dumps(counts, ensure_ascii=False))
print("日付・条件・除外ごとの人数:", by)
