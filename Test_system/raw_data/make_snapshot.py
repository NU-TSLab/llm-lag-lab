"""本実験の生データ（11/17 前回・11/19 今回）のスナップショットを
raw_data/snapshot_YYYYMMDD_HHMM/ に作る。

- 元の DB は読み取り専用で開き、SQLite のバックアップ機能で写す。値は一切変えない。
- 写した DB から、対象日（日本時間）以外の行とテスト用の行だけを取り除く（行単位で除外。列や値の加工はしない）。
  除外した行は excluded_rows.csv に理由付きで残す。
- 各テーブルを、列も行もそのまま CSV に書き出す（Excel で開けるよう UTF-8 BOM 付き）。
- ログは、先頭から「対象日の翌日以降の日付が最初に出てくる行」の手前までをそのままコピーする。
- 秘密情報（secret_key, admin_password.txt, .env）はコピーしない。既存のスナップショットは上書きしない。
"""
import csv, hashlib, json, os, sqlite3, stat, sys, re
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Test_system
HERE = os.path.dirname(os.path.abspath(__file__))

DBS = [  # (名前, 元フォルダ, 対象日(JST), 説明)
    ("v3_20261117", "instance_v3", "2026-11-17", "前回の本実験 11/17（app_v3 / model_server_v7）"),
    ("v6_20261119", "instance_v6", "2026-11-19", "今回の本実験 11/19（app_v6 / model_server_v8）"),
]
TIME_COL = {"participants": "created_at", "phases": "started_at", "exchanges": "user_sent_at",
            "test_answers": "answered_at", "survey_answers": "answered_at", "events": "created_at",
            "client_timings": "received_at", "rag_checks": "evaluated_at", "exchange_analysis": "analyzed_at"}
LOGS = [  # (元, 対象日, ログ内の日付表記)
    ("public_access/logs/app_v3.log", "v3_20261117", "17/Nov/2026"),
    ("public_access/logs/model_server_v7.log", "v3_20261117", "17/Nov/2026"),
    ("logs_v6/app_v6.log", "v6_20261119", "19/Nov/2026"),
    ("logs_v6/model_server_v8.log", "v6_20261119", "19/Nov/2026"),
]
DATE_RE = re.compile(r"\[(\d{2})/Nov/2026 ")

def jst(col):
    return f"date(substr({col},1,19),'+9 hours')"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def exclusions(d, day):
    """(テーブル, where句, 理由) のリスト"""
    tables = {r[0] for r in d.execute("select name from sqlite_master where type='table'")}
    ids = [r[0] for r in d.execute(f"select id from participants where {jst('created_at')} != '{day}'")]
    bad_p = "participant_id in (" + (",".join(map(str, ids)) or "NULL") + ")"
    ex = [("participants", f"{jst('created_at')} != '{day}'", f"{day} 以外に作成された参加者")]
    for t in sorted(tables & (set(TIME_COL) | {"allocation"})):
        if t == "participants":
            continue
        cols = [r[1] for r in d.execute(f'pragma table_info("{t}")')]
        if "participant_id" in cols:
            ex.append((t, bad_p, f"{day} 以外に作成された参加者の行"))
        if t in TIME_COL and TIME_COL[t] in cols:
            ex.append((t, f"{TIME_COL[t]} is not null and {jst(TIME_COL[t])} != '{day}'", f"{day} 以外（日本時間）に記録された行"))
    ex.append(("allocation", "participant_id is null", "参加者が割り当てられなかった空き枠"))
    ex.append(("events", "participant_id is null and type = 'participant_deleted'", "実験開始前にテスト用参加者を削除した記録"))
    return ex

def main():
    out = os.path.join(HERE, "snapshot_" + datetime.now().strftime("%Y%m%d_%H%M"))
    if os.path.exists(out):
        sys.exit(f"既にあります（上書きしません）: {out}")
    os.makedirs(out)
    manifest, removed = [], []
    for name, src_dir, day, desc in DBS:
        src = os.path.join(BASE, src_dir, "experiment.db")
        dst_dir = os.path.join(out, "db", name); os.makedirs(dst_dir)
        dst = os.path.join(dst_dir, "experiment.db")
        s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        d = sqlite3.connect(dst)
        s.backup(d); s.close()
        for t, where, why in exclusions(d, day):
            cur = d.execute(f'select rowid, * from "{t}" where {where}')
            cols = [c[0] for c in cur.description][1:]
            for row in cur.fetchall():
                removed.append((name, t, why, json.dumps(dict(zip(cols, row[1:])), ensure_ascii=False, default=str)[:300]))
                d.execute(f'delete from "{t}" where rowid = ?', (row[0],))
        d.commit(); d.execute("vacuum"); d.close()
        manifest.append(("db", f"db/{name}/experiment.db", desc, "", sha256(dst)))
        d = sqlite3.connect(f"file:{dst}?mode=ro", uri=True)
        csv_dir = os.path.join(out, "csv", name); os.makedirs(csv_dir)
        for (t,) in d.execute("select name from sqlite_master where type='table' and name!='sqlite_sequence' order by name").fetchall():
            cur = d.execute(f'select * from "{t}"')
            p = os.path.join(csv_dir, f"{t}.csv"); n = 0
            with open(p, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f); w.writerow([c[0] for c in cur.description])
                for row in cur:
                    w.writerow([v.hex() if isinstance(v, bytes) else v for v in row]); n += 1
            manifest.append(("csv", f"csv/{name}/{t}.csv", desc, n, sha256(p)))
        d.close()
    for rel, name, tag in LOGS:
        src = os.path.join(BASE, rel)
        if not os.path.exists(src):
            continue
        target = int(tag[:2])
        dst = os.path.join(out, "logs", name, os.path.basename(rel))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        kept = total = 0; stop = False
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            for line in fi:
                total += 1
                m = DATE_RE.search(line.decode("utf-8", "replace"))
                if m and int(m.group(1)) > target:
                    stop = True
                if not stop:
                    fo.write(line); kept += 1
        manifest.append(("log", f"logs/{name}/{os.path.basename(rel)}",
                         f"元: Test_system/{rel}（全{total}行のうち先頭{kept}行）", kept, sha256(dst)))
    with open(os.path.join(out, "excluded_rows.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["DB", "テーブル", "除外理由", "行の中身（先頭300字）"]); w.writerows(removed)
    with open(os.path.join(out, "MANIFEST.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["種類", "ファイル", "説明", "行数", "sha256"]); w.writerows(manifest)
    for root, dirs, files in os.walk(out):
        for fn in files:
            os.chmod(os.path.join(root, fn), stat.S_IRUSR | stat.S_IRGRP)
    print(out)

if __name__ == "__main__":
    main()
