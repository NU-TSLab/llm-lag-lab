# 00_snapshot_existing_dbs.py
# 既存DB（minpo_db以外）の全テーブル行数を読み取り専用で記録する。
# 作業前後で実行し、既存DBに変化がないことを確認するために使う。
#   使い方: python 00_snapshot_existing_dbs.py <出力CSVパス>

import csv
import sys

import psycopg2

BASE = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/{db}"
EXCLUDE = {"minpo_db"}


def main(out_path):
    conn = psycopg2.connect(BASE.format(db="postgres"))
    cur = conn.cursor()
    cur.execute("SELECT datname FROM pg_database WHERE NOT datistemplate ORDER BY datname;")
    dbs = [r[0] for r in cur.fetchall() if r[0] not in EXCLUDE]
    conn.close()

    rows = []
    for db in dbs:
        c = psycopg2.connect(BASE.format(db=db))
        c.set_session(readonly=True)
        k = c.cursor()
        k.execute("""
            SELECT schemaname, tablename FROM pg_tables
            WHERE schemaname NOT IN ('pg_catalog', 'information_schema')
            ORDER BY schemaname, tablename;
        """)
        for schema, table in k.fetchall():
            k.execute(f'SELECT count(*) FROM "{schema}"."{table}";')
            rows.append((db, schema, table, k.fetchone()[0]))
        c.close()

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["database", "schema", "table", "row_count"])
        w.writerows(rows)
    print(f"{len(dbs)} DB / {len(rows)} テーブルを記録 -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1])
