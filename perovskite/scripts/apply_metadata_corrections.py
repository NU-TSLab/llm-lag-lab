#!/usr/bin/env python3
"""Apply reviewed Japanese metadata to CSV artifacts and allow-listed DBs."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import psycopg2


ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ("Perovskite_db", "Perovskite_db_ja")


def corrections() -> dict[str, dict[str, str]]:
    with (ROOT / "metadata_corrections_ja.csv").open(encoding="utf-8") as handle:
        return {row["pdf_name"]: row for row in csv.DictReader(handle)}


def update_csv(path: Path, reviewed: dict[str, dict[str, str]]) -> int:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    changed = 0
    for row in rows:
        correction = reviewed.get(row["pdf_name"])
        if not correction:
            continue
        for field in ("title", "author", "affiliation", "publication_date", "doi"):
            if field in row and correction.get(field):
                row[field] = correction[field]
        if "extraction_confidence" in row:
            row["extraction_confidence"] = "reviewed"
        changed += 1
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return changed


def update_db(database: str, reviewed: dict[str, dict[str, str]]) -> int:
    conn = psycopg2.connect(
        host=os.getenv("PEROVSKITE_PG_HOST", "localhost"),
        port=int(os.getenv("PEROVSKITE_PG_PORT", "5432")),
        user=os.getenv("PEROVSKITE_PG_USER", "postgres"),
        password=os.environ["PEROVSKITE_PG_PASSWORD"],
        dbname=database,
    )
    changed = 0
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            if cur.fetchone()[0] != database or database not in ALLOWED:
                raise RuntimeError("Unexpected database")
            for row in reviewed.values():
                cur.execute(
                    """UPDATE metadata
                          SET title=%s, author=%s, affiliation=%s, publication_date=%s
                        WHERE pdf_name=%s""",
                    (row["title"], row["author"], row["affiliation"],
                     row["publication_date"], row["pdf_name"]),
                )
                changed += cur.rowcount
        conn.commit()
    finally:
        conn.close()
    return changed


def main() -> None:
    reviewed = corrections()
    print("all_csv", update_csv(ROOT / "work/all/metadata.csv", reviewed))
    print("ja_csv", update_csv(ROOT / "work/ja/metadata.csv", reviewed))
    for database in ALLOWED:
        print(database, update_db(database, reviewed))


if __name__ == "__main__":
    main()
