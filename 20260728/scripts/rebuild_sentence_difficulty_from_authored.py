#!/usr/bin/env python3
"""独立自作文CSVからsentence_difficultyを再構築する。評価文字起こしは入力しない。"""
from __future__ import annotations
import argparse, csv, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import psycopg2
from psycopg2.extras import execute_values
from embedding_utils import PlamoEmbedder

DB_URLS = {
    "Perovskite_db": "postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_db",
    "Perovskite_db_ja": "postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_db_ja",
}

def vector_literal(values):
    return "[" + ",".join(f"{float(x):.8f}" for x in values) + "]"

def load_bank(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"text", "difficulty", "topic", "difficulty_basis", "source"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"必要列不足: {required - set(rows[0] if rows else [])}")
    bank = []
    for row in rows:
        difficulty = int(row["difficulty"])
        if difficulty not in (1, 2, 3) or not row["text"].strip():
            raise ValueError(f"不正な行: {row}")
        bank.append(row)
    if len({row["text"] for row in bank}) != len(bank):
        raise ValueError("自作文バンク内に重複文があります")
    return bank

def rebuild(name, url, bank, embeddings, backup_name):
    connection = psycopg2.connect(url)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(f"CREATE TABLE IF NOT EXISTS {backup_name} AS TABLE sentence_difficulty")
                cursor.execute("ALTER TABLE sentence_difficulty ADD COLUMN IF NOT EXISTS participant_id text")
                cursor.execute("ALTER TABLE sentence_difficulty ADD COLUMN IF NOT EXISTS source text")
                cursor.execute("ALTER TABLE sentence_difficulty ADD COLUMN IF NOT EXISTS topic text")
                cursor.execute("ALTER TABLE sentence_difficulty ADD COLUMN IF NOT EXISTS difficulty_basis text")
                cursor.execute("TRUNCATE sentence_difficulty RESTART IDENTITY")
                values = [
                    (row["text"], int(row["difficulty"]), vector_literal(embedding), None,
                     row["source"], row["topic"], row["difficulty_basis"])
                    for row, embedding in zip(bank, embeddings)
                ]
                execute_values(cursor, """INSERT INTO sentence_difficulty
                    (text,difficulty,vector,participant_id,source,topic,difficulty_basis)
                    VALUES %s""", values,
                    template="(%s,%s,%s::vector,%s,%s,%s,%s)")
                cursor.execute("SELECT difficulty,count(*),count(vector) FROM sentence_difficulty GROUP BY difficulty ORDER BY difficulty")
                print(name, cursor.fetchall())
    finally:
        connection.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, default=ROOT / "20260728/authored_sentence_db/perovskite_authored_sentence_bank_v1.csv")
    parser.add_argument("--databases", nargs="+", choices=DB_URLS, default=list(DB_URLS))
    parser.add_argument("--backup-name", default="sentence_difficulty_invalid_transcript_20260728")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    bank = load_bank(args.bank)
    print("rows", len(bank), "difficulty", Counter(int(row["difficulty"]) for row in bank))
    if not args.apply:
        print("dry-run: --applyでDBへ反映")
        return
    model = PlamoEmbedder()
    embeddings = []
    for number, row in enumerate(bank, 1):
        embeddings.append(model.encode(row["text"]))
        print(f"\rembedding {number}/{len(bank)}", end="", flush=True)
    print()
    for name in args.databases:
        rebuild(name, DB_URLS[name], bank, embeddings, args.backup_name)

if __name__ == "__main__":
    main()
