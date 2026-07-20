#!/usr/bin/env python3
"""Idempotently load the two allow-listed Perovskite databases."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values
import torch
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
ALLOWED = {"Perovskite_db": "all", "Perovskite_db_ja": "ja"}
MODEL_NAME = "pfnet/plamo-embedding-1b"


def connection(db_name: str):
    if db_name not in ALLOWED:
        raise ValueError(f"Database is not allow-listed: {db_name}")
    return psycopg2.connect(
        host=os.getenv("PEROVSKITE_PG_HOST", "localhost"),
        port=int(os.getenv("PEROVSKITE_PG_PORT", "5432")),
        user=os.getenv("PEROVSKITE_PG_USER", "postgres"),
        password=os.environ["PEROVSKITE_PG_PASSWORD"],
        dbname=db_name,
    )


def assert_database(conn, expected: str) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT current_database()")
        actual = cur.fetchone()[0]
    if actual != expected:
        raise RuntimeError(f"Connected to {actual}, expected {expected}")


def vec_literal(vector) -> str:
    values = [float(value) for value in vector]
    if len(values) != 2048 or not all(math.isfinite(value) for value in values):
        raise ValueError("Embedding must contain 2048 finite values")
    return "[" + ",".join(f"{value:.7f}" for value in values) + "]"


class BatchEmbedder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True).to("cpu")
        self.model.eval()

    def encode(self, texts: list[str]):
        with torch.no_grad():
            vectors = self.model.encode_document(texts, self.tokenizer).to("cpu")
        if vectors.ndim == 1:
            vectors = vectors.unsqueeze(0)
        return vectors.tolist()


def batches(items, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def read_chunks(scope: str) -> list[dict]:
    path = ROOT / "work" / scope / "chunks.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_corpus(db_name: str, embedder: BatchEmbedder, limit_pdfs: int | None) -> dict:
    scope = ALLOWED[db_name]
    metadata_path = ROOT / "work" / scope / "metadata.csv"
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle))
    if limit_pdfs is not None:
        metadata = metadata[:limit_pdfs]
    selected = {row["pdf_name"] for row in metadata}
    chunks = [chunk for chunk in read_chunks(scope) if chunk["pdf_name"] in selected and not chunk["is_reference"]]

    conn = connection(db_name)
    assert_database(conn, db_name)
    inserted_docs = 0
    inserted_metadata = 0
    manifest = []
    try:
        for meta in metadata:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM metadata WHERE pdf_name=%s", (meta["pdf_name"],))
                existing = cur.fetchone()
                if existing:
                    metadata_id = existing[0]
                else:
                    cur.execute(
                        """INSERT INTO metadata
                           (title, author, affiliation, publication_date, pdf_name)
                           VALUES (%s,%s,%s,%s,%s) RETURNING id""",
                        (meta["title"], meta["author"], meta["affiliation"],
                         meta["publication_date"], meta["pdf_name"]),
                    )
                    metadata_id = cur.fetchone()[0]
                    inserted_metadata += 1
            conn.commit()

            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM documents WHERE metadata_id=%s", (metadata_id,))
                already_loaded = cur.fetchone()[0] > 0
            if already_loaded:
                continue
            pdf_chunks = [chunk for chunk in chunks if chunk["pdf_name"] == meta["pdf_name"]]
            for group in batches(pdf_chunks, 32):
                texts = [chunk["content"] for chunk in group]
                vectors = embedder.encode(texts)
                rows = [(text, vec_literal(vector), metadata_id) for text, vector in zip(texts, vectors)]
                with conn.cursor() as cur:
                    execute_values(
                        cur,
                        "INSERT INTO documents (content, embedding, metadata_id) VALUES %s",
                        rows,
                        template="(%s,%s::vector,%s)",
                    )
                conn.commit()
                inserted_docs += len(rows)
            manifest.append({"pdf_name": meta["pdf_name"], "metadata_id": metadata_id,
                             "chunks": len(pdf_chunks)})
    finally:
        conn.close()
    manifest_path = ROOT / "work" / scope / "db_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"metadata_inserted": inserted_metadata, "documents_inserted": inserted_docs}


def load_sentences(db_name: str, embedder: BatchEmbedder) -> dict:
    with (ROOT / "sentence_difficulty.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 75:
        raise ValueError(f"Expected 75 sentence rows, found {len(rows)}")
    if {level: sum(row["difficulty"] == level for row in rows) for level in ("1", "2", "3")} != {
        "1": 25, "2": 25, "3": 25
    }:
        raise ValueError("Sentence difficulty distribution must be 25/25/25")

    conn = connection(db_name)
    assert_database(conn, db_name)
    inserted = 0
    try:
        for group in batches(rows, 16):
            vectors = embedder.encode([row["text"] for row in group])
            with conn.cursor() as cur:
                for row, vector in zip(group, vectors):
                    cur.execute("SELECT 1 FROM sentence_difficulty WHERE id=%s OR text=%s", (row["id"], row["text"]))
                    if cur.fetchone():
                        continue
                    cur.execute(
                        "INSERT INTO sentence_difficulty (id,text,difficulty,vector) VALUES (%s,%s,%s,%s::vector)",
                        (int(row["id"]), row["text"], int(row["difficulty"]), vec_literal(vector)),
                    )
                    inserted += 1
            conn.commit()
        with conn.cursor() as cur:
            cur.execute("SELECT setval('sentence_difficulty_id_seq', GREATEST((SELECT max(id) FROM sentence_difficulty),1))")
        conn.commit()
    finally:
        conn.close()
    return {"sentences_inserted": inserted}


def load_terms(db_name: str, embedder: BatchEmbedder) -> dict:
    scope = ALLOWED[db_name]
    path = ROOT / "work" / scope / "technical_terms_candidates.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    conn = connection(db_name)
    assert_database(conn, db_name)
    inserted = 0
    try:
        for group in batches(rows, 64):
            vectors = embedder.encode([row["term"] for row in group])
            values = []
            for row, vector in zip(group, vectors):
                values.append((row["term"], int(row["frequency"]), vec_literal(vector), int(row["freq_level"])))
            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """INSERT INTO technical_terms (term,frequency,embedding,freq_level)
                       VALUES %s ON CONFLICT ((lower(term))) DO NOTHING""",
                    values,
                    template="(%s,%s,%s::vector,%s)",
                )
                inserted += cur.rowcount
            conn.commit()
    finally:
        conn.close()
    return {"terms_candidates": len(rows), "terms_inserted": inserted}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", choices=sorted(ALLOWED), required=True)
    parser.add_argument("--mode", choices=["corpus", "sentences", "terms", "all"], required=True)
    parser.add_argument("--limit-pdfs", type=int)
    args = parser.parse_args()
    started = time.time()
    embedder = BatchEmbedder()
    result = {}
    if args.mode in {"corpus", "all"}:
        result["corpus"] = load_corpus(args.database, embedder, args.limit_pdfs)
    if args.mode in {"sentences", "all"}:
        result["sentences"] = load_sentences(args.database, embedder)
    if args.mode in {"terms", "all"}:
        result["terms"] = load_terms(args.database, embedder)
    result["elapsed_seconds"] = round(time.time() - started, 2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
