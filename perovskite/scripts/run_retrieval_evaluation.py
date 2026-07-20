#!/usr/bin/env python3
"""Run reproducible pgvector retrieval evaluation for the two Perovskite DBs."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import psycopg2
import torch
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"Perovskite_db": "all", "Perovskite_db_ja": "ja"}
MODEL_NAME = "pfnet/plamo-embedding-1b"


def connect(database: str):
    if database not in ALLOWED:
        raise ValueError(f"Database is not allow-listed: {database}")
    return psycopg2.connect(
        host=os.getenv("PEROVSKITE_PG_HOST", "localhost"),
        port=int(os.getenv("PEROVSKITE_PG_PORT", "5432")),
        user=os.getenv("PEROVSKITE_PG_USER", "postgres"),
        password=os.environ["PEROVSKITE_PG_PASSWORD"],
        dbname=database,
    )


class QueryEmbedder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True).to("cpu")
        self.model.eval()

    def encode(self, text: str) -> str:
        with torch.no_grad():
            vector = self.model.encode_query([text], self.tokenizer).squeeze().to("cpu").tolist()
        if len(vector) != 2048 or not all(math.isfinite(float(value)) for value in vector):
            raise ValueError("Query embedding must contain 2048 finite values")
        return "[" + ",".join(f"{float(value):.7f}" for value in vector) + "]"


def search(conn, vector: str, top_k: int) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.id, d.content, m.pdf_name, m.title,
                   1 - (d.embedding <=> %s::vector) AS similarity
              FROM documents d
              JOIN metadata m ON m.id=d.metadata_id
             WHERE d.embedding IS NOT NULL
             ORDER BY d.embedding <=> %s::vector
             LIMIT %s
            """,
            (vector, vector, top_k),
        )
        return [
            {"doc_id": str(row[0]), "text": row[1], "pdf_name": row[2],
             "title": row[3], "similarity": float(row[4])}
            for row in cur.fetchall()
        ]


def load_items(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("results", payload.get("items", payload))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, choices=sorted(ALLOWED))
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    items = load_items(args.benchmark)
    embedder = QueryEmbedder()
    conn = connect(args.database)
    rows = []
    reciprocal_ranks = []
    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            if cur.fetchone()[0] != args.database:
                raise RuntimeError("Connected to unexpected database")
        for item in items:
            contexts = search(conn, embedder.encode(item["query"]), args.top_k)
            contexts = [row for row in contexts if row["similarity"] >= args.threshold]
            expected = item.get("source_pdf")
            rank = None
            if expected:
                rank = next((i for i, row in enumerate(contexts, 1) if row["pdf_name"] == expected), None)
                reciprocal_ranks.append(0.0 if rank is None else 1.0 / rank)
                for k in hits:
                    hits[k] += int(rank is not None and rank <= k)
            rows.append({
                "query_id": item.get("query_id", str(len(rows))),
                "query": item["query"],
                "gt_answer": item.get("gt_answer", ""),
                "source_pdf": expected,
                "source_rank": rank,
                "response": item.get("response", ""),
                "retrieved_context": contexts,
            })
    finally:
        conn.close()

    labelled = len(reciprocal_ranks)
    metrics = {
        "database": args.database,
        "question_count": len(rows),
        "labelled_question_count": labelled,
        "top_k": args.top_k,
        "similarity_threshold": args.threshold,
        "mrr": sum(reciprocal_ranks) / labelled if labelled else None,
        **{f"document_hit_rate_at_{k}": hits[k] / labelled if labelled else None for k in hits},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"metrics": metrics, "results": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
