#!/usr/bin/env python3
"""Extract level-aware retrieval features from Perovskite_hier_DB (SELECT only)."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
import torch
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "20260803"
DEFAULT_OUT = OUT_ROOT / "hierarchy_retrieval_validation/hierarchy_answer_features.csv"
DEFAULT_CACHE = OUT_ROOT / "hierarchy_retrieval_validation/query_embeddings.npz"


def read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError(f"Cannot decode {path}")


def participant_id(filename: object) -> str:
    return re.sub(r"_q\d+$", "", Path(str(filename)).stem, flags=re.I)


def ensure_output(path: Path) -> None:
    if path.resolve() != OUT_ROOT.resolve() and OUT_ROOT.resolve() not in path.resolve().parents:
        raise ValueError("Output must be under 20260803")


def embed_queries(texts: list[str], cache_path: Path, batch_size: int) -> np.ndarray:
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        if cached["texts"].tolist() == texts:
            return cached["vectors"]
    tokenizer = AutoTokenizer.from_pretrained(
        "pfnet/plamo-embedding-1b", trust_remote_code=True, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        "pfnet/plamo-embedding-1b", trust_remote_code=True, local_files_only=True
    ).to("cpu")
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            vector = model.encode_query(batch, tokenizer).detach().cpu().numpy().astype("float32")
            batches.append(vector)
            print(f"embedded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    vectors = np.vstack(batches)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, texts=np.asarray(texts, dtype=object), vectors=vectors)
    return vectors


def vector_literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in vector) + "]"


def retrieve(cursor, vector: np.ndarray, level: int | None, top_k: int) -> list[tuple]:
    literal = vector_literal(vector)
    if level is None:
        cursor.execute(
            "SELECT 1-(d.embedding <=> %s::vector) AS similarity,d.level,d.section,m.pdf_name "
            "FROM documents d JOIN metadata m ON m.id=d.metadata_id "
            "WHERE d.embedding IS NOT NULL ORDER BY d.embedding <=> %s::vector LIMIT %s",
            (literal, literal, top_k),
        )
    else:
        cursor.execute(
            "SELECT 1-(d.embedding <=> %s::vector) AS similarity,d.level,d.section,m.pdf_name "
            "FROM documents d JOIN metadata m ON m.id=d.metadata_id "
            "WHERE d.embedding IS NOT NULL AND d.level=%s "
            "ORDER BY d.embedding <=> %s::vector LIMIT %s",
            (literal, level, literal, top_k),
        )
    return cursor.fetchall()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=ROOT / "0618_features.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--embedding-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    ensure_output(args.output); ensure_output(args.embedding_cache)

    raw = read_csv(args.features)
    raw["audio_file"] = raw["ファイル名"].astype(str)
    raw["participant_id"] = raw["ファイル名"].map(participant_id)
    raw["text"] = raw["文字起こしテキスト"].fillna("").astype(str)
    if len(raw) != 120:
        raise RuntimeError(f"Expected 120 answers, got {len(raw)}")
    vectors = embed_queries(raw["text"].tolist(), args.embedding_cache, args.batch_size)

    dsn = os.getenv(
        "PEROVSKITE_HIER_DATABASE_URL",
        "postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_hier_DB",
    )
    connection = psycopg2.connect(dsn)
    connection.set_session(readonly=True, autocommit=True)
    rows = []
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database()")
            if cursor.fetchone()[0] != "Perovskite_hier_DB":
                raise RuntimeError("Unexpected database")
            for index, (answer, vector) in enumerate(zip(raw.itertuples(), vectors), 1):
                values = {}
                level_similarities = []
                for level in (1, 2, 3):
                    hits = retrieve(cursor, vector, level, args.top_k)
                    similarities = np.asarray([float(hit[0]) for hit in hits])
                    values[f"level{level}_top{args.top_k}_mean_similarity"] = float(similarities.mean())
                    values[f"level{level}_max_similarity"] = float(similarities.max())
                    level_similarities.append(float(similarities.mean()))
                all_hits = retrieve(cursor, vector, None, 10)
                positive = np.exp(12.0 * (np.asarray(level_similarities) - max(level_similarities)))
                depth = float(np.dot(positive, np.asarray([1.0, 2.0, 3.0])) / positive.sum())
                rows.append({
                    "audio_file": answer.audio_file,
                    "participant_id": answer.participant_id,
                    "question_no": int(re.search(r"_q(\d+)", answer.audio_file, re.I).group(1)),
                    **values,
                    "hierarchy_depth_score": depth,
                    "global_top10_mean_similarity": float(np.mean([float(hit[0]) for hit in all_hits])),
                    "global_top10_unique_papers": len({hit[3] for hit in all_hits}),
                    "global_top10_level1_count": sum(int(hit[1]) == 1 for hit in all_hits),
                    "global_top10_level2_count": sum(int(hit[1]) == 2 for hit in all_hits),
                    "global_top10_level3_count": sum(int(hit[1]) == 3 for hit in all_hits),
                })
                print(f"retrieved {index}/{len(raw)}", flush=True)
    finally:
        connection.close()
    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, encoding="utf-8-sig")
    metadata = {
        "database": "Perovskite_hier_DB", "connection_mode": "read_only",
        "answers": len(output), "top_k_per_level": args.top_k,
        "embedding_model": "pfnet/plamo-embedding-1b query encoding",
    }
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
