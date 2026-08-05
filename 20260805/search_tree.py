#!/usr/bin/env python3
"""PLaMo query embeddingで全階層を検索し、階層特徴量を返す。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tree_core import retrieval_features

ROOT = Path(__file__).resolve().parent


def load_config() -> dict:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def connect(config: dict):
    import psycopg2
    db = config["database"]
    return psycopg2.connect(
        host=db["host"], port=db["port"], dbname=db["name"],
        user=os.getenv(db["user_env"], "postgres"),
        password=os.environ[db["password_env"]],
    )


def embed_query(text: str, config: dict):
    import torch
    from transformers import AutoModel, AutoTokenizer
    settings = config["embedding"]
    tokenizer = AutoTokenizer.from_pretrained(
        settings["model"], trust_remote_code=True, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        settings["model"], trust_remote_code=True, local_files_only=True
    ).to(settings["device"])
    model.eval()
    with torch.no_grad():
        return model.encode_query([text], tokenizer)[0].detach().cpu().tolist()


def search(vector: list[float], top_k: int, config: dict) -> list[dict]:
    literal = "[" + ",".join(f"{float(v):.8f}" for v in vector) + "]"
    connection = connect(config)
    connection.set_session(readonly=True, autocommit=True)
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT n.node_id,n.metadata_id,n.parent_id,n.level,n.type,n.content,
                          n.source_location,1-(n.embedding <=> %s::vector) AS similarity
                   FROM hierarchy_nodes n
                   ORDER BY n.embedding <=> %s::vector LIMIT %s""",
                (literal, literal, top_k),
            )
            columns = [item.name for item in cursor.description]
            return [dict(zip(columns, row)) for row in cursor.fetchall()]
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    config = load_config()
    top_k = args.top_k or int(config["retrieval"]["top_k"])
    hits = search(embed_query(args.query, config), top_k, config)
    print(json.dumps({"query": args.query, "hits": hits,
                      "features": retrieval_features(hits)}, ensure_ascii=False, indent=2,
                     default=str))


if __name__ == "__main__":
    main()
