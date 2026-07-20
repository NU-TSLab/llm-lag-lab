#!/usr/bin/env python3
"""Retrieve from an allow-listed DB and generate grounded answers via approved lab LLM."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests

from run_retrieval_evaluation import ALLOWED, QueryEmbedder, connect, load_items, search


EXPECTED_HOST = "spark.nu-tf-lab.jp"
MODEL = "openai/gpt-oss-120b"


def answer(base_url: str, api_key: str, query: str, contexts: list[dict]) -> str:
    evidence = "\n\n".join(
        f"[{i}] PDF={row['pdf_name']} similarity={row['similarity']:.4f}\n{row['text']}"
        for i, row in enumerate(contexts, 1)
    )
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": (
                    "あなたはペロブスカイト分野のRAG回答器です。提示された検索資料だけを根拠に、"
                    "日本語で簡潔かつ正確に答えてください。根拠が不足する場合は不足していると明記してください。"
                )},
                {"role": "user", "content": f"質問:\n{query}\n\n検索資料:\n{evidence}"},
            ],
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
            "stream": False,
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, choices=sorted(ALLOWED))
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--base-url", default=os.getenv("LOCAL_LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LOCAL_LLM_API_KEY", ""))
    parser.add_argument("--confirm-external", action="store_true", required=True)
    args = parser.parse_args()
    if EXPECTED_HOST not in args.base_url:
        raise SystemExit(f"Only the approved host {EXPECTED_HOST} is allowed")
    if not args.api_key:
        raise SystemExit("LOCAL_LLM_API_KEY is required")

    items = load_items(args.benchmark)
    embedder = QueryEmbedder()
    conn = connect(args.database)
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output.with_suffix(".checkpoint.json")
    completed = {}
    if checkpoint.exists():
        completed = {row["query_id"]: row for row in json.loads(checkpoint.read_text(encoding="utf-8"))["results"]}
    try:
        for index, item in enumerate(items):
            query_id = item.get("query_id", str(index))
            if query_id in completed:
                rows.append(completed[query_id])
                continue
            contexts = search(conn, embedder.encode(item["query"]), max(args.top_k, 10))
            contexts = [row for row in contexts if row["similarity"] >= args.threshold][:args.top_k]
            started = time.perf_counter()
            response = answer(args.base_url, args.api_key, item["query"], contexts)
            row = {
                "query_id": query_id,
                "query": item["query"],
                "gt_answer": item.get("gt_answer", ""),
                "source_pdf": item.get("source_pdf"),
                "response": response,
                "retrieved_context": [
                    {"doc_id": ctx["doc_id"], "text": ctx["text"], "pdf_name": ctx["pdf_name"],
                     "similarity": ctx["similarity"]} for ctx in contexts
                ],
                "generation_seconds": round(time.perf_counter() - started, 3),
            }
            rows.append(row)
            checkpoint.write_text(json.dumps({"results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        conn.close()
    args.output.write_text(json.dumps({"results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"database": args.database, "results": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
