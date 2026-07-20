#!/usr/bin/env python3
"""Run RAGChecker using the explicitly approved lab OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from ragchecker import RAGChecker, RAGResults
from ragchecker.metrics import all_metrics


EXPECTED_HOST = "spark.nu-tf-lab.jp"
MODEL = "openai/gpt-oss-120b"


def normalize(path: Path) -> RAGResults:
    source = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in source["results"]:
        rows.append({
            "query_id": item["query_id"],
            "query": item["query"],
            "gt_answer": item["gt_answer"],
            "response": item["response"],
            "retrieved_context": [
                {"doc_id": context.get("doc_id"), "text": context["text"]}
                for context in item["retrieved_context"]
            ],
        })
    return RAGResults.from_json(json.dumps({"results": rows}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default=os.getenv("LOCAL_LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LOCAL_LLM_API_KEY", ""))
    parser.add_argument("--confirm-external", action="store_true", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if EXPECTED_HOST not in args.base_url:
        raise SystemExit(f"Only the approved host {EXPECTED_HOST} is allowed")
    if not args.api_key:
        raise SystemExit("LOCAL_LLM_API_KEY is required")

    def one(prompt) -> str:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        response = requests.post(
            args.base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"},
            json={"model": MODEL, "messages": messages, "temperature": 0,
                  "max_tokens": 1400, "reasoning_effort": "low", "stream": False},
            timeout=240,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def approved_api(prompts):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            return list(pool.map(one, prompts))

    results = normalize(args.input)
    evaluator = RAGChecker(
        extractor_name=MODEL,
        checker_name=MODEL,
        batch_size_extractor=8,
        batch_size_checker=8,
        joint_check=True,
        joint_check_num=5,
        custom_llm_api_func=approved_api,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    evaluator.evaluate(results, all_metrics, save_path=str(args.output))
    args.output.write_text(results.to_json(indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results.metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
