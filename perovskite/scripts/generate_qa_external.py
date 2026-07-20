#!/usr/bin/env python3
"""Generate 64 grounded Japanese QA items via the explicitly approved lab LLM."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HOST = "spark.nu-tf-lab.jp"
MODEL = "openai/gpt-oss-120b"


def parse_json(text: str):
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = match.group(1) if match else text
    start, end = candidate.find("["), candidate.rfind("]")
    if start < 0 or end < start:
        raise ValueError("LLM output did not contain a JSON array")
    return json.loads(candidate[start:end + 1])


def call_llm(base_url: str, api_key: str, prompt: str) -> list[dict]:
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "与えられた資料だけを根拠に、厳密な評価用QAをJSONで作成してください。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 2400,
            "reasoning_effort": "low",
            "stream": False,
        },
        timeout=180,
    )
    response.raise_for_status()
    return parse_json(response.json()["choices"][0]["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-external", action="store_true", required=True)
    parser.add_argument("--base-url", default=os.getenv("LOCAL_LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LOCAL_LLM_API_KEY", ""))
    args = parser.parse_args()
    if not args.confirm_external:
        raise SystemExit("Explicit --confirm-external is required")
    if EXPECTED_HOST not in args.base_url:
        raise SystemExit(f"Only the approved host {EXPECTED_HOST} is allowed")
    if not args.api_key:
        raise SystemExit("LOCAL_LLM_API_KEY is required")

    with (ROOT / "work/ja/metadata.csv").open(encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle))
    output_dir = ROOT / "evaluation/common"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "qa_generation_checkpoint.json"
    completed = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}

    for doc in metadata:
        pdf_name = doc["pdf_name"]
        if pdf_name in completed:
            continue
        text = (ROOT / "work/ja/extracted_text" / f"{Path(pdf_name).stem}.txt").read_text(encoding="utf-8")
        excerpt = text[:9000]
        prompt = f"""文献名: {doc['title']}
PDF識別子: {pdf_name}

以下の文献抜粋から、日本語の評価質問を4件作ってください。
- 抜粋に明記された事実だけを問う
- 4件の論点を重複させない
- 質問だけで意味が通じるよう具体的にする
- answerは簡潔だが必要な数値・条件・因果を含める
- evidenceはanswerを直接裏付ける抜粋中の短い一節にする
- JSON配列のみを返し、各要素は query, answer, evidence の3キーにする

文献抜粋:
{excerpt}
"""
        items = call_llm(args.base_url, args.api_key, prompt)
        if len(items) != 4 or any(not all(k in item for k in ("query", "answer", "evidence")) for item in items):
            raise ValueError(f"Invalid four-item QA output for {pdf_name}")
        completed[pdf_name] = items
        checkpoint.write_text(json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(0.2)

    dev, final = [], []
    counter = 1
    for doc in metadata:
        pdf_name = doc["pdf_name"]
        for index, item in enumerate(completed[pdf_name]):
            row = {
                "query_id": f"perovskite-common-{counter:03d}",
                "query": item["query"],
                "gt_answer": item["answer"],
                "evidence": item["evidence"],
                "source_pdf": pdf_name,
                "response": "",
                "retrieved_context": [],
            }
            (dev if index == 0 else final).append(row)
            counter += 1
    if len(dev) != 16 or len(final) != 48:
        raise RuntimeError(f"Unexpected split sizes: dev={len(dev)}, final={len(final)}")
    for name, rows in (("development_16.json", dev), ("final_48.json", final),
                       ("all_64.json", dev + final)):
        (output_dir / name).write_text(
            json.dumps({"results": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps({"development": len(dev), "final": len(final), "total": len(dev) + len(final)}))


if __name__ == "__main__":
    main()
