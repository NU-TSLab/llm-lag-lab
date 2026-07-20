#!/usr/bin/env python3
"""Create a source-passage-verified v2 of the 64-item common QA set."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HOST = "spark.nu-tf-lab.jp"
MODEL = "openai/gpt-oss-120b"


def parse_json(text: str):
    block = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = block.group(1) if block else text
    start, end = candidate.find("["), candidate.rfind("]")
    if start < 0 or end < start:
        raise ValueError("No JSON array in verifier output")
    return json.loads(candidate[start:end + 1])


def passages(text: str) -> dict[str, str]:
    clean = re.sub(r"\[\[PAGE \d+\]\]", "\n", text[:14000])
    blocks = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n", clean)]
    blocks = [part for part in blocks if len(part) >= 40]
    result = {}
    for i, block in enumerate(blocks):
        for start in range(0, len(block), 700):
            piece = block[start:start + 800]
            if len(piece) >= 40:
                result[f"P{len(result) + 1:03d}"] = piece
    return result


def call(base_url: str, api_key: str, prompt: str):
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
              "temperature": 0, "max_tokens": 2600, "reasoning_effort": "low", "stream": False},
        timeout=240,
    )
    response.raise_for_status()
    return parse_json(response.json()["choices"][0]["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-external", action="store_true", required=True)
    parser.add_argument("--base-url", default=os.getenv("LOCAL_LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LOCAL_LLM_API_KEY", ""))
    args = parser.parse_args()
    if EXPECTED_HOST not in args.base_url or not args.api_key:
        raise SystemExit("Approved endpoint and LOCAL_LLM_API_KEY are required")

    original = json.loads((ROOT / "evaluation/common/all_64.json").read_text(encoding="utf-8"))["results"]
    by_pdf = {}
    for item in original:
        by_pdf.setdefault(item["source_pdf"], []).append(item)
    output_dir = ROOT / "evaluation/common_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "verification_checkpoint.json"
    done = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else {}

    for pdf_name, old_items in by_pdf.items():
        if pdf_name in done:
            continue
        text = (ROOT / "work/ja/extracted_text" / f"{Path(pdf_name).stem}.txt").read_text(encoding="utf-8")
        source = passages(text)
        source_text = "\n".join(f"[{key}] {value}" for key, value in source.items())
        old_text = json.dumps(
            [{"query": row["query"], "answer": row["gt_answer"]} for row in old_items],
            ensure_ascii=False, indent=2,
        )
        prompt = f"""次の段落ID付き原文だけを根拠として、評価用QAを厳密に校正してください。

規則:
- 既存4問を検証し、誤り・曖昧さ・原文にない内容があれば修正または置換する。
- 4問は異なる論点にし、質問単独で意味が通る日本語にする。
- answerは原文から直接導ける簡潔な答えにする。
- evidence_idsにはanswer全体を直接裏付ける段落IDを1～2個だけ指定する。
- 原文外の知識を絶対に加えない。
- JSON配列のみ返し、各要素を query, answer, evidence_ids とする。

既存QA:
{old_text}

原文:
{source_text}
"""
        items = call(args.base_url, args.api_key, prompt)
        if len(items) != 4:
            raise ValueError(f"Expected four verified items for {pdf_name}")
        for item in items:
            ids = item.get("evidence_ids", [])
            if not ids or any(identifier not in source for identifier in ids):
                raise ValueError(f"Invalid evidence IDs for {pdf_name}: {ids}")
            item["evidence"] = "\n".join(source[identifier] for identifier in ids)
        done[pdf_name] = items
        checkpoint.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(0.2)

    dev, final = [], []
    counter = 1
    for pdf_name in by_pdf:
        for index, item in enumerate(done[pdf_name]):
            row = {"query_id": f"perovskite-v2-{counter:03d}", "query": item["query"],
                   "gt_answer": item["answer"], "evidence": item["evidence"],
                   "evidence_ids": item["evidence_ids"], "source_pdf": pdf_name,
                   "response": "", "retrieved_context": []}
            (dev if index == 0 else final).append(row)
            counter += 1
    for name, rows in (("development_16.json", dev), ("final_48.json", final),
                       ("all_64.json", dev + final)):
        (output_dir / name).write_text(
            json.dumps({"results": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps({"development": len(dev), "final": len(final), "total": len(dev) + len(final)}))


if __name__ == "__main__":
    main()
