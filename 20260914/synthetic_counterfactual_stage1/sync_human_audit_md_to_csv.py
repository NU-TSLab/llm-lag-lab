#!/usr/bin/env python3
"""記入済みMarkdownの監査結果をCSVへ同期する。"""

from __future__ import annotations

import csv
import re
from pathlib import Path


BASE = Path(__file__).resolve().parent
MD_PATH = BASE / "human_audit_18.md"
CSV_PATH = BASE / "human_audit_18.csv"


def field(block: str, label: str) -> str:
    match = re.search(rf"^- {re.escape(label)}:\s*(.*?)\s*$", block, re.MULTILINE)
    if not match:
        raise ValueError(f"項目がありません: {label}")
    return match.group(1).strip().strip("`")


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^## (\d+)\. (SL\d+)・(q[1-6])（人物設定: (low|mid|high)）\n(.*?)(?=^## (?:\d+\.|追加確認例)|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    decisions = {}
    for number, learner_id, question_id, target_k, block in pattern.findall(text):
        reviewer_date = field(block, "確認者・日付")
        if "・" not in reviewer_date:
            raise ValueError(f"確認者・日付の形式が不正: {reviewer_date}")
        reviewer, review_date = reviewer_date.rsplit("・", 1)
        decisions[(learner_id, question_id)] = {
            "human_final_K": field(block, "人間の最終判定（low / mid / high）"),
            "naturalness_0_to_4": field(block, "自然さ（0～4）"),
            "adopt_yes_no": field(block, "採用（yes / no）"),
            "human_reason": field(block, "判断理由"),
            "reviewer": reviewer,
            "review_date": review_date,
        }

    if len(decisions) != 18:
        raise ValueError(f"18件ではありません: {len(decisions)}")

    with CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0])

    for row in rows:
        key = (row["synthetic_learner_id"], row["question_id"])
        row.update(decisions[key])

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"同期完了: {len(rows)}件")


if __name__ == "__main__":
    main()
