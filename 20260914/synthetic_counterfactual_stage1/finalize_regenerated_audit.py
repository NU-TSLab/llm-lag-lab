#!/usr/bin/env python3
"""再生成4件の監査結果をCSVおよび最終候補JSONへ反映する。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re


BASE = Path(__file__).resolve().parent
MD_PATH = BASE / "human_audit_regenerated_4.md"
CSV_PATH = BASE / "human_audit_regenerated_4.csv"
SOURCE_JSON = BASE / "gemini_synthetic_learners_regenerated_v2.json"
OUTPUT_JSON = BASE / "gemini_synthetic_learners_audited_final.json"


def read_field(block: str, label: str) -> str:
    found = re.search(rf"^- {re.escape(label)}:\s*(.*?)\s*$", block, re.MULTILINE)
    if not found:
        raise ValueError(f"項目がありません: {label}")
    return found.group(1).strip().strip("`")


def main() -> None:
    text = MD_PATH.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^## \d+\. (SL\d+)・(q[1-6])（人物設定: (low|mid|high)）\n(.*?)(?=^## \d+\.|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    decisions = {}
    for learner_id, question_id, target_k, block in pattern.findall(text):
        reviewer_date = read_field(block, "確認者・日付")
        reviewer, review_date = reviewer_date.rsplit("・", 1)
        decisions[(learner_id, question_id)] = {
            "human_final_K": read_field(block, "人間の最終判定（low / mid / high）"),
            "naturalness_0_to_4": int(read_field(block, "自然さ（0～4）")),
            "adopt_yes_no": read_field(block, "採用（yes / no）"),
            "human_reason": read_field(block, "判断理由"),
            "reviewer": reviewer,
            "review_date": review_date,
        }
    if len(decisions) != 4:
        raise ValueError(f"4件ではありません: {len(decisions)}")

    with CSV_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0])
    for row in rows:
        row.update(decisions[(row["synthetic_learner_id"], row["question_id"])])
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    data = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    applied = 0
    for learner in data["synthetic_learners"]:
        for answer in learner["answers"]:
            key = (learner["synthetic_learner_id"], answer["question_id"])
            if key not in decisions:
                continue
            decision = decisions[key]
            answer["final_answer_K"] = decision["human_final_K"]
            answer["final_answer_K_source"] = "human_reaudit"
            answer["human_reaudit"] = decision
            answer["regeneration_history"]["status"] = "accepted_after_human_reaudit"
            applied += 1
    if applied != 4:
        raise ValueError(f"JSON反映が4件ではありません: {applied}")

    data["generation_summary"]["regeneration_v2"].update({
        "status": "accepted_after_human_reaudit",
        "accepted": 4,
        "rejected": 0,
    })
    data["generation_summary"]["human_audit"] = {
        "stratified_original_answers_reviewed": 18,
        "original_answers_accepted": 14,
        "original_answers_rejected_and_regenerated": 4,
        "regenerated_answers_reaudited": 4,
        "regenerated_answers_accepted": 4,
        "audit_fraction_of_original_pool": 0.20,
        "status": "pilot_stratified_audit_complete",
        "reviewer": next(iter(decisions.values()))["reviewer"],
        "review_date": next(iter(decisions.values()))["review_date"],
    }
    OUTPUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(CSV_PATH)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()
