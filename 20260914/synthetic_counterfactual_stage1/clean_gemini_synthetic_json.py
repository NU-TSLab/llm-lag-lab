#!/usr/bin/env python3
"""Gemini合成回答JSONを非破壊で清掃し、集計を再計算する。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re


LENGTH_NOTE = re.compile(
    r"\s*[（(]\s*\d+\s*文字\s*[/／]\s*(?:短文|中程度|長文)\s*[）)]\s*$"
)
SL004_Q1_MISCONCEPTION = (
    "太陽光を電気へ変換できること自体を、シリコン型にはない固有のメリットだと誤認している"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    learners = data.get("synthetic_learners", [])

    removed_notes = 0
    state_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    question_counts: Counter[str] = Counter()
    character_counts_by_class: dict[str, list[int]] = {
        "low": [], "mid": [], "high": []
    }
    misconception_fixed = False

    for learner in learners:
        learner_id = learner["synthetic_learner_id"]
        target_k = learner["target_K"]
        class_counts[target_k] += 1

        for answer in learner.get("answers", []):
            original = answer["generated_text"]
            cleaned = LENGTH_NOTE.sub("", original)
            if cleaned != original:
                removed_notes += 1
            answer["generated_text"] = cleaned
            answer["actual_character_count"] = len(cleaned)

            state_counts[answer["planned_state"]] += 1
            question_counts[answer["question_id"]] += 1
            character_counts_by_class.setdefault(target_k, []).append(len(cleaned))

            if learner_id == "SL004" and answer["question_id"] == "q1":
                concepts = answer.setdefault("included_misconceptions", [])
                if SL004_Q1_MISCONCEPTION not in concepts:
                    concepts.append(SL004_Q1_MISCONCEPTION)
                    misconception_fixed = True

    total_answers = sum(state_counts.values())
    length_summary = {}
    for target_k, counts in character_counts_by_class.items():
        if counts:
            length_summary[target_k] = {
                "count": len(counts),
                "mean": round(sum(counts) / len(counts), 2),
                "min": min(counts),
                "max": max(counts),
            }

    summary = data.setdefault("generation_summary", {})
    summary["number_of_learners"] = len(learners)
    summary["number_of_answers"] = total_answers
    summary["class_counts"] = {
        key: class_counts.get(key, 0) for key in ("low", "mid", "high")
    }
    summary["answer_state_counts"] = {
        key: state_counts.get(key, 0)
        for key in (
            "correct", "mostly_correct", "partial",
            "misconception", "incorrect", "no_answer"
        )
    }
    summary["question_counts"] = {
        f"q{i}": question_counts.get(f"q{i}", 0) for i in range(1, 7)
    }
    summary["actual_character_count_by_class"] = length_summary
    summary["cleaning_record"] = {
        "source_file": str(args.input.resolve()),
        "length_notes_removed": removed_notes,
        "actual_character_count_added": total_answers,
        "sl004_q1_misconception_fixed": misconception_fixed,
        "summary_recalculated_from_answers": True,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["cleaning_record"], ensure_ascii=False))


if __name__ == "__main__":
    main()
