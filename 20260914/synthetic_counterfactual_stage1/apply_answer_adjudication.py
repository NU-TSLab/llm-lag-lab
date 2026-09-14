#!/usr/bin/env python3
"""5件の人手判定を合成回答とJudge結果へ非破壊で反映する。"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
SOURCE_DATA = BASE / "gemini_synthetic_learners_cleaned.json"
SOURCE_JUDGE = BASE.parent.parent / "依頼.txt"
OUTPUT_DATA = BASE / "gemini_synthetic_learners_adjudicated.json"
OUTPUT_JUDGE = BASE / "gemini_judge_adjudicated.json"

STATE_TO_K = {
    "correct": "high",
    "mostly_correct": "mid",
    "partial": "mid",
    "misconception": "low",
    "incorrect": "low",
    "no_answer": "low",
}

ADJUDICATIONS = {
    ("SL001", "q4"): {
        "final_K": "low",
        "reason": "水分で劣化する結果だけで、親水性や結晶崩壊の理由を説明していないため。",
    },
    ("SL003", "q1"): {
        "final_K": "mid",
        "reason": "シリコン型より薄いという正しいメリットを一つ答えており、部分理解と認められるため。",
    },
    ("SL003", "q5"): {
        "final_K": "mid",
        "reason": "I-V特性の測定値が安定しない現象まで理解しているが、掃引方向依存が不足するため。",
    },
    ("SL005", "q2"): {
        "final_K": "low",
        "reason": "光吸収には触れるが、高誘電率と電子・正孔の分離という質問の中心に答えていないため。",
    },
    ("SL007", "q1"): {
        "final_K": "mid",
        "reason": "柔軟性と設置場所の拡大という正しいメリットを一系統答えており、部分理解と認められるため。",
    },
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    data = load(SOURCE_DATA)
    judge = load(SOURCE_JUDGE)

    answer_lookup = {}
    for learner in data["synthetic_learners"]:
        for answer in learner["answers"]:
            key = (learner["synthetic_learner_id"], answer["question_id"])
            planned_k = STATE_TO_K[answer["planned_state"]]
            answer["planned_answer_K"] = planned_k
            answer["final_answer_K"] = planned_k
            answer["final_answer_K_source"] = "planned_state_mapping"
            if key in ADJUDICATIONS:
                decision = ADJUDICATIONS[key]
                answer["final_answer_K"] = decision["final_K"]
                answer["final_answer_K_source"] = "human_adjudication"
                answer["human_adjudication_reason"] = decision["reason"]
            answer_lookup[key] = answer

    final_counts = Counter(
        answer["final_answer_K"] for answer in answer_lookup.values()
    )
    data["generation_summary"]["final_answer_K_counts"] = {
        key: final_counts.get(key, 0) for key in ("low", "mid", "high")
    }
    data["generation_summary"]["human_adjudication"] = {
        "number_of_answers": len(ADJUDICATIONS),
        "status": "five_borderline_answers_completed",
        "note": "研究用採用確定には、別途、全90件の最低20%を層化して人手監査する。",
    }

    for evaluation in judge["evaluations"]:
        key = (evaluation["synthetic_learner_id"], evaluation["question_id"])
        answer = answer_lookup[key]
        evaluation["planned_state"] = answer["planned_state"]
        evaluation["planned_answer_K"] = answer["planned_answer_K"]
        evaluation["final_answer_K"] = evaluation["predicted_K"]
        evaluation["final_answer_K_source"] = "independent_judge"
        if key in ADJUDICATIONS:
            decision = ADJUDICATIONS[key]
            evaluation["final_answer_K"] = decision["final_K"]
            evaluation["final_answer_K_source"] = "human_adjudication"
            evaluation["human_adjudication_reason"] = decision["reason"]
        evaluation["content_validation"] = (
            "match" if evaluation["final_answer_K"] == answer["final_answer_K"] else "mismatch"
        )

    validation_counts = Counter(e["content_validation"] for e in judge["evaluations"])
    judge["summary"] = {
        "total_answers": len(judge["evaluations"]),
        "content_validation_counts": dict(validation_counts),
        "human_adjudicated_answers": len(ADJUDICATIONS),
        "answer_unit_rule": "compare final_answer_K with the curated answer-level label, not participant target_K",
        "participant_level_target_matches": sum(
            e["target_K"] == e["predicted_K_from_six_answers"]
            for e in judge["learner_level_evaluations"]
        ),
        "participant_level_total": len(judge["learner_level_evaluations"]),
        "remaining_requirement": "stratified human audit of at least 20% of all 90 answers",
    }

    dump(OUTPUT_DATA, data)
    dump(OUTPUT_JUDGE, judge)
    print(OUTPUT_DATA)
    print(OUTPUT_JUDGE)


if __name__ == "__main__":
    main()
