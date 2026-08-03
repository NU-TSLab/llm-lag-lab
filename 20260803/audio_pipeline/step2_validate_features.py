#!/usr/bin/env python3
"""Validate step-2 feature ranges and report robust outliers."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_OUTPUT_ROOT = PROJECT_ROOT / "20260803"
NUMERIC_FEATURES = [
    "response_start_latency_seconds", "response_duration_seconds", "word_count",
    "filler_per_word", "filler_per_second", "silence_count_025s", "silence_count_1s",
    "pause_total_seconds_025s", "pause_mean_seconds_025s", "silence_rate",
    "speech_rate_words_per_second", "articulation_rate_words_per_second",
    "repetition_count", "repair_cue_count", "self_repair_count",
]


def participant_and_question(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    if "_q" not in stem:
        raise ValueError(f"Unexpected audio filename: {filename}")
    participant, question = stem.rsplit("_q", 1)
    return participant, f"q{question}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    resolved = args.output_csv.resolve()
    allowed = ALLOWED_OUTPUT_ROOT.resolve()
    if allowed not in resolved.parents:
        raise ValueError("Output must be under 20260803")
    with args.features_csv.open(encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    participants, questions, issues = Counter(), Counter(), []
    for record in records:
        participant, question = participant_and_question(record["audio_file"])
        participants[participant] += 1
        questions[question] += 1
        values = {key: float(record[key]) for key in NUMERIC_FEATURES}
        if not all(math.isfinite(value) for value in values.values()):
            issues.append((record["audio_file"], "non_finite", "", ""))
        if not 0 <= values["silence_rate"] <= 1:
            issues.append((record["audio_file"], "range", "silence_rate", values["silence_rate"]))
        if values["pause_total_seconds_025s"] > values["response_duration_seconds"] + 1e-6:
            issues.append((record["audio_file"], "range", "pause_total", values["pause_total_seconds_025s"]))
    for feature in NUMERIC_FEATURES:
        values = np.asarray([float(record[feature]) for record in records], dtype=float)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        if mad == 0:
            continue
        robust_z = 0.6745 * (values - median) / mad
        for record, value, score in zip(records, values, robust_z):
            if abs(score) > 5:
                issues.append((record["audio_file"], "robust_outlier", feature,
                               f"value={value:.6g}; robust_z={score:.3f}"))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["audio_file", "issue_type", "feature", "detail"])
        writer.writerows(issues)
    expected_balanced = len(records) == 120 and len(participants) == 20 and set(participants.values()) == {6}
    print(f"records={len(records)} participants={len(participants)} questions={dict(sorted(questions.items()))}")
    print(f"balanced_20x6={expected_balanced} issues={len(issues)}")


if __name__ == "__main__":
    main()
