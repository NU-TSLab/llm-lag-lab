#!/usr/bin/env python3
"""既存の120回答特徴を使い4方式を同一条件で簡易比較する。"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from tree_core import LABELS, estimate_comprehension

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_csv(path: Path):
    for encoding in ("utf-8-sig", "cp932"):
        try:
            with path.open(encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


def metrics(truth: list[str], prediction: list[str]) -> dict:
    matrix = [[sum(t == a and p == b for t, p in zip(truth, prediction))
               for b in LABELS] for a in LABELS]
    per_class = {}
    for index, label in enumerate(LABELS):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(3)) - tp
        fn = sum(matrix[index]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1,
                            "support": sum(matrix[index])}
    return {"accuracy": sum(t == p for t, p in zip(truth, prediction)) / len(truth),
            "per_class": per_class, "confusion_matrix": matrix,
            "labels": list(LABELS), "count": len(truth)}


def main() -> None:
    text_rows = read_csv(ROOT / "20260803/audio_level_scores.csv")
    hierarchy_rows = read_csv(
        ROOT / "20260803/hierarchy_retrieval_validation/hierarchy_answer_features.csv"
    )
    hierarchy = {row["audio_file"]: row for row in hierarchy_rows}
    grouped = defaultdict(list)
    for row in text_rows:
        h = hierarchy[row["audio_file"]]
        grouped[row["participant_id"]].append({
            "sentence": float(row["sentence_difficulty_score"]),
            "vocabulary": float(row["technical_vocabulary_score"]),
            "audio": float(row["audio_feature_score"]),
            "depth": float(h["hierarchy_depth_score"]),
            "true": row["true_label"],
        })
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))["comprehension"]
    methods = ("existing", "hierarchy_only", "integrated", "future_audio")
    predictions = {method: [] for method in methods}
    truths = []
    detail = []
    for participant, rows in sorted(grouped.items()):
        mean = lambda key: sum(row[key] for row in rows) / len(rows)
        true = rows[0]["true"]
        truths.append(true)
        record = {"participant_id": participant, "true_label": true}
        for method in methods:
            result = estimate_comprehension(mean("sentence"), mean("vocabulary"),
                {"mean_level": mean("depth") - 1.0}, config, method, mean("audio"))
            predictions[method].append(result["comprehension"])
            record[f"{method}_prediction"] = result["comprehension"]
            record[f"{method}_score"] = result["score"]
        detail.append(record)
    report = {method: metrics(truths, values) for method, values in predictions.items()}
    (HERE / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (HERE / "evaluation_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader(); writer.writerows(detail)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
