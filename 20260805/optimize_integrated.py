#!/usr/bin/env python3
"""統合方式の重み・しきい値をネストLOPOで最適化する。

外側テスト参加者のラベルはパラメータ選択に一切使用しない。全20名で選ぶ
deployment候補は、ネストLOPOの性能報告とは明確に分離して保存する。
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path

from evaluate_methods import metrics, read_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABEL_ORDER = {"低": 0, "中": 1, "高": 2}


def load_data() -> list[dict]:
    rows = read_csv(ROOT / "20260803/hierarchy_retrieval_validation/participant_features.csv")
    return [{
        "participant_id": row["participant_id"],
        "true_label": row["true_label"],
        "sentence": float(row["sentence_difficulty_score"]),
        "vocabulary": float(row["technical_vocabulary_score"]),
        "hierarchy": float(row["hierarchy_depth_score"]),
    } for row in rows]


def candidates():
    # 合計1.0、各特徴を少なくとも0.1使用する。
    for sentence_i in range(1, 9):
        for vocabulary_i in range(1, 10 - sentence_i):
            hierarchy_i = 10 - sentence_i - vocabulary_i
            if hierarchy_i < 1:
                continue
            weights = (sentence_i / 10, vocabulary_i / 10, hierarchy_i / 10)
            for low_i in range(12, 19):
                for medium_i in range(low_i + 3, 27):
                    yield weights, low_i / 10, medium_i / 10


def predict(row: dict, parameters) -> tuple[str, float]:
    weights, low_max, medium_max = parameters
    score = (weights[0] * row["sentence"] + weights[1] * row["vocabulary"]
             + weights[2] * row["hierarchy"])
    label = "低" if score <= low_max else "中" if score <= medium_max else "高"
    return label, score


def macro_f1(truth: list[str], prediction: list[str]) -> float:
    report = metrics(truth, prediction)
    return sum(report["per_class"][label]["f1"] for label in LABEL_ORDER) / 3


def select_parameters(train: list[dict]):
    truth = [row["true_label"] for row in train]
    best_key = None
    best_parameters = None
    for parameters in candidates():
        prediction = [predict(row, parameters)[0] for row in train]
        report = metrics(truth, prediction)
        macro = sum(report["per_class"][label]["f1"] for label in LABEL_ORDER) / 3
        weights, low_max, medium_max = parameters
        # 同点時はaccuracy、均等重みへの近さ、広い中間帯の順で決定的に選ぶ。
        balance = -sum(abs(weight - 1 / 3) for weight in weights)
        key = (round(macro, 12), round(report["accuracy"], 12), balance,
               medium_max - low_max, tuple(-weight for weight in weights),
               -low_max, -medium_max)
        if best_key is None or key > best_key:
            best_key, best_parameters = key, parameters
    return best_parameters, best_key[0], best_key[1]


def serialise(parameters) -> dict:
    weights, low_max, medium_max = parameters
    return {
        "weights": {"sentence": weights[0], "technical_vocabulary": weights[1],
                    "hierarchy": weights[2]},
        "thresholds": {"low_max": low_max, "medium_max": medium_max},
    }


def main() -> None:
    data = load_data()
    if len(data) != 20 or set(row["true_label"] for row in data) != set(LABEL_ORDER):
        raise RuntimeError("Expected 20 participants and all three labels")
    nested_rows = []
    truth, prediction = [], []
    for outer_index, test in enumerate(data):
        train = data[:outer_index] + data[outer_index + 1:]
        parameters, train_macro_f1, train_accuracy = select_parameters(train)
        predicted, score = predict(test, parameters)
        truth.append(test["true_label"]); prediction.append(predicted)
        selected = serialise(parameters)
        nested_rows.append({
            "participant_id": test["participant_id"], "true_label": test["true_label"],
            "prediction": predicted, "score": score,
            "sentence_weight": selected["weights"]["sentence"],
            "vocabulary_weight": selected["weights"]["technical_vocabulary"],
            "hierarchy_weight": selected["weights"]["hierarchy"],
            "low_max": selected["thresholds"]["low_max"],
            "medium_max": selected["thresholds"]["medium_max"],
            "outer_train_macro_f1": train_macro_f1,
            "outer_train_accuracy": train_accuracy,
        })
    nested_report = metrics(truth, prediction)
    nested_report["macro_f1"] = macro_f1(truth, prediction)
    nested_report["protocol"] = "outer leave-one-participant-out; grid selection on outer train only"
    deployment_parameters, full_macro, full_accuracy = select_parameters(data)
    deployment = {
        "warning": "Selected on all 20 labels for future deployment; do not report its training score as test performance.",
        "comprehension": {"method": "integrated", **serialise(deployment_parameters)},
        "training_macro_f1": full_macro, "training_accuracy": full_accuracy,
    }
    with (HERE / "nested_lopo_optimized_predictions.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(nested_rows[0]))
        writer.writeheader(); writer.writerows(nested_rows)
    (HERE / "nested_lopo_optimization_report.json").write_text(
        json.dumps(nested_report, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / "optimized_config.json").write_text(
        json.dumps(deployment, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"nested_lopo": nested_report,
                      "deployment_candidate": deployment}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
