#!/usr/bin/env python3
"""Evaluate fixed text, nested text, nested audio, and nested late fusion by LOPO."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

from step4_late_fusion import (
    AUDIO_FEATURES, OUT_ROOT, ROOT, audio_model, expected_audio_score,
    fit_predict_outer, inner_lopo_audio_scores, prepare_participant_data, score_to_label,
)


LABELS = ["低", "中", "高"]
THRESHOLD_GRID = tuple(itertools.product(
    (1.3, 1.4, 1.5, 1.6, 1.7),
    (1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5),
))
FIXED_TEXT_THRESHOLDS = (1.60, 1.70)


def choose_thresholds(scores: np.ndarray, true: np.ndarray,
                      preferred: tuple[float, float]) -> tuple[float, float, float]:
    best = None
    for low, high in THRESHOLD_GRID:
        prediction = np.asarray([score_to_label(x, low, high) for x in scores])
        accuracy = float(np.mean(prediction == true))
        candidate = (accuracy, -abs(low - preferred[0]) - abs(high - preferred[1]), low, high)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return best[2], best[3], best[0]


def select_audio_only(train: pd.DataFrame) -> dict:
    best = None
    true = train["true_label"].to_numpy()
    for c_value in (0.01, 0.1, 1.0):
        scores = inner_lopo_audio_scores(train.reset_index(drop=True), c_value)
        low, high, accuracy = choose_thresholds(scores, true, (1.5, 2.5))
        candidate = (accuracy, -abs(np.log10(c_value) + 1.0), c_value, low, high)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return {"inner_accuracy": best[0], "c_value": best[2],
            "low_threshold": best[3], "high_threshold": best[4]}


def evaluate(data: pd.DataFrame) -> pd.DataFrame:
    results = []
    for outer_index in range(len(data)):
        test = data.iloc[[outer_index]]
        train = data.drop(index=outer_index)
        participant = test.iloc[0]["participant_id"]
        true = test.iloc[0]["true_label"]
        p_text = float(test.iloc[0]["p_T"])

        fixed_prediction = score_to_label(p_text, *FIXED_TEXT_THRESHOLDS)
        text_low, text_high, text_inner = choose_thresholds(
            train["p_T"].to_numpy(), train["true_label"].to_numpy(), FIXED_TEXT_THRESHOLDS
        )
        nested_text_prediction = score_to_label(p_text, text_low, text_high)

        audio_selected = select_audio_only(train)
        model = audio_model(audio_selected["c_value"])
        model.fit(train[list(AUDIO_FEATURES)], train["true_label"])
        p_audio_only = float(expected_audio_score(model, test)[0])
        audio_prediction = score_to_label(
            p_audio_only, audio_selected["low_threshold"], audio_selected["high_threshold"]
        )

        fused = fit_predict_outer(train, test)
        results.append({
            "participant_id": participant, "test_score": test.iloc[0]["test_score"], "true_label": true,
            "p_T": p_text,
            "fixed_text_low_threshold": FIXED_TEXT_THRESHOLDS[0],
            "fixed_text_high_threshold": FIXED_TEXT_THRESHOLDS[1],
            "fixed_text_prediction": fixed_prediction,
            "fixed_text_correct": fixed_prediction == true,
            "nested_text_inner_accuracy": text_inner,
            "nested_text_low_threshold": text_low, "nested_text_high_threshold": text_high,
            "nested_text_prediction": nested_text_prediction,
            "nested_text_correct": nested_text_prediction == true,
            "audio_inner_accuracy": audio_selected["inner_accuracy"],
            "audio_c": audio_selected["c_value"], "p_A_audio_only": p_audio_only,
            "audio_low_threshold": audio_selected["low_threshold"],
            "audio_high_threshold": audio_selected["high_threshold"],
            "audio_prediction": audio_prediction, "audio_correct": audio_prediction == true,
            "fusion_inner_accuracy": fused["inner_accuracy"], "fusion_c": fused["c_value"],
            "text_weight": fused["text_weight"], "audio_weight": fused["audio_weight"],
            "fusion_low_threshold": fused["low_threshold"],
            "fusion_high_threshold": fused["high_threshold"],
            "p_A_fusion": fused["p_A"], "p_F": fused["p_F"],
            "fusion_prediction": fused["prediction"], "fusion_correct": fused["prediction"] == true,
        })
        print(f"[{outer_index + 1}/20] {participant}: true={true} fixed={fixed_prediction} "
              f"text={nested_text_prediction} audio={audio_prediction} fusion={fused['prediction']}")
    return pd.DataFrame(results)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    methods = [
        ("fixed_text", "既存固定テキスト", "fixed_text_prediction"),
        ("nested_text", "ネスト調整テキスト", "nested_text_prediction"),
        ("audio_only", "解釈可能音声のみ", "audio_prediction"),
        ("late_fusion", "後期融合", "fusion_prediction"),
    ]
    rows = []
    for method, name, prediction_column in methods:
        correct = int((results[prediction_column] == results["true_label"]).sum())
        matrix = confusion_matrix(results["true_label"], results[prediction_column], labels=LABELS)
        rows.append({"method": method, "method_name": name, "matches": correct,
                     "mismatches": len(results) - correct, "total": len(results),
                     "accuracy": correct / len(results),
                     "confusion_matrix_labels_low_mid_high": json.dumps(matrix.tolist(), ensure_ascii=False)})
    return pd.DataFrame(rows)


def save_confusion_figure(results: pd.DataFrame, output: Path) -> None:
    methods = [("fixed_text_prediction", "Fixed text"), ("nested_text_prediction", "Nested text"),
               ("audio_prediction", "Audio only"), ("fusion_prediction", "Late fusion")]
    figure, axes = plt.subplots(2, 2, figsize=(10, 8))
    for axis, (column, title) in zip(axes.flat, methods):
        matrix = confusion_matrix(results["true_label"], results[column], labels=LABELS)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=LABELS, yticklabels=LABELS, ax=axis)
        axis.set_title(title); axis.set_xlabel("Predicted"); axis.set_ylabel("True")
    figure.tight_layout(); figure.savefig(output, dpi=180); plt.close(figure)


def confusion_long_table(results: pd.DataFrame) -> pd.DataFrame:
    methods = [("fixed_text", "fixed_text_prediction"), ("nested_text", "nested_text_prediction"),
               ("audio_only", "audio_prediction"), ("late_fusion", "fusion_prediction")]
    rows = []
    for method, column in methods:
        matrix = confusion_matrix(results["true_label"], results[column], labels=LABELS)
        for true_index, true_label in enumerate(LABELS):
            for predicted_index, predicted_label in enumerate(LABELS):
                rows.append({"method": method, "true_label": true_label,
                             "predicted_label": predicted_label,
                             "count": int(matrix[true_index, predicted_index])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path,
                        default=OUT_ROOT / "audio_pipeline/step3_audio_feature_import.csv")
    parser.add_argument("--text-scores", type=Path, default=OUT_ROOT / "audio_level_scores.csv")
    parser.add_argument("--labels", type=Path, default=ROOT / "score.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=OUT_ROOT / "audio_pipeline/step5_results")
    args = parser.parse_args()
    if OUT_ROOT.resolve() not in args.output_dir.resolve().parents:
        raise ValueError("Output must be under 20260803")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = prepare_participant_data(args.features, args.text_scores, args.labels)
    results = evaluate(data)
    summary = summarize(results)
    results.to_csv(args.output_dir / "lopo_participant_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.output_dir / "lopo_summary.csv", index=False, encoding="utf-8-sig")
    confusion_long_table(results).to_csv(
        args.output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig"
    )
    save_confusion_figure(results, args.output_dir / "confusion_matrices.png")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
