#!/usr/bin/env python3
"""Evaluate early fusion with leakage-safe nested leave-one-participant-out CV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from step4_late_fusion import AUDIO_FEATURES, LABEL_SCORE, OUT_ROOT, ROOT, prepare_participant_data


LABELS = ["低", "中", "高"]
EARLY_FEATURES = ("sentence_difficulty_score", "technical_vocabulary_score", *AUDIO_FEATURES)
C_VALUES = (0.001, 0.01, 0.1, 1.0)


def early_model(c_value: float):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(),
        LogisticRegression(C=c_value, class_weight="balanced", max_iter=3000,
                           random_state=42, solver="lbfgs"),
    )


def predict_with_score(model, frame: pd.DataFrame) -> tuple[str, float, dict[str, float]]:
    probabilities = model.predict_proba(frame[list(EARLY_FEATURES)])[0]
    classes = model[-1].classes_
    by_label = {str(label): float(probability) for label, probability in zip(classes, probabilities)}
    expected = float(sum(LABEL_SCORE[label] * probability for label, probability in by_label.items()))
    prediction = str(classes[int(np.argmax(probabilities))])
    return prediction, expected, by_label


def inner_lopo_predictions(train: pd.DataFrame, c_value: float) -> np.ndarray:
    prediction = np.empty(len(train), dtype=object)
    work = train.reset_index(drop=True)
    for index in range(len(work)):
        inner_train = work.drop(index=index)
        inner_test = work.loc[[index]]
        model = early_model(c_value)
        model.fit(inner_train[list(EARLY_FEATURES)], inner_train["true_label"])
        prediction[index] = model.predict(inner_test[list(EARLY_FEATURES)])[0]
    return prediction


def select_c(train: pd.DataFrame) -> dict:
    true = train["true_label"].to_numpy()
    best = None
    for c_value in C_VALUES:
        prediction = inner_lopo_predictions(train, c_value)
        accuracy = float(np.mean(prediction == true))
        # C=0.1 is preferred on ties; stronger regularization is preferred next.
        candidate = (accuracy, -abs(np.log10(c_value) + 1.0), -c_value, c_value)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    return {"inner_accuracy": best[0], "c_value": best[3]}


def fit_predict_outer(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    selected = select_c(train)
    model = early_model(selected["c_value"])
    model.fit(train[list(EARLY_FEATURES)], train["true_label"])
    prediction, score, probabilities = predict_with_score(model, test)
    return {**selected, "participant_id": test.iloc[0]["participant_id"],
            "early_fusion_score": score, "prediction": prediction,
            "probability_low": probabilities.get("低", 0.0),
            "probability_mid": probabilities.get("中", 0.0),
            "probability_high": probabilities.get("高", 0.0),
            "true_label": test.iloc[0]["true_label"], "correct": prediction == test.iloc[0]["true_label"]}


def evaluate(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for index in range(len(data)):
        test = data.iloc[[index]]
        train = data.drop(index=index)
        result = fit_predict_outer(train, test)
        result["test_score"] = test.iloc[0]["test_score"]
        rows.append(result)
        print(f"[{index + 1}/20] {result['participant_id']}: true={result['true_label']} "
              f"prediction={result['prediction']} C={result['c_value']}")
    return pd.DataFrame(rows)


def save_outputs(results: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "early_fusion_participant_results.csv", index=False, encoding="utf-8-sig")
    matrix = confusion_matrix(results["true_label"], results["prediction"], labels=LABELS)
    correct = int(results["correct"].sum())
    summary = pd.DataFrame([{"method": "early_fusion", "matches": correct,
                             "mismatches": len(results) - correct, "total": len(results),
                             "accuracy": correct / len(results),
                             "confusion_matrix_labels_low_mid_high": json.dumps(matrix.tolist(), ensure_ascii=False)}])
    summary.to_csv(output_dir / "early_fusion_summary.csv", index=False, encoding="utf-8-sig")
    long_rows = []
    for true_index, true_label in enumerate(LABELS):
        for predicted_index, predicted_label in enumerate(LABELS):
            long_rows.append({"true_label": true_label, "predicted_label": predicted_label,
                              "count": int(matrix[true_index, predicted_index])})
    pd.DataFrame(long_rows).to_csv(
        output_dir / "early_fusion_confusion_matrix.csv", index=False, encoding="utf-8-sig"
    )
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Greens", cbar=False,
                xticklabels=["Low", "Mid", "High"], yticklabels=["Low", "Mid", "High"], ax=axis)
    axis.set_title("Early fusion (nested LOPO)")
    axis.set_xlabel("Predicted"); axis.set_ylabel("True")
    figure.tight_layout(); figure.savefig(output_dir / "early_fusion_confusion_matrix.png", dpi=180)
    plt.close(figure)
    print(summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path,
                        default=OUT_ROOT / "audio_pipeline/step3_audio_feature_import.csv")
    parser.add_argument("--text-scores", type=Path, default=OUT_ROOT / "audio_level_scores.csv")
    parser.add_argument("--labels", type=Path, default=ROOT / "score.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=OUT_ROOT / "audio_pipeline/early_fusion_results")
    args = parser.parse_args()
    if OUT_ROOT.resolve() not in args.output_dir.resolve().parents:
        raise ValueError("Output must be under 20260803")
    data = prepare_participant_data(args.features, args.text_scores, args.labels)
    save_outputs(evaluate(data), args.output_dir)


if __name__ == "__main__":
    main()
