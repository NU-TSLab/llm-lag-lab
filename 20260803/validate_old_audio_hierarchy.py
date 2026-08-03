#!/usr/bin/env python3
"""Re-evaluate the 20260728 audio model with flat and hierarchical DB scores.

All inputs outside 20260803 are read-only.  Every output is written below
20260803/old_audio_hierarchy_validation.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "20260803/old_audio_hierarchy_validation"
FEATURE_SOURCE = ROOT / "0618_features.csv"
LABEL_SOURCE = ROOT / "score.csv"
FLAT_SOURCE = ROOT / "20260728/results/comprehension_lopo_results_Perovskite_db.csv"
HIER_SOURCE = ROOT / "20260803/comprehension_results_Perovskite_hier_DB.csv"
OLD_PREDICTION_SOURCE = ROOT / "20260728/results/audio_nested_lopo_results.csv"

RAW_FEATURES = [
    "MFCC7_標準偏差", "0.5秒超ポーズ数", "MFCC11_最小", "MFCC6_標準偏差",
    "沈黙時間割合", "最初の発話開始位置割合", "発話時間割合",
]
FEATURES = [f"mean__{name}" for name in RAW_FEATURES]
LABELS = ["低", "中", "高"]
LABEL_SCORE = {"低": 1.0, "中": 2.0, "高": 3.0}


def read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError(f"Cannot decode {path}")


def participant_id(filename: object) -> str:
    return re.sub(r"_q\d+$", "", Path(str(filename)).stem, flags=re.I)


def model(c_value: float):
    return make_pipeline(
        SimpleImputer(strategy="median"), RobustScaler(),
        LogisticRegression(C=c_value, max_iter=5000, class_weight="balanced",
                           solver="lbfgs", random_state=42),
    )


def prepare_audio_data() -> pd.DataFrame:
    raw = read_csv(FEATURE_SOURCE)
    numeric = raw[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    numeric.insert(0, "participant_id", raw["ファイル名"].map(participant_id))
    data = numeric.groupby("participant_id", as_index=False)[RAW_FEATURES].mean()
    data = data.rename(columns=dict(zip(RAW_FEATURES, FEATURES)))
    labels = read_csv(LABEL_SOURCE).iloc[:, :3].copy()
    labels.columns = ["participant_id", "test_score", "true_label"]
    labels["participant_id"] = labels["participant_id"].astype(str).str.strip()
    labels["true_label"] = labels["true_label"].astype(str).str.strip()
    return data.merge(labels, on="participant_id", validate="one_to_one").sort_values(
        "participant_id"
    ).reset_index(drop=True)


def nested_old_audio_lopo(data: pd.DataFrame) -> pd.DataFrame:
    y = data["true_label"].to_numpy()
    groups = data["participant_id"].to_numpy()
    configurations = [
        (columns, c_value)
        for size in (1, 2)
        for columns in itertools.combinations(FEATURES, size)
        for c_value in (0.01, 0.1, 1.0)
    ]
    rows = []
    for outer_train, outer_test in LeaveOneGroupOut().split(data, y, groups):
        train = data.iloc[outer_train].reset_index(drop=True)
        train_y = y[outer_train]
        train_groups = groups[outer_train]
        best = None
        for columns, c_value in configurations:
            inner_prediction = np.empty(len(train), dtype=object)
            for inner_train, inner_test in LeaveOneGroupOut().split(
                train, train_y, train_groups
            ):
                fitted = model(c_value)
                fitted.fit(train.iloc[inner_train][list(columns)], train_y[inner_train])
                inner_prediction[inner_test] = fitted.predict(
                    train.iloc[inner_test][list(columns)]
                )
            correct = int(np.sum(inner_prediction == train_y))
            key = (correct, -len(columns), -abs(np.log10(c_value) + 1.0))
            if best is None or key > best[0]:
                best = (key, columns, c_value, correct)
        _, columns, c_value, inner_correct = best
        fitted = model(c_value)
        fitted.fit(data.iloc[outer_train][list(columns)], y[outer_train])
        prediction = fitted.predict(data.iloc[outer_test][list(columns)])[0]
        rows.append({
            "participant_id": groups[outer_test][0], "true_label": y[outer_test][0],
            "old_audio_prediction": prediction,
            "old_audio_correct": prediction == y[outer_test][0],
            "selected_features": "|".join(columns), "C": c_value,
            "inner_correct": inner_correct, "inner_total": len(outer_train),
        })
    return pd.DataFrame(rows).sort_values("participant_id").reset_index(drop=True)


def fused_label(score: float) -> str:
    if score <= 1.30:
        return "低"
    if score <= 2.20:
        return "中"
    return "高"


def database_scores(path: Path, prefix: str) -> pd.DataFrame:
    frame = read_csv(path)
    keep = frame[["participant_id", "sentence_score", "vocabulary_score", "language_score"]].copy()
    return keep.rename(columns={name: f"{prefix}_{name}" for name in keep if name != "participant_id"})


def evaluate(audio: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = audio.merge(database_scores(FLAT_SOURCE, "flat"), on="participant_id")
    result = result.merge(database_scores(HIER_SOURCE, "hier"), on="participant_id")
    result["old_audio_score"] = result["old_audio_prediction"].map(LABEL_SCORE)
    for prefix in ("flat", "hier"):
        result[f"{prefix}_fusion_score"] = (
            0.5 * result[f"{prefix}_language_score"] + 0.5 * result["old_audio_score"]
        )
        result[f"{prefix}_fusion_prediction"] = result[f"{prefix}_fusion_score"].map(fused_label)
        result[f"{prefix}_fusion_correct"] = (
            result[f"{prefix}_fusion_prediction"] == result["true_label"]
        )
    result["language_score_difference_hier_minus_flat"] = (
        result["hier_language_score"] - result["flat_language_score"]
    )
    result["prediction_changed_by_hierarchy"] = (
        result["hier_fusion_prediction"] != result["flat_fusion_prediction"]
    )

    rows = []
    methods = {
        "old_audio_only": "old_audio_prediction",
        "flat_db_plus_old_audio": "flat_fusion_prediction",
        "hier_db_plus_old_audio": "hier_fusion_prediction",
    }
    for method, prediction_column in methods.items():
        matrix = confusion_matrix(result["true_label"], result[prediction_column], labels=LABELS)
        correct = int(np.sum(result[prediction_column] == result["true_label"]))
        rows.append({
            "method": method, "correct": correct, "incorrect": len(result) - correct,
            "total": len(result), "accuracy": correct / len(result),
            "confusion_matrix_labels_low_mid_high": json.dumps(matrix.tolist(), ensure_ascii=False),
        })
    summary = pd.DataFrame(rows)
    return result, summary


def exact_paired_comparison(result: pd.DataFrame) -> pd.DataFrame:
    flat = result["flat_fusion_correct"].astype(bool)
    hier = result["hier_fusion_correct"].astype(bool)
    flat_only = int(np.sum(flat & ~hier))
    hier_only = int(np.sum(~flat & hier))
    discordant = flat_only + hier_only
    # Exact two-sided McNemar/binomial test without an extra scipy dependency.
    if discordant == 0:
        p_value = 1.0
    else:
        from math import comb
        tail = sum(comb(discordant, k) for k in range(min(flat_only, hier_only) + 1)) / 2**discordant
        p_value = min(1.0, 2.0 * tail)
    return pd.DataFrame([{
        "flat_correct_hier_incorrect": flat_only,
        "flat_incorrect_hier_correct": hier_only,
        "discordant_pairs": discordant,
        "mcnemar_exact_two_sided_p": p_value,
        "accuracy_difference_hier_minus_flat": float(hier.mean() - flat.mean()),
        "prediction_change_count": int(result["prediction_changed_by_hierarchy"].sum()),
        "max_abs_language_score_difference": float(
            result["language_score_difference_hier_minus_flat"].abs().max()
        ),
    }])


def save_figure(result: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, (column, title) in zip(axes, [
        ("flat_fusion_prediction", "Flat DB + 20260728 audio"),
        ("hier_fusion_prediction", "Hierarchical DB + 20260728 audio"),
    ]):
        matrix = confusion_matrix(result["true_label"], result[column], labels=LABELS)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=LABELS, yticklabels=LABELS, ax=axis)
        axis.set_title(title); axis.set_xlabel("Predicted"); axis.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(OUT / "flat_vs_hier_confusion_matrices.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audio = nested_old_audio_lopo(prepare_audio_data())
    saved = read_csv(OLD_PREDICTION_SOURCE)[["participant_id", "prediction"]].rename(
        columns={"prediction": "saved_20260728_prediction"}
    )
    audio = audio.merge(saved, on="participant_id", validate="one_to_one")
    audio["reproduces_saved_20260728"] = (
        audio["old_audio_prediction"] == audio["saved_20260728_prediction"]
    )
    result, summary = evaluate(audio)
    paired = exact_paired_comparison(result)
    result.to_csv(OUT / "participant_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(OUT / "paired_comparison.csv", index=False, encoding="utf-8-sig")
    save_figure(result)
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))
    print("reproduced old predictions:", int(audio["reproduces_saved_20260728"].sum()), "/", len(audio))


if __name__ == "__main__":
    main()
