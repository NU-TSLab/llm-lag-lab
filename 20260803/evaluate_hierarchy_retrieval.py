#!/usr/bin/env python3
"""Strict nested-LOPO ablation for level-aware retrieval features."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "20260803/hierarchy_retrieval_validation"
RAW = ROOT / "0618_features.csv"
TEXT = ROOT / "20260803/audio_level_scores.csv"
HIER = OUT / "hierarchy_answer_features.csv"
LABEL_FILE = ROOT / "score.csv"
FIXED_RESULT = ROOT / "20260803/old_audio_hierarchy_validation/participant_results.csv"
LABELS = ["低", "中", "高"]
RAW_AUDIO = [
    "MFCC7_標準偏差", "0.5秒超ポーズ数", "MFCC11_最小", "MFCC6_標準偏差",
    "沈黙時間割合", "最初の発話開始位置割合", "発話時間割合",
]
AUDIO = [f"audio__{name}" for name in RAW_AUDIO]
TEXT_FEATURES = ["sentence_difficulty_score", "technical_vocabulary_score"]
HIER_FEATURES = [
    "level1_top5_mean_similarity", "level2_top5_mean_similarity",
    "level3_top5_mean_similarity", "hierarchy_depth_score",
]


def read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError(path)


def pid(filename: object) -> str:
    return re.sub(r"_q\d+$", "", Path(str(filename)).stem, flags=re.I)


def prepare() -> pd.DataFrame:
    raw = read_csv(RAW)
    raw["participant_id"] = raw["ファイル名"].map(pid)
    audio = raw[RAW_AUDIO].apply(pd.to_numeric, errors="coerce")
    audio.columns = AUDIO
    audio.insert(0, "participant_id", raw["participant_id"])
    audio = audio.groupby("participant_id", as_index=False).mean()

    text = read_csv(TEXT)
    text = text.groupby("participant_id", as_index=False)[TEXT_FEATURES].mean()
    hierarchy = read_csv(HIER)
    hierarchy = hierarchy.groupby("participant_id", as_index=False)[HIER_FEATURES].mean()
    labels = read_csv(LABEL_FILE).iloc[:, :3].copy()
    labels.columns = ["participant_id", "test_score", "true_label"]
    labels["participant_id"] = labels["participant_id"].astype(str).str.strip()
    labels["true_label"] = labels["true_label"].astype(str).str.strip()
    data = labels.merge(text, on="participant_id", validate="one_to_one")
    data = data.merge(audio, on="participant_id", validate="one_to_one")
    data = data.merge(hierarchy, on="participant_id", validate="one_to_one")
    if len(data) != 20:
        raise RuntimeError(f"Expected 20 participants, got {len(data)}")
    return data.sort_values("participant_id").reset_index(drop=True)


def classifier(c_value: float):
    return make_pipeline(
        SimpleImputer(strategy="median"), RobustScaler(),
        LogisticRegression(C=c_value, class_weight="balanced", solver="lbfgs",
                           max_iter=5000, random_state=42),
    )


def choose_c(train: pd.DataFrame, features: list[str]) -> tuple[float, float]:
    y = train["true_label"].to_numpy()
    groups = train["participant_id"].to_numpy()
    best = None
    for c_value in (0.001, 0.01, 0.1, 1.0, 10.0):
        prediction = np.empty(len(train), dtype=object)
        for inner_train, inner_test in LeaveOneGroupOut().split(train, y, groups):
            fitted = classifier(c_value)
            fitted.fit(train.iloc[inner_train][features], y[inner_train])
            prediction[inner_test] = fitted.predict(train.iloc[inner_test][features])
        accuracy = accuracy_score(y, prediction)
        # Prefer stronger regularization, then C=0.1, on ties.
        candidate = (accuracy, -abs(math.log10(c_value) + 1.0), -c_value, c_value)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    return best[3], best[0]


def nested_lopo(data: pd.DataFrame, features: list[str], method: str) -> pd.DataFrame:
    rows = []
    for outer_index in range(len(data)):
        test = data.iloc[[outer_index]]
        train = data.drop(index=outer_index).reset_index(drop=True)
        c_value, inner_accuracy = choose_c(train, features)
        fitted = classifier(c_value)
        fitted.fit(train[features], train["true_label"])
        prediction = fitted.predict(test[features])[0]
        probabilities = fitted.predict_proba(test[features])[0]
        probability_by_label = dict(zip(fitted[-1].classes_, probabilities))
        rows.append({
            "method": method, "participant_id": test.iloc[0]["participant_id"],
            "true_label": test.iloc[0]["true_label"], "prediction": prediction,
            "correct": prediction == test.iloc[0]["true_label"],
            "selected_C": c_value, "inner_accuracy": inner_accuracy,
            **{f"probability_{label}": probability_by_label[label] for label in LABELS},
        })
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in results.groupby("method", sort=False):
        y, prediction = group["true_label"], group["prediction"]
        matrix = confusion_matrix(y, prediction, labels=LABELS)
        rows.append({
            "method": method, "correct": int((y == prediction).sum()),
            "incorrect": int((y != prediction).sum()), "total": len(group),
            "accuracy": accuracy_score(y, prediction),
            "balanced_accuracy": balanced_accuracy_score(y, prediction),
            "macro_f1": f1_score(y, prediction, labels=LABELS, average="macro", zero_division=0),
            "confusion_matrix_labels_low_mid_high": json.dumps(matrix.tolist(), ensure_ascii=False),
        })
    return pd.DataFrame(rows)


def mcnemar(left: pd.DataFrame, right: pd.DataFrame, left_name: str, right_name: str) -> dict:
    joined = left[["participant_id", "correct"]].merge(
        right[["participant_id", "correct"]], on="participant_id", suffixes=("_left", "_right")
    )
    left_only = int((joined.correct_left & ~joined.correct_right).sum())
    right_only = int((~joined.correct_left & joined.correct_right).sum())
    n = left_only + right_only
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(min(left_only, right_only) + 1)) / 2**n
        p_value = min(1.0, 2 * tail)
    return {
        "left_method": left_name, "right_method": right_name,
        "left_correct_right_incorrect": left_only,
        "left_incorrect_right_correct": right_only,
        "discordant_pairs": n, "mcnemar_exact_two_sided_p": p_value,
        "accuracy_difference_right_minus_left": float(right.correct.mean() - left.correct.mean()),
    }


def save_figure(results: pd.DataFrame) -> None:
    methods = list(results.method.unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(4.5 * len(methods), 4))
    for axis, method in zip(np.atleast_1d(axes), methods):
        group = results[results.method == method]
        matrix = confusion_matrix(group.true_label, group.prediction, labels=LABELS)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Low", "Mid", "High"], yticklabels=["Low", "Mid", "High"], ax=axis)
        axis.set_title(method); axis.set_xlabel("Predicted"); axis.set_ylabel("True")
    fig.tight_layout(); fig.savefig(OUT / "hierarchy_ablation_confusion_matrices.png", dpi=180); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = prepare()
    configurations = {
        "nonhier_early_fusion": TEXT_FEATURES + AUDIO,
        "hierarchy_only": HIER_FEATURES,
        "hier_early_fusion": TEXT_FEATURES + AUDIO + HIER_FEATURES,
    }
    frames = [nested_lopo(data, features, method) for method, features in configurations.items()]
    results = pd.concat(frames, ignore_index=True)

    fixed = read_csv(FIXED_RESULT)[
        ["participant_id", "true_label", "hier_fusion_prediction", "hier_fusion_correct"]
    ].rename(columns={"hier_fusion_prediction": "prediction", "hier_fusion_correct": "correct"})
    fixed.insert(0, "method", "fixed_late_fusion_20260728")
    fixed["correct"] = fixed["correct"].astype(bool)
    results_all = pd.concat([fixed, results], ignore_index=True, sort=False)
    report_summary = summary(results_all)

    nonhier = results[results.method == "nonhier_early_fusion"]
    hier = results[results.method == "hier_early_fusion"]
    comparisons = pd.DataFrame([
        mcnemar(nonhier, hier, "nonhier_early_fusion", "hier_early_fusion"),
        mcnemar(fixed, hier, "fixed_late_fusion_20260728", "hier_early_fusion"),
    ])
    participant_features = data.copy()
    participant_features.to_csv(OUT / "participant_features.csv", index=False, encoding="utf-8-sig")
    results_all.to_csv(OUT / "nested_lopo_participant_results.csv", index=False, encoding="utf-8-sig")
    report_summary.to_csv(OUT / "nested_lopo_summary.csv", index=False, encoding="utf-8-sig")
    comparisons.to_csv(OUT / "paired_comparisons.csv", index=False, encoding="utf-8-sig")
    save_figure(results_all)
    print(report_summary.to_string(index=False))
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
