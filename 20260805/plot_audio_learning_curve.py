#!/usr/bin/env python3
"""20260728音声7特徴モデルの参加者数別学習曲線を作成する。"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "20260803/hierarchy_retrieval_validation/participant_features.csv"
LABELS = ["低", "中", "高"]
FEATURES = [
    "audio__MFCC7_標準偏差", "audio__0.5秒超ポーズ数", "audio__MFCC11_最小",
    "audio__MFCC6_標準偏差", "audio__沈黙時間割合",
    "audio__最初の発話開始位置割合", "audio__発話時間割合",
]
TRAIN_SIZES = [6, 9, 12, 16]


def load_data():
    with DATA.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    x = np.asarray([[float(row[name]) for name in FEATURES] for row in rows])
    y = np.asarray([row["true_label"] for row in rows])
    return x, y


def classifier():
    return make_pipeline(
        SimpleImputer(strategy="median"), RobustScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                           max_iter=5000, random_state=42),
    )


def stratified_subset(indices, y, size, rng):
    """各クラスを最低1件含む、ほぼ比例配分の訓練部分集合。"""
    by_label = {label: list(indices[y[indices] == label]) for label in LABELS}
    for values in by_label.values():
        rng.shuffle(values)
    counts = {label: 1 for label in LABELS}
    remaining = size - len(LABELS)
    while remaining:
        candidates = [label for label in LABELS if counts[label] < len(by_label[label])]
        label = min(candidates, key=lambda item: counts[item] / len(by_label[item]))
        counts[label] += 1; remaining -= 1
    selected = [index for label in LABELS for index in by_label[label][:counts[label]]]
    rng.shuffle(selected)
    return np.asarray(selected)


def main():
    x, y = load_data()
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
    records = []
    rng = np.random.default_rng(42)
    for split_no, (train_pool, test) in enumerate(splitter.split(x, y), 1):
        for size in TRAIN_SIZES:
            train = stratified_subset(train_pool, y, size, rng)
            fitted = classifier(); fitted.fit(x[train], y[train])
            for scope, indices in (("train", train), ("validation", test)):
                prediction = fitted.predict(x[indices])
                records.append({
                    "split": split_no, "train_size": size, "scope": scope,
                    "accuracy": accuracy_score(y[indices], prediction),
                    "macro_f1": f1_score(y[indices], prediction, labels=LABELS,
                                         average="macro", zero_division=0),
                })
    with (HERE / "音声7特徴_学習曲線.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)

    summary = defaultdict(dict)
    for size in TRAIN_SIZES:
        for scope in ("train", "validation"):
            group = [row for row in records if row["train_size"] == size and row["scope"] == scope]
            for metric in ("accuracy", "macro_f1"):
                values = np.asarray([row[metric] for row in group])
                summary[(scope, metric)][size] = (values.mean(), values.std(ddof=1))

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    specs = (("accuracy", "Accuracy"), ("macro_f1", "Macro F1"))
    colors = {"train": "#2563eb", "validation": "#dc2626"}
    labels = {"train": "訓練", "validation": "検証（未知参加者）"}
    for axis, (metric, title) in zip(axes, specs):
        for scope in ("train", "validation"):
            means = np.asarray([summary[(scope, metric)][size][0] for size in TRAIN_SIZES])
            stds = np.asarray([summary[(scope, metric)][size][1] for size in TRAIN_SIZES])
            axis.plot(TRAIN_SIZES, means, marker="o", linewidth=2.5,
                      color=colors[scope], label=labels[scope])
            axis.fill_between(TRAIN_SIZES, np.maximum(0, means-stds),
                              np.minimum(1, means+stds), color=colors[scope], alpha=.15)
        axis.axhline(1/3, color="#64748b", linestyle="--", linewidth=1.3,
                     label="3クラス偶然水準" if metric == "accuracy" else None)
        axis.set_title(title, fontsize=15, fontweight="bold")
        axis.set_xlabel("学習参加者数")
        axis.set_ylabel("スコア")
        axis.set_xticks(TRAIN_SIZES)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=.25)
        axis.legend(loc="best")
    fig.suptitle("20260728音声7特徴モデルの学習曲線\n反復層化5分割（20反復、網掛け＝±1標準偏差）",
                 fontsize=16, fontweight="bold")
    fig.savefig(HERE / "音声7特徴_学習曲線.png", dpi=240, bbox_inches="tight")
    fig.savefig(HERE / "音声7特徴_学習曲線.svg", bbox_inches="tight")
    plt.close(fig)

    with (HERE / "音声7特徴_学習曲線サマリ.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["train_size", "train_accuracy_mean", "train_accuracy_std",
                  "validation_accuracy_mean", "validation_accuracy_std",
                  "train_macro_f1_mean", "train_macro_f1_std",
                  "validation_macro_f1_mean", "validation_macro_f1_std"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for size in TRAIN_SIZES:
            writer.writerow({
                "train_size": size,
                **{f"{scope}_{metric}_{stat}": summary[(scope, metric)][size][index]
                   for scope in ("train", "validation") for metric in ("accuracy", "macro_f1")
                   for index, stat in enumerate(("mean", "std"))},
            })


if __name__ == "__main__":
    main()
