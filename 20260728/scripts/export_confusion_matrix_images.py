#!/usr/bin/env python3
"""最新のLOPO結果から5手法の混同行列PNGをDB別に出力する。"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "20260728" / "results"
OUTPUT_DIR = RESULT_DIR / "confusion_matrix_images"
LABELS = ["低", "中", "高"]
METHODS = [
    ("sentence_only", "文章難易度のみ"),
    ("vocabulary_only", "専門語彙難易度のみ"),
    ("audio_only", "音声情報のみ"),
    ("language", "文章難易度＋専門語彙難易度"),
    ("language_audio", "文章難易度＋専門語彙難易度＋音声情報"),
]
DATABASES = ["Perovskite_db", "Perovskite_db_ja"]


def setup_japanese_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def draw_matrix(ax, matrix, title, accuracy, show_ylabel=True):
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=7)
    ax.set_title(f"{title}\n一致率 {accuracy:.0%}", fontsize=11, pad=10)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("推定ラベル")
    ax.set_ylabel("正解ラベル" if show_ylabel else "")
    threshold = matrix.max() / 2
    for row in range(3):
        row_total = matrix[row].sum()
        for column in range(3):
            count = matrix[row, column]
            percentage = count / row_total if row_total else 0
            ax.text(column, row, f"{count}\n({percentage:.0%})",
                    ha="center", va="center",
                    color="white" if count > threshold else "black", fontsize=10)
    return image


def main():
    setup_japanese_font()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    database_results = {}
    for database in DATABASES:
        frame = pd.read_csv(
            RESULT_DIR / f"comprehension_lopo_results_{database}.csv",
            encoding="utf-8-sig",
        )
        matrices = []
        for method_key, method_name in METHODS:
            matrix = confusion_matrix(frame["true_label"], frame[method_key], labels=LABELS)
            accuracy = float((frame["true_label"] == frame[method_key]).mean())
            matrices.append((method_key, method_name, matrix, accuracy))

            fig, ax = plt.subplots(figsize=(5.4, 4.8))
            image = draw_matrix(ax, matrix, method_name, accuracy)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="人数")
            fig.suptitle(database, fontsize=13, y=0.99)
            fig.tight_layout()
            fig.savefig(OUTPUT_DIR / f"{database}_{method_key}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

        database_results[database] = matrices
        fig, axes = plt.subplots(1, 5, figsize=(24, 4.7), constrained_layout=True)
        for index, (method_key, method_name, matrix, accuracy) in enumerate(matrices):
            image = draw_matrix(axes[index], matrix, method_name, accuracy, show_ylabel=index == 0)
        fig.colorbar(image, ax=axes, shrink=0.78, label="人数")
        fig.suptitle(f"{database}：5手法の混同行列（行＝正解、列＝推定）", fontsize=16)
        fig.savefig(OUTPUT_DIR / f"{database}_all_5_methods.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(24, 9), constrained_layout=True)
    for row, database in enumerate(DATABASES):
        for column, (_, method_name, matrix, accuracy) in enumerate(database_results[database]):
            image = draw_matrix(axes[row, column], matrix, method_name, accuracy, show_ylabel=column == 0)
            if column == 0:
                axes[row, column].text(-0.68, 0.5, database, transform=axes[row, column].transAxes,
                                       rotation=90, va="center", ha="center", fontsize=13)
    fig.colorbar(image, ax=axes, shrink=0.72, label="人数")
    fig.suptitle("DB別・5手法の混同行列比較（行＝正解、列＝推定）", fontsize=17)
    fig.savefig(OUTPUT_DIR / "database_comparison_all_5_methods.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"output: {OUTPUT_DIR}")
    for path in sorted(OUTPUT_DIR.glob("*.png")):
        print(path.name)

if __name__ == "__main__":
    main()
