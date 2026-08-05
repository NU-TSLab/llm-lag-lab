#!/usr/bin/env python3
"""階層型DB条件の既存手法・提案手法の混同行列を画像化する。"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = ["低", "中", "高"]
MATRICES = [
    ("既存手法\n文章難易度＋専門語彙難易度", np.array([[7, 0, 0], [3, 3, 0], [3, 0, 4]]), 0.70),
    ("提案手法\n文章難易度＋専門語彙難易度＋音声情報", np.array([[7, 0, 0], [1, 3, 2], [1, 1, 5]]), 0.75),
]


def main() -> None:
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=True)
    image = None
    for axis, (title, matrix, accuracy) in zip(axes, MATRICES):
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=7)
        axis.set_title(f"{title}\nAccuracy = {accuracy:.1%}", fontsize=14, pad=14)
        axis.set_xlabel("予測ラベル", fontsize=12)
        axis.set_ylabel("正解ラベル", fontsize=12)
        axis.set_xticks(range(3), LABELS)
        axis.set_yticks(range(3), LABELS)
        for row in range(3):
            for column in range(3):
                value = int(matrix[row, column])
                color = "white" if value >= 4 else "#172033"
                axis.text(column, row, str(value), ha="center", va="center",
                          fontsize=20, fontweight="bold", color=color)
        axis.set_xticks(np.arange(-.5, 3, 1), minor=True)
        axis.set_yticks(np.arange(-.5, 3, 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=2)
        axis.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(image, ax=axes, shrink=.82, label="参加者数")
    fig.suptitle("階層型DB条件における理解度推定の混同行列\n（行＝正解、列＝予測、N=20）",
                 fontsize=17, fontweight="bold")
    fig.savefig(HERE / "既存手法_提案手法_混同行列.png", dpi=240, bbox_inches="tight")
    fig.savefig(HERE / "既存手法_提案手法_混同行列.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
