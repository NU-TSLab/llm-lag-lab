#!/usr/bin/env python3
"""Create presentation-ready confusion matrices from the strict evaluation."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "20260915" / "bounded_exhaustive_search" / "results.json"
OUT = ROOT / "20260916" / "presentation_confusion_matrices"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans CJK JP"],
    "font.size": 12,
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
})
LABELS = ["低", "中", "高"]
METHODS = {
    "テキストのみ": "text_only",
    "テキスト＋音声": "nested_best",
}


def draw(ax, matrix, heading=None, compact=False):
    cm = np.asarray(matrix, dtype=int)
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(6, int(cm.max())))
    if heading:
        ax.set_title(heading, fontsize=7 if compact else 15, weight="bold", pad=3 if compact else 12)
    ax.set_xlabel("推定ラベル", fontsize=6.5 if compact else 13, labelpad=2 if compact else 4)
    ax.set_ylabel("正解ラベル", fontsize=6.5 if compact else 13, labelpad=2 if compact else 4)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.tick_params(length=0, labelsize=7 if compact else 12, pad=1 if compact else 3.5)
    threshold = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=11 if compact else 21, weight="bold",
                    color="white" if cm[i, j] > threshold else "#172B3A")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def save(fig, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))["results"]
    for display, key in METHODS.items():
        fig, ax = plt.subplots(figsize=(5.2, 4.7))
        fig.subplots_adjust(left=.19, right=.96, bottom=.16, top=.96)
        draw(ax, data[key]["confusion_matrix"])
        save(fig, f"混合行列_{display}_タイトルなし")

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.55))
    fig.subplots_adjust(left=.09, right=.98, bottom=.17, top=.87, wspace=.34)
    for ax, (display, key) in zip(axes, METHODS.items()):
        draw(ax, data[key]["confusion_matrix"], display)
    save(fig, "混合行列_テキストと音声統合の比較")

    # Physical width is about 82 mm so it fits a single A4 two-column column
    # even when LaTeX includes the PDF at its natural size.
    fig, axes = plt.subplots(1, 2, figsize=(3.23, 1.62))
    fig.subplots_adjust(left=.10, right=.99, bottom=.19, top=.87, wspace=.42)
    for ax, (display, key) in zip(axes, METHODS.items()):
        draw(ax, data[key]["confusion_matrix"], display, compact=True)
    save(fig, "混合行列_比較_Overleaf1カラム用_幅82mm")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
