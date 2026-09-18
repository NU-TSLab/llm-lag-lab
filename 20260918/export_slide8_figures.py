from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


OUT = Path("/home/ts-lab/LLM/LLM_Main/20260918/research_presentation/slide8_images")
OUT.mkdir(parents=True, exist_ok=True)

font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font = font_manager.FontProperties(fname=font_path)
plt.rcParams["font.family"] = font.get_name()
plt.rcParams["axes.unicode_minus"] = False

labels = ["低", "中", "高"]
matrices = [
    ("テキストのみ", "Accuracy 50.0%", np.array([[4, 1, 2], [2, 2, 2], [2, 1, 4]])),
    ("テキスト＋音声", "Accuracy 75.0%", np.array([[6, 1, 0], [1, 4, 1], [2, 0, 5]])),
    ("探索的最高条件", "Accuracy 80.0%", np.array([[6, 1, 0], [1, 4, 1], [1, 0, 6]])),
]

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65), constrained_layout=True)
for ax, (title, acc, matrix) in zip(axes, matrices):
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=6)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=12)
    ax.set_xticks(range(3), labels=labels, fontsize=12)
    ax.set_yticks(range(3), labels=labels, fontsize=12)
    ax.set_xlabel("推定", fontsize=12)
    ax.set_ylabel("正解", fontsize=12)
    for i in range(3):
        for j in range(3):
            value = matrix[i, j]
            ax.text(j, i, str(value), ha="center", va="center",
                    fontsize=18, fontweight="bold",
                    color="white" if value >= 4 else "#17324d")
    ax.text(0.5, -0.25, acc, transform=ax.transAxes, ha="center",
            fontsize=13, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.savefig(OUT / "8ページ目_混合行列3条件.png", dpi=300, bbox_inches="tight",
            facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 2.25))
ax.axis("off")
columns = ["評価指標", "テキストのみ", "テキスト＋音声"]
rows = [
    ["Accuracy", "50.0%", "75.0%"],
    ["Macro-F1", "0.489", "0.749"],
    ["中理解度 Recall", "33.3%", "66.7%"],
]
table = ax.table(cellText=rows, colLabels=columns, loc="center", cellLoc="center",
                 colWidths=[0.38, 0.29, 0.33])
table.auto_set_font_size(False)
table.set_fontsize(14)
table.scale(1, 1.75)
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#9aa7b2")
    cell.set_linewidth(1.0)
    if row == 0:
        cell.set_facecolor("#1f4e78")
        cell.get_text().set_color("white")
        cell.get_text().set_fontweight("bold")
    elif col == 0:
        cell.set_facecolor("#eaf1f7")
        cell.get_text().set_fontweight("bold")
    else:
        cell.set_facecolor("white")
        if col == 2:
            cell.get_text().set_color("#0b5d1e")
            cell.get_text().set_fontweight("bold")

fig.savefig(OUT / "8ページ目_評価指標表.png", dpi=300, bbox_inches="tight",
            facecolor="white", pad_inches=0.08)
plt.close(fig)

print(OUT / "8ページ目_混合行列3条件.png")
print(OUT / "8ページ目_評価指標表.png")
