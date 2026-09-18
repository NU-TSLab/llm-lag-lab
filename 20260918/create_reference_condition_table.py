from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager, patches


OUT = Path("/home/ts-lab/LLM/LLM_Main/20260918/research_presentation/reference_images")
OUT.mkdir(parents=True, exist_ok=True)

font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font = font_manager.FontProperties(fname=font_path)
plt.rcParams["font.family"] = font.get_name()

NAVY = "#17365D"
BLUE = "#2D5F8B"
PALE = "#EAF1F7"
GRID = "#9AA7B2"
GREEN = "#E8F3E8"
TEXT = "#17212B"

fig = plt.figure(figsize=(16, 9), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

ax.text(0.65, 8.48, "探索した分類条件（全144条件）", fontsize=29,
        fontweight="bold", color=NAVY, va="center")
ax.text(15.35, 8.48, "12仕様 × 3方式 × 4方式", fontsize=17,
        fontweight="bold", color=BLUE, ha="right", va="center")
ax.plot([0.65, 15.35], [8.08, 8.08], color=NAVY, lw=2.2)


def panel(x, y, w, h, title, subtitle):
    ax.add_patch(patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.08",
        facecolor="white", edgecolor=GRID, linewidth=1.5))
    ax.add_patch(patches.FancyBboxPatch(
        (x, y + h - 0.77), w, 0.77,
        boxstyle="round,pad=0.015,rounding_size=0.08",
        facecolor=NAVY, edgecolor=NAVY, linewidth=1.5))
    ax.add_patch(patches.Rectangle((x, y + h - 0.77), w, 0.35,
                                   facecolor=NAVY, edgecolor=NAVY))
    ax.text(x + 0.25, y + h - 0.38, title, fontsize=20, fontweight="bold",
            color="white", va="center")
    ax.text(x + 0.25, y + h - 1.06, subtitle, fontsize=12.5,
            color=BLUE, va="center")


panel(0.62, 0.72, 7.05, 7.02, "① 分類器：12仕様", "各回答について「低・中・高」の予測確率を算出")
panel(7.95, 4.39, 7.43, 3.35, "② 質問別補正：3方式", "設問ごとの説明量・発話時間の違いを調整")
panel(7.95, 0.72, 7.43, 3.35, "③ 6回答の集約：4方式", "回答ごとの予測確率から被験者の理解度を決定")

# Classifier table
rows = [
    ("多クラスロジスティック回帰", "C＝0.03／0.1／0.3／1.0", "4"),
    ("線形SVM", "C＝0.1／1.0", "2"),
    ("RBF-SVM", "C＝0.1／1.0", "2"),
    ("Shrinkage LDA", "共分散を縮小推定", "1"),
    ("Gaussian Naive Bayes", "ガウス分布を仮定", "1"),
    ("順序ロジスティック回帰", "C＝0.1／1.0", "2"),
]
x, y, w = 0.87, 1.12, 6.55
col = [3.05, 2.75, 0.75]
header_y = 5.74
for j, (label, cw) in enumerate(zip(["分類器", "設定", "数"], col)):
    xx = x + sum(col[:j])
    ax.add_patch(patches.Rectangle((xx, header_y), cw, 0.58, facecolor=BLUE,
                                   edgecolor=GRID, linewidth=1))
    ax.text(xx + cw/2, header_y + 0.29, label, ha="center", va="center",
            fontsize=14, color="white", fontweight="bold")
rh = 0.70
for i, row in enumerate(rows):
    yy = header_y - (i + 1) * rh
    for j, (value, cw) in enumerate(zip(row, col)):
        xx = x + sum(col[:j])
        fc = PALE if i % 2 == 0 else "white"
        ax.add_patch(patches.Rectangle((xx, yy), cw, rh, facecolor=fc,
                                       edgecolor=GRID, linewidth=1))
        ax.text(xx + (0.14 if j < 2 else cw/2), yy + rh/2, value,
                ha="left" if j < 2 else "center", va="center",
                fontsize=13.2, color=TEXT, fontweight="bold" if j == 0 else "normal")
ax.text(1.02, 1.43, "※ C：正則化の強さを調整する値", fontsize=11.5, color="#53616E")


def small_table(x, top, widths, headers, data, highlight=None, hh=0.44, rh=0.48,
                fontsize=11.8):
    for j, (label, cw) in enumerate(zip(headers, widths)):
        xx = x + sum(widths[:j])
        ax.add_patch(patches.Rectangle((xx, top-hh), cw, hh, facecolor=BLUE,
                                       edgecolor=GRID, linewidth=1))
        ax.text(xx+cw/2, top-hh/2, label, ha="center", va="center",
                fontsize=12.6, color="white", fontweight="bold")
    for i, row in enumerate(data):
        yy = top-hh-(i+1)*rh
        for j, (value, cw) in enumerate(zip(row, widths)):
            xx = x + sum(widths[:j])
            fc = GREEN if highlight == i else (PALE if i % 2 == 0 else "white")
            ax.add_patch(patches.Rectangle((xx, yy), cw, rh, facecolor=fc,
                                           edgecolor=GRID, linewidth=1))
            ax.text(xx+(0.13 if j else cw/2), yy+rh/2, value,
                    ha="left" if j else "center", va="center",
                    fontsize=fontsize, color=TEXT,
                    fontweight="bold" if (j == 0 or highlight == i) else "normal")


small_table(8.23, 6.26, [1.62, 5.55], ["方式", "処理内容"], [
    ("補正なし", "音声特徴をそのまま使用"),
    ("中央値中心化", "学習側の質問別中央値を差し引く"),
    ("Robust補正", "中央値を引き、質問別IQRで尺度化"),
], highlight=1, rh=0.48)

small_table(8.23, 2.58, [1.62, 5.55], ["方式", "処理内容"], [
    ("平均", "6回答の予測確率を単純平均"),
    ("中央値", "6回答の予測確率の中央値"),
    ("トリム平均", "最大・最小を除いた4回答を平均"),
    ("確信度加重", "判定が明確な回答を強くして平均"),
], highlight=3, hh=0.38, rh=0.34, fontsize=11.1)

ax.text(15.25, 0.16,
        "緑色：探索的最高80%の固定候補（LR C=0.1・中央値中心化・確信度加重）",
        fontsize=11.5, color="#176B2C", ha="right", fontweight="bold")

path = OUT / "分類器_質問補正_6回答集約_探索条件一覧.png"
fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.06)
plt.close(fig)
print(path)
