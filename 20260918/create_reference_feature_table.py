from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
import pandas as pd


ROOT = Path("/home/ts-lab/LLM/LLM_Main")
SRC = ROOT / "20260916/defensible_feature_optimization/feature_evidence.csv"
OUT = ROOT / "20260918/research_presentation/reference_images"
OUT.mkdir(parents=True, exist_ok=True)

font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font = font_manager.FontProperties(fname=font_path)
plt.rcParams["font.family"] = font.get_name()

NAVY = "#17365D"
BLUE = "#2D5F8B"
PALE = "#EAF1F7"
GRID = "#9AA7B2"
GREEN = "#E4F1E5"
GREEN_TEXT = "#176B2C"
GRAY = "#F1F3F5"
TEXT = "#17212B"

d = pd.read_csv(SRC, encoding="utf-8-sig")
fixed = {"内部発話割合", "回答開始潜時", "連続発話時間"}
d["status"] = d["japanese"].map(lambda x: "採用" if x in fixed else "除外")
d = d.sort_values("abs_full_spearman_exploratory", ascending=False).reset_index(drop=True)

fig = plt.figure(figsize=(16, 9), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

ax.text(0.65, 8.48, "11種類の音声特徴と選定結果", fontsize=29,
        fontweight="bold", color=NAVY, va="center")
ax.text(15.35, 8.48, "相関係数だけでなく分類性能で最終決定", fontsize=16,
        fontweight="bold", color=BLUE, ha="right", va="center")
ax.plot([0.65, 15.35], [8.08, 8.08], color=NAVY, lw=2.2)

cols = [
    ("音声特徴", 4.00),
    ("得点との\n|相関係数|", 2.05),
    ("候補に残った回数\n（20回中）", 2.45),
    ("組合せに選ばれた回数\n（20回中）", 2.65),
    ("固定候補", 1.55),
]
x0 = 1.03
top = 7.58
hh = 0.70
rh = 0.51

for j, (name, width) in enumerate(cols):
    x = x0 + sum(c[1] for c in cols[:j])
    ax.add_patch(patches.Rectangle((x, top-hh), width, hh, facecolor=NAVY,
                                   edgecolor=GRID, linewidth=1.1))
    ax.text(x+width/2, top-hh/2, name, ha="center", va="center",
            fontsize=14, color="white", fontweight="bold", linespacing=1.15)

for i, r in d.iterrows():
    y = top-hh-(i+1)*rh
    selected = r["status"] == "採用"
    values = [
        r["japanese"],
        f'{r["abs_full_spearman_exploratory"]:.3f}',
        f'{int(r["screened_outer_folds"])}/20',
        f'{int(r["selected_outer_folds"])}/20',
        r["status"],
    ]
    for j, ((_, width), value) in enumerate(zip(cols, values)):
        x = x0 + sum(c[1] for c in cols[:j])
        face = GREEN if selected else (PALE if i % 2 == 0 else "white")
        if j == 4 and not selected:
            face = GRAY
        ax.add_patch(patches.Rectangle((x, y), width, rh, facecolor=face,
                                       edgecolor=GRID, linewidth=0.9))
        ax.text(x+(0.17 if j == 0 else width/2), y+rh/2, value,
                ha="left" if j == 0 else "center", va="center",
                fontsize=13.2, color=GREEN_TEXT if selected else TEXT,
                fontweight="bold" if (j == 0 or j == 4 or selected) else "normal")

ax.add_patch(patches.FancyBboxPatch((1.03, 0.47), 13.97, 0.58,
                                    boxstyle="round,pad=0.012,rounding_size=0.05",
                                    facecolor="#F6F8FA", edgecolor=GRID, linewidth=1))
ax.text(1.25, 0.76,
        "採用：内部発話割合・回答開始潜時・連続発話時間　　除外：その他8特徴",
        fontsize=13.7, color=NAVY, fontweight="bold", va="center")
ax.text(15.35, 0.19,
        "※ |相関係数|は全20名による説明用の探索値。実際の選定は評価対象者を除いたLOPO内で実施。",
        fontsize=10.8, color="#53616E", ha="right")

path = OUT / "11音声特徴_相関係数と選定除外結果.png"
fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.06)
plt.close(fig)
print(path)
