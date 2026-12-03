"""混合行列を画像にする（2026-12-03）。行 = 想定、列 = 推定。色は行ごとの割合（想定の数がちがうため）、数字は件数と割合
  ../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/9_confusion/plot_confusion.py  （Test_system で）
  → confusion_main.png（318 問：v12・v15・混合 境1.2＋④）、confusion_all.png（データ 4 × 決め方 6）"""
import collections, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
HERE = os.path.dirname(os.path.abspath(__file__)); PILOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PILOT, "6_combo_check"))
from compare_combo import RULES, levels  # noqa: E402
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.edgecolor": "#cccccc"})
L = ("低", "中", "高")
INK, INK2 = "#191919", "#666666"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
rows = [json.loads(l) for l in open(os.path.join(PILOT, "4_mask_check", "compare_mask.jsonl"), encoding="utf-8")]
rows += [json.loads(l) for l in open(os.path.join(PILOT, "6_combo_check", "held180_mask.jsonl"), encoding="utf-8")]
RULE_NAMES = {"今（v12）": "v12（今の起動版）", "④ だけ（v13）": "v13（④）", "③ 境 1.0": "v14 境1.0（③）",
              "③ 境 1.2": "v14 境1.2（③）", "混合 境 1.0 ＋ ④": "v15（混合 境1.0＋④）", "混合 境 1.2 ＋ ④": "混合 境1.2＋④"}
SETS = [("single", "単発 38問"), ("check", "確認用 100問"), ("held180", "例文とは別の 180文"), ("all", "3つを合わせた 318問")]


def matrix(setname, rname):
    rs = [r for r in rows if r["set"] in (("single", "check", "held180") if setname == "all" else (setname,))]
    f, mask = next((f, m) for n, f, m in RULES if n == rname)
    c = collections.Counter((r["expected"], x) for r, x in zip(rs, levels(rs, f, mask)))
    return [[c[(e, p)] for p in L] for e in L], len(rs)


def draw(ax, m, n, title):
    tot = [sum(r) or 1 for r in m]
    share = [[v / t for v in r] for r, t in zip(m, tot)]
    ax.imshow(share, cmap=CMAP, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            v = share[i][j]
            dark = v > 0.42
            ax.text(j, i - 0.1, f"{m[i][j]}", ha="center", va="center", fontsize=15, fontweight="bold" if i == j else "normal",
                    color="#ffffff" if dark else INK)
            ax.text(j, i + 0.24, f"{v * 100:.0f}%", ha="center", va="center", fontsize=9.5, color="#ffffff" if dark else "#444444")
    ax.set_xticks(range(3), L); ax.set_yticks(range(3), L)
    ax.set_xlabel("推定", color=INK2); ax.set_ylabel("想定", color=INK2)
    ax.tick_params(length=0, colors=INK)
    ax.set_xticks([0.5, 1.5], minor=True); ax.set_yticks([0.5, 1.5], minor=True)
    ax.grid(which="minor", color="#ffffff", lw=2)
    for k in range(3):  # 対角（当たり）を太枠で示す（グリッドより上に描く）
        ax.add_patch(plt.Rectangle((k - 0.47, k - 0.47), 0.94, 0.94, fill=False, ec="#f47230", lw=2.4, zorder=5))
    hit = sum(m[k][k] for k in range(3))
    ax.set_title(f"{title}\n一致 {hit}/{n}（{hit * 100 / n:.0f}%）", fontsize=11.5, color=INK, pad=8)


# 1. 318 問：主な 3 つ
fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.3))
for ax, rn in zip(axes, ("今（v12）", "混合 境 1.0 ＋ ④", "混合 境 1.2 ＋ ④")):
    m, n = matrix("all", rn)
    draw(ax, m, n, RULE_NAMES[rn])
fig.suptitle("理解度推定の混合行列（単発38・確認用100・例文とは別の180 を合わせた 318問）", fontsize=13.5, color=INK, x=0.02, ha="left")
fig.text(0.02, 0.015, "行 = 想定、列 = 推定。数字は件数、その下は想定ごとの割合（色の濃さ）。オレンジの枠が当たり。v16（v15＋a）は v15 と同じ結果",
         fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(os.path.join(HERE, "confusion_main.png"), dpi=150, facecolor="#ffffff")

# 2. データ 4 × 決め方 6
fig, axes = plt.subplots(4, 6, figsize=(22, 15.5))
for i, (s, sname) in enumerate(SETS):
    for j, rn in enumerate(RULE_NAMES):
        m, n = matrix(s, rn)
        draw(axes[i][j], m, n, f"{RULE_NAMES[rn]}" if i == 0 else "")
        if i:
            hit = sum(m[k][k] for k in range(3))
            axes[i][j].set_title(f"一致 {hit}/{n}（{hit * 100 / n:.0f}%）", fontsize=11, color=INK, pad=6)
    axes[i][0].set_ylabel(f"{sname}\n\n想定", color=INK, fontsize=12)
fig.suptitle("理解度推定の混合行列：データ（行）× 試した決め方（列）", fontsize=16, color=INK, x=0.01, ha="left")
fig.text(0.01, 0.006, "行 = 想定、列 = 推定。数字は件数、その下は想定ごとの割合（色の濃さ）。オレンジの枠が当たり。単発38問は境1.2を決めるのに使ったデータ。v16（v15＋a）は v15 と同じ結果",
         fontsize=11, color=INK2)
fig.tight_layout(rect=(0, 0.015, 1, 0.97), h_pad=2.5)
fig.savefig(os.path.join(HERE, "confusion_all.png"), dpi=110, facecolor="#ffffff")
print("ok")
