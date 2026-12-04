"""完了した参加者の DB（../data/done_*.db のいちばん新しいもの）から、アンケートの結果をまとめる（2026-12-04）。
- DB は読み取り専用で開く。統計に入れるのは excluded = 0 の参加者（管理者画面の除外と同じ）
- 出力（このフォルダ）：summary.json（数値）、items.csv・scales.csv（表）、fig1〜fig3（グラフ）
- 5段階：1 = 全くそう思わない … 5 = とてもそう思う。term_burden は逆転項目（尺度では 6 − 値）
使い方：Test_system で ../rakuten-env/bin/python viewer_done_20261204/survey_summary/analyze_survey.py
"""
import csv, glob, json, math, os, sqlite3, statistics as st
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
V = os.path.dirname(HERE); TS = os.path.dirname(V)
DB = sorted(glob.glob(os.path.join(V, "data", "done_*.db")))[-1]
ITEMS = json.load(open(os.path.join(TS, "items_v4", "survey_items_v3.json"), encoding="utf-8"))
COND = ["with", "without"]; LABEL = {"with": "推定あり", "without": "推定なし"}

# ---- データ ----
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True); con.row_factory = sqlite3.Row
P = {r["id"]: dict(r) for r in con.execute("SELECT id, code, condition FROM participants WHERE excluded = 0 AND is_test = 0")}
A = {}
for r in con.execute("SELECT participant_id, item_id, value FROM survey_answers"):
    if r["participant_id"] in P:
        A.setdefault(r["participant_id"], {})[r["item_id"]] = r["value"]
lat = {r[0]: r[1] / 1000 for r in con.execute("SELECT participant_id, AVG(latency_ms) FROM exchanges WHERE status = 'ok' GROUP BY 1")}
con.close()
pids = {c: [p for p in P if P[p]["condition"] == c] for c in COND}
N = {c: len(pids[c]) for c in COND}

likert = [it for it in ITEMS["items"] if it["type"] == "likert"]
ORDER = ["sat_overall", "rag_quality", "level_fit", "term_burden", "need_reask", "redundancy", "response_wait", "ui_ease", "topic_useful"]
GROUP = {"sat_overall": "満足度", "rag_quality": "満足度", "level_fit": "理解度との合い方", "term_burden": "理解度との合い方（逆）",
         "need_reask": "やり取りの負担", "redundancy": "やり取りの負担", "response_wait": "待ち時間", "ui_ease": "ダミー", "topic_useful": "ダミー"}
TEXT = {it["id"]: it["text"] for it in ITEMS["items"]}


def vals(item, c):
    return [int(A[p][item]) for p in pids[c] if item in A.get(p, {})]


def cliff(x, y):
    gt = sum(1 for a in x for b in y if a > b); lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


def hedges(x, y):
    nx, ny = len(x), len(y)
    sp = math.sqrt(((nx - 1) * st.variance(x) + (ny - 1) * st.variance(y)) / (nx + ny - 2))
    d = (st.mean(x) - st.mean(y)) / sp if sp else 0.0
    g = d * (1 - 3 / (4 * (nx + ny) - 9))
    se = math.sqrt((nx + ny) / (nx * ny) + g * g / (2 * (nx + ny)))
    return g, g - 1.96 * se, g + 1.96 * se


def ci95(x):
    m = st.mean(x); h = stats.t.ppf(0.975, len(x) - 1) * st.stdev(x) / math.sqrt(len(x))
    return m, m - h, m + h


def alpha(cols):
    k = len(cols); tot = [sum(t) for t in zip(*cols)]
    return k / (k - 1) * (1 - sum(st.variance(c) for c in cols) / st.variance(tot))


out = {"db": os.path.relpath(DB, TS), "n": N, "items": [], "scales": [], "choices": [], "latency": {}, "free_text": []}

# ---- 項目ごと ----
for iid in ORDER:
    x, y = vals(iid, "with"), vals(iid, "without")
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    row = {"id": iid, "group": GROUP[iid], "text": TEXT[iid]}
    for c, v in (("with", x), ("without", y)):
        row[c] = {"n": len(v), "mean": round(st.mean(v), 2), "sd": round(st.stdev(v), 2), "median": st.median(v),
                  "dist": [v.count(k) for k in range(1, 6)], "agree_pct": round(100 * sum(k >= 4 for k in v) / len(v), 1)}
    row.update({"diff": round(st.mean(x) - st.mean(y), 2), "U": u.statistic, "p": round(u.pvalue, 3), "cliff_delta": round(cliff(x, y), 2)})
    out["items"].append(row)

# ---- 尺度 ----
def scale_vals(name, p):
    a = A[p]
    if name == "satisfaction": return (int(a["sat_overall"]) + int(a["rag_quality"])) / 2
    if name == "fit": return (int(a["level_fit"]) + 6 - int(a["term_burden"])) / 2
    if name == "burden": return (int(a["need_reask"]) + int(a["redundancy"])) / 2


SC = [("satisfaction", "満足度", ("sat_overall", "rag_quality"), "高いほど良い"),
      ("fit", "理解度との合い方", ("level_fit", "term_burden"), "高いほど良い（知らない言葉は逆転）"),
      ("burden", "やり取りの負担", ("need_reask", "redundancy"), "高いほど負担が大きい")]
for name, lab, its, note in SC:
    x = [scale_vals(name, p) for p in pids["with"]]; y = [scale_vals(name, p) for p in pids["without"]]
    allp = pids["with"] + pids["without"]
    cols = [[(6 - int(A[p][i])) if i == "term_burden" else int(A[p][i]) for p in allp] for i in its]
    t = stats.ttest_ind(x, y, equal_var=False); u = stats.mannwhitneyu(x, y, alternative="two-sided")
    g, lo, hi = hedges(x, y)
    out["scales"].append({"id": name, "label": lab, "items": its, "note": note,
                          "with": dict(zip(("mean", "lo", "hi"), [round(v, 2) for v in ci95(x)]), sd=round(st.stdev(x), 2), n=len(x)),
                          "without": dict(zip(("mean", "lo", "hi"), [round(v, 2) for v in ci95(y)]), sd=round(st.stdev(y), 2), n=len(y)),
                          "diff": round(st.mean(x) - st.mean(y), 2), "welch_t": round(t.statistic, 2), "p_welch": round(t.pvalue, 3),
                          "p_mwu": round(u.pvalue, 3), "hedges_g": round(g, 2), "g_ci": [round(lo, 2), round(hi, 2)],
                          "alpha": round(alpha(cols), 2), "r_items": round(stats.spearmanr(*cols).statistic, 2)})

# ---- 選ぶ形の項目（共変量） ----
for iid in ("ai_usage", "prior_knowledge"):
    opts = next(it["options"] for it in ITEMS["items"] if it["id"] == iid)
    d = {c: [opts.index(A[p][iid]) for p in pids[c]] for c in COND}
    u = stats.mannwhitneyu(d["with"], d["without"], alternative="two-sided")
    out["choices"].append({"id": iid, "text": TEXT[iid], "options": opts,
                           **{c: [d[c].count(k) for k in range(len(opts))] for c in COND}, "p_mwu": round(u.pvalue, 3)})

# ---- 待ち時間（実際の応答時間）と「待ち時間は気にならなかった」 ----
for c in COND:
    L = [lat[p] for p in pids[c] if p in lat]
    out["latency"][c] = {"mean_sec": round(st.mean(L), 1), "median_sec": round(st.median(L), 1)}
both = [p for p in P if p in lat]
rho = stats.spearmanr([lat[p] for p in both], [int(A[p]["response_wait"]) for p in both])
out["latency"]["rho_latency_vs_response_wait"] = round(rho.statistic, 2); out["latency"]["p"] = round(rho.pvalue, 3)

# ---- 自由記述 ----
for p in sorted(P, key=lambda p: P[p]["code"]):
    t = (A.get(p, {}).get("free_noticed") or "").strip()
    if t:
        out["free_text"].append({"code": P[p]["code"], "condition": P[p]["condition"], "text": t})

# ---- 日付ごとの尺度（ばらつきの確認） ----
out["by_day"] = {}
for day in ("1117", "1119"):
    for c in COND:
        ps = [p for p in pids[c] if P[p]["code"].startswith(day)]
        out["by_day"][f"{day}_{c}"] = {"n": len(ps), **{n: round(st.mean(scale_vals(n, p) for p in ps), 2) for n, *_ in SC}}

json.dump(out, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(os.path.join(HERE, "items.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["項目", "まとまり", "あり_n", "あり_平均", "あり_SD", "あり_中央値", "あり_そう思う%", "なし_n", "なし_平均", "なし_SD", "なし_中央値", "なし_そう思う%", "差", "U", "p", "Cliffのδ"])
    for r in out["items"]:
        w.writerow([r["text"], r["group"]] + [r[c][k] for c in COND for k in ("n", "mean", "sd", "median", "agree_pct")] + [r["diff"], r["U"], r["p"], r["cliff_delta"]])
# 条件ごとの表（項目 × 統計の指標）：items_with.csv・items_without.csv
from collections import Counter
HEAD = ["項目", "n", "平均", "標準偏差", "中央値", "最頻値", "最小", "第1四分位", "第3四分位", "最大", "「そう思う」以上%"]
out["by_condition"] = {}
for c in COND:
    rows = []
    for iid in ORDER:
        v = vals(iid, c); cnt = Counter(v); top = max(cnt.values())
        q1, q3 = np.percentile(v, [25, 75])
        name = TEXT[iid] + ("（逆）" if iid in ("term_burden", "need_reask", "redundancy") else "") + ("（ダミー）" if GROUP[iid] == "ダミー" else "")
        rows.append([name, len(v), round(st.mean(v), 2), round(st.stdev(v), 2), st.median(v),
                     "・".join(str(k) for k in sorted(cnt) if cnt[k] == top) + f"（{top}人）", min(v), round(float(q1), 2), round(float(q3), 2), max(v),
                     round(100 * sum(k >= 4 for k in v) / len(v), 1)])
    out["by_condition"][c] = [dict(zip(HEAD, r)) for r in rows]
    with open(os.path.join(HERE, f"items_{c}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(HEAD); w.writerows(rows)
    print(f"\n### {LABEL[c]}（n = {N[c]}）\n\n| " + " | ".join(HEAD) + " |\n|" + "---|" * len(HEAD))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
json.dump(out, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

with open(os.path.join(HERE, "scales.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["尺度", "あり_平均", "あり_95%CI", "なし_平均", "なし_95%CI", "差", "Welch_t", "p(Welch)", "p(MWU)", "Hedges_g", "g_95%CI", "α", "項目間ρ"])
    for s in out["scales"]:
        w.writerow([s["label"], s["with"]["mean"], f'{s["with"]["lo"]}–{s["with"]["hi"]}', s["without"]["mean"], f'{s["without"]["lo"]}–{s["without"]["hi"]}',
                    s["diff"], s["welch_t"], s["p_welch"], s["p_mwu"], s["hedges_g"], f'{s["g_ci"][0]}–{s["g_ci"][1]}', s["alpha"], s["r_items"]])

# ---- グラフ ----
jp = [f for f in font_manager.findSystemFonts() if "NotoSansCJK" in f or "NotoSansJP" in f]
for f in jp: font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "Noto Sans CJK TC", "sans-serif"], "font.size": 10,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919",
                     "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff"})
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SERIES = {"with": "#257de0", "without": "#f47230"}
LIK = ["#ec4647", "#f5a3a3", "#e0e0e0", "#9dc8f7", "#257de0"]   # 全くそう思わない … とてもそう思う（赤 ↔ 灰 ↔ 青）
LIKLAB = ["全くそう思わない", "そう思わない", "どちらともいえない", "そう思う", "とてもそう思う"]

# fig1：項目ごとの回答の分布（中立を中心にした積み上げ）
fig, ax = plt.subplots(figsize=(10, 9.6))
ylabels, y = [], 0.6
ypos = []
for r in out["items"]:
    ax.text(-100, y - 0.85, f"{r['text']}" + ("（逆）" if r["id"] in ("term_burden", "need_reask", "redundancy") else "") + ("（ダミー）" if r["group"] == "ダミー" else ""),
            ha="left", va="center", fontsize=10, color=INK, fontweight="bold")
    for c in COND:
        dist = np.array(r[c]["dist"]) / r[c]["n"] * 100
        left = -(dist[0] + dist[1] + dist[2] / 2)
        for k in range(5):
            ax.barh(y, dist[k], left=left, color=LIK[k], height=0.78, edgecolor="#ffffff", linewidth=1.5)
            if dist[k] >= 9:
                ax.text(left + dist[k] / 2, y, f"{dist[k]:.0f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if k in (0, 4) else INK)
            left += dist[k]
        ax.text(102, y, f"平均 {r[c]['mean']:.2f}", va="center", fontsize=8.5, color=INK2)
        ylabels.append(f"{LABEL[c]}"); ypos.append(y); y += 1
    y += 1.0
ax.set_yticks(ypos, ylabels, fontsize=8.5, color=INK2); ax.invert_yaxis()
ax.axvline(0, color="#c2c2c2", linewidth=1)
ax.set_xlim(-100, 118); ax.set_xticks(range(-100, 101, 25), [f"{abs(v)}" for v in range(-100, 101, 25)])
ax.set_xlabel("回答の割合（%）　← そう思わない側 ／ そう思う側 →")
ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in LIK], labels=LIKLAB, ncol=5, loc="upper center",
          bbox_to_anchor=(0.5, 1.06), frameon=False, fontsize=8.5)
fig.suptitle(f"アンケート：項目ごとの回答の分布（推定あり n={N['with']}、推定なし n={N['without']}）", x=0.02, ha="left", fontsize=12, color=INK)
fig.text(0.02, 0.005, "（逆）＝「そう思う」が多いほど悪い項目。中の数字は %（9% 未満は省略）", fontsize=8, color=INK2)
ax.set_ylim(y - 0.6, -0.8)
fig.subplots_adjust(left=0.1, right=0.97, top=0.91, bottom=0.07)
fig.savefig(os.path.join(HERE, "fig1_items_distribution.png"), dpi=160); plt.close(fig)

# fig2：尺度の平均と 95% 信頼区間（一人ひとりの点も重ねる）
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
rng = np.random.default_rng(0)
for ax, (name, lab, its, note), s in zip(axes, SC, out["scales"]):
    for i, c in enumerate(COND):
        v = [scale_vals(name, p) for p in pids[c]]
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), np.array(v) + rng.uniform(-0.06, 0.06, len(v)), s=12, color=SERIES[c], alpha=0.28, linewidths=0)
        ax.errorbar(i + 0.3, s[c]["mean"], yerr=[[s[c]["mean"] - s[c]["lo"]], [s[c]["hi"] - s[c]["mean"]]], fmt="o", color=SERIES[c],
                    markersize=8, capsize=4, linewidth=2, markeredgecolor="#ffffff", markeredgewidth=1.5)
        ax.text(i + 0.42, s[c]["mean"], f"{s[c]['mean']:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xticks([0.15, 1.15], [LABEL[c] for c in COND]); ax.set_xlim(-0.4, 1.75)
    ax.set_title(f"{lab}\n差 {s['diff']:+.2f}　g = {s['hedges_g']:+.2f}　p = {s['p_welch']:.2f}", fontsize=10, color=INK)
    ax.text(0.5, -0.2, note, transform=ax.transAxes, ha="center", fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_ylim(0.8, 5.2); axes[0].set_yticks(range(1, 6)); axes[0].set_ylabel("尺度の得点（1〜5）")
fig.suptitle("アンケート：3つの尺度の平均と 95% 信頼区間（薄い点は一人ひとり）", x=0.02, ha="left", fontsize=12, color=INK)
fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.2, wspace=0.12)
fig.savefig(os.path.join(HERE, "fig2_scales.png"), dpi=160); plt.close(fig)

# fig3：参加者の背景（対話型 AI の利用・事前の知識）の割合
SEQ = ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"]
fig, axes = plt.subplots(2, 1, figsize=(10, 4.0))
for ax, ch in zip(axes, out["choices"]):
    for i, c in enumerate(COND):
        cnt = np.array(ch[c]); pct = cnt / cnt.sum() * 100; left = 0
        for k, v in enumerate(pct):
            ax.barh(i, v, left=left, color=SEQ[k], height=0.7, edgecolor="#ffffff", linewidth=1.5)
            if v >= 7: ax.text(left + v / 2, i, f"{cnt[k]}人", ha="center", va="center", fontsize=8.5, color="#ffffff" if k >= 1 else INK)
            left += v
    ax.set_yticks([0, 1], [LABEL[c] for c in COND]); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_title(f"{ch['text']}（条件の差 p = {ch['p_mwu']:.2f}）", loc="left", fontsize=10, color=INK)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SEQ[k]) for k in range(len(ch["options"]))], labels=ch["options"],
              ncol=4, loc="upper left", bbox_to_anchor=(0, -0.32), frameon=False, fontsize=8.5)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("割合（%）", fontsize=8, labelpad=1, loc="right")
fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.17, hspace=1.4)
fig.savefig(os.path.join(HERE, "fig3_background.png"), dpi=160); plt.close(fig)

print(json.dumps({k: out[k] for k in ("n", "scales", "latency", "by_day")}, ensure_ascii=False, indent=1))
for r in out["items"]:
    print(r["id"], r["with"]["mean"], r["without"]["mean"], r["diff"], "p", r["p"], "δ", r["cliff_delta"], r["with"]["dist"], r["without"]["dist"], r["with"]["agree_pct"], r["without"]["agree_pct"])
for ch in out["choices"]: print(ch)
