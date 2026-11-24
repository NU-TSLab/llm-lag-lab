"""フェーズ3：今あるデータでの予備分析（読むだけ）。
- 対象：common.load() の included（アンケートまで終えた人、11/17 の P001 を除く）
- 参照資料の本文は pgvector の documents 表を読み取りだけで引く（.env の接続先。SELECT のみ）
- 出力：reports/out/phase3_results.json、reports/figures/*.png、reports/out/phase3_requestion_examples.csv
"""
import csv, json, os, re, statistics as st, sys
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import load, save_json, TS, OUT, FIG
sys.path.insert(0, TS)
import estimation_v2
from jreadability import compute_readability

# ---------- 図の体裁（検証済みの既定の配色：系列1 青・系列2 橙。文字は墨色） ----------
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ecebe7", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
C = {"with": "#2a78d6", "without": "#eb6834"}
NAME = {"with": "推定あり", "without": "推定なし"}
INK2 = "#52514e"
os.makedirs(FIG, exist_ok=True)


def savefig(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=160); plt.close(fig)


def desc(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(st.fmean(xs), 3), "sd": round(st.stdev(xs), 3) if len(xs) > 1 else None,
            "median": round(st.median(xs), 3), "q1": round(float(np.percentile(xs, 25)), 3), "q3": round(float(np.percentile(xs, 75)), 3)}


def mwu(a, b):
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if len(a) < 2 or len(b) < 2:
        return None
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"p": round(float(p), 4), "delta": round(2 * u / (len(a) * len(b)) - 1, 3), "n": [len(a), len(b)]}


def spear(a, b):
    r = stats.spearmanr(a, b)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4), "n": len(a)}


P, X, T, S, PH = load()
inc = [p for p in P if p["included"]]
K = {p["key"]: p for p in inc}
XI = [x for x in X if x["included"] and x["status"] == "ok"]
R = {}

# ---------- 専門語の数え方（辞書の最長一致。埋め込みは使わない） ----------
scorer = estimation_v2.VocabScorer.__new__(estimation_v2.VocabScorer)
scorer.level = {r["term"]: int(r["level"]) for r in json.load(open(os.path.join(estimation_v2.DATA_DIR, "new_technical_terms.json"), encoding="utf-8"))}


def feats(t):
    t = t or ""
    items = scorer.extract(t)["items"]
    tl = [i["term"] for i in items if i["kind"] == "dict" and scorer.level[i["term"]] >= 2]
    try:
        jr = float(compute_readability(t, estimation_v2.TAGGER)) if t.strip() else None
    except Exception:
        jr = None
    return {"chars": len(t), "terms": len(tl), "per100": 100 * len(tl) / len(t) if t else None, "jread": jr, "term_list": tl}


# ---------- 参照資料の本文 ----------
import psycopg2
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(TS), ".env"), override=True)
cfg = json.load(open(os.path.join(TS, "model_config.json"), encoding="utf-8"))
con = psycopg2.connect(os.environ["PGVECTOR_CONNECTION_STRING"].rsplit("/", 1)[0] + "/" + cfg["rag_db"])
con.set_session(readonly=True)
ids = sorted({r["doc_id"] for x in XI for r in json.loads(x["retrieved"]) if r.get("used") and r.get("doc_id") is not None})
cur = con.cursor(); cur.execute("SELECT id, content FROM documents WHERE id = ANY(%s)", (ids,)); DOC = dict(cur.fetchall()); con.close()

# 発話ごとの特徴
seq = defaultdict(list)
for x in XI:
    x["rf"] = feats(x["assistant_text"])
    x["uf"] = feats(x["user_text"])
    used = [r["doc_id"] for r in json.loads(x["retrieved"]) if r.get("used") and r.get("doc_id") in DOC]
    x["df"] = feats("\n".join(DOC[i] for i in dict.fromkeys(used))) if used else None
    seq[(x["key"], x["phase"])].append(x)
for k in seq:
    seq[k].sort(key=lambda x: x["id"])
    for i, x in enumerate(seq[k]):
        x["turn"] = i + 1
        x["prev"] = seq[k][i - 1] if i else None

# ---------- A. 応答の専門度と参照資料 ----------
A = {}
for c in ("with", "without"):
    xs = [x for x in XI if x["condition"] == c and x["df"]]
    A[c] = {"docs_per100": desc([x["df"]["per100"] for x in xs]), "resp_per100": desc([x["rf"]["per100"] for x in xs]),
            "docs_jread": desc([x["df"]["jread"] for x in xs]), "resp_jread": desc([x["rf"]["jread"] for x in xs]),
            "corr_docs_resp_per100": spear([x["df"]["per100"] for x in xs], [x["rf"]["per100"] for x in xs]),
            "resp_terms_in_docs_share": round(st.fmean(
                [sum(t in x["df"]["term_list"] for t in x["rf"]["term_list"]) / len(x["rf"]["term_list"]) for x in xs if x["rf"]["term_list"]]), 3)}
    A[c]["by_level_resp_per100"] = {lv: desc([x["rf"]["per100"] for x in xs if x["comprehension"] == lv]) for lv in ("低", "中", "高")}
R["A_response_vs_docs"] = A
R["A_no_docs_exchanges"] = sum(1 for x in XI if not x["df"])

fig, ax = plt.subplots(figsize=(6.4, 3.6))
groups = [("参照資料", [x["df"]["per100"] for x in XI if x["df"]], INK2)]
for c in ("without", "with"):
    for lv in ("低", "中", "高"):
        groups.append((f"{NAME[c]}・{lv}", [x["rf"]["per100"] for x in XI if x["condition"] == c and x["comprehension"] == lv], C[c]))
ys = range(len(groups))
for y, (lab, v, col) in zip(ys, groups):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([q1, q3], [y, y], color=col, lw=2, solid_capstyle="round")
    ax.plot(med, y, "o", color=col, ms=8, mec="#fcfcfb", mew=2)
    ax.text(q3 + 0.15, y, f"{med:.1f}（n={len(v)}）", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(list(ys), [g[0] for g in groups]); ax.invert_yaxis()
ax.set_xlabel("100字あたりの専門語の数（辞書の難易度2以上）　点＝中央値・線＝四分位範囲")
ax.set_title("応答と参照資料の専門度（推定の段階別）", loc="left", fontsize=11)
savefig(fig, "fig1_response_vs_docs.png")

# ---------- B. 推定値の分布と対話中の変化 ----------
LV = {"低": 1, "中": 2, "高": 3}
B = {}
for c in ("with", "without"):
    xs = [x for x in XI if x["condition"] == c]
    B[c] = {"user_jread": desc([x["uf"]["jread"] for x in xs]), "vocab_score": desc([x["vocab_score"] for x in xs]),
            "first_turn_level": dict(Counter(x["comprehension"] for x in xs if x["turn"] == 1)),
            "later_turn_level": dict(Counter(x["comprehension"] for x in xs if x["turn"] > 1))}
bt = defaultdict(list)
for x in XI:
    if x["phase"] == "chat1":
        bt[(x["condition"], min(x["turn"], 8))].append(LV[x["comprehension"]])
B["chat1_mean_level_by_turn"] = {f"{c}:{t}": desc(v) for (c, t), v in sorted(bt.items())}
# 参加者の平均（両条件の推定値は同じ方法。条件で差があるか）
pm = {k: st.fmean(LV[x["comprehension"]] for x in XI if x["key"] == k) for k in K if any(x["key"] == k for x in XI)}
B["participant_mean_level"] = {c: desc([v for k, v in pm.items() if K[k]["condition"] == c]) for c in ("with", "without")}
B["participant_mean_level_mwu"] = mwu([v for k, v in pm.items() if K[k]["condition"] == "with"], [v for k, v in pm.items() if K[k]["condition"] == "without"])
# 直前の応答の専門語と、次の発話の推定値（応答の言葉を使うと推定が上がるか）
pairs = [(x["prev"]["rf"]["terms"], LV[x["comprehension"]]) for x in XI if x["prev"]]
B["prev_resp_terms_vs_next_level"] = {c: spear([x["prev"]["rf"]["terms"] for x in XI if x["prev"] and x["condition"] == c],
                                             [LV[x["comprehension"]] for x in XI if x["prev"] and x["condition"] == c]) for c in ("with", "without")}
# 上がった直後（推定あり）：直前より段階が上がった応答の次の発話
R["B_estimates"] = B

fig, ax = plt.subplots(figsize=(6.4, 3.4))
for c in ("with", "without"):
    ts = sorted(t for cc, t in bt if cc == c)
    m = [st.fmean(bt[(c, t)]) for t in ts]
    se = [st.stdev(bt[(c, t)]) / np.sqrt(len(bt[(c, t)])) if len(bt[(c, t)]) > 1 else 0 for t in ts]
    ax.fill_between(ts, np.array(m) - se, np.array(m) + se, color=C[c], alpha=0.12, lw=0)
    ax.plot(ts, m, color=C[c], lw=2, marker="o", ms=6, mec="#fcfcfb", mew=1.5, label=NAME[c])
    ax.text(ts[-1] + 0.15, m[-1], NAME[c], color=INK2, va="center", fontsize=9)
ax.set_xticks(range(1, 9), [str(i) for i in range(1, 8)] + ["8+"])
ax.set_yticks([1, 2, 3], ["低 = 1", "中 = 2", "高 = 3"]); ax.set_ylim(0.9, 3.1)
ax.set_xlabel("1回目の質問の何番目の発話か"); ax.legend(frameon=False, loc="upper left")
ax.set_title("推定された理解度の平均（1回目、帯＝±1 標準誤差）", loc="left", fontsize=11)
savefig(fig, "fig2_level_by_turn.png")

# ---------- C. 再質問らしき発話 ----------
PAT = {
    "用語の聞き返し": re.compile(r"って(どういう|何|なに|なん)|(?<!こ)とは|の意味|ってなに|って？"),
    "言い換え・易しくの依頼": re.compile(r"(簡単に|かんたんに|やさしく|易しく|わかりやすく|分かりやすく|噛み砕|かみくだ|簡潔に|もっと短く|一言で|例えば|たとえば|具体的に|具体例)"),
    "分からないの表明": re.compile(r"(わからない|分からない|わかりません|分かりません|わかんない|難しい|むずかしい|ピンと)"),
    "確認（〜ということ？）": re.compile(r"(ということ(です)?(か|？|\?)|ってこと|という意味|つまり|要するに)"),
}
TERM_EXTRACT = re.compile(r"[「『]?([^「」『』、。？?\s]{1,25}?)[」』]?\s*(?:って(?:どういう|何|なに|なん)|(?<!こ)とは|の意味)")
C_ = {"by_pattern": {}, "examples": []}
for name, rx in PAT.items():
    for c in ("with", "without"):
        for ph in ("chat1", "chat2"):
            xs = [x for x in XI if x["condition"] == c and x["phase"] == ph]
            C_["by_pattern"][f"{name}:{c}:{ph}"] = {"utterances": sum(bool(rx.search(x["user_text"])) for x in xs), "of": len(xs)}
anyre = lambda t: [n for n, rx in PAT.items() if rx.search(t)]
for x in XI:
    m = anyre(x["user_text"])
    x["req"] = bool(m)
    x["req_types"] = m
# 用語の聞き返しの語が、直前の応答に出ていたか（応答が原因の聞き返しか）
echo = Counter()
for x in XI:
    if PAT["用語の聞き返し"].search(x["user_text"]):
        mm = TERM_EXTRACT.search(x["user_text"])
        term = mm.group(1) if mm else None
        where = "最初の発話" if not x["prev"] else ("直前の応答に出た語" if term and term in (x["prev"]["assistant_text"] or "") else "直前の応答にない語")
        echo[f"{x['condition']}:{where}"] += 1
C_["term_question_echo"] = dict(echo)
# 直前の応答の専門語の数と、次の発話が再質問らしいか（発話単位。同じ人の発話は独立でないので参考）
bins = [(0, 0, "0"), (1, 4, "1–4"), (5, 9, "5–9"), (10, 999, "10+")]
tab = {}
for c in ("with", "without"):
    for lo, hi, lab in bins:
        xs = [x for x in XI if x["prev"] and x["condition"] == c and lo <= x["prev"]["rf"]["terms"] <= hi]
        tab[f"{c}:{lab}"] = {"n": len(xs), "requestion": sum(x["req"] for x in xs), "rate": round(sum(x["req"] for x in xs) / len(xs), 3) if xs else None}
C_["requestion_by_prev_terms"] = tab
allp = [x for x in XI if x["prev"]]
C_["prev_terms_vs_requestion_pointbiserial"] = spear([x["prev"]["rf"]["terms"] for x in allp], [int(x["req"]) for x in allp])
# 参加者ごとの再質問らしき割合
rate = {k: (lambda xs: sum(x["req"] for x in xs) / len(xs) if xs else None)([x for x in XI if x["key"] == k and x["phase"] == "chat1"]) for k in K}
C_["participant_rate_chat1"] = {c: desc([v for k, v in rate.items() if K[k]["condition"] == c]) for c in ("with", "without")}
C_["participant_rate_chat1_mwu"] = mwu([v for k, v in rate.items() if K[k]["condition"] == "with"], [v for k, v in rate.items() if K[k]["condition"] == "without"])
R["C_requestion"] = C_
with open(os.path.join(OUT, "phase3_requestion_examples.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["参加者", "条件", "段階", "何番目", "種類", "発話", "直前の応答の専門語の数"])
    for x in XI:
        if x["req"]:
            w.writerow([x["key"], x["condition"], x["phase"], x["turn"], "・".join(x["req_types"]), x["user_text"], x["prev"]["rf"]["terms"] if x["prev"] else ""])

fig, ax = plt.subplots(figsize=(6.4, 3.4))
w_ = 0.36
for j, c in enumerate(("with", "without")):
    xs_ = np.arange(len(bins)) + (j - 0.5) * w_
    vals = [tab[f"{c}:{b[2]}"]["rate"] or 0 for b in bins]
    ax.bar(xs_, vals, width=w_ - 0.04, color=C[c], label=NAME[c])
    for xx, v, b in zip(xs_, vals, bins):
        ax.text(xx, v + 0.01, f"{v:.2f}\nn={tab[f'{c}:{b[2]}']['n']}", ha="center", va="bottom", fontsize=7.5, color=INK2)
ax.set_xticks(range(len(bins)), [b[2] for b in bins]); ax.set_xlabel("直前の応答に含まれる専門語の数（辞書の難易度2以上）")
ax.set_ylabel("次の発話が再質問らしい割合"); ax.set_ylim(0, max(v["rate"] or 0 for v in tab.values()) * 1.55)
ax.legend(frameon=False, loc="upper center", ncol=2); ax.set_title("直前の応答の専門語と、次の発話の再質問（発話単位・参考）", loc="left", fontsize=11)
savefig(fig, "fig3_requestion_by_prev_terms.png")

# ---------- D. 対話の量・時間 ----------
D = {}
turns = Counter((x["key"], x["phase"]) for x in XI)
dur = {}
for x in PH:
    if x["included"] and x["name"] in ("chat1", "chat2") and x["ended_at"]:
        dur[(x["key"], x["name"])] = (datetime.fromisoformat(x["ended_at"]) - datetime.fromisoformat(x["started_at"])).total_seconds() / 60
for ph in ("chat1", "chat2"):
    D[f"turns_{ph}"] = {c: desc([turns[(k, ph)] for k in K if K[k]["condition"] == c]) for c in ("with", "without")}
    D[f"minutes_{ph}"] = {c: desc([dur.get((k, ph)) for k in K if K[k]["condition"] == c]) for c in ("with", "without")}
# 画面側の時間：回答を読んで次の質問を書き始めるまで（think）と、入力時間（type）
import sqlite3
from common import connect, DAYS
tm = defaultdict(list)
for day in DAYS:
    c = connect(day)
    for r in c.execute("select t.exchange_id, t.timing from client_timings t"):
        tm[(day, r[0])] = json.loads(r[1]) if r[1] else {}
for x in XI:
    t = tm.get((x["day"], x["id"]), {})
    x["think_s"] = t.get("think_ms", None) and t["think_ms"] / 1000
    x["type_s"] = t.get("type_ms", None) and t["type_ms"] / 1000
    x["anchor"] = t.get("anchor_kind")
D["think_after_response_s"] = {c: desc([x["think_s"] for x in XI if x["condition"] == c and x["prev"] and x["think_s"] is not None]) for c in ("with", "without")}
D["think_per_100chars_prev"] = {c: desc([x["think_s"] / max(len(x["prev"]["assistant_text"]), 1) * 100 for x in XI
                                         if x["condition"] == c and x["prev"] and x["think_s"] is not None]) for c in ("with", "without")}
def _pmed(k):
    v = [x["think_s"] for x in XI if x["key"] == k and x["prev"] and x["think_s"] is not None]
    return st.median(v) if v else None
D["think_after_response_participant_median"] = {c: desc([_pmed(k) for k in K if K[k]["condition"] == c]) for c in ("with", "without")}
D["think_after_response_mwu_participant"] = mwu(*[[_pmed(k) for k in K if K[k]["condition"] == c] for c in ("with", "without")])
D["anchor_kinds"] = dict(Counter(x["anchor"] for x in XI))
R["D_volume_time"] = D

fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2))
rng = np.random.default_rng(0)
for ax, (lab, getter) in zip(axes, [("1回目の発話の数", lambda k: turns[(k, "chat1")]), ("2回目の発話の数", lambda k: turns[(k, "chat2")]),
                                    ("2回目の時間（分、上限30で表示）", lambda k: min(dur.get((k, "chat2"), np.nan), 30))]):
    for j, c in enumerate(("with", "without")):
        v = np.array([getter(k) for k in K if K[k]["condition"] == c], dtype=float)
        v = v[~np.isnan(v)]
        ax.scatter(j + rng.uniform(-0.15, 0.15, len(v)), v, s=22, color=C[c], alpha=0.75, edgecolor="#fcfcfb", linewidth=0.8)
        ax.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color="#0b0b0b", lw=2, solid_capstyle="round")
    ax.set_xticks([0, 1], [NAME["with"], NAME["without"]]); ax.set_title(lab, fontsize=9.5, loc="left"); ax.grid(axis="x", visible=False)
fig.suptitle("対話の量と時間（1点＝1人、横線＝中央値）", x=0.01, ha="left", fontsize=11)
savefig(fig, "fig4_turns_time.png")

# ---------- E. アンケート ----------
SI = [s for s in S if s["included"]]
sv = defaultdict(dict)
for s in SI:
    sv[s["key"]][s["item_id"]] = s["value"]
ITEMS = [("sat_overall", "回答に満足できた"), ("rag_quality", "回答は質問に対して適切だった"), ("level_fit", "難しさは自分の理解度に合っていた"),
         ("term_burden", "知らない言葉が多かった"), ("need_reask", "聞き直す必要があった"), ("redundancy", "余計なやり取りが多いと感じた"),
         ("response_wait", "待つ時間は気にならなかった"), ("ui_ease", "（ダミー）画面の操作は分かりやすかった"), ("topic_useful", "（ダミー）交通信号の研究は役立つ")]
E = {}
for i, lab in ITEMS:
    a = [int(sv[k][i]) for k in K if K[k]["condition"] == "with" and sv[k].get(i)]
    b = [int(sv[k][i]) for k in K if K[k]["condition"] == "without" and sv[k].get(i)]
    E[i] = {"label": lab, "with": desc(a), "without": desc(b), "mwu": mwu(a, b),
            "dist_with": dict(sorted(Counter(a).items())), "dist_without": dict(sorted(Counter(b).items()))}
E["prior_knowledge"] = {c: dict(Counter(sv[k].get("prior_knowledge") for k in K if K[k]["condition"] == c)) for c in ("with", "without")}
E["ai_usage"] = {c: dict(Counter(sv[k].get("ai_usage") for k in K if K[k]["condition"] == c)) for c in ("with", "without")}
R["E_survey"] = E
with open(os.path.join(OUT, "phase3_free_text.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["参加者", "条件", "自由記述"])
    for k in K:
        if (sv[k].get("free_noticed") or "").strip():
            w.writerow([k, K[k]["condition"], sv[k]["free_noticed"]])

fig, ax = plt.subplots(figsize=(6.8, 4.0))
for y, (i, lab) in enumerate(ITEMS):
    for j, c in enumerate(("with", "without")):
        v = [int(sv[k][i]) for k in K if K[k]["condition"] == c and sv[k].get(i)]
        m, se = st.fmean(v), st.stdev(v) / np.sqrt(len(v))
        yy = y + (j - 0.5) * 0.3
        ax.plot([m - 1.96 * se, m + 1.96 * se], [yy, yy], color=C[c], lw=2, solid_capstyle="round")
        ax.plot(m, yy, "o", color=C[c], ms=7, mec="#fcfcfb", mew=1.5, label=NAME[c] if y == 0 else None)
ax.set_yticks(range(len(ITEMS)), [lab for _, lab in ITEMS]); ax.invert_yaxis(); ax.set_xlim(1, 5)
ax.set_xticks([1, 2, 3, 4, 5], ["1\n全くそう\n思わない", "2", "3", "4", "5\nとても\nそう思う"])
ax.set_title("アンケートの平均（線＝95% 信頼区間）", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
savefig(fig, "fig5_survey.png")

# ---------- F. 理解の確認（テスト） ----------
TI = [t for t in T if t["included"]]
F = {}
for tn in ("test1", "test2"):
    for lv in ("低", "中", "高"):
        for kind in ("exact", "partial"):
            v = {c: [st.fmean(t[kind] for t in TI if t["key"] == k and t["test_name"] == tn and t["difficulty"] == lv) for k in K if K[k]["condition"] == c] for c in ("with", "without")}
            F[f"{tn}:{lv}:{kind}"] = {"with": desc(v["with"]), "without": desc(v["without"]), "mwu": mwu(v["with"], v["without"])}
ps = {k: {tn: st.fmean(t["partial"] for t in TI if t["key"] == k and t["test_name"] == tn) for tn in ("test1", "test2")} for k in K}
F["partial_total"] = {tn: {"with": desc([ps[k][tn] for k in K if K[k]["condition"] == "with"]), "without": desc([ps[k][tn] for k in K if K[k]["condition"] == "without"]),
                           "mwu": mwu([ps[k][tn] for k in K if K[k]["condition"] == "with"], [ps[k][tn] for k in K if K[k]["condition"] == "without"])} for tn in ("test1", "test2")}
F["test1_vs_test2_partial"] = spear([ps[k]["test1"] for k in K], [ps[k]["test2"] for k in K])
F["test2_minus_test1_partial"] = {c: desc([ps[k]["test2"] - ps[k]["test1"] for k in K if K[k]["condition"] == c]) for c in ("with", "without")}
F["chat1_turns_vs_test1_partial"] = spear([turns[(k, "chat1")] for k in K], [ps[k]["test1"] for k in K])
F["chat1_reqrate_vs_test1_partial"] = spear([rate[k] for k in K if rate[k] is not None], [ps[k]["test1"] for k in K if rate[k] is not None])
F["prior_knowledge_vs_test1_partial"] = spear([["全く知らなかった", "聞いたことがある程度", "概要は知っていた", "詳しく知っていた"].index(sv[k]["prior_knowledge"]) for k in K],
                                              [ps[k]["test1"] for k in K])
# 当てずっぽうの期待値（実際に出た問題の正解の数で計算）
import itertools
items = json.load(open(os.path.join(TS, "items_v4", "test_items_traffic_v4.json"), encoding="utf-8"))
corr = {it["id"]: set(it["correct"]) for tn in items["tests"].values() for it in items["tests"][next(iter(items["tests"]))] + []} if False else \
       {it["id"]: set(it["correct"]) for v in items["tests"].values() for it in v}
def agree(sel, cor):
    return sum((i in sel) == (i in cor) for i in range(4)) / 4
def expect(cor, strat):
    if strat == "1つだけ選ぶ":
        return st.fmean(agree({i}, cor) for i in range(4))
    if strat == "各選択肢を半々で選ぶ":
        subs = [set(c) for r in range(1, 5) for c in itertools.combinations(range(4), r)]
        return st.fmean(agree(sb, cor) for sb in subs)  # 1 つ以上を選ぶ条件（空は不可）
used = [t["item_id"] for t in TI]
F["chance_partial"] = {sname: round(st.fmean(expect(corr[i], sname) for i in used), 3) for sname in ("1つだけ選ぶ", "各選択肢を半々で選ぶ")}
F["chance_exact_one_option"] = round(st.fmean((0.25 if len(corr[i]) == 1 else 0.0) for i in used), 3)
F["observed_exact_rate"] = round(st.fmean(t["exact"] for t in TI), 3)
F["selected_count_dist"] = dict(Counter(len(json.loads(t["selected"])) for t in TI))
# 用語の聞き返しの語が、その人のテスト1 の問題・選択肢に出ていたか（2 回目の聞き返しがテスト由来か）
qtext = {it["id"]: it["question"] + " ".join(o if isinstance(o, str) else str(o) for o in it["options"]) for v in items["tests"].values() for it in v}
seen = defaultdict(str)
for t in TI:
    if t["test_name"] == "test1":
        seen[t["key"]] += qtext[t["item_id"]]
tq = Counter()
for x in XI:
    if PAT["用語の聞き返し"].search(x["user_text"]):
        mm = TERM_EXTRACT.search(x["user_text"])
        term = mm.group(1) if mm else None
        hit = bool(term and len(term) >= 2 and term in seen[x["key"]])
        tq[f"{x['phase']}:{'テスト1に出た語' if hit else 'テスト1にない語'}"] += 1
F["term_question_from_test1"] = dict(tq)
R["F_test"] = F

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
for ax, tn, title in zip(axes, ("test1", "test2"), ("テスト1（1回目の後）", "テスト2（2回目の後）")):
    for j, c in enumerate(("with", "without")):
        xs_ = np.arange(3) + (j - 0.5) * 0.3
        for xx, lv in zip(xs_, ("低", "中", "高")):
            v = [st.fmean(t["partial"] for t in TI if t["key"] == k and t["test_name"] == tn and t["difficulty"] == lv) for k in K if K[k]["condition"] == c]
            m, se = st.fmean(v), st.stdev(v) / np.sqrt(len(v))
            ax.plot([xx, xx], [m - 1.96 * se, m + 1.96 * se], color=C[c], lw=2, solid_capstyle="round")
            ax.plot(xx, m, "o", color=C[c], ms=7, mec="#fcfcfb", mew=1.5, label=NAME[c] if lv == "低" and tn == "test1" else None)
    for yv, lab in ((F["chance_partial"]["各選択肢を半々で選ぶ"], "当てずっぽう（半々で選ぶ）"), (F["chance_partial"]["1つだけ選ぶ"], "当てずっぽう（1つだけ選ぶ）")):
        ax.axhline(yv, color="#a3a29b", lw=1, ls=(0, (4, 3)))
        ax.text(-0.45, yv + 0.004, f"{lab} {yv:.2f}", fontsize=7, color=INK2, ha="left", va="bottom")
    ax.set_xticks(range(3), ["問題の段階：低", "中", "高"]); ax.set_title(title, fontsize=9.5, loc="left"); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("選択肢ごとの正誤の一致率（部分点）"); axes[0].set_xlim(-0.5, 2.5); axes[1].set_xlim(-0.5, 2.5)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2)
fig.suptitle("テストの部分点（点＝平均、線＝95% 信頼区間）", x=0.01, ha="left", fontsize=11)
savefig(fig, "fig6_test_partial.png")

save_json("phase3_results.json", R)
print("ok", len(XI), "発話", len(DOC), "チャンク")
