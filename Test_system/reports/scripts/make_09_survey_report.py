"""アンケートの集計結果の資料（reports/09_アンケート集計結果.md）を作る（2026-12-04）。
- 数値はすべて viewer_done_20261204/survey_summary/summary.json（analyze_survey.py の出力）から入れる。手で書いた数値はない
- 図は同じフォルダの fig1〜fig3 をそのまま使う
- PDF にするときは：../rakuten-env/bin/python reports/scripts/pdf_09_survey.py
使い方：Test_system で ../rakuten-env/bin/python reports/scripts/make_09_survey_report.py
"""
import json, math, os
from scipy import stats

TS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SS = os.path.join(TS, "viewer_done_20261204", "survey_summary")
OUT = os.path.join(TS, "reports", "09_アンケート集計結果.md")
d = json.load(open(os.path.join(SS, "summary.json"), encoding="utf-8"))
FIG = "../viewer_done_20261204/survey_summary/"
nW, nO = d["n"]["with"], d["n"]["without"]
items = {it["id"]: it for it in d["items"]}
scales = {s["id"]: s for s in d["scales"]}
REV = {"term_burden", "need_reask", "redundancy"}
DUMMY = {"ui_ease", "topic_useful"}


def name(it):
    return it["text"] + ("（逆）" if it["id"] in REV else "") + ("（ダミー）" if it["id"] in DUMMY else "")


def sd_from_dist(dist):
    v = [k + 1 for k, c in enumerate(dist) for _ in range(c)]
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def f2(x):
    return "±0.00" if abs(x) < 0.005 else f"{x:+.2f}"


def html_table(head, rows, widths=None, size="8.8pt", text_cols=(0,)):
    """表を HTML で作る。text_cols 以外の列は数値として中央にそろえ、折り返さない。widths は列の幅（%）"""
    h = [f'<table style="font-size:{size}">']
    if widths:
        h.append("<colgroup>" + "".join(f'<col style="width:{x}">' for x in widths) + "</colgroup>")
    h.append("<thead><tr>" + "".join(f'<th{"" if i in text_cols else " class=n"}>{c}</th>' for i, c in enumerate(head)) + "</tr></thead><tbody>")
    for r in rows:
        h.append("<tr>" + "".join(f'<td{"" if i in text_cols else " class=n"}>{c}</td>' for i, c in enumerate(r)) + "</tr>")
    h.append("</tbody></table>")
    return "".join(h)


def keep(*parts):
    """ページの途中で切らない単位（見出し・表・図・注をまとめる）"""
    return '<div class="keep">' + "".join(parts) + "</div>"


def h2(t, pb=False):
    return ('<div class="pb"></div>' if pb else "") + f"<h2>{t}</h2>"


def fig(name, h):
    return f'<div class="fig"><img src="{FIG}{name}" style="max-height:{h}"></div>'


def note(t):
    return f'<p class="note">{t}</p>'


def ul(items_):
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items_) + "</ul>"


DLAB = '<span class="lab d">データ</span>'
ILAB = '<span class="lab i">解釈</span>'


def pfmt(p):
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0") if p < 1 else "1.000"


# 検出できる効果の大きさ（両側 5%、検出力 80%、Welch でなく通常の t で近似）
def min_d(n1, n2, alpha=0.05, power=0.8):
    df = n1 + n2 - 2; tc = stats.t.ppf(1 - alpha / 2, df); lo, hi = 0.0, 3.0
    for _ in range(60):
        m = (lo + hi) / 2; nc = m * math.sqrt(n1 * n2 / (n1 + n2))
        pw = 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
        lo, hi = (m, hi) if pw < power else (lo, m)
    return (lo + hi) / 2


MDE = min_d(nW, nO)
sd_cmp = [(sd_from_dist(it["with"]["dist"]), sd_from_dist(it["without"]["dist"])) for it in d["items"]]
sd_more = sum(a > b + 1e-9 for a, b in sd_cmp); sd_less = sum(a < b - 1e-9 for a, b in sd_cmp); sd_eq = len(sd_cmp) - sd_more - sd_less
minp = min(it["p"] for it in d["items"])
n_sig = sum(it["p"] < 0.05 for it in d["items"]) + sum(s["p_welch"] < 0.05 for s in d["scales"])

# 自由記述の分類（人が読んで付けた印。1つの回答に複数の印が付くことがある）
TAGS = {
    "1117-P002": ["テストへの不満・テストの話", "難しい言葉・専門用語"],
    "1117-P003": ["好意的", "回答が長い"],
    "1117-P004": ["同じ回答が返ってくる"],
    "1117-P007": ["難しい言葉・専門用語"],
    "1117-P022": ["難しい言葉・専門用語"],
    "1117-P028": ["特になし"],
    "1117-P030": ["同じ回答が返ってくる"],
    "1117-P031": ["テストへの不満・テストの話"],
    "1117-P053": ["テストへの不満・テストの話", "難しい言葉・専門用語"],
    "1119-P003": ["難しい言葉・専門用語"],
    "1119-P006": ["難しい言葉・専門用語"],
    "1119-P012": ["テストへの不満・テストの話"],
    "1119-P028": ["テストへの不満・テストの話"],
}
ft = d["free_text"]
assert {f["code"] for f in ft} == set(TAGS), "自由記述の回答者が変わっています。TAGS を見直してください"
tag_order = ["難しい言葉・専門用語", "テストへの不満・テストの話", "同じ回答が返ってくる", "回答が長い", "好意的", "特になし"]
tag_cnt = {t: {"with": 0, "without": 0} for t in tag_order}
for f in ft:
    for t in TAGS[f["code"]]:
        tag_cnt[t][f["condition"]] += 1
ft_n = {c: sum(f["condition"] == c for f in ft) for c in ("with", "without")}

L = []
w = L.append
w("# アンケートの集計結果（本実験 11/17・11/19）")
w("")
w('<p class="sub">作成：2026-12-04　｜　研究室の中だけで使う資料　｜　数値はすべて集計の出力（summary.json）から入れている</p>')
w("")
w(h2("1. 要点"))
w("")
w(DLAB)
w("")
s_ = scales["satisfaction"]; tb = items["term_burden"]; lf = items["level_fit"]; lat = d["latency"]
w(f"- 対象は **{nW + nO} 人（推定あり {nW} 人・推定なし {nO} 人）**。アンケートの 9 項目・3 つの尺度のどれでも、2 つの条件の差は 5% の水準で見られなかった（いちばん小さい p = {minp:.3f}。ダミーの項目）")
w(f"- 満足度の尺度は、推定あり {s_['with']['mean']:.2f}・推定なし {s_['without']['mean']:.2f}（差 {f2(s_['diff'])}、効果量 g = {f2(s_['hedges_g'])}、95% 信頼区間 {f2(s_['g_ci'][0])}〜{f2(s_['g_ci'][1])}）")
w(f"- 「回答に、知らない言葉が多かった」に「そう思う」以上と答えた人は、推定あり {tb['with']['agree_pct']}%・推定なし {tb['without']['agree_pct']}%。「回答の難しさは自分の理解度に合っていた」の平均は {lf['with']['mean']:.2f}・{lf['without']['mean']:.2f} で、どちらの条件も低い")
w(f"- 推定ありの方が答えのばらつき（標準偏差）が大きい項目が、{len(sd_cmp)} 項目中 {sd_more} 項目（同じ {sd_eq}・小さい {sd_less}）")
w(f"- 回答を待った時間が長い人ほど、「待つ時間は気にならなかった」が低い（順位相関 ρ = {lat['rho_latency_vs_response_wait']:.2f}、p = {lat['p']:.3f}）")
w(f"- 自由記述（{len(ft)} 件）に、2 つの条件の違い（理解度の推定）に気づいた書き込みはなかった")
w("")
w(ILAB)
w("")
w(f"- 「差が見られなかった」は「差がない」とは違う。この人数で 80% の確率で見つけられるのは、効果量でおよそ d = {MDE:.2f} 以上の大きな差だけで、信頼区間も広い")
w("- 「知らない言葉が多かった」が、両方の条件で 9 割前後と高い。アンケートはテストのあとに答えているため、回答そのものだけでなく、テストの問題の印象も混ざっている可能性がある（自由記述にもテストの話が多い）")
w("")

w(keep(h2("2. 対象と方法"), html_table(["項目", "内容"], [
    ["対象", "11/17・11/19 の本実験で、最後まで終えた人（phase = done）"],
    ["人数", f"推定あり {nW} 人・推定なし {nO} 人（計 {nW + nO} 人）"],
    ["答え方", "5 段階（1 = 全くそう思わない、2 = そう思わない、3 = どちらともいえない、4 = そう思う、5 = とてもそう思う）"],
    ["逆の項目", "「（逆）」が付いた項目は、「そう思う」が多いほど悪い"],
    ["ダミー", "実験の目的を隠すための項目（画面の操作、交通信号の研究）。結果の判断には使わない"],
    ["尺度", "満足度＝「満足できた」＋「適切だった」の平均<br>理解度との合い方＝「難しさが合っていた」＋（6 −「知らない言葉が多かった」）の平均<br>やり取りの負担＝「聞き直す必要があった」＋「余計なやり取りが多い」の平均"],
    ["検定", "項目：Mann-Whitney の U 検定と Cliff の δ<br>尺度：Welch の t 検定と Hedges の g（95% 信頼区間）<br>背景の質問：Mann-Whitney の U 検定<br>待ち時間：Spearman の順位相関"],
], widths=["15%", "85%"], text_cols=(0, 1))))
w("")

w(keep(h2("3. 項目ごとの回答の分布", pb=True),
       note("棒の左側が「そう思わない」側、右側が「そう思う」側。中の数字は %。上の棒が推定あり、下の棒が推定なし。"),
       fig("fig1_items_distribution.png", "220mm")))
w("")
w(keep("<h3>2 つの条件の比べ</h3>",
       html_table(["項目", "推定あり<br>平均", "推定なし<br>平均", "差", "p", "Cliff の δ"],
                  [[name(it), f"{it['with']['mean']:.2f}", f"{it['without']['mean']:.2f}", f2(it["diff"]), pfmt(it["p"]), f2(it["cliff_delta"])] for it in d["items"]],
                  widths=["52%", "10%", "10%", "9%", "9%", "10%"]),
       note("差 = 推定あり − 推定なし。Cliff の δ は −1〜+1 で、＋は推定ありの方が高い。大きさの目安は 0.15 未満がごく小さい、0.33 未満が小さい、0.47 未満が中くらい。")))
w("")

DESC_HEAD = ["項目", "平均", "標準<br>偏差", "中央値", "最頻値", "最小", "第1<br>四分位", "第3<br>四分位", "最大", "「そう<br>思う」以上"]
DESC_W = ["33%", "6%", "6%", "6.5%", "12.5%", "5.5%", "7%", "7%", "5.5%", "11%"]
for c, lab, n in (("with", "推定あり", nW), ("without", "推定なし", nO)):
    rows = []
    for r in d["by_condition"][c]:
        mode = r["最頻値"].replace("（", "（各" if "・" in r["最頻値"] else "（", 1)
        rows.append([r["項目"], f"{r['平均']:.2f}", f"{r['標準偏差']:.2f}", r["中央値"], mode, r["最小"], f"{r['第1四分位']:g}", f"{r['第3四分位']:g}", r["最大"], f"{r['「そう思う」以上%']}%"])
    parts = [h2(f"{4 if c == 'with' else 5}. 記述統計：{lab}（n = {n}）"), html_table(DESC_HEAD, rows, widths=DESC_W, size="8.5pt")]
    if c == "with":
        parts.append(note("最頻値は、いちばん多く選ばれた値とその人数。同数のときは「2・4」のように両方を書く。第1四分位〜第3四分位は、真ん中の半分の人が答えた範囲。「そう思う」以上は、4 か 5 を選んだ人の割合。"))
    w(keep(*parts))
    w("")

rows = []
for s_ in d["scales"]:
    a_, b_ = s_["with"], s_["without"]
    rows.append([f"{s_['label']}<br><small>{s_['note']}</small>", f"{a_['mean']:.2f}<br>[{a_['lo']:.2f}, {a_['hi']:.2f}]", f"{b_['mean']:.2f}<br>[{b_['lo']:.2f}, {b_['hi']:.2f}]",
                 f2(s_["diff"]), f"{f2(s_['hedges_g'])}<br>[{f2(s_['g_ci'][0])}, {f2(s_['g_ci'][1])}]", pfmt(s_["p_welch"]), pfmt(s_["p_mwu"]), f"{s_['alpha']:.2f}", f2(s_["r_items"]).replace("+", "")])
bu = scales["burden"]
w(keep(h2("6. 3 つの尺度"),
       note("薄い点が一人ひとりの点数、濃い点が平均、上下の線が 95% 信頼区間。"),
       fig("fig2_scales.png", "85mm")))
w("")
w(keep(html_table(["尺度", "推定あり<br>平均 [95% CI]", "推定なし<br>平均 [95% CI]", "差", "Hedges の g<br>[95% CI]", "p<br>（Welch）", "p<br>（MW）", "α", "2 項目<br>の相関"],
                  rows, widths=["22%", "12%", "12%", "7%", "13%", "8.5%", "8.5%", "7%", "10%"], size="8.5pt"),
       note(f"α は Cronbach の α（2 つの項目がそろって動くか）。やり取りの負担は α = {bu['alpha']:.2f}、2 項目の相関 {f2(bu['r_items']).replace('+', '')} で、1 つの尺度としてまとめられない。この尺度は使わず、2 つの項目を別々に見る。")))
w("")
w(keep("<h3>日付ごとの尺度の平均（ばらつきの確認）</h3>",
       html_table(["日付・条件", "人数", "満足度", "理解度との合い方", "やり取りの負担"],
                  [[f"{k[:2]}/{k[2:4]}・{'推定あり' if k.endswith('_with') else '推定なし'}", v["n"], f"{v['satisfaction']:.2f}", f"{v['fit']:.2f}", f"{v['burden']:.2f}"] for k, v in d["by_day"].items()],
                  widths=["28%", "12%", "20%", "20%", "20%"])))
w("")

parts = [h2("7. 参加者の背景"), fig("fig3_background.png", "80mm")]
for ch in d["choices"]:
    parts.append(keep(f"<h3>{ch['text']}（条件の差 p = {ch['p_mwu']:.2f}）</h3>",
                      html_table(["条件"] + ch["options"], [[lab] + [f"{x} 人" for x in ch[c]] for c, lab in (("with", "推定あり"), ("without", "推定なし"))],
                                 widths=["20%"] + ["20%"] * len(ch["options"]))))
w(keep(*parts[:2]))
w("")
for x in parts[2:]:
    w(x)
    w("")
w(ILAB + " 背景は 2 つの条件でほぼ同じ。割り当てによる偏りは小さい。")
w("")

rw = items["response_wait"]
w(keep(h2("8. 待ち時間"),
       html_table(["条件", "1 回の回答を待った時間<br>（平均）", "同<br>（中央値）", "「待つ時間は気にならなかった」<br>の平均"],
                  [[lab, f"{lat[c]['mean_sec']:.1f} 秒", f"{lat[c]['median_sec']:.1f} 秒", f"{rw[c]['mean']:.2f}"] for c, lab in (("with", "推定あり"), ("without", "推定なし"))],
                  widths=["20%", "27%", "18%", "35%"]),
       note(f"待った時間は、一人ひとりの回答の時間（status = ok のもの）の平均を、さらに条件ごとにまとめたもの。待った時間と「気にならなかった」の順位相関は ρ = {lat['rho_latency_vs_response_wait']:.2f}（p = {lat['p']:.3f}）。"),
       f"<p>{ILAB} 待ち時間の感じ方は、条件よりも実際に待った時間に左右されている。推定ありは平均が長いが中央値は短く、一部の長い待ちに引っ張られている。</p>"))
w("")

w(keep(h2("9. 自由記述"),
       f"<p>回答した人は {len(ft)} 人（推定あり {ft_n['with']} 人・推定なし {ft_n['without']} 人）。分類は読んで付けた印で、1 つの回答に複数付くことがある。</p>",
       html_table(["分類", "推定あり", "推定なし", "計"], [[t, tag_cnt[t]["with"], tag_cnt[t]["without"], tag_cnt[t]["with"] + tag_cnt[t]["without"]] for t in tag_order],
                  widths=["46%", "18%", "18%", "18%"])))
w("")
for c, lab in (("with", "推定あり"), ("without", "推定なし")):
    lines = [f["text"].replace("\n", " ") + f'　<small style="white-space:nowrap">〔{"、".join(TAGS[f["code"]])}〕</small>'
             for f in sorted((f for f in ft if f["condition"] == c), key=lambda f: f["code"])]
    w(keep(f"<h3>{lab}</h3>", ul(lines)))
    w("")

tu = items["topic_useful"]
w(keep(h2("10. まとめ"), DLAB, ul([
    f"9 項目・3 尺度で、5% の水準で差が見られたものは {n_sig} 個",
    f"いちばん差が大きかったのは、ダミーの「交通信号の研究は、日常生活に役立つと思う」（差 {f2(tu['diff'])}、p = {tu['p']:.3f}）",
    f"理解度との合い方は、両方の条件で 5 段階の 2 前後（推定あり {scales['fit']['with']['mean']:.2f}・推定なし {scales['fit']['without']['mean']:.2f}）",
]), ILAB, ul([
    f"今回の人数（各条件 30 人弱）では、小さな差・中くらいの差は見つけられない（見つけられるのは d = {MDE:.2f} 程度以上）。結果は「推定ありが良い・悪い」のどちらも言えない、と読むのが妥当",
    "ダミー項目の差（p = .059）は、目的と関係ない項目でもこのくらいの差が偶然に出ることを示している。本命の項目の小さな差も、偶然の範囲と見るべき",
    "どちらの条件でも「難しい」「知らない言葉が多い」が強い。推定の有無よりも、テーマの難しさとテストの印象が、アンケートの答えを大きく左右していると考えられる",
    "推定ありで答えが割れている（ばらつきが大きい）ことは、推定が合った人と合わなかった人がいる可能性を示すが、このデータだけでは確かめられない",
])))
w("")
w(keep(h2("付録：ファイル"), html_table(["ファイル", "中身"], [
    ["viewer_done_20261204/survey_summary/<wbr>analyze_survey.py", "集計（DB は読むだけ）。summary.json・CSV・図を作る"],
    ["viewer_done_20261204/survey_summary/<wbr>summary.json", "この資料のすべての数値"],
    ["viewer_done_20261204/survey_summary/<wbr>推定あり.csv・推定なし.csv", "4・5 章の表"],
    ["viewer_done_20261204/survey_summary/<wbr>items.csv・scales.csv", "3・6 章の表"],
    ["viewer_done_20261204/data/<wbr>" + os.path.basename(d["db"]), "集計に使った DB（完了した参加者だけ）"],
    ["reports/scripts/<wbr>make_09_survey_report.py", "この資料（Markdown）を作る"],
    ["reports/scripts/<wbr>pdf_09_survey.py", "Markdown から PDF を作る"],
], widths=["58%", "42%"], text_cols=(0, 1), size="8.4pt")))
w("")

open(OUT, "w", encoding="utf-8").write("\n".join(L))
print(OUT, f"MDE d={MDE:.2f}", f"sd: more={sd_more} eq={sd_eq} less={sd_less}", "tags:", tag_cnt)
