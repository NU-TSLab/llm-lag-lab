"""アンケートの数値の「根拠」になる、実際の会話のやり取りを抜き出す資料（reports/10_アンケート結果の根拠となる応答.md）を作る（2026-12-04）。
- DB は viewer_done_20261204/data/done_*.db（いちばん新しいもの）を読み取り専用で開く。LLM は呼ばない
- 対象は excluded = 0・is_test = 0 の参加者の、status = ok のやり取り（アンケートの集計と同じ 56 人）
- 数値はすべてこのスクリプトで計算する。抜き出す例は、下の EX に書いた発話の id（DB の exchanges.id）
- 専門用語の数は、下の TERMS（この研究室の資料によく出る言葉）が回答に何回出るかで数える簡単な目安
- 出力：reports/10_アンケート結果の根拠となる応答.md と reports/out/evidence_10.json
使い方：Test_system で ../rakuten-env/bin/python reports/scripts/make_10_evidence.py
"""
import difflib, glob, json, os, re, sqlite3, statistics as st
from collections import Counter, defaultdict
from scipy import stats

TS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB = sorted(glob.glob(os.path.join(TS, "viewer_done_20261204", "data", "done_*.db")))[-1]
OUT = os.path.join(TS, "reports", "10_アンケート結果の根拠となる応答.md")
OUTJ = os.path.join(TS, "reports", "out", "evidence_10.json")

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True); con.row_factory = sqlite3.Row
P = {r["id"]: dict(r) for r in con.execute("SELECT id, code, condition FROM participants WHERE excluded = 0 AND is_test = 0")}
X = [dict(r) for r in con.execute("SELECT * FROM exchanges WHERE status = 'ok' ORDER BY participant_id, id") if r["participant_id"] in P]
A = defaultdict(dict)
for r in con.execute("SELECT participant_id, item_id, value FROM survey_answers"):
    A[r[0]][r[1]] = r[2]
con.close()
XID = {x["id"]: x for x in X}
COND = ("with", "without"); LAB = {"with": "推定あり", "without": "推定なし"}
by = defaultdict(list)
for x in X:
    by[x["participant_id"]].append(x)
cond_of = lambda x: P[x["participant_id"]]["condition"]
people = {c: [p for p in P if P[p]["condition"] == c] for c in COND}

TERMS = ["オフセット", "スプリット", "サイクル長", "遺伝的アルゴリズム", "GA", "DQN", "ATT", "平均旅行時間", "個体", "突然変異", "交叉",
         "強化学習", "CNN", "LSTM", "滞留長", "需要率", "近傍探索", "分解能", "エージェント", "報酬", "Q値", "Q 値", "世代", "適合度",
         "評価値", "シミュレーション", "パラメータ", "系統制御", "ε"]
n_terms = lambda t: sum(t.count(k) for k in TERMS)
DEFQ = re.compile(r"(とは|って何|ってなに|ってどういう|どういう意味|の意味|とはなん|とは何|ってなん)")
EASYQ = re.compile(r"(わかりやすく|分かりやすく|簡単に|かんたんに|噛み砕|かみくだ|やさしく|易しく|中学生|小学生|もっと|もう少し|具体的に|具体例|例えば|たとえば|わからない|分からない|わかりません|分かりません|難しい)")
TESTQ = re.compile(r"(問[1-9１-９]|テスト|問題|正解|答え)")
R = {}

# ---- 1. 回答に出てくる専門用語（推定の段階ごと） ----
R["terms"] = {}
for c in COND:
    R["terms"][c] = {}
    for lv in ("低", "中", "高", None):
        xs = [x for x in X if cond_of(x) == c and (lv is None or x["comprehension"] == lv)]
        R["terms"][c][lv or "全体"] = {"n": len(xs), "terms_mean": round(st.mean(n_terms(x["assistant_text"]) for x in xs), 1),
                                       "zero_share": round(100 * sum(n_terms(x["assistant_text"]) == 0 for x in xs) / len(xs)),
                                       "len_median": st.median(len(x["assistant_text"]) for x in xs)}

# ---- 2. 言葉の意味を聞いた・分かりやすくと頼んだ発話（一人あたりの割合） ----
def rate(pat, c):
    v = [sum(bool(pat.search(x["user_text"])) for x in by[p]) / len(by[p]) for p in people[c] if by[p]]
    return v
R["ask"] = {}
for name, pat in (("def", DEFQ), ("easy", EASYQ), ("test", TESTQ)):
    R["ask"][name] = {}
    for c in COND:
        v = rate(pat, c)
        R["ask"][name][c] = {"turns": sum(bool(pat.search(x["user_text"])) for x in X if cond_of(x) == c),
                             "of": sum(1 for x in X if cond_of(x) == c), "mean_pct": round(100 * st.mean(v), 1),
                             "people": sum(x > 0 for x in v), "n": len(v)}
    R["ask"][name]["p_mwu"] = round(stats.mannwhitneyu(rate(pat, "with"), rate(pat, "without")).pvalue, 3)

# 前の回答に出た言葉を、次の発話で「〜とは？」と聞いた回数
chain = Counter()
for p, xs in by.items():
    for a, b in zip(xs, xs[1:]):
        m = re.search(r"^[「『]?(.{2,20}?)[」』]?(?:とは|って何|ってなに|ってどういう|の意味|とはなん|ってなん)", b["user_text"].strip())
        if m and m.group(1) in a["assistant_text"]:
            chain[P[p]["condition"]] += 1
R["chain"] = dict(chain)

# ---- 3. ほぼ同じ回答（同じ人の、3つ前までの回答と比べて文字の一致率 0.5 超） ----
sims = []
for p, xs in by.items():
    for i in range(1, len(xs)):
        for j in range(max(0, i - 3), i):
            r = difflib.SequenceMatcher(None, xs[j]["assistant_text"], xs[i]["assistant_text"]).ratio()
            if r > 0.5:
                sims.append({"ratio": round(r, 2), "code": P[p]["code"], "condition": P[p]["condition"], "a": xs[j]["id"], "b": xs[i]["id"]})
R["similar"] = sorted(sims, key=lambda s: -s["ratio"])
R["similar_count"] = dict(Counter(s["condition"] for s in sims))

# ---- 4. 待ち時間 ----
def proc(x):
    t = json.loads(x["model_meta"] or "{}").get("timings_sec", {})
    return sum(v for k, v in t.items() if k != "total")
R["wait"] = {}
for day in ("1117", "1119"):
    for c in COND:
        xs = [x for x in X if cond_of(x) == c and P[x["participant_id"]]["code"].startswith(day)]
        lat = [x["latency_ms"] / 1000 for x in xs]
        R["wait"][f"{day}_{c}"] = {"n_turns": len(xs), "lat_mean": round(st.mean(lat), 1), "lat_median": round(st.median(lat), 1),
                                   "over60": sum(l > 60 for l in lat), "proc_mean": round(st.mean(proc(x) for x in xs), 1)}
per = {p: st.mean(x["latency_ms"] / 1000 for x in by[p]) for p in P if by[p]}
ps = [p for p in per if "response_wait" in A[p]]
R["wait_rho"] = [round(v, 3) for v in stats.spearmanr([per[p] for p in ps], [int(A[p]["response_wait"]) for p in ps])]
R["sat_rho_latency"] = [round(v, 3) for v in stats.spearmanr([per[p] for p in ps], [int(A[p]["sat_overall"]) for p in ps])]
R["wait_people"] = {P[p]["code"]: {"wait": int(A[p]["response_wait"]), "lat_mean": round(per[p], 1)} for p in ps}

# ---- 5. 推定ありの「難しさが合っていた」と、推定の段階の割合 ----
w = [p for p in people["with"] if by[p]]
low_share = [sum(x["comprehension"] == "低" for x in by[p]) / len(by[p]) for p in w]
R["fit_vs_low"] = [round(v, 3) for v in stats.spearmanr([int(A[p]["level_fit"]) for p in w], low_share)]
R["fit_people"] = {P[p]["code"]: {"level_fit": int(A[p]["level_fit"]), "low_pct": round(100 * s)} for p, s in zip(w, low_share)}

os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
json.dump(R, open(OUTJ, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ---------------- 資料 ----------------
def cut(t, n):
    t = t.replace("\n", " ").replace("  ", " ").strip()
    return t if len(t) <= n else t[:n] + "…（略）"


def ex(i, n=170, note="", head3=""):
    """発話 1 つを、質問と回答の組で示す"""
    x = XID[i]
    head = f"{P[x['participant_id']]['code']}（{LAB[cond_of(x)]}）・{ {'chat1': '1回目', 'chat2': '2回目'}.get(x['phase'], x['phase']) }の会話"
    meta = f"推定 {x['comprehension']}・{len(x['assistant_text'])} 字・待ち {x['latency_ms'] / 1000:.0f} 秒・専門用語 {n_terms(x['assistant_text'])} 回"
    return ((f'<div class="keep"><h3>{head3}</h3>' if head3 else "") + f'<div class="keep ex"><div class="exh">{head}　<small>{meta}</small></div>'
            f'<div class="q"><b>質問</b>{cut(x["user_text"], 120)}</div><div class="a"><b>回答</b>{cut(x["assistant_text"], n)}</div>'
            + (f'<div class="exn">{note}</div>' if note else "") + "</div>" + ("</div>" if head3 else ""))


def table(head, rows, widths):
    h = '<div class="keep"><table><colgroup>' + "".join(f'<col style="width:{x}">' for x in widths) + "</colgroup><thead><tr>"
    h += "".join(f'<th{"" if i == 0 else " class=n"}>{c}</th>' for i, c in enumerate(head)) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f'<td{"" if i == 0 else " class=n"}>{c}</td>' for i, c in enumerate(r)) + "</tr>"
    return h + "</tbody></table></div>"


DL = '<span class="lab d">データ</span>'; IL = '<span class="lab i">解釈</span>'
T = R["terms"]; K = R["ask"]; W = R["wait"]
L = []; w_ = L.append
w_("# アンケート結果の根拠となる応答（本実験 11/17・11/19）")
w_("")
w_('<p class="sub">作成：2026-12-04　｜　研究室の中だけで使う資料　｜　09_アンケート集計結果 の数値が、実際の会話のどこから来ているかを示す</p>')
w_("")
w_('<div class="keep"><h2>この資料の見方</h2>')
w_("<ul><li>対象はアンケートの集計と同じ 56 人の会話（" + f"{len(X)} 回の質問と回答）。数値はすべて DB から計算した</li>"
   "<li>例の見出しの「推定」は、システムが推定した理解度（低・中・高）。推定なしの条件でも推定は記録されているが、回答には使っていない</li>"
   "<li>「専門用語」の回数は、資料によく出る言葉（オフセット、スプリット、GA、DQN、ATT、遺伝的アルゴリズム、平均旅行時間、個体、突然変異、強化学習 など 29 語）が回答に出た回数。目安の数え方</li>"
   "<li>長い回答は途中を「…（略）」で省いた</li></ul></div>")
w_("")

# ---- 1 ----
w_(f'<div class="keep"><h2>1. 「回答に、知らない言葉が多かった」（そう思う以上：推定あり 88.9%・推定なし 96.6%）</h2>{DL}')
w_(table(["回答の種類", "回答の数", "専門用語の回数<br>（1 回答あたり）", "専門用語が<br>1 つもない回答", "回答の長さ<br>（中央値）"],
         [[f"{LAB[c]}・推定 {lv}", T[c][lv]["n"], T[c][lv]["terms_mean"], f"{T[c][lv]['zero_share']}%", f"{T[c][lv]['len_median']:g} 字"]
          for c in COND for lv in ("低", "中", "高", "全体")], ["34%", "13%", "19%", "17%", "17%"]))
w_(f"<p>言葉の意味を聞いた発話（「〜とは？」「〜って何？」など）は、一人あたり 推定あり {K['def']['with']['mean_pct']}%・推定なし {K['def']['without']['mean_pct']}%"
   f"（聞いた人は {K['def']['with']['people']}/{K['def']['with']['n']} 人・{K['def']['without']['people']}/{K['def']['without']['n']} 人、p = {K['def']['p_mwu']:.3f}）。"
   f"直前の回答に出た言葉をそのまま聞き返したのは、推定あり {R['chain'].get('with', 0)} 回・推定なし {R['chain'].get('without', 0)} 回。</p></div>")
w_("")
w_(ex(241, 200, "「GAとは？」の次に「DQNとは？」と聞くと、数式と記号（Q(s,a)、ε‑greedy、γ）が入った回答が返っている。", head3="推定なし：回答そのものに専門用語が多い"))
w_(ex(400, 200, "「分かりやすく」と頼んでも、数式が入った回答になっている。この人は自由記述に「専門用語を並べて説明するのは得意…噛み砕いて説明するのがすこし苦手そう」と書いている。"))
w_(ex(214, 170, "推定が「低」のとき、回答は「オフセット」「スプリット」を使わず、「信号が青になるタイミング」と言い換えている。", head3="推定あり：会話では専門用語を避けたが、テストで初めて出会った"))
w_(ex(105, 170, "同じく推定ありの人が、2回目の会話でテストの問題文の言葉（標準路長）の意味を聞いている。1回目の会話の回答（推定 低）には、この言葉は出ていなかった。"))
w_('<div class="keep"><p class="quote">自由記述（1117-P031・推定あり）：「AIの問答において話されたことと比較して、問題で問われたことの専門性が高く、最初の10分間の時点で概要部分しか分からないと感じた。」</p>')
w_(f"<p>{IL} 推定なしでは、回答そのものに専門用語が多い（1 回答に平均 {T['without']['全体']['terms_mean']} 回）。言葉の意味を聞く発話も多い。"
   f"推定ありでは、推定が「低」の回答の {T['with']['低']['zero_share']}% に専門用語が 1 つもない。それでも「知らない言葉が多かった」はほぼ同じくらい高い。"
   f"なお、意味を聞く発話の割合は条件で差があり（p = {K['def']['p_mwu']:.3f}）、アンケートでは出なかった違いが行動には出ている。"
   "推定ありの参加者は、会話ではなくテストの問題文で知らない言葉に出会った可能性が高い。つまり、同じ「知らない言葉が多い」でも、推定なしは「回答が難しい」、推定ありは「テストの言葉を会話で教わっていない」と、原因が違うと考えられる。</p></div>")
w_("")

# ---- 2 ----
w_(f'<div class="keep"><h2>2. 「回答の分からないところを、聞き直す必要があった」（そう思う以上：70.4%・86.2%）</h2>{DL}')
w_(f"<p>「分かりやすく」「簡単に」「具体的に」「分からない」などを含む発話は、推定あり {K['easy']['with']['turns']}/{K['easy']['with']['of']} 回・推定なし {K['easy']['without']['turns']}/{K['easy']['without']['of']} 回"
   f"（一人あたり {K['easy']['with']['mean_pct']}%・{K['easy']['without']['mean_pct']}%）。これに、上の「言葉の意味を聞いた発話」が加わる。</p></div>")
w_(ex(348, 200, "「知識がないから分かりやすく」と頼んだ回答にも、GA・ATT・個体・交叉・突然変異が出ている。"))
w_(ex(53, 200, "推定ありの例。「簡単にまとめて」に対して、専門用語を使わずにまとめている。"))
w_(f'<p>{IL} 推定なしでは「言い換えを頼む → また専門用語が出る → もう一度聞く」の繰り返しが見られる。推定ありの言い換えは平易だが、聞き直しはなくなっていない（一人あたり {K["easy"]["with"]["mean_pct"]}%）。</p>')
w_("")

# ---- 3 ----
w_(f'<div class="keep"><h2>3. 自由記述「前と同じ回答が返ってくる」（推定なしの 2 人）</h2>{DL}')
w_(f"<p>同じ人の 3 つ前までの回答と、文字の 5 割以上が一致した回答は {len(sims)} 組（推定あり {R['similar_count'].get('with', 0)}・推定なし {R['similar_count'].get('without', 0)}）。</p></div>")
w_(ex(272, 150))
w_(ex(277, 150, "「専門用語を全て解説して」のあと、「さっきの質問答えを教えて」に対して、ほぼ同じ用語集が返っている（1117-P030。自由記述に「前の質問の答えとほぼ同じ答えが返ってくる」）。"))
w_(ex(144, 150, f"1 回目の会話の最初の質問「何の研究してますか？」と、言い方を変えて聞き直したが、一致率 {next(s['ratio'] for s in sims if s['b'] == 144)} のほぼ同じ回答が返っている（1117-P022）。"))
w_(ex(84, 120, "推定ありの例。テストの問題を聞こうとして、同じ断りの文が 2 回続いた（一致率 1.00）。"))
w_(f"<p>{IL} 推定なしでは、言い方を変えて聞き直しても、同じ資料から同じ説明が返ることがある。「分からないところを聞き直しても、同じ説明が返る」ことが、聞き直しの負担を大きくしていると考えられる。</p>")
w_("")

# ---- 4 ----
w_(f'<div class="keep"><h2>4. 「待つ時間は気にならなかった」（そう思う以上：29.6%・34.5%）</h2>{DL}')
w_(table(["日付・条件", "回答の数", "待ち時間<br>（平均）", "待ち時間<br>（中央値）", "60 秒を<br>超えた回答", "システムの<br>処理時間（平均）"],
         [[f"{k[:2]}/{k[2:4]}・{LAB[k[5:]]}", v["n_turns"], f"{v['lat_mean']} 秒", f"{v['lat_median']} 秒", f"{v['over60']} 回", f"{v['proc_mean']} 秒"] for k, v in W.items()],
         ["24%", "12%", "16%", "16%", "15%", "17%"]))
wp = R["wait_people"]
w_(f"<p>一人ひとりの平均の待ち時間と「気にならなかった」の順位相関は ρ = {R['wait_rho'][0]:.2f}（p = {R['wait_rho'][1]:.3f}）。"
   f"「満足できた」とは ρ = {R['sat_rho_latency'][0]:.2f}（p = {R['sat_rho_latency'][1]:.3f}）。"
   f"例：1119-P009（推定あり）は平均 {wp['1119-P009']['lat_mean']} 秒で「気にならなかった」に 1、1119-P023（推定あり）は平均 {wp['1119-P023']['lat_mean']} 秒で 5。</p></div>")
w_(ex(409, 120, "待ち時間がいちばん長かった回答の一つ。「何もわからなかったから」と始まる質問に、113 秒かかっている。"))
w_(f"<p>{IL} 待ち時間の長さを決めていたのは、条件より日付だった。11/19 の推定ありは中央値 {W['1119_with']['lat_median']} 秒で、ほかの 3 つ（{W['1117_with']['lat_median']}〜{W['1119_without']['lat_median']} 秒）の 2 倍以上ある。"
   f"記録された処理の内訳を足しても {min(v['proc_mean'] for v in W.values())}〜{max(v['proc_mean'] for v in W.values())} 秒なので、残りは処理が始まるまでの待ち（同時に使っている人が多いときの順番待ちなど）とみられる。"
   f"また、待ち時間が長い人ほど「満足できた」も低い（ρ = {R['sat_rho_latency'][0]:.2f}）。推定ありの満足度がわずかに低かったこと（2.89 と 3.21）には、11/19 の長い待ちが関わっている可能性がある。"
   "11/19 の推定ありが長かった理由は、この記録からは分からない。</p>")
w_("")

# ---- 5 ----
w_(f'<div class="keep"><h2>5. 推定ありの「難しさが合っていた」が割れている（最頻値 1、そう思う以上 11.1%）</h2>{DL}')
fp = R["fit_people"]
hi = [k for k, v in fp.items() if v["level_fit"] >= 4]; lo = [k for k, v in fp.items() if v["level_fit"] == 1]
w_(f"<p>推定ありの 27 人で、「難しさが合っていた」と「推定が低だった回答の割合」の順位相関は ρ = {R['fit_vs_low'][0]:.2f}（p = {R['fit_vs_low'][1]:.3f}）。"
   f"「合っていた」（4）と答えた {len(hi)} 人の「低」の割合は {'・'.join(str(fp[k]['low_pct']) + '%' for k in hi)}。"
   f"「全く合っていない」（1）と答えた {len(lo)} 人は {min(fp[k]['low_pct'] for k in lo)}〜{max(fp[k]['low_pct'] for k in lo)}%。</p></div>")
w_(ex(27, 150, "推定「低」の平易な回答。この人（1117-P007）は「難しさが合っていた」に 1、自由記述に「難しかった」と書いた。10 回の質問のうち 6 回が、テストやその答えに関するものだった。"))
w_(f"<p>{IL} 平易な回答を多く受けた人も、そうでない人も、「合っていた」「合っていない」の両方にいる。ばらつきは、推定がどの段階になったかでは説明できない。"
   "テストとの組み合わせ（会話は平易でも、テストは専門的）が、評価を下げている可能性がある。</p>")
w_("")

# ---- 6 ----
w_(f'<div class="keep"><h2>6. テストの影響（自由記述のテストの話：5 件）</h2>{DL}')
w_(f"<p>会話の中で、テスト・問題・答えなどに触れた発話は、推定あり {K['test']['with']['turns']} 回（{K['test']['with']['people']} 人）・推定なし {K['test']['without']['turns']} 回（{K['test']['without']['people']} 人）。"
   "2回目の会話にテストの問題文をそのまま貼り付けた人もいる。</p></div>")
w_(ex(18, 150))
w_(ex(116, 150, "テストの問題文を貼り付けると、選択肢で答えが返っている（2回目の会話）。"))
w_(f"<p>{IL} 参加者の関心は「研究を知る」より「テストに答える」に向いていた。アンケートの「知らない言葉」「難しさ」には、会話の回答だけでなく、テストの印象が入っていると考えるのが自然。"
   "なお、会話でテストの答えが返る場合があり、テストの点数を読むときには注意が要る。</p>")
w_("")

# ---- まとめ ----
w_('<div class="keep"><h2>7. まとめ</h2><table><colgroup><col style="width:30%"><col style="width:70%"></colgroup><thead><tr><th>アンケートの数値</th><th>会話から見えた根拠</th></tr></thead><tbody>')
rows = [
    ["知らない言葉が多かった（両方 9 割前後）",
     f"推定なし：回答に専門用語が平均 {T['without']['全体']['terms_mean']} 回出て、意味を聞く発話が多い（一人あたり {K['def']['without']['mean_pct']}%）。推定あり：「低」の回答は専門用語なし（{T['with']['低']['zero_share']}%）だが、テストの言葉に会話で出会っていない"],
    ["聞き直す必要があった（7〜9 割）", "推定なしは、言い換えを頼んでも専門用語が残り、もう一度聞く。推定ありは平易だが、聞き直しは残る"],
    ["同じ回答が返ってくる（自由記述）", f"言い方を変えても、ほぼ同じ回答が返る例が {len(sims)} 組（推定なし {R['similar_count'].get('without', 0)}）"],
    ["待つ時間が気になった（ρ = −0.39）", f"11/19 の推定ありの待ちが長い（中央値 {W['1119_with']['lat_median']} 秒）。処理そのものより順番待ちが長い。待ちが長い人ほど満足度も低い（ρ = {R['sat_rho_latency'][0]:.2f}）"],
    ["推定ありで「難しさ」の評価が割れる", f"推定の段階の割合とは関係がない（ρ = {R['fit_vs_low'][0]:.2f}）。会話は平易でもテストは専門的、というずれが影響している可能性"],
]
w_("".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</tbody></table></div>")
w_("")
w_('<p class="note">数値の出どころ：reports/out/evidence_10.json（このスクリプトの計算結果）。例に使った発話は、スクリプトの中に DB の番号（exchanges.id）で書いてある。</p>')

open(OUT, "w", encoding="utf-8").write("\n".join(L))
print(OUT)
print(json.dumps({k: R[k] for k in ("terms", "ask", "chain", "similar_count", "wait", "wait_rho", "sat_rho_latency", "fit_vs_low")}, ensure_ascii=False))
