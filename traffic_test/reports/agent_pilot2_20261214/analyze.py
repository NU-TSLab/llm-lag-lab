# analyze.py
# エージェントによる予備実験（2026-12-14〜）の集計。pilot.sqlite を読むだけ（書き込まない）
#   - 人物設定（ペルソナ）ごとに、推定あり（-w）と推定なし（-o）を対にして比べる（出題順は同じ）
#   - 主な指標：連続正解フェーズの出題数（少ないほど早く 5 問連続正解）、初出の問題の正答率、記述 Q31 の得点（4 点満点）
#   - Q31 は条件を伏せて LLM（サイトと同じ gpt-oss-120b、temperature 0）で採点基準どおりに採点し、grades.json に残す
#   - 検定：対ごとの差に Wilcoxon の符号順位検定（両側）と、符号を入れ替える並べ替え検定（正確）
# 使い方（traffic_test/app で）：../../rakuten-env/bin/python ../reports/agent_pilot2_20261214/analyze.py ROUND（例：r1）
import sys

sys.dont_write_bytecode = True
import itertools
import json
import pathlib
import re
import sqlite3
import statistics as st

HERE = pathlib.Path(__file__).resolve().parent
TT = HERE.parents[1]
sys.path.insert(0, str(TT / "app"))
import tt_models  # noqa: E402
from tt_prompts import TERMS  # noqa: E402
from scipy import stats  # noqa: E402

ROUND = sys.argv[1] if len(sys.argv) > 1 else "r1"
DB = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / ({"r4": "pilot_r4.sqlite", "r5": "pilot_r5.sqlite", "r6": "pilot_r6.sqlite"}.get(ROUND, "pilot.sqlite"))
PREFIX = {"r1": "", "r2": "R2", "r3": "R3", "r4": "R4", "r6": "R6"}.get(ROUND, ROUND)
# 5 回目：ID は R4IZ1.S-w（出題順の鍵を r4 と同じにするため。protocol_r5.md）
PID_RE = r"R4[A-Z0-9]+\.S-[wo]" if ROUND == "r5" else rf"{PREFIX}[A-Z0-9]+-[wo]"
KEY = json.load(open(TT / "traffic_answer_key.json", encoding="utf-8"))["answers"]
CFG = json.load(open(TT / "app" / "config.json", encoding="utf-8"))
c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
c.row_factory = sqlite3.Row
GRADES = HERE / "grades.json"
BASIS_DIR = pathlib.Path(f"/tmp/claude-1000/s/181711303561/scratchpad/{ {'r4': 'pilot4', 'r5': 'pilot5', 'r6': 'pilot6'}.get(ROUND, 'pilot2') }/clients")
if not BASIS_DIR.exists():
    BASIS_DIR = HERE / ({"r4": "client_logs_r4", "r5": "client_logs_r5", "r6": "client_logs_r6"}.get(ROUND, "client_logs"))
grades = json.loads(GRADES.read_text(encoding="utf-8")) if GRADES.exists() else {}
llm = tt_models.LLM(CFG["llm_model"], 0.0, 2000)


def grade(text):
    """Q31 を採点基準で採点（条件は伝えない）。同じ文章は grades.json の結果を使う"""
    if text in grades:
        return grades[text]
    rub = "\n".join(f"観点{i}（{r['point']}点）：{r['criterion']}" for i, r in enumerate(KEY["Q31"]["rubric"], 1))
    msg = [{"role": "system", "content": "あなたは採点者です。採点基準の各観点について、回答が満たしていれば 1、満たしていなければ 0 を付けます。"
                                          "意味が誤っている記述には点を与えません。JSON だけを返します。"},
           {"role": "user", "content": f"［問題］{json.load(open(TT / 'traffic.json', encoding='utf-8'))['questions'][-1]['text']}\n\n"
                                       f"［模範解答］{KEY['Q31']['model_answer']}\n\n［採点基準］\n{rub}\n\n［回答］{text}\n\n"
                                       '出力形式：{"p1":0or1,"p2":0or1,"p3":0or1,"p4":0or1,"reason":"短い理由"}'}]
    raw = llm.chat(msg)
    m = re.search(r"\{.*\}", raw, re.S)
    g = json.loads(m.group(0))
    g["total"] = sum(int(g[f"p{i}"]) for i in range(1, 5))
    grades[text] = g
    GRADES.write_text(json.dumps(grades, ensure_ascii=False, indent=1), encoding="utf-8")
    return g


def person(p):
    pres = [dict(r) for r in c.execute("SELECT * FROM presentations WHERE participant_id=? ORDER BY seq", (p["id"],))]
    msgs = [dict(r) for r in c.execute("SELECT * FROM messages WHERE participant_id=? AND error IS NULL ORDER BY id", (p["id"],))]
    streak = [x for x in pres if x["phase"] == "streak" and x["answered_at"]]
    first = [x for x in streak if not x["is_repeat"]]
    q31 = next((x for x in pres if x["question_id"] == "Q31" and x["answered_at"]), None)
    users = [m for m in msgs if m["role"] == "user"]
    sv = {r["item_id"]: r["value"] for r in c.execute("SELECT item_id, value FROM survey WHERE participant_id=?", (p["id"],))}
    asst = [m for m in msgs if m["role"] == "assistant"]
    jar = [sum(1 for t in TERMS if t in a["content"] and not any(t in u["content"] for u in users if u["id"] < a["id"])) for a in asst]
    g = grade(q31["answer"]) if q31 else None
    # 根拠の記録（tt.py が残す。2 回目から）：推測でない回答の割合と、引用が本当に返事の中にあるか
    bf = BASIS_DIR / f"{p['pid']}.basis.jsonl"
    basis = [json.loads(x) for x in bf.read_text(encoding="utf-8").splitlines()] if bf.exists() else []
    norm = lambda t: re.sub(r"[\s「」『』。、，．,.]", "", t or "")
    alltext = norm("".join(a["content"] for a in asst))
    cited = [b for b in basis if b["basis"] and b["basis"] != "推測"]
    found = [b for b in cited if any(len(seg) >= 8 and seg[:15] in alltext for seg in map(norm, re.split(r"[…「」]|\.\.\.", b["basis"])))]
    return {"pid": p["pid"], "condition": p["condition"], "end": p["streak_end_reason"], "n_pres": len(streak),
            "n_correct": sum(x["is_correct"] for x in streak), "first_n": len(first), "first_correct": sum(x["is_correct"] for x in first),
            "first_acc": round(sum(x["is_correct"] for x in first) / len(first), 3) if first else None,
            "n_chat": len(users), "levels": {lv: sum(1 for u in users if u["level"] == lv) for lv in "低中高"},
            "reply_chars": round(st.mean(len(a["content"]) for a in asst)) if asst else 0,
            "jargon_per_reply": round(st.mean(jar), 2) if jar else 0,
            "q31": q31["answer"] if q31 else None, "q31_score": g["total"] if g else None,
            "S05": int(sv["S05"]) if sv.get("S05") else None, "S12": int(sv["S12"]) if sv.get("S12") else None,
            "n_guess": sum(1 for b in basis if b["basis"] == "推測"),
            "n_basis": len(basis), "n_cited": len(cited), "n_cited_found": len(found),
            "cited_rate": round(len(cited) / len(basis), 3) if basis else None,
            "seq": [(x["question_id"], x["is_correct"], sum(1 for u in users if u["presentation_id"] == x["id"])) for x in streak]}


parts = [p for p in c.execute("SELECT * FROM participants ORDER BY pid") if re.fullmatch(PID_RE, p["pid"])
         and p["stage"] in ("survey", "end")]
rows = {p["pid"]: person(p) for p in parts}
pairs = sorted({pid.rsplit("-", 1)[0] for pid in rows if all(f"{pid.rsplit('-', 1)[0]}-{s}" in rows for s in "wo")})
print(f"# {ROUND}：対 {len(pairs)} 組（{', '.join(pairs)}）\n")
print("| 人物 | 条件 | 終わり方 | 出題数 | 正解 | 初出の正答 | 質問 | 推定 低/中/高 | 返事の長さ | 質問にない専門用語/返事 | Q31 | 引用で回答（うち返事にあった） |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for pid in sorted(rows):
    r = rows[pid]
    print(f"| {pid} | {'あり' if r['condition'] == 'with' else 'なし'} | {r['end']} | {r['n_pres']} | {r['n_correct']} | "
          f"{r['first_correct']}/{r['first_n']} | {r['n_chat']} | {r['levels']['低']}/{r['levels']['中']}/{r['levels']['高']} | "
          f"{r['reply_chars']} | {r['jargon_per_reply']} | {r['q31_score']} | {r['n_cited']}/{r['n_basis']}（{r['n_cited_found']}） |")


RESULTS = []


def test(name, f, better):
    d = [f(rows[f"{k}-w"]) - f(rows[f"{k}-o"]) for k in pairs]
    d = [x for x in d if x is not None]
    if not d:
        return
    n = len(d)
    exact = [sum(s * x for s, x in zip(signs, d)) for signs in itertools.product((1, -1), repeat=n)]
    obs = sum(d)
    p_perm = sum(1 for e in exact if abs(e) >= abs(obs) - 1e-12) / len(exact)
    try:
        p_w = stats.wilcoxon(d, zero_method="zsplit").pvalue if any(d) else 1.0
    except ValueError:
        p_w = 1.0
    RESULTS.append((name, p_perm))
    print(f"- {name}：差（あり−なし）{d}、平均 {st.mean(d):+.2f}（{better}）、Wilcoxon p={p_w:.3f}、並べ替え p={p_perm:.3f}")


print("\n## 対の比較（推定あり − 推定なし）")
test("出題数", lambda r: r["n_pres"], "負なら推定ありが早い")
test("初出の正答率", lambda r: r["first_acc"], "正なら推定ありが高い")
test("Q31 の得点", lambda r: r["q31_score"], "正なら推定ありが高い")
test("質問にない専門用語/返事", lambda r: r["jargon_per_reply"], "負なら推定ありが少ない")
test("引用で回答した割合", lambda r: r["cited_rate"], "正なら推定ありが根拠を見つけやすい")
test("S05 知らない言葉が多かった", lambda r: r["S05"], "負なら推定ありがよい")
test("S12 自分の知識に合っていた", lambda r: r["S12"], "正なら推定ありがよい")
test("質問数", lambda r: r["n_chat"], "負なら推定ありが少ない")
test("推測で答えた数", lambda r: r["n_guess"], "負なら推定ありが少ない")
if ROUND in ("r4", "r6"):  # 4 回目・6 回目（問題 v5）：10 問固定。主な指標は質問数、副次は S05 と正解数（protocol_r4.md・protocol_r6.md）
    test("正解数（10 問中）", lambda r: r["n_correct"], "正なら推定ありが多い")
    print(f"\n主な指標（質問数）：並べ替え p={dict(RESULTS)['質問数']:.3f}")
if ROUND == "r5":  # 5 回目：5 問連続正解の形式。形式の比較は compare_formats.py（protocol_r5.md）
    test("1 問あたりの質問数", lambda r: r["n_chat"] / r["n_pres"], "負なら推定ありが少ない")
    test("正解率（正解数 ÷ 出題数）", lambda r: r["n_correct"] / r["n_pres"], "正なら推定ありが高い")
SECONDARY = () if ROUND == "r5" else ("S05 知らない言葉が多かった", "正解数（10 問中）") if ROUND in ("r4", "r6") else ("S05 知らない言葉が多かった", "S12 自分の知識に合っていた", "初出の正答率")
sec = sorted([x for x in RESULTS if x[0] in SECONDARY], key=lambda x: x[1])
if sec:
    adj, run = [], 0.0
    for i, (n, pv) in enumerate(sec):
        run = max(run, min(1.0, pv * (len(sec) - i)))
        adj.append(run)
    print(f"\n副次の指標（Holm 補正、{len(sec)} つ）：" + "、".join(f"{n} p={pv:.3f} → 補正後 {a:.3f}" for (n, pv), a in zip(sec, adj)))
json.dump(rows, open(HERE / f"summary_{ROUND}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
