# 「語がない」を分ける方式（A）と、意味を尋ねる語だけ除く方式（B）の比較（LLM は使わない。6:4 の規則で判定）
#   A = 応答の語・意味を尋ねる語を除く（EXP_CONTEXT_MODE=all）。専門用語を使っていたのに全部除かれた場合は「手がかりなし」とし、
#       文章難易度だけで判定（1 → 低、2 → 中、3 → 高）。専門用語がもともとない（一般語だけ・語なし）の場合は今まで通り 0
#   B = 意味を尋ねる語だけ除く（EXP_CONTEXT_MODE=asked）
#   参考：off（補正なし）、all（v5 の既定）
# 検証 1：実験 DB の対話（読み取り専用・immutable）の各時点の後に、想定の理解度が分かっている確認用の質問 142 問をつなげて判定
# 検証 2：実験 DB の実際の発話 71 件（参加者はすべて初学者）の判定の分布
import sys, json, sqlite3, collections, statistics as st
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main"); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/Test_system")
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/20261109_difficulty_rebuild/scripts")
from dotenv import load_dotenv; load_dotenv("/home/ts-lab/LLM/LLM_Main/.env", override=True)
from embedding_utils import PlamoEmbedder
import estimation_v2 as ev, estimation_context as ec, eval_sets
OUT = "/home/ts-lab/LLM/LLM_Main/20261110_context_vocab/out"
V = ev.VocabScorer(PlamoEmbedder())
w64 = lambda s, v: "低" if 0.6 * s + 0.4 * v < 1 else ("中" if 0.6 * s + 0.4 * v < 2 else "高")
S_ONLY = {1.0: "低", 2.0: "中", 3.0: "高"}

def judge(method, s, sp, q, h):
    if method == "off":
        return w64(s, sp["score"]), sp["score"]
    if method == "B":
        r = ec.apply(sp, q, h, exclude_echo=False); return w64(s, r["score"]), r["score"]
    r = ec.apply(sp, q, h, exclude_echo=True)
    if method == "A":
        had_terms = any((t.get("value") or 0) > 0 for t in sp["terms"])
        kept_pos = any((t.get("value") or 0) > 0 and not t.get("context_excluded") for t in r["terms"])
        if had_terms and not kept_pos:
            return S_ONLY[s], None   # 手がかりなし → 文章難易度だけ
    return w64(s, r["score"]), r["score"]

METHODS = ["off", "all", "A", "B"]
Q = json.load(open("/home/ts-lab/LLM/LLM_Main/20261109_verification/data/check_questions.json", encoding="utf-8"))
probes = [(lv, q) for lv in ("低", "中", "高") for q in Q[lv]] + [("低", q) for q in eval_sets.A_BASIC] \
         + [("中", q) for q in eval_sets.B_MID] + [("高", q) for q in eval_sets.C_EXPERT]
P = [(lv, q, ev.sentence_trace(q)["score"], V.trace(q)[1]) for lv, q in probes]

c = sqlite3.connect("file:/home/ts-lab/LLM/LLM_Main/Test_system/instance/experiment.db?mode=ro&immutable=1", uri=True)
rows = c.execute("SELECT participant_id, phase, user_text, assistant_text FROM exchanges ORDER BY participant_id, phase, id").fetchall()
contexts, hist, real = [[]], collections.defaultdict(list), []
for pid, phase, u, a in rows:
    h = hist[(pid, phase)]
    s = ev.sentence_trace(u)["score"]; sp = V.trace(u)[1]
    real.append({m: judge(m, s, sp, u, h + [{"role": "user", "content": u}])[0] for m in METHODS})
    h += [{"role": "user", "content": u}, {"role": "assistant", "content": a or ""}]
    contexts.append(list(h))

res = {m: collections.defaultdict(collections.Counter) for m in METHODS}
echo_hit = collections.Counter()
for ctx in contexts:
    for lv, q, s, sp in P:
        h = ctx + [{"role": "user", "content": q}]
        for m in METHODS:
            res[m][lv][judge(m, s, sp, q, h)[0]] += 1
        if any(e["reason"] == "echo" for e in ec.apply(sp, q, h)["context"]["excluded"]): echo_hit[lv] += 1
lines = [f"検証 1：対話の時点 {len(contexts)}（最初の質問を含む）× 確認用の質問 {len(P)} 問 = {len(contexts) * len(P)} 通り",
         "  応答の語のくり返しがあった割合：" + "、".join(f"想定{lv} {echo_hit[lv] / (len(contexts) * sum(p[0] == lv for p in P)):.0%}" for lv in "低中高")]
for m in METHODS:
    r = res[m]; n = sum(sum(x.values()) for x in r.values()); acc = sum(r[lv][lv] for lv in r) / n
    rec = {lv: r[lv][lv] / sum(r[lv].values()) for lv in "低中高"}
    lines.append(f"  {m}: 一致 {acc:.1%}（低 {rec['低']:.0%}・中 {rec['中']:.0%}・高 {rec['高']:.0%}）  "
                 + "  ".join(f"想定{lv} → 低{r[lv]['低']}/中{r[lv]['中']}/高{r[lv]['高']}" for lv in "低中高"))
lines.append(f"検証 2：実験 DB の実際の発話 {len(real)} 件（参加者は全員初学者）")
for m in METHODS:
    lines.append(f"  {m}: {dict(collections.Counter(x[m] for x in real))}")
txt = "\n".join(lines); print(txt)
open(f"{OUT}/compare_methods.txt", "w", encoding="utf-8").write(txt)
# 実際の発話で「高」になったもの
hist = collections.defaultdict(list)
print("実際の発話で A か B が「高」にしたもの:")
for (pid, phase, u, a), x in zip(rows, real):
    if "高" in (x["A"], x["B"]):
        print(f"  off {x['off']}・all {x['all']}・A {x['A']}・B {x['B']}  s={ev.sentence_trace(u)['score']:g}  {u}")
