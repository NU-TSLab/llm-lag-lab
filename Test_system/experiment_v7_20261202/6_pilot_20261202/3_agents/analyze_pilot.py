"""エージェント 10 人の予備実験の集計（2026-12-02）→ summary.txt
- pilot.db（確認用アプリ 5053 の DB）だけを読む
- 確かめること：データが欠けずに残るか／推定の分布と、一度出てきた語の除去がどれだけ効いたか／応答時間／範囲外・断りの扱い／
  条件ごとのテスト・アンケート（仮説の検定の形で集計できるか。エージェントなので仮説の証拠にはならない）
- 使い方（Test_system で）：../rakuten-env/bin/python experiment_v7_20261202/6_pilot_20261202/3_agents/analyze_pilot.py"""
import collections
import json
import os
import sqlite3
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
OOS = "その内容は、このチャットボットの資料（自動車の流れをよくする交通信号の研究）には含まれていないため、お答えできません。"
c = sqlite3.connect(os.path.join(HERE, "pilot.db"))
c.row_factory = sqlite3.Row
out = []
P = c.execute("SELECT p.*, s.student_id FROM participants p LEFT JOIN student_ids s ON s.participant_id = p.id ORDER BY p.id").fetchall()
out.append(f"■ 参加者 {len(P)} 人：" + "、".join(f"{p['student_id']}={p['code']}（{'あり' if p['condition'] == 'with' else 'なし'}・{p['phase']}）" for p in P))

# 1. データが残っているか
out.append("\n■ 1. データの記録")
for t in ("participants", "phases", "exchanges", "test_answers", "survey_answers", "client_timings", "student_ids", "events"):
    out.append(f"  {t}: {c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]} 行")
miss = c.execute("SELECT COUNT(*) FROM exchanges WHERE status = 'ok' AND (comprehension IS NULL OR estimation_trace IS NULL)").fetchone()[0]
err = c.execute("SELECT COUNT(*) FROM exchanges WHERE status != 'ok'").fetchone()[0]
out.append(f"  回答のうち推定の記録がないもの {miss}、エラー・応答待ちのまま {err}")
for p in P:
    ph = {r["name"]: r for r in c.execute("SELECT * FROM phases WHERE participant_id = ?", (p["id"],))}
    n = {k: c.execute("SELECT COUNT(*) FROM exchanges WHERE participant_id = ? AND phase = ? AND status = 'ok'", (p["id"], k)).fetchone()[0]
         for k in ("chat1", "chat2")}
    dur = {}
    for k in ("chat1", "chat2"):
        if k in ph and ph[k]["ended_at"]:
            from datetime import datetime
            dur[k] = round((datetime.fromisoformat(ph[k]["ended_at"]) - datetime.fromisoformat(ph[k]["started_at"])).total_seconds() / 60, 1)
    out.append(f"  {p['code']}：質問 1回目 {n['chat1']}（{dur.get('chat1')} 分、終わり方 {ph.get('chat1')['end_reason'] if 'chat1' in ph else None}）"
               f"・2回目 {n['chat2']}（{dur.get('chat2')} 分）")

# 2. 推定
ex = c.execute("SELECT e.*, p.condition, p.code FROM exchanges e JOIN participants p ON p.id = e.participant_id WHERE e.status = 'ok' ORDER BY e.id").fetchall()
out.append(f"\n■ 2. 理解度の推定（回答 {len(ex)} 件）")
cnt = collections.Counter(e["comprehension"] for e in ex)
out.append("  全体：" + "、".join(f"{lv} {cnt[lv]}（{cnt[lv] / len(ex):.0%}）" for lv in "低中高"))
for ph in ("chat1", "chat2"):
    cc = collections.Counter(e["comprehension"] for e in ex if e["phase"] == ph)
    out.append(f"  {ph}：" + "、".join(f"{lv} {cc[lv]}" for lv in "低中高"))
changed, excl_n, terms = [], 0, collections.Counter()
for e in ex:
    tr = json.loads(e["estimation_trace"])
    sp = tr["specialized"]
    ctx = sp.get("context") or {}
    if ctx.get("excluded"):
        excl_n += 1
        for x in ctx["excluded"]:
            terms[(x["term"], x["reason"])] += 1
        before = tr["classification"]["reference"]
        # 除かなかった場合の判定（同じ文章難易度、除く前の専門語彙）
        s, v0 = e["sentence_score"], ctx["score_without_context"]
        lv0 = "低" if (s <= 1.5 and 0 <= v0 <= 1) else ("高" if (s > 2.4 or v0 >= 2) else "中")
        if lv0 != e["comprehension"]:
            changed.append((e["code"], e["phase"], e["user_text"][:50], lv0, e["comprehension"], v0, e["vocab_score"], s))
out.append(f"  一度出てきた語・意味を尋ねた語を除いた発話：{excl_n}/{len(ex)}。そのうち推定が変わったもの：{len(changed)}")
for x in changed:
    out.append(f"    {x[0]} {x[1]}「{x[2]}」 {x[3]} → {x[4]}（専門語彙 {x[5]} → {x[6]}、文章 {x[7]:.2f}）")
out.append("  よく除かれた語：" + "、".join(f"{t}（{r}）×{n}" for (t, r), n in terms.most_common(12)))
hi = [e for e in ex if e["comprehension"] == "高"]
out.append(f"  「高」と推定した発話（{len(hi)} 件。初学者の設定なので、多ければ推定の問題）")
for e in hi[:12]:
    out.append(f"    {e['code']} 文章 {e['sentence_score']:.2f} 専門 {e['vocab_score']}「{e['user_text'][:60]}」")

# 3. 応答時間・範囲外・断り
out.append("\n■ 3. 応答")
lat = sorted(e["latency_ms"] / 1000 for e in ex)
out.append(f"  応答時間：中央値 {statistics.median(lat):.1f} 秒、90% {lat[int(len(lat) * .9)]:.1f} 秒、最長 {lat[-1]:.1f} 秒、1分超 {sum(x > 60 for x in lat)}/{len(lat)}")
for cond in ("with", "without"):
    l2 = [e["latency_ms"] / 1000 for e in ex if e["condition"] == cond]
    out.append(f"    {'あり' if cond == 'with' else 'なし'}：中央値 {statistics.median(l2):.1f} 秒")
oos = [e for e in ex if OOS in (e["assistant_text"] or "")]
out.append(f"  範囲外の一文で答えた：{len(oos)} 件")
for e in oos:
    out.append(f"    {e['code']}「{e['user_text'][:60]}」")
retry = []
for e in ex:
    tr = json.loads(e["estimation_trace"])
    ck = tr.get("v10_check") or {}
    if ck.get("refusal_retried") or ck.get("number_retried") or ck.get("out_of_scope_rechecked"):
        retry.append((e["code"], e["user_text"][:40], {k: v for k, v in ck.items() if k in ("refusal_retried", "number_retried", "out_of_scope_rechecked", "still_refused", "still_out_of_scope") and v}))
out.append(f"  作り直し：{len(retry)} 件")
for x in retry[:15]:
    out.append(f"    {x[0]}「{x[1]}」 {x[2]}")

# 4. 条件ごとのテスト・アンケート
out.append("\n■ 4. 条件ごと（エージェントなので仮説の証拠ではない。集計の形の確認）")
for t in ("test1", "test2"):
    for cond in ("with", "without"):
        r = c.execute("SELECT AVG(a.exact), AVG(a.partial), COUNT(DISTINCT a.participant_id) FROM test_answers a JOIN participants p ON p.id = a.participant_id "
                      "WHERE a.test_name = ? AND p.condition = ?", (t, cond)).fetchone()
        if r[2]:
            out.append(f"  {t} {'あり' if cond == 'with' else 'なし'}（{r[2]} 人）：完全正答率 {r[0]:.2f}、部分点 {r[1]:.2f}")
    by = c.execute("SELECT a.difficulty, p.condition, AVG(a.exact) FROM test_answers a JOIN participants p ON p.id = a.participant_id "
                   "WHERE a.test_name = ? GROUP BY 1, 2", (t,)).fetchall()
    if by:
        out.append("    難易度別の完全正答率：" + "、".join(f"{r[0]}・{'あり' if r[1] == 'with' else 'なし'} {r[2]:.2f}" for r in by))
items = [r[0] for r in c.execute("SELECT DISTINCT item_id FROM survey_answers WHERE item_id NOT IN ('free_noticed','ai_usage','prior_knowledge')")]
for it in items:
    vals = {cond: [int(r[0]) for r in c.execute("SELECT s.value FROM survey_answers s JOIN participants p ON p.id = s.participant_id "
                                                "WHERE s.item_id = ? AND p.condition = ? AND s.value != ''", (it, cond))] for cond in ("with", "without")}
    if vals["with"] and vals["without"]:
        out.append(f"  アンケート {it}：あり {statistics.mean(vals['with']):.1f} / なし {statistics.mean(vals['without']):.1f}")
for cond in ("with", "without"):
    ws = [e for e in ex if e["condition"] == cond]
    if ws:
        L = statistics.mean(len(e["assistant_text"]) for e in ws)
        out.append(f"  回答の文字数（{'あり' if cond == 'with' else 'なし'}）：平均 {L:.0f}")
for r in c.execute("SELECT p.code, s.value FROM survey_answers s JOIN participants p ON p.id = s.participant_id WHERE s.item_id = 'free_noticed' AND s.value != ''"):
    out.append(f"  自由記述 {r[0]}：{r[1][:120]}")
text = "\n".join(out)
open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8").write(text + "\n")
print(text)
