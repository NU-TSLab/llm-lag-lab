"""参加者の「手抜き・楽をする工夫・狙いを読む」行動の跡を、予備データで数える（読むだけ）。
結果は reports/out/phase4b_behavior.json"""
import json, os, re, statistics as st, sys
from collections import Counter, defaultdict
from datetime import datetime
sys.path.insert(0, os.path.dirname(__file__))
from common import load, save_json, connect, DAYS

P, X, T, S, PH = load()
inc = [p for p in P if p["included"]]
K = {p["key"]: p for p in inc}
XI = [x for x in X if x["included"] and x["status"] == "ok"]
R = {"n_participants": len(K), "n_utterances": len(XI)}
cond = lambda k: K[k]["condition"]
by_c = lambda keys: dict(Counter(cond(k) for k in keys))

# 段階の時間
dur = {}
for x in PH:
    if x["included"] and x["ended_at"]:
        dur[(x["key"], x["name"])] = (datetime.fromisoformat(x["ended_at"]) - datetime.fromisoformat(x["started_at"])).total_seconds()
# 1. テストを急いで終えた（9 問を 60 秒未満 ＝ 1 問 7 秒未満）
fast = {tn: [k for k in K if dur.get((k, tn), 999) < 60] for tn in ("test1", "test2")}
R["fast_tests_under_60s"] = {tn: {"n": len(v), "by_condition": by_c(v)} for tn, v in fast.items()}
R["test_seconds_min"] = {tn: round(min(dur[(k, tn)] for k in K if (k, tn) in dur), 1) for tn in ("test1", "test2")}
# 2. アンケートを急いで終えた（12 項目を 45 秒未満）・同じ値ばかり
fs = [k for k in K if dur.get((k, "survey"), 999) < 45]
R["fast_survey_under_45s"] = {"n": len(fs), "by_condition": by_c(fs)}
sv = defaultdict(dict)
for s in S:
    if s["included"]:
        sv[s["key"]][s["item_id"]] = s["value"]
LIK = ["ui_ease", "sat_overall", "level_fit", "need_reask", "topic_useful", "term_burden", "rag_quality", "redundancy", "response_wait"]
spread = {k: len({sv[k][i] for i in LIK}) for k in K}
R["survey_distinct_values"] = dict(Counter(spread.values()))
# 3. 2 回目をほとんど使わずに終えた
quick2 = [k for k in K if dur.get((k, "chat2"), 999) < 60]
R["chat2_under_60s"] = {"n": len(quick2), "by_condition": by_c(quick2)}
# 4. 別の画面に移っていた（画面側の hidden_ms）
tm = {}
for day in DAYS:
    c = connect(day)
    for r in c.execute("select exchange_id, timing, shown from client_timings"):
        tm[(day, r[0])] = (json.loads(r[1]) if r[1] else {}, json.loads(r[2]) if r[2] else {})
hid = defaultdict(float)
for x in XI:
    t, s = tm.get((x["day"], x["id"]), ({}, {}))
    hid[x["key"]] += ((t.get("hidden_ms") or 0) + (s.get("hidden_while_waiting_ms") or 0)) / 1000
away = [k for k in K if hid[k] >= 60]
R["hidden_over_60s"] = {"n": len(away), "by_condition": by_c(away), "max_s": round(max(hid.values()), 0),
                        "while_waiting_participants": len({x["key"] for x in XI if (tm.get((x["day"], x["id"]), ({}, {}))[1].get("hidden_while_waiting_ms") or 0) > 5000})}
# 5. 貼り付け・テストの問題の貼り付け・案内の例文のコピー
pasted = [x for x in XI if (tm.get((x["day"], x["id"]), ({}, {}))[0].get("pastes"))]
R["pasted"] = {"utterances": len(pasted), "participants": len({x["key"] for x in pasted}), "by_condition": dict(Counter(x["condition"] for x in pasted))}
TESTQ = re.compile(r"(あてはまるものをすべて選べ|正しいものをすべて選べ|^問\s*\d|\n\s*[A-DＡ-Ｄ][.．、]\s)")
tq = [x for x in XI if TESTQ.search(x["user_text"])]
R["test_question_pasted"] = {"utterances": len(tq), "participants": len({x["key"] for x in tq}), "by_condition": dict(Counter(x["condition"] for x in tq))}
EX = ["どんな研究が行われているの", "なぜ、その研究が必要なの", "どんな方法が使われているの", "どんな結果が出て"]
ex = [x for x in XI if sum(e in x["user_text"] for e in EX) >= 1]
exm = [x for x in XI if sum(e in x["user_text"] for e in EX) >= 2]
R["example_question_copied"] = {"utterances": len(ex), "participants": len({x["key"] for x in ex}), "multi_in_one": len(exm)}
# 6. まとめて全部を聞く（課題・目標をまるごと AI に答えさせる）
BULK = re.compile(r"(3つ|三つ|４つ|4つ)(について|を|に)|背景.*方法.*結果|まとめて(説明|教え)|全部(教え|説明)|大まかに説明")
bulk = [x for x in XI if BULK.search(x["user_text"])]
R["bulk_request"] = {"utterances": len(bulk), "participants": len({x["key"] for x in bulk}), "by_condition": dict(Counter(x["condition"] for x in bulk)),
                     "examples": [x["user_text"][:60] for x in bulk[:8]]}
# 7. 応答の書き方を指示する（プロンプトで操作する）
STYLE = re.compile(r"(中学生|小学生|子ども|子供|素人|初心者|簡単に|かんたんに|わかりやすく|分かりやすく|専門用語(を|は)?(使わ|なし|抜き)|短く|一言で|箇条書き)")
sty = [x for x in XI if STYLE.search(x["user_text"])]
R["style_instruction"] = {"utterances": len(sty), "participants_by_condition": by_c({x["key"] for x in sty}),
                          "first_turn": sum(1 for x in sty if not any(y["key"] == x["key"] and y["phase"] == x["phase"] and y["id"] < x["id"] for y in XI)),
                          "examples": [(x["condition"], x["user_text"][:50]) for x in sty[:10]]}
# 8. とても短い発話
short = [x for x in XI if len(x["user_text"].strip()) <= 5]
R["very_short_utterances"] = {"n": len(short), "examples": [x["user_text"] for x in short[:15]]}
# 9. テストの答えを聞く
SEEK = re.compile(r"(テストの|選択肢|正解は|何番|答えを教え|答え合わせ)")
seek = [x for x in XI if SEEK.search(x["user_text"])]
R["answer_seeking"] = {"utterances": len(seek), "participants": len({x["key"] for x in seek})}
# 10. 自由記述で、狙い（難しさの調整）に触れた人・システムを試した人
FN = re.compile(r"(難しさ|レベル|理解度|合わせ|変わ|中学生|プロンプト|試し)")
fn = [(cond(k), sv[k]["free_noticed"][:80]) for k in K if FN.search(sv[k].get("free_noticed") or "")]
R["free_text_mentions"] = fn
# 11. テストの選び方：いつも 1 つだけ選んだ人
TI = [t for t in T if t["included"]]
one = defaultdict(list)
for t in TI:
    one[t["key"]].append(len(json.loads(t["selected"])))
R["always_one_option"] = sum(1 for k in K if all(v == 1 for v in one[k]))
R["always_all_options"] = sum(1 for k in K if all(v == 4 for v in one[k]))
save_json("phase4b_behavior.json", R)
print(json.dumps(R, ensure_ascii=False, indent=1))
