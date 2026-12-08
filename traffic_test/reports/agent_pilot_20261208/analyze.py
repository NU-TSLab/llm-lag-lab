"""予備実験（エージェント）の記録を集計する。読み取りだけ"""
import json, re, sqlite3, sys, statistics as st
sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main/traffic_test/app")
from tt_prompts import TERMS

DB = "/tmp/claude-1000/s/181711303561/scratchpad/pilot/agent_pilot.sqlite"
KEY = json.load(open("/home/ts-lab/LLM/LLM_Main/traffic_test/traffic_answer_key.json"))["answers"]
QS = {q["id"]: q for q in json.load(open("/home/ts-lab/LLM/LLM_Main/traffic_test/traffic.json"))["questions"]}
LEAK = {"Q1": [r"40\s*秒"], "Q3": [r"(?<![,，\d])900\s*台", r"660", r"810", r"(?<![,，\d])800\s*台"], "Q6": [r"30\s*秒", r"20\s*秒"],
        "Q9": [r"729"], "Q8": [], "Q2": [], "Q4": [], "Q7": []}
IMP = re.compile(r"なるほど|分かりました|わかりました|理解でき|理解した|すごい|難しい|ありがと|よく分から|ここまで")
MD = re.compile(r"\*\*|^#+ |^\s*[-・•]\s|^\s*\d+[.)．]\s|\|.*\||\\\(|\\frac|\$", re.M)
c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
parts = [p for p in c.execute("SELECT * FROM participants WHERE pid LIKE 'AG%' ORDER BY pid")]
out = {}
for p in parts:
    pid = p["id"]
    ans = {r["question_id"]: r for r in c.execute("SELECT * FROM answers WHERE participant_id=?", (pid,))}
    msgs = [dict(r) for r in c.execute("SELECT * FROM messages WHERE participant_id=? ORDER BY id", (pid,))]
    ev = [dict(r) for r in c.execute("SELECT * FROM events WHERE participant_id=? ORDER BY id", (pid,))]
    sv = {r["item_id"]: r["value"] for r in c.execute("SELECT * FROM survey WHERE participant_id=?", (pid,))}
    print(f"\n######## {p['pid']}  condition={p['condition']} stage={p['stage']}")
    correct = 0
    for qid in QS:
        a = ans.get(qid)
        k = KEY[qid].get("correct")
        ok = "" if k is None or a is None else ("○" if a["answer"] == str(k) else "×")
        correct += ok == "○"
        nu = sum(1 for m in msgs if m["question_id"] == qid and m["role"] == "user")
        print(f"  {qid}: ans={a['answer'][:60] if a else '-'} {ok} 正答={k} 質問={nu} 時間={a['elapsed_sec'] if a else '-'}s")
    print(f"  選択式正答 {correct}/8")
    users = [m for m in msgs if m["role"] == "user"]
    asst = [m for m in msgs if m["role"] == "assistant"]
    errs = [m for m in users if m["error"]]
    rej = [e for e in ev if e["type"] == "chat_rejected"]
    lat = [m["latency_ms"] / 1000 for m in asst]
    print(f"  質問 {len(users)}（失敗 {len(errs)}）拒否 {len(rej)}  応答時間 中央 {st.median(lat) if lat else 0:.0f}s 最大 {max(lat) if lat else 0:.0f}s")
    for e in errs: print("   失敗:", e["error"][:120])
    for e in rej: print("   拒否:", e["question_id"], e["detail"])
    lv = {}
    for m in users: lv[m["level"]] = lv.get(m["level"], 0) + 1
    print("  推定レベル:", lv)
    # 返事の分析
    prev_user = None
    for m in msgs:
        if m["role"] == "user":
            prev_user = m; continue
        q = prev_user["content"] if prev_user else ""
        r = m["content"]
        new_terms = [t for t in TERMS if t in r and t not in q]
        leak = [pat for pat in LEAK.get(m["question_id"], []) if re.search(pat, r)]
        md = MD.findall(r)
        flags = []
        if leak: flags.append(f"数値:{leak}")
        if md: flags.append(f"書式:{md[:3]}")
        if "以上のように" in r or "まとめると" in r: flags.append("まとめ句")
        m["_len"] = len(r); m["_terms"] = len(new_terms); m["_flags"] = flags
        est = json.loads(prev_user["estimation"]) if prev_user and prev_user["estimation"] else {}
        print(f"   [{m['question_id']}] lv={m['level']} 使用={m['used_level']} 文{(est.get('sentence') or {}).get('score')} 語{(est.get('vocab') or {}).get('score')} "
              f"len={len(r)} 新出用語={len(new_terms)} {m['latency_ms']/1000:.0f}s {' '.join(flags)}")
        print(f"      Q: {q[:110]}")
    bad_user = [m["content"] for m in users if IMP.search(m["content"])]
    print("  感想・理解の表現を含む質問:", bad_user)
    print("  user長さ 平均", round(st.mean(len(m["content"]) for m in users), 1) if users else 0)
    print("  返事長さ 平均", round(st.mean(m["_len"] for m in asst), 1) if asst else 0, " 最大", max((m["_len"] for m in asst), default=0))
    print("  survey:", sv)
    out[p["pid"]] = dict(cond=p["condition"], correct=correct, n_user=len(users), n_err=len(errs), n_rej=len(rej),
                         lat_med=st.median(lat) if lat else None, levels=lv,
                         len_mean=st.mean(m["_len"] for m in asst) if asst else None,
                         terms_by_level={l: [m["_terms"] for m in asst if m["level"] == l] for l in ("低", "中", "高")})
print("\n==== まとめ")
for k, v in out.items(): print(k, v)
for p in parts:
    if p["pid"] == "smoke": continue
for e in c.execute("SELECT type, COUNT(*) FROM events GROUP BY type"): print(tuple(e))
