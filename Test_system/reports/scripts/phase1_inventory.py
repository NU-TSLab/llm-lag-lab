"""フェーズ1：データの中身の棚卸し（読むだけ）。
raw_data のスナップショット（11/17・11/19 の本実験分）を読み取り専用で開き、件数・期間・欠損などを数える。
出力：reports/out/phase1_inventory.json（数値）と、標準出力の要約。個人を特定できる値（チャット名＝学生番号など）は出さない。
"""
import json, os, sqlite3, statistics as st, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(os.path.dirname(HERE))
SNAP = os.path.join(TS, "raw_data", "snapshot_20261124_1334")
DBS = {"v3_20261117": "前回 11/17", "v6_20261119": "今回 11/19"}


def desc(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(st.fmean(xs), 2), "sd": round(st.stdev(xs), 2) if len(xs) > 1 else None,
            "median": round(st.median(xs), 2), "min": round(min(xs), 2), "max": round(max(xs), 2)}


def ts(s):
    from datetime import datetime
    return datetime.fromisoformat(s) if s else None


def run(name):
    c = sqlite3.connect(f"file:{os.path.join(SNAP, 'db', name, 'experiment.db')}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    R = {}
    P = [dict(r) for r in c.execute("select * from participants")]
    cond = {p["id"]: p["condition"] for p in P}
    R["participants"] = {
        "n": len(P), "by_condition": Counter(p["condition"] for p in P),
        "is_test": sum(p["is_test"] for p in P), "excluded": sum(bool(p["excluded"]) for p in P),
        "final_phase_by_condition": {k: Counter(p["phase"] for p in P if p["condition"] == k) for k in ("with", "without")},
        "display_name_filled": sum(bool((p["display_name"] or "").strip()) for p in P),
        "assignment_method": Counter((p["assignment_method"] or "").split("(")[0] for p in P),
        "created_via": Counter(p["created_via"] for p in P),
        "created_range_utc": [min(p["created_at"] for p in P), max(p["created_at"] for p in P)],
    }
    snaps = [json.loads(p["config_snapshot"]) for p in P]
    R["snapshot"] = {
        "model_server": Counter((s.get("model_server") or {}).get("server", "?")[:40] for s in snaps),
        "prompt_version": Counter((s.get("model_server") or {}).get("prompt_version") for s in snaps),
        "estimation_method": Counter((s.get("model_server") or {}).get("estimation_method") for s in snaps),
        "llm_model": Counter(str((s.get("model_server") or {}).get("llm_model") or (s.get("model_server") or {}).get("model")) for s in snaps),
        "test_items_version": Counter((s.get("test_items") or {}).get("version") for s in snaps),
        "survey_items_version": Counter((s.get("survey_items") or {}).get("version") for s in snaps),
        "git_commit": Counter(str(s.get("git_commit"))[:12] for s in snaps),
        "greeting_present": sum(bool((s.get("config") or {}).get("greeting")) for s in snaps),
    }
    R["allocation"] = {"n": c.execute("select count(*) from allocation").fetchone()[0],
                       "by_condition": dict(c.execute("select condition,count(*) from allocation group by 1").fetchall())}

    # 段階
    ph = [dict(r) for r in c.execute("select * from phases")]
    R["phases"] = {"by_name_end": Counter(f"{r['name']}:{r['end_reason']}" for r in ph)}
    dur = defaultdict(list)
    for r in ph:
        if r["started_at"] and r["ended_at"]:
            dur[(r["name"], cond[r["participant_id"]])].append((ts(r["ended_at"]) - ts(r["started_at"])).total_seconds() / 60)
    R["phases"]["duration_min"] = {f"{k[0]}:{k[1]}": desc(v) for k, v in sorted(dur.items())}

    # 発話
    X = [dict(r) for r in c.execute("select * from exchanges")]
    R["exchanges"] = {"n": len(X), "status": Counter(x["status"] for x in X),
                      "estimation_source": Counter(x["estimation_source"] for x in X),
                      "by_phase_condition": Counter(f"{x['phase']}:{cond[x['participant_id']]}" for x in X)}
    ok = [x for x in X if x["status"] == "ok"]
    cols = ["user_text", "assistant_text", "latency_ms", "comprehension", "vocab_score", "sentence_score",
            "clarified_query", "state_summary", "retrieved", "model_meta", "estimation_trace", "assistant_at"]
    R["exchanges"]["missing_in_ok"] = {k: sum(x[k] in (None, "") for x in ok) for k in cols}
    turns = defaultdict(lambda: defaultdict(int))
    for x in ok:
        turns[(x["phase"], cond[x["participant_id"]])][x["participant_id"]] += 1
    started = defaultdict(set)
    for r in ph:
        started[r["name"]].add(r["participant_id"])
    R["exchanges"]["turns_per_participant"] = {}
    for phase in ("chat1", "chat2"):
        for k in ("with", "without"):
            pids = [p["id"] for p in P if p["condition"] == k and p["id"] in started[phase]]
            R["exchanges"]["turns_per_participant"][f"{phase}:{k}"] = desc([turns[(phase, k)].get(i, 0) for i in pids])
    R["exchanges"]["latency_sec"] = {k: desc([x["latency_ms"] / 1000 for x in ok if cond[x["participant_id"]] == k and x["latency_ms"]])
                                     for k in ("with", "without")}
    R["exchanges"]["comprehension"] = {k: Counter(x["comprehension"] for x in ok if cond[x["participant_id"]] == k) for k in ("with", "without")}
    meta = [json.loads(x["model_meta"]) for x in ok if x["model_meta"]]
    R["exchanges"]["used_in_response_vs_condition"] = Counter(f"{m.get('condition')}:{m.get('comprehension_used_in_response')}" for m in meta)
    R["exchanges"]["prompt_version"] = Counter(m.get("prompt_version") for m in meta)
    R["exchanges"]["state_summary_nonempty"] = {k: sum(bool((x["state_summary"] or "").strip()) for x in ok if cond[x["participant_id"]] == k) for k in ("with", "without")}
    tr = [(cond[x["participant_id"]], json.loads(x["estimation_trace"])) for x in ok if x["estimation_trace"]]
    R["exchanges"]["low_rewrite"] = Counter(f"{k}:{bool((t.get('v3_check') or {}).get('rewritten'))}" for k, t in tr)
    R["exchanges"]["v3_check_keys"] = sorted({kk for _, t in tr for kk in (t.get("v3_check") or {}).keys()})
    R["exchanges"]["estimation_llm_called"] = Counter(str((t.get("classification") or {}).get("llm_called")) for _, t in tr)
    R["exchanges"]["v8_flow_present"] = Counter(f"{k}:{bool(t.get('v8'))}" for k, t in tr)
    R["exchanges"]["sent_range_utc"] = [min(x["user_sent_at"] for x in X), max(x["user_sent_at"] for x in X)] if X else None
    R["exchanges"]["regenerated"] = sum(bool(m.get("regenerated")) for m in meta)
    R["exchanges"]["errors"] = [x["error"][:120] for x in X if x["status"] != "ok"]

    # テスト
    T = [dict(r) for r in c.execute("select * from test_answers")]
    per = defaultdict(lambda: Counter())
    for t in T:
        per[t["participant_id"]][t["test_name"]] += 1
    R["tests"] = {"n": len(T), "item_version": Counter(t["item_version"] for t in T),
                  "answers_per_participant": Counter(f"{v.get('test1', 0)}+{v.get('test2', 0)}" for v in per.values()),
                  "participants_with_any": len(per), "by_difficulty": Counter(t["difficulty"] for t in T),
                  "distinct_items": len({t["item_id"] for t in T})}

    # アンケート
    S = [dict(r) for r in c.execute("select * from survey_answers")]
    sv = defaultdict(set)
    nper = Counter()
    for s in S:
        sv[s["participant_id"]].add(s["item_version"])
        nper[s["participant_id"]] += 1
    R["survey"] = {"n": len(S), "participants": len(sv), "version_per_participant": Counter("|".join(sorted(v)) for v in sv.values()),
                   "version_by_condition": {k: Counter("|".join(sorted(v)) for pid, v in sv.items() if cond[pid] == k) for k in ("with", "without")},
                   "answers_per_participant": Counter(nper.values()),
                   "items_by_version": {ver: sorted({s["item_id"] for s in S if s["item_version"] == ver}) for ver in {s["item_version"] for s in S}},
                   "free_text_nonempty": sum(1 for s in S if s["item_id"] in ("free_noticed", "free_comment") and (s["value"] or "").strip())}
    # 版の切り替わり（作成時刻順で、どの参加者からか）
    first_ver = {}
    for p in sorted(P, key=lambda p: p["created_at"]):
        if p["id"] in sv:
            first_ver[p["code"]] = "|".join(sorted(sv[p["id"]]))
    R["survey"]["version_sequence"] = [f"{k}:{v}" for k, v in first_ver.items()]

    # 時間の記録・操作ログ
    R["client_timings"] = {"n": c.execute("select count(*) from client_timings").fetchone()[0],
                           "exchanges_with_timing": c.execute("select count(distinct exchange_id) from client_timings where exchange_id is not null").fetchone()[0],
                           "shown_recorded": c.execute("select count(*) from client_timings where shown is not null").fetchone()[0]}
    R["events"] = dict(Counter(r[0] for r in c.execute("select type from events")))
    R["empty_tables"] = [t for (t,) in c.execute("select name from sqlite_master where type='table'")
                         if c.execute(f'select count(*) from "{t}"').fetchone()[0] == 0]
    # 共通 ID：各表の participant_id がすべて participants にあるか
    R["orphans"] = {t: c.execute(f"select count(*) from {t} where participant_id not in (select id from participants)").fetchone()[0]
                    for t in ("phases", "exchanges", "test_answers", "survey_answers", "client_timings")}
    return R


out = {n: run(n) for n in DBS}
os.makedirs(os.path.join(TS, "reports", "out"), exist_ok=True)
with open(os.path.join(TS, "reports", "out", "phase1_inventory.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=dict)
json.dump(out, sys.stdout, ensure_ascii=False, indent=1, default=dict)
