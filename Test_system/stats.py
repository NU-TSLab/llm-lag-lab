# ▶️ stats.py
# - 管理者画面用の集計（参加者ごとの指標・条件ごとの統計）
# - 検定は行わず、記述統計のみ。検定は CSV を出力して外部で行う想定

import json
import statistics

import db
from turn_analysis import REQUESTION_TYPES, TURN_TYPES

LEVEL_VALUE = {"低": 1, "中": 2, "高": 3}
CONDITION_LABEL = {"with": "あり", "without": "なし"}

# 管理者画面・CSV に出す指標（キー, 表示名）
METRICS = [
    ("chat1_turns", "1回目 会話回数"),
    ("chat1_duration_sec", "1回目 時間(秒)"),
    ("chat2_turns", "2回目 会話回数"),
    ("chat2_duration_sec", "2回目 時間(秒)"),
    ("test1_exact", "テスト1 完全正答数"),
    ("test1_partial", "テスト1 部分点"),
    ("test2_exact", "テスト2 完全正答数"),
    ("test2_partial", "テスト2 部分点"),
    ("mean_latency_sec", "平均応答待ち(秒)"),
    ("mean_user_chars", "平均質問文字数"),
    ("mean_assistant_chars", "平均応答文字数"),
    ("error_count", "応答エラー数"),
    ("chat1_requestions", "1回目 再質問数"),
    ("chat1_requestion_rate", "1回目 再質問の割合(%)"),
    ("chat2_requestions", "2回目 再質問数"),
    ("chat2_requestion_rate", "2回目 再質問の割合(%)"),
    ("mean_response_difficulty", "応答の難しさ（加重平均）"),
    ("mean_mismatch", "応答とユーザのずれ（絶対値）"),
]


def user_weighted(e) -> float | None:
    """ユーザの発話の難しさ（理解度推定の 6:4 加重平均）。応答の難しさと同じ尺度で比べるため"""
    if e["sentence_score"] is None or e["vocab_score"] is None:
        return None
    return round(0.6 * float(e["sentence_score"]) + 0.4 * float(e["vocab_score"]), 3)


def _analysis_fields(a) -> dict:
    """対話の分析（exchange_analysis）を発話の記録の形にそろえる。分析していない発話は値が None"""
    if a is None:
        return {"turn_type": None, "turn_type_auto": None, "turn_type_manual": None, "turn_type_source": None,
                "is_requestion": None, "response_difficulty": None, "analysis_error": None}
    effective = a["turn_type_manual"] or a["turn_type_auto"]
    rd = None
    if a["resp_weighted"] is not None:
        rd = {"sentence_score": a["resp_sentence"], "vocab_score": a["resp_vocab"], "weighted": a["resp_weighted"],
              "level": a["resp_level"], "trace": json.loads(a["resp_trace"]) if a["resp_trace"] else None}
    return {"turn_type": effective, "turn_type_auto": a["turn_type_auto"], "turn_type_manual": a["turn_type_manual"],
            "turn_type_source": "manual" if a["turn_type_manual"] else ("auto" if a["turn_type_auto"] else None),
            "is_requestion": None if effective is None else effective in REQUESTION_TYPES,
            "response_difficulty": rd, "analysis_error": a["error"] if a["status"] == "error" else None}


def _duration(phase_row):
    if not phase_row or not phase_row["ended_at"]:
        return None
    return round(
        (db.parse_iso(phase_row["ended_at"]) - db.parse_iso(phase_row["started_at"])).total_seconds(), 1
    )


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 2) if values else None


def label(d: dict) -> str:
    """管理者画面での表示名：チャット名があれば「名前（番号）」、なければ番号"""
    return f"{d['display_name']}（{d['code']}）" if d.get("display_name") else d["code"]


RAGCHECK_METRICS = ["faithfulness", "hallucination", "precision", "recall", "f1", "claim_recall", "context_precision"]


def _rag_check(r) -> dict:
    load = lambda v: json.loads(v) if v else None
    return {
        "status": r["status"], "gt_answer": r["gt_answer"], "gt_papers": load(r["gt_papers"]),
        "context_source": r["context_source"], "contexts": load(r["contexts"]),
        "metrics": {k: r[k] for k in RAGCHECK_METRICS}, "extra_metrics": load(r["extra_metrics"]) or {},
        "details": load(r["details"]) or {}, "evaluator": load(r["evaluator"]) or {},
        "error": r["error"], "duration_sec": r["duration_sec"], "evaluated_at": r["evaluated_at"],
    }


def _estimation_fields(e, condition: str) -> dict:
    """発話ごとの推定の記録。古い記録（過程なし）や後から推定した記録（backfill）も同じ形にそろえる"""
    meta = json.loads(e["model_meta"] or "{}")
    trace = json.loads(e["estimation_trace"]) if e["estimation_trace"] else None
    source = e["estimation_source"] or ("live" if e["comprehension"] else None)
    applied = None
    if e["comprehension"]:
        # 推定結果を応答に反映したか（なし条件・後から推定した記録は反映していない）。古い記録は条件から判断する
        applied = False if source == "backfill" else meta.get("comprehension_used_in_response", condition == "with")
    return {
        "comprehension_applied": applied,
        "estimation_trace": trace,           # 推定の過程（estimation_trace.py。古い記録は None）
        "estimation_source": source,         # live = 応答時に推定 / backfill = 後から推定
        "estimation_method": meta.get("estimation_method") or (trace or {}).get("method"),
        "specialized_terms": meta.get("specialized_terms") or ((trace or {}).get("extraction") or {}).get("terms"),
        "classification_raw": meta.get("classification_raw") or ((trace or {}).get("classification") or {}).get("raw"),
        "pipeline_version": meta.get("pipeline_version") or "v1",   # 古い記録は v1
        "query_processing": meta.get("query_processing"),
    }


def participant_detail(conn, pid: int) -> dict | None:
    p = conn.execute("SELECT * FROM participants WHERE id = ?", (pid,)).fetchone()
    if not p:
        return None
    phases = {r["name"]: r for r in conn.execute(
        "SELECT * FROM phases WHERE participant_id = ?", (pid,)).fetchall()}
    exchanges = conn.execute(
        "SELECT * FROM exchanges WHERE participant_id = ? ORDER BY id", (pid,)).fetchall()
    tests = conn.execute(
        "SELECT * FROM test_answers WHERE participant_id = ? ORDER BY id", (pid,)).fetchall()
    survey = conn.execute(
        "SELECT * FROM survey_answers WHERE participant_id = ? ORDER BY id", (pid,)).fetchall()
    checks = {r["exchange_id"]: _rag_check(r) for r in conn.execute(
        "SELECT * FROM rag_checks WHERE participant_id = ?", (pid,)).fetchall()}
    analyses = {r["exchange_id"]: r for r in conn.execute(
        "SELECT * FROM exchange_analysis WHERE participant_id = ?", (pid,)).fetchall()}

    metrics = {}
    chats = {}
    for ph in ("chat1", "chat2"):
        ok = [e for e in exchanges if e["phase"] == ph and e["status"] == "ok"]
        # 未開始の段階は 0 ではなく欠損として扱う（統計に混ぜないため）
        metrics[f"{ph}_turns"] = len(ok) if ph in phases else None
        metrics[f"{ph}_duration_sec"] = _duration(phases.get(ph))
        chats[ph] = {
            "started_at": phases[ph]["started_at"] if ph in phases else None,
            "ended_at": phases[ph]["ended_at"] if ph in phases else None,
            "end_reason": phases[ph]["end_reason"] if ph in phases else None,
            "exchanges": [
                {
                    "id": e["id"], "status": e["status"], "user_text": e["user_text"],
                    "user_sent_at": e["user_sent_at"], "assistant_text": e["assistant_text"],
                    "latency_ms": e["latency_ms"], "comprehension": e["comprehension"],
                    "vocab_score": e["vocab_score"], "sentence_score": e["sentence_score"],
                    "clarified_query": e["clarified_query"], "state_summary": e["state_summary"],
                    "retrieved": json.loads(e["retrieved"]) if e["retrieved"] else None,
                    **_estimation_fields(e, p["condition"]),
                    **_analysis_fields(analyses.get(e["id"])),
                    "user_weighted": user_weighted(e),
                    "error": e["error"],
                    "ragcheck": checks.get(e["id"]),  # RAGChecker の評価（未評価は None）
                }
                for e in exchanges if e["phase"] == ph
            ],
            # 理解度推移（両条件。なし条件は記録のみ）。横軸 = 対話回数
            "comprehension_series": [
                {"turn": i + 1, "level": e["comprehension"], "value": LEVEL_VALUE.get(e["comprehension"]),
                 "applied": p["condition"] == "with" and (e["estimation_source"] or "live") == "live",
                 "source": e["estimation_source"] or "live"}
                for i, e in enumerate(ok) if e["comprehension"]
            ],
        }
    for name in ("test1", "test2"):
        rows = [t for t in tests if t["test_name"] == name]
        metrics[f"{name}_exact"] = sum(t["exact"] for t in rows) if rows else None
        metrics[f"{name}_partial"] = round(sum(t["partial"] for t in rows), 2) if rows else None
    ok_all = [e for e in exchanges if e["status"] == "ok"]
    metrics["mean_latency_sec"] = _mean([e["latency_ms"] / 1000 for e in ok_all if e["latency_ms"] is not None])
    metrics["mean_user_chars"] = _mean([len(e["user_text"]) for e in ok_all])
    metrics["mean_assistant_chars"] = _mean([len(e["assistant_text"] or "") for e in ok_all])
    metrics["error_count"] = sum(1 for e in exchanges if e["status"] == "error")
    # 再質問（用語の聞き返し・言い換えの依頼）：発話の種類を付けた発話だけで数える（付けていなければ欠損）
    for ph in ("chat1", "chat2"):
        typed = [x for x in chats[ph]["exchanges"] if x["status"] == "ok" and x["turn_type"]]
        n_req = sum(x["is_requestion"] for x in typed)
        metrics[f"{ph}_requestions"] = n_req if typed else None
        metrics[f"{ph}_requestion_rate"] = round(100 * n_req / len(typed), 1) if typed else None
    scored = [x for ph in ("chat1", "chat2") for x in chats[ph]["exchanges"]
              if x["status"] == "ok" and x["response_difficulty"]]
    metrics["mean_response_difficulty"] = _mean([x["response_difficulty"]["weighted"] for x in scored])
    metrics["mean_mismatch"] = _mean([abs(x["response_difficulty"]["weighted"] - x["user_weighted"])
                                      for x in scored if x["user_weighted"] is not None])

    return {
        "id": p["id"], "code": p["code"], "display_name": p["display_name"], "condition": p["condition"],
        "condition_label": CONDITION_LABEL[p["condition"]], "assignment_method": p["assignment_method"],
        "is_test": bool(p["is_test"]), "note": p["note"], "phase": p["phase"],
        "excluded": bool(p["excluded"]), "exclusion_reason": p["exclusion_reason"],
        "created_at": p["created_at"], "created_via": p["created_via"], "token": p["token"],
        "config_snapshot": json.loads(p["config_snapshot"]),
        "phases": {k: dict(v) for k, v in phases.items()},
        "metrics": metrics, "chats": chats,
        "tests": [dict(t) | {"selected": json.loads(t["selected"]), "correct": json.loads(t["correct"])}
                  for t in tests],
        "survey": {s["item_id"]: s["value"] for s in survey},
    }


def list_participants(conn) -> list[dict]:
    rows = conn.execute("SELECT * FROM participants ORDER BY is_test, id").fetchall()
    out = []
    for p in rows:
        turns = conn.execute(
            "SELECT phase, COUNT(*) AS n FROM exchanges WHERE participant_id = ? AND status = 'ok' GROUP BY phase",
            (p["id"],)).fetchall()
        out.append({
            "id": p["id"], "code": p["code"], "display_name": p["display_name"], "condition": p["condition"],
            "condition_label": CONDITION_LABEL[p["condition"]], "is_test": bool(p["is_test"]),
            "phase": p["phase"], "created_at": p["created_at"], "note": p["note"],
            "excluded": bool(p["excluded"]), "token": p["token"], "turns": {r["phase"]: r["n"] for r in turns},
        })
    return out


def _describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "sd": None}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "sd": round(statistics.stdev(values), 2) if len(values) > 1 else None,
    }


def condition_stats(details: list[dict], survey_items: list[dict]) -> dict:
    """条件（あり／なし）ごとの記述統計"""
    out = {}
    likert = [it for it in survey_items if it["type"] == "likert"]
    for cond in ("with", "without"):
        group = [d for d in details if d["condition"] == cond]
        out[cond] = {
            "label": CONDITION_LABEL[cond],
            "participants": [label(d) for d in group],
            "metrics": {k: _describe([d["metrics"].get(k) for d in group]) for k, _ in METRICS},
            "survey": {
                it["id"]: _describe([int(d["survey"][it["id"]]) for d in group if d["survey"].get(it["id"])])
                for it in likert
            },
        }
    return out


# ---------- 分析画面（グラフ・表の自動作成）用 ----------

# 条件間で比較する主な指標（キー, 表示名, 単位, 値の取り出し）
ANALYSIS_METRICS = [
    ("chat1_turns", "1回目の会話回数", "回", lambda m: m.get("chat1_turns")),
    ("chat2_turns", "2回目の会話回数", "回", lambda m: m.get("chat2_turns")),
    ("chat2_duration_min", "2回目の質問時間（満足するまで）", "分",
     lambda m: None if m.get("chat2_duration_sec") is None else round(m["chat2_duration_sec"] / 60, 2)),
    ("test1_exact", "テスト1 完全正答数", "問", lambda m: m.get("test1_exact")),
    ("test2_exact", "テスト2 完全正答数", "問", lambda m: m.get("test2_exact")),
    ("mean_assistant_chars", "応答1回あたりの文字数", "字", lambda m: m.get("mean_assistant_chars")),
    ("mean_latency_sec", "応答待ち時間", "秒", lambda m: m.get("mean_latency_sec")),
    ("chat1_requestion_rate", "1回目の再質問の割合", "%", lambda m: m.get("chat1_requestion_rate")),
    ("chat2_requestion_rate", "2回目の再質問の割合", "%", lambda m: m.get("chat2_requestion_rate")),
    ("mean_mismatch", "応答の難しさとユーザのずれ", "点", lambda m: m.get("mean_mismatch")),
]
DIFFICULTIES = ("低", "中", "高")


def _summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "sd": round(statistics.stdev(values), 2) if len(values) > 1 else None,
        "median": round(statistics.median(values), 2),
        "min": min(values), "max": max(values),
    }


def _cohens_d(a, b):
    """効果量（あり − なし、プールした標準偏差で割る）。各群2人以上で計算"""
    a = [v for v in a if v is not None]
    b = [v for v in b if v is not None]
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a), statistics.variance(b)
    pooled = (((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)) ** 0.5
    if pooled == 0:
        return None
    return round((statistics.fmean(a) - statistics.fmean(b)) / pooled, 2)


def analysis(details: list[dict], survey_items: list[dict]) -> dict:
    """分析画面のグラフ・表に必要な集計をまとめて返す（記述統計のみ）"""
    groups = {c: [d for d in details if d["condition"] == c] for c in ("with", "without")}
    out = {
        "groups": {c: {"label": CONDITION_LABEL[c], "n": len(g), "completed": sum(d["phase"] == "done" for d in g)}
                   for c, g in groups.items()},
        "metrics": [], "comprehension": {}, "test_difficulty": [], "survey": [],
    }

    for key, name, unit, get in ANALYSIS_METRICS:
        values = {c: [{"label": label(d), "value": get(d["metrics"])} for d in g if get(d["metrics"]) is not None]
                  for c, g in groups.items()}
        summ = {c: _summary([v["value"] for v in vs]) for c, vs in values.items()}
        diff = (round(summ["with"]["mean"] - summ["without"]["mean"], 2)
                if summ["with"]["n"] and summ["without"]["n"] else None)
        out["metrics"].append({
            "key": key, "label": name, "unit": unit, "values": values, "summary": summ, "diff": diff,
            "d": _cohens_d([v["value"] for v in values["with"]], [v["value"] for v in values["without"]]),
        })

    # 理解度推移：条件ごとに、各参加者の系列と対話回数ごとの平均（なし条件の値は記録のみで応答には未反映）
    for ph in ("chat1", "chat2"):
        out["comprehension"][ph] = {}
        for c, g in groups.items():
            individual, by_turn = [], {}
            for d in g:
                pts = [{"turn": s["turn"], "value": s["value"], "level": s["level"]}
                       for s in d["chats"][ph]["comprehension_series"] if s["value"] is not None]
                if pts:
                    individual.append({"label": label(d), "points": pts})
                for pt in pts:
                    by_turn.setdefault(pt["turn"], []).append(pt["value"])
            out["comprehension"][ph][c] = {
                "individual": individual,
                "mean": [{"turn": t, "mean": round(statistics.fmean(v), 2), "n": len(v)} for t, v in sorted(by_turn.items())],
                # 推定結果の分布（低・中・高の件数）：推定が偏っていないかの確認用
                "levels": {lv: sum(pt["level"] == lv for ind in individual for pt in ind["points"]) for lv in ("低", "中", "高")},
            }

    # 理解度の水位：条件 × 段階ごとの集計と参加者ごとの平均（なし条件は記録のみ。後から推定した値も含め、区別できるようにする）
    def level_summary(exs):
        vals = [LEVEL_VALUE[e["comprehension"]] for e in exs]
        counts = {lv: sum(e["comprehension"] == lv for e in exs) for lv in ("低", "中", "高")}
        return {"n": len(exs), "value": _summary(vals), "levels": counts,
                "percent": {lv: round(100 * k / len(exs), 1) if exs else None for lv, k in counts.items()},
                "applied": sum(bool(e["comprehension_applied"]) for e in exs),
                "backfill": sum(e["estimation_source"] == "backfill" for e in exs),
                "with_trace": sum(e["estimation_trace"] is not None for e in exs)}

    def estimated(d, phases):
        return [e for ph in phases for e in d["chats"][ph]["exchanges"]
                if e["status"] == "ok" and e["comprehension"] in LEVEL_VALUE]

    out["comprehension_levels"] = {
        "by_condition": {f"{c}_{key}": level_summary([e for d in g for e in estimated(d, phases)])
                         for c, g in groups.items()
                         for key, phases in (("all", ("chat1", "chat2")), ("chat1", ("chat1",)), ("chat2", ("chat2",)))},
        "participants": [
            {"label": label(d), "condition": c,
             **{key: level_summary(estimated(d, phases))
                for key, phases in (("all", ("chat1", "chat2")), ("chat1", ("chat1",)), ("chat2", ("chat2",)))},
             "not_estimated": sum(1 for ph in ("chat1", "chat2") for e in d["chats"][ph]["exchanges"]
                                  if e["status"] == "ok" and not e["comprehension"])}
            for c, g in groups.items() for d in g],
    }

    # 対話の分析：発話の種類（再質問）と、応答の難しさ（ユーザの理解度とのずれ・操作の確認）
    def turns(d, phases):
        return [x for ph in phases for x in d["chats"][ph]["exchanges"] if x["status"] == "ok"]
    PH = (("all", ("chat1", "chat2")), ("chat1", ("chat1",)), ("chat2", ("chat2",)))
    by_cond = {}
    for c, g in groups.items():
        for key, phases in PH:
            typed = [x for d in g for x in turns(d, phases) if x["turn_type"]]
            rates = []
            for d in g:
                t = [x for x in turns(d, phases) if x["turn_type"]]
                if t:
                    rates.append(round(100 * sum(x["is_requestion"] for x in t) / len(t), 1))
            by_cond[f"{c}_{key}"] = {
                "turns": len(typed), "requestions": sum(x["is_requestion"] for x in typed),
                "counts": {k: sum(x["turn_type"] == k for x in typed) for k in TURN_TYPES},
                "rate": _summary(rates),  # 参加者ごとの再質問の割合（%）の平均 ± SD
                "not_analyzed": sum(1 for d in g for x in turns(d, phases) if not x["turn_type"]),
            }
    response_by_level, mismatch = {}, {}
    for c, g in groups.items():
        scored = [x for d in g for x in turns(d, ("chat1", "chat2")) if x["response_difficulty"]]
        for lv in DIFFICULTIES:
            xs = [x for x in scored if x["comprehension"] == lv]
            response_by_level[f"{c}_{lv}"] = {
                **_summary([x["response_difficulty"]["weighted"] for x in xs]),
                "levels": {k: sum(x["response_difficulty"]["level"] == k for x in xs) for k in DIFFICULTIES}}
        pairs = [x for x in scored if x["user_weighted"] is not None]
        agree = [x for x in scored if x["comprehension"] in DIFFICULTIES]
        mismatch[c] = {
            "abs": _summary([abs(x["response_difficulty"]["weighted"] - x["user_weighted"]) for x in pairs]),
            "signed": _summary([x["response_difficulty"]["weighted"] - x["user_weighted"] for x in pairs]),
            "level_agree": {"n": len(agree), "agree": sum(x["response_difficulty"]["level"] == x["comprehension"] for x in agree),
                            "rate": round(100 * sum(x["response_difficulty"]["level"] == x["comprehension"] for x in agree)
                                          / len(agree), 1) if agree else None},
        }
    out["turn_analysis"] = {
        "types": TURN_TYPES, "requestion_types": list(REQUESTION_TYPES),
        "by_condition": by_cond, "response_by_level": response_by_level, "mismatch": mismatch,
        "participants": [
            {"label": label(d), "condition": c,
             **{f"{key}_turns": len([x for x in turns(d, phases) if x["turn_type"]]) for key, phases in PH},
             **{f"{key}_requestions": sum(bool(x["is_requestion"]) for x in turns(d, phases)) for key, phases in PH},
             "chat1_rate": d["metrics"].get("chat1_requestion_rate"), "chat2_rate": d["metrics"].get("chat2_requestion_rate"),
             "mean_response_difficulty": d["metrics"].get("mean_response_difficulty"),
             "mean_mismatch": d["metrics"].get("mean_mismatch"),
             "not_analyzed": sum(1 for x in turns(d, ("chat1", "chat2")) if not x["turn_type"])}
            for c, g in groups.items() for d in g],
    }

    # 難易度別の完全正答率（テスト1・テスト2・合計）
    for test in ("test1", "test2", "all"):
        for diff in DIFFICULTIES:
            row = {"test": test, "difficulty": diff}
            for c, g in groups.items():
                answers = [t for d in g for t in d["tests"]
                           if t["difficulty"] == diff and (test == "all" or t["test_name"] == test)]
                correct = sum(t["exact"] for t in answers)
                row[c] = {"correct": correct, "total": len(answers),
                          "rate": round(100 * correct / len(answers), 1) if answers else None,
                          "participants": len({id(d) for d in g if any(
                              t["difficulty"] == diff and (test == "all" or t["test_name"] == test) for t in d["tests"])})}
            out["test_difficulty"].append(row)

    # アンケート（5段階）：条件ごとの平均と回答分布
    for it in survey_items:
        if it["type"] != "likert":
            continue
        row = {"id": it["id"], "text": it["text"] + ("［ダミー］" if it.get("dummy") else ""), "labels": it["labels"],
               "dummy": bool(it.get("dummy"))}
        for c, g in groups.items():
            vals = [int(d["survey"][it["id"]]) for d in g if d["survey"].get(it["id"])]
            s = _summary(vals)
            s["dist"] = [vals.count(k) for k in range(1, len(it["labels"]) + 1)]
            row[c] = s
        out["survey"].append(row)
    return out


# ---------- RAG（検索）の評価 ----------

SIM_BINS = [(None, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, None)]


def _bin_label(lo, hi):
    if lo is None:
        return f"{hi:.1f}未満"
    if hi is None:
        return f"{lo:.1f}以上"
    return f"{lo:.1f}–{hi:.1f}"


def rag_exchanges(d: dict, threshold: float) -> list[dict]:
    """1人分の応答済みのやり取りを、検索結果の評価に使う形にする"""
    rows = []
    for ph in ("chat1", "chat2"):
        turn = 0
        for e in d["chats"][ph]["exchanges"]:
            if e["status"] != "ok":
                continue
            turn += 1
            cands = []
            for k, r in enumerate([r for r in (e["retrieved"] or []) if r.get("kind") != "neighbor"], start=1):
                sim = r.get("similarity")
                used = r.get("used", sim is not None and sim >= threshold)  # 古い記録には used がない
                cands.append({"rank": k, "title": r.get("title") or r.get("source") or "", "pdf_name": r.get("pdf_name") or "",
                              "similarity": sim, "used": bool(used)})
            top = cands[0]["similarity"] if cands else None
            rows.append({
                "label": label(d), "condition": d["condition"], "phase": ph, "turn": turn,
                "question": e["user_text"], "clarified_query": e["clarified_query"], "answer_chars": len(e["assistant_text"] or ""),
                "candidates": cands, "top_similarity": top, "used_count": sum(c["used"] for c in cands),
                "hit": any(c["used"] for c in cands),
                "answer": e["assistant_text"], "ragcheck": e.get("ragcheck"),
            })
    return rows


def rag_evaluation(details: list[dict], survey_items: list[dict]) -> dict:
    """検索の評価：ヒット率・類似度・よく使われた論文・ヒットしなかった質問（記録からの集計のみ）"""
    threshold = 0.6
    for d in details:  # 参加者作成時のモデル設定に記録されたしきい値を使う
        t = (d["config_snapshot"].get("model_server") or {}).get("similarity_threshold")
        if t is not None:
            threshold = float(t)
            break
    ex = [r for d in details for r in rag_exchanges(d, threshold)]
    conds = ("with", "without")

    def summarize(rows):
        tops = [r["top_similarity"] for r in rows if r["top_similarity"] is not None]
        n = len(rows)
        return {
            "questions": n,
            "hits": sum(r["hit"] for r in rows),
            "hit_rate": round(100 * sum(r["hit"] for r in rows) / n, 1) if n else None,
            "top_similarity": _summary(tops),
            "mean_used_docs": round(statistics.fmean([r["used_count"] for r in rows]), 2) if n else None,
        }

    by_cond = {c: summarize([r for r in ex if r["condition"] == c]) for c in conds}
    by_phase = {f"{c}_{ph}": summarize([r for r in ex if r["condition"] == c and r["phase"] == ph])
                for c in conds for ph in ("chat1", "chat2")}

    hist = []
    for lo, hi in SIM_BINS:
        row = {"bin": _bin_label(lo, hi), "lo": lo, "hi": hi}
        for c in conds:
            row[c] = sum(1 for r in ex if r["condition"] == c and r["top_similarity"] is not None
                         and (lo is None or r["top_similarity"] >= lo) and (hi is None or r["top_similarity"] < hi))
        hist.append(row)

    papers = {}
    for r in ex:
        seen = set()
        for cnd in r["candidates"]:
            if not cnd["used"] or cnd["title"] in seen:  # 1回の質問で同じ論文の複数チャンクは1回と数える
                continue
            seen.add(cnd["title"])
            p = papers.setdefault(cnd["title"], {"title": cnd["title"], "pdf_name": cnd["pdf_name"], "with": 0, "without": 0, "sims": []})
            p[r["condition"]] += 1
            p["sims"].append(cnd["similarity"])
    paper_rows = sorted(
        ({"title": p["title"], "pdf_name": p["pdf_name"], "with": p["with"], "without": p["without"],
          "total": p["with"] + p["without"], "mean_similarity": round(statistics.fmean(p["sims"]), 3)}
         for p in papers.values()), key=lambda x: (-x["total"], x["title"]))

    participants = []
    for d in details:
        rows = [r for r in ex if r["label"] == label(d)]
        if rows:
            s = summarize(rows)
            participants.append({"label": label(d), "condition": d["condition"], **s})

    rag_items = [it for it in survey_items if it["type"] == "likert" and it["id"] == "rag_quality"]
    survey = []
    for it in rag_items:
        row = {"id": it["id"], "text": it["text"], "labels": it["labels"]}
        for c in conds:
            vals = [int(d["survey"][it["id"]]) for d in details if d["condition"] == c and d["survey"].get(it["id"])]
            row[c] = _summary(vals)
        survey.append(row)

    # RAGChecker（評価済みの応答だけ。値は 0〜1 を % にする。正解のない質問・エラーは指標の集計に入れない）
    def rc_summary(rows):
        checked = [r for r in rows if r["ragcheck"]]
        ok = [r for r in checked if r["ragcheck"]["status"] == "ok"]
        out = {"answers": len(rows), "evaluated": len(checked), "ok": len(ok),
               "no_reference": sum(r["ragcheck"]["status"] == "no_reference" for r in checked),
               "error": sum(r["ragcheck"]["status"] == "error" for r in checked)}
        for k in RAGCHECK_METRICS:
            out[k] = _summary([round(100 * r["ragcheck"]["metrics"][k], 1) for r in ok
                               if r["ragcheck"]["metrics"].get(k) is not None])
        return out

    ragchecker = {
        "metrics": RAGCHECK_METRICS,
        "by_condition": {c: rc_summary([r for r in ex if r["condition"] == c]) for c in conds},
        "by_phase": {f"{c}_{ph}": rc_summary([r for r in ex if r["condition"] == c and r["phase"] == ph])
                     for c in conds for ph in ("chat1", "chat2")},
    }

    return {
        "threshold": threshold,
        "ragchecker": ragchecker,
        "by_condition": by_cond, "by_phase": by_phase, "histogram": hist, "papers": paper_rows,
        "participants": participants, "survey": survey,
        "misses": [r for r in ex if not r["hit"]],
        "exchanges": ex,
    }
