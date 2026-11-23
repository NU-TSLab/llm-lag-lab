# ▶️ ragcheck_traffic9/run_ragcheck_traffic9.py（2026-11-23 新規）
# ragcheck_pooled（2026-11-19）の評価を、参照回答（擬似正解）の作り方だけ直して、もう一度行う。
#   直したこと（参照回答の根拠にする論文の選び方。rag_eval.reference_messages・指標・LLM は同じ）
#     1. 論文を、システムが検索する交通の論文 9 本（model_config の search_pdf_names）だけから選ぶ
#        （前回は DB の全論文 32 本から選んでいたため、NIRS・ロボットの安全などの論文が正解になることがあった）
#     2. 論文を選ぶ検索に、質問文・書き換えた質問に加えて、同じ質問時間の直前のユーザーの質問も使う
#        （「どうして？」「結果はどうなりましたか」のような、前の話を受けた質問のため）
#   選んだ 3 本が前回とまったく同じ（順番も同じ）なら、参照回答も同じになるので、前回の結果をそのまま使い LLM を呼ばない
#   （reused_from_pooled = true と記録する）
# - DB は読み取り専用。結果は out/results.jsonl に追記。参加者が動いている間は待つ（ragcheck_pooled と同じ仕組み）
# - 起動：./ragcheck9.sh start
import datetime as dt
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TS, "ragcheck_pooled"))
import run_ragcheck_pooled as rp  # noqa: E402  （対象の取り出し・待つ仕組みを使う。この import で TS に移動する）

OUT = os.path.join(HERE, "out", "results.jsonl")
rp.STATUS = os.path.join(HERE, "out", "status.json")
OLD = os.path.join(TS, "ragcheck_pooled", "out", "results.jsonl")
GT_SELECTION_VERSION = "gt-traffic9-prevq-2026-11-23a"


def load_jsonl(path):
    d = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            d[r["key"]] = r
    return d


def prev_question(history):
    for t in reversed(history):
        if t.get("role") == "user" and (t.get("content") or "").strip():
            return t["content"].strip()
    return None


def main():
    rp.wait_until_idle()
    import model_server as ms
    import rag_eval
    _orig = rag_eval.llm_call

    def llm_call(*a, **kw):
        rp.wait_until_idle()
        return _orig(*a, **kw)

    rag_eval.llm_call = llm_call
    traffic = ms.SEARCH_PDF_NAMES
    if not traffic:
        raise SystemExit("search_pdf_names が設定されていません")

    def reference_papers9(queries):
        """ms.reference_papers と同じ選び方。ただし検索を交通の論文 9 本に限る"""
        best = {}
        for q in queries:
            if not (q or "").strip():
                continue
            with ms._lock:
                vec = ms.embedder.encode(q)
            for _, sim, m in ms.search_similar(vec, top_k=rag_eval.SEARCH_TOP_K, pdf_names=traffic):
                mid = m.get("metadata_id")
                if mid is not None and sim > best.get(mid, (-1, None))[0]:
                    best[mid] = (sim, m.get("title"))
        chosen = sorted(best.items(), key=lambda x: -x[1][0])[:rag_eval.REFERENCE_PAPERS]
        return [{"metadata_id": mid, "title": title, "max_similarity": round(sim, 4),
                 "chunks": [r[0] for r in ms._rag_rows("SELECT content FROM documents WHERE metadata_id = %s ORDER BY id", (mid,))]}
                for mid, (sim, title) in chosen]

    old = load_jsonl(OLD)
    done = {k for k, r in load_jsonl(OUT).items() if r.get("status") in ("ok", "no_reference")}
    todo = [t for t in rp.targets() if t["key"] not in done]
    print(f"対象 {len(todo) + len(done)} 件、評価済み {len(done)} 件、残り {len(todo)} 件", flush=True)
    for i, t in enumerate(todo, 1):
        rp._state.update(total=len(todo) + len(done), done=len(done) + i - 1, current=t["key"])
        rp.write_status(**rp._state, paused=False)
        t0 = time.time()
        p = t["payload"]
        question, response = p["question"].strip(), p["response"].strip()
        clarified = (p.get("clarified_query") or question).strip()
        prevq = prev_question(p["history"])
        rec = {k: t[k] for k in ("key", "ver", "exchange_id", "code", "condition", "phase")}
        rec.update(question=question, response=response, prev_question=prevq)
        try:
            rp.wait_until_idle()
            papers = reference_papers9([question, clarified, prevq])
            ids = [x["metadata_id"] for x in papers]
            o = old.get(t["key"])
            gt_papers = [{k: x[k] for k in ("metadata_id", "title", "max_similarity")} for x in papers]
            ev = {**rag_eval.evaluator_info(ms.LLM_MODEL), "gt_selection": GT_SELECTION_VERSION,
                  "gt_paper_pool": traffic, "gt_queries": ["question", "clarified_query", "prev_question"]}
            if o and o.get("status") in ("ok", "no_reference") and [x["metadata_id"] for x in o.get("gt_papers") or []] == ids:
                rec.update({k: o.get(k) for k in ("gt_answer", "contexts", "context_source", "status", "metrics",
                                                   "extra_metrics", "details")})
                rec.update(gt_papers=gt_papers, evaluator=ev, reused_from_pooled=True)
            else:
                contexts, source = ms.used_contexts(p.get("retrieved"), clarified)
                gt = rag_eval.llm_call(ms.LLM_MODEL, rag_eval.reference_messages(question, p["history"], papers),
                                       max_tokens=2000).strip()
                rec.update(gt_answer=gt, gt_papers=gt_papers, contexts=[{"doc_id": c["doc_id"]} for c in contexts],
                           context_source=source, evaluator=ev, reused_from_pooled=False)
                if not gt or rag_eval.is_no_answer(gt):
                    rec.update(status="no_reference", metrics={k: None for k in rag_eval.METRICS}, extra_metrics={}, details={})
                else:
                    rec.update(status="ok", **rag_eval.run_ragchecker(ms.LLM_MODEL, question, gt, response, contexts))
        except Exception as ex:
            rec.update(status="error", error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc()[-2000:])
        rec["wall_sec"] = round(time.time() - t0, 1)
        rec["evaluated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        m = rec.get("metrics") or {}
        print(f"[{i}/{len(todo)}] {rec['key']} {rec['condition']} {rec['phase']} {rec['status']}"
              f"{' 前回と同じ論文→再利用' if rec.get('reused_from_pooled') else ''} {rec['wall_sec']}s "
              f"claim_recall={m.get('claim_recall')} ctx_prec={m.get('context_precision')}", flush=True)
    rp._state.update(done=rp._state.get("total"), current=None)
    rp.write_status(**rp._state, paused=False, finished=True)
    print("終了", flush=True)


if __name__ == "__main__":
    main()
