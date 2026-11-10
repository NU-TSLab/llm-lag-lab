# ▶️ model_server_v4.py
# - model_server_v3.py に、用語の意味を尋ねる質問への対応（prompts_v4.py）を足した起動用ファイル（2026-11-10）
# - 既存の model_server.py・model_server_v3.py・prompts*.py は変更しない。読み込んだあとに差し替える
#   1. 共通プロンプト（prompts.COMMON_SYSTEMS["v2"]）→ prompts_v4.COMMON_SYSTEM_V4（両条件・全理解度で同じ）
#   2. prompts.build_messages（v3 のもの）を包む：用語の質問なら、その語をそのまま含む資料のチャンクを足す
#      あわせて、その語が資料に出てくるかを調べて伝える（出てこない語に資料での使われ方を作らないように）
#   3. 応答生成の直後（v3 の「低」の書き直し・後処理より前）：用語の質問で断った応答なら、念押しを付けて 1 回だけ作り直す
#   4. 結果は estimation_trace.definition_check と timings_sec.definition_retry に残す（experiment.py が DB に残すのは決まった項目だけのため）
# - 確認用の環境変数は model_server_v3.py と同じ（EXP_PROMPT_SET は v3 のみ対応。EXP_ALLOW_FORCE_LEVEL=1 で理解度を固定できる）

import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

assert os.getenv("EXP_PROMPT_SET", "v3") == "v3", "model_server_v4.py は EXP_PROMPT_SET=v3 だけに対応"

import prompts  # noqa: E402
import prompts_v4  # noqa: E402

_COMMON_KEY = "v2"
prompts.COMMON_SYSTEMS[_COMMON_KEY] = prompts_v4.COMMON_SYSTEM_V4  # メモリ上だけ。prompts.py は変更しない

import model_server_v3 as v3  # noqa: E402  （model_server を読み込み、v3 の差し替えを行う）

ms = v3.ms
assert ms.PROMPT_KEY == _COMMON_KEY, f"pipeline の prompt が {ms.PROMPT_KEY}（v4 は v2 の共通プロンプトを置き換える）"

_v3_prompt_version = prompts.prompt_version
prompts.prompt_version = lambda version="v1": f"{_v3_prompt_version(version)}+{prompts_v4.V4_VERSION}"

_local = threading.local()


def mention_chunks(term: str, have: list[tuple[str, str]]) -> list[tuple[str, str, int]]:
    """検索対象の論文から、語をそのまま含むチャンク（すでに資料にあるものは除く）。[(本文, 論文名, doc_id)]"""
    where = "AND m.pdf_name = ANY(%s)" if ms.SEARCH_PDF_NAMES else ""
    args = (f"%{term}%", *((list(ms.SEARCH_PDF_NAMES),) if ms.SEARCH_PDF_NAMES else ()), prompts_v4.MENTION_MAX_CHUNKS + 10)
    rows = ms._rag_rows(f"""SELECT d.id, d.content, m.title FROM documents d LEFT JOIN metadata m ON d.metadata_id = m.id
                            WHERE d.content LIKE %s {where} ORDER BY d.id LIMIT %s""", args)
    joined = "\n".join(t for t, _ in have)
    out = []
    for i, content, title in rows:
        if content.strip() and content.strip() not in joined:
            out.append((content, title or "", i))
        if len(out) >= prompts_v4.MENTION_MAX_CHUNKS:
            break
    return out


_v3_build_messages = prompts.build_messages


def build_messages(condition, query, chunks, clarified, history, level=None, state_summary=None, version="v1"):
    term = prompts_v4.definition_term(query)
    info = {"term": term, "mention_doc_ids": []}
    if term:
        try:
            extra = mention_chunks(term, chunks)
        except Exception as e:  # 足せなくても応答は作る
            extra = []
            info["mention_error"] = f"{type(e).__name__}: {e}"
        info["mention_doc_ids"] = [i for _, _, i in extra]
        chunks = list(chunks) + [(c, t) for c, t, _ in extra]
    msgs = _v3_build_messages(condition, query, chunks, clarified, history, level, state_summary, version)
    if term:
        note, found = prompts_v4.term_note(term, chunks)
        info["term_in_sources"] = found
        msgs[-1] = dict(msgs[-1], content=msgs[-1]["content"] + note)
    _local.messages, _local.info = msgs, info
    return msgs


prompts.build_messages = build_messages

_true_orig_run_query = v3._orig_run_query


def run_query_with_definition(history: list, condition: str) -> dict:
    _local.messages, _local.info = None, None
    result = _true_orig_run_query(history, condition)
    info = dict(_local.info or {"term": None})
    info.update(version=prompts_v4.V4_VERSION, refused_first=False, retried=False)
    t = time.perf_counter()
    if info.get("term") and prompts_v4.is_refusal(result["response"]) and _local.messages:
        info["refused_first"] = True
        info["first_response"] = result["response"]
        msgs = [dict(m) for m in _local.messages]
        msgs[-1]["content"] += prompts_v4.DEFINITION_NUDGE.format(term=info["term"])
        again = ms.gen_client.chat_completion(model=ms.LLM_MODEL, messages=msgs, max_tokens=prompts.MAX_TOKENS,
                                              temperature=prompts.RETRY_TEMPERATURE, reasoning_effort="low")
        if again and not prompts.degenerate_reason(again):
            result["response"] = again
            info["retried"] = True
            info["still_refused"] = prompts_v4.is_refusal(again)
        else:
            info["retry_failed"] = prompts.degenerate_reason(again) or "empty"
    info["sec"] = round(time.perf_counter() - t, 2)
    result["definition_check"] = info
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["definition_check"] = info
    if isinstance(result.get("timings_sec"), dict):
        result["timings_sec"]["definition_retry"] = info["sec"]
    return result


v3._orig_run_query = run_query_with_definition  # v3 の run_query（「低」の書き直し・後処理）はこの結果に対して行う

_v3_server_info = ms.server_info


def server_info() -> dict:
    info = _v3_server_info()
    info["server"] = "Test_system/model_server_v4.py（model_server.py ＋ prompts_v3 ＋ prompts_v4）"
    info["definition_fix"] = prompts_v4.V4_VERSION
    for f in ("prompts_v4.py", "model_server_v4.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
