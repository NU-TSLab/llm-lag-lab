# ▶️ model_server_v3.py
# - model_server.py を、修正版の応答プロンプト（prompts_v3.py）で動かす起動用ファイル（2026-11-09）
# - 既存の model_server.py・prompts.py・prompts_low0.py・model_server_low0.py は変更しない。読み込んだあとに差し替える
#   1. prompts.build_messages → prompts_v3.build_messages（推定あり条件の「低」「中」の文面が変わる。「高」・なし条件は同じ）
#   2. run_query → 生成後の処理を足したもの
#      - 両条件・全理解度：Markdown の記法と資料番号の言及を取り除く（prompts_v3.clean_response。問題点 9）
#      - 推定あり・「低」：専門用語（新しい辞書で難易度 1 以上）、長すぎる文、多すぎる文があれば、1 回だけ書き直させる（問題点 6）
#      - 結果は推定の過程（estimation_trace.v3_check）に残す（experiment.py が DB に残すのは決まった項目だけのため）
#   3. server_info → 版とファイルのハッシュを追加
# - 確認用の環境変数（本番では設定しない）
#   EXP_PROMPT_SET = v3（既定）/ low0（model_server_low0.py と同じ）/ base（prompts.py のまま）… 比較のため
#   EXP_ALLOW_FORCE_LEVEL = 1 のとき、/query の force_level（低・中・高）で推定結果を置き換えられる（プロンプトの確認用）

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prompts  # noqa: E402
import prompts_low0  # noqa: E402
import prompts_v3  # noqa: E402

PROMPT_SET = os.getenv("EXP_PROMPT_SET", "v3")
assert PROMPT_SET in ("v3", "low0", "base"), PROMPT_SET
ALLOW_FORCE_LEVEL = os.getenv("EXP_ALLOW_FORCE_LEVEL") == "1"
TERM_MIN = 1.0

_orig_prompt_version = prompts.prompt_version
if PROMPT_SET == "v3":
    prompts.build_messages = prompts_v3.build_messages
    prompts.prompt_version = lambda version="v1": f"{_orig_prompt_version(version)}+{prompts_v3.V3_VERSION}"
elif PROMPT_SET == "low0":
    prompts.build_messages = prompts_low0.build_messages
    prompts.prompt_version = lambda version="v1": f"{_orig_prompt_version(version)}+{prompts_low0.LOW0_VERSION}"

import model_server as ms  # noqa: E402
import estimation_v2  # noqa: E402
from flask import request  # noqa: E402

_vocab = ms.vocab_v2 or estimation_v2.VocabScorer(ms.embedder)


def technical_terms(text: str) -> list[str]:
    _, sp = _vocab.trace(text)
    out = []
    for r in sp["terms"]:
        if (r.get("value") or 0) >= TERM_MIN and r["term"] not in out:
            out.append(r["term"])
    return out


def low_problems(text: str) -> tuple[list[str], dict]:
    terms = technical_terms(text)
    sents = prompts_v3.sentences(text)
    long_s = [s for s in sents if len(s) > prompts_v3.LOW_MAX_SENTENCE_CHARS]
    problems = []
    if terms:
        problems.append("次の語を、日常の言葉に言い換える：" + "、".join(terms))
    if long_s:
        problems.append(f"{prompts_v3.LOW_MAX_SENTENCE_CHARS}字を超える長い文を、短い文に分ける："
                        + " / ".join(s[:30] + "…" for s in long_s))
    if len(sents) > prompts_v3.LOW_MAX_SENTENCES:
        problems.append(f"文の数を5文以内にまとめる（今は {len(sents)} 文）")
    return problems, {"terms": terms, "n_sentences": len(sents), "long_sentences": len(long_s),
                      "max_sentence_chars": max((len(s) for s in sents), default=0)}


# ---------- 確認用：推定結果の置き換え ----------
_orig_estimate = ms.estimate_comprehension


def estimate_comprehension(user_input: str) -> dict:
    est = _orig_estimate(user_input)
    if ALLOW_FORCE_LEVEL:
        try:
            forced = (request.get_json(silent=True) or {}).get("force_level")
        except RuntimeError:  # リクエストの外（呼ばれない想定）
            forced = None
        if forced in ("低", "中", "高"):
            est["trace"]["forced_level"] = {"estimated": est["comprehension"], "forced": forced}
            est["comprehension"] = forced
    return est


ms.estimate_comprehension = estimate_comprehension

# ---------- 生成後の処理 ----------
_orig_run_query = ms.run_query


def run_query(history: list, condition: str) -> dict:
    result = _orig_run_query(history, condition)
    if PROMPT_SET == "base":
        return result
    t = time.perf_counter()
    question = next((h.get("content") or "" for h in reversed(history) if h.get("role") == "user"), "")
    first = result["response"]
    check = {"prompt_set": PROMPT_SET, "version": prompts_v3.V3_VERSION if PROMPT_SET == "v3" else prompts_low0.LOW0_VERSION,
             "first_response": first, "rewritten": False}
    response = first
    is_low = condition == "with" and result.get("comprehension") == "低"
    if is_low:
        if PROMPT_SET == "v3":
            problems, info = low_problems(response)
            msgs = prompts_v3.low_rewrite_messages(question, response, problems) if problems else None
        else:  # low0：専門用語だけを確かめる（model_server_low0.py と同じ）
            info = {"terms": technical_terms(response)}
            problems = [f"専門用語：{'、'.join(info['terms'])}"] if info["terms"] else []
            msgs = prompts_low0.rewrite_messages(question, response, info["terms"]) if problems else None
        check.update(low_first=info, low_problems=problems)
        if msgs:
            rewritten = ms.gen_client.chat_completion(model=ms.LLM_MODEL, messages=msgs, max_tokens=prompts.MAX_TOKENS,
                                                      temperature=prompts.RETRY_TEMPERATURE, reasoning_effort="low")
            if rewritten and not prompts.degenerate_reason(rewritten):
                response = rewritten
                check["rewritten"] = True
            else:
                check["rewrite_failed"] = prompts.degenerate_reason(rewritten) or "empty"
    if PROMPT_SET == "v3":
        response, fixes = prompts_v3.clean_response(response)
        check["clean_fixes"] = fixes
    if is_low:
        check["low_final"] = low_problems(response)[1] if PROMPT_SET == "v3" else {"terms": technical_terms(response)}
    result["response"] = response
    result["ends_with_question"] = prompts.ends_with_question(response)
    check["post_sec"] = round(time.perf_counter() - t, 2)
    result["v3_check"] = check
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["v3_check"] = check
    if isinstance(result.get("timings_sec"), dict):
        result["timings_sec"]["post_check"] = check["post_sec"]
    return result


ms.run_query = run_query

_orig_server_info = ms.server_info


def server_info() -> dict:
    info = _orig_server_info()
    info["server"] = f"Test_system/model_server_v3.py（model_server.py ＋ prompts_v3。prompt_set = {PROMPT_SET}）"
    info["prompt_set"] = PROMPT_SET
    info["allow_force_level"] = ALLOW_FORCE_LEVEL
    for f in ("prompts_v3.py", "prompts_low0.py", "model_server_v3.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
