# ▶️ model_server_low0.py
# - model_server.py を、理解度「低」の応答だけ強化版のプロンプト（prompts_low0.py）で動かす起動用ファイル（2026-11-09）
# - 既存の model_server.py・prompts.py は変更しない。読み込んだあとに次の 3 つだけを差し替える
#   1. prompts.build_messages → prompts_low0.build_messages（推定あり・理解度「低」のときだけ文面が変わる）
#   2. run_query → 生成後に専門用語の確認を足したもの：推定あり・「低」の応答に、新しい専門用語辞書（難易度 1 以上）の語が
#      残っていれば、その語を挙げて 1 回だけ日常の言葉に書き換えさせる。結果は応答の記録（low0_check）に残す
#   3. server_info → 版（prompt_version に +low0 が付く）とファイルのハッシュを追加
# - 起動：model_server.py の代わりにこのファイルを起動する（ポートなどの環境変数は同じ。EXP_MODEL_PORT 既定 3101）

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prompts  # noqa: E402  （Test_system/prompts.py。model_server より先に読み込み、同じものを使わせる）
import prompts_low0  # noqa: E402

LOW0_TERM_MIN = 1.0  # 応答の語の値がこれ以上なら「専門用語」とみなす（新しい辞書の難易度 1〜3）

_orig_prompt_version = prompts.prompt_version
prompts.build_messages = prompts_low0.build_messages
prompts.prompt_version = lambda version="v1": f"{_orig_prompt_version(version)}+{prompts_low0.LOW0_VERSION}"

import model_server as ms  # noqa: E402  （読み込み時にモデル・辞書を準備する。app.run はここでは行われない）
import estimation_v2  # noqa: E402

_vocab = ms.vocab_v2 or estimation_v2.VocabScorer(ms.embedder)


def technical_terms(text: str) -> list[str]:
    """応答に含まれる専門用語（新しい辞書で値が LOW0_TERM_MIN 以上の語。重複は除く）"""
    _, sp = _vocab.trace(text)
    out = []
    for r in sp["terms"]:
        if (r.get("value") or 0) >= LOW0_TERM_MIN and r["term"] not in out:
            out.append(r["term"])
    return out


_orig_run_query = ms.run_query


def run_query(history: list, condition: str) -> dict:
    result = _orig_run_query(history, condition)
    if not (condition == "with" and result.get("comprehension") == "低"):
        return result
    t = time.perf_counter()
    first = result["response"]
    terms = technical_terms(first)
    check = {"version": prompts_low0.LOW0_VERSION, "terms_first": terms, "rewritten": False,
             "first_response": None, "terms_final": terms, "rewrite_sec": 0.0}
    if terms:
        question = next((h.get("content") or "" for h in reversed(history) if h.get("role") == "user"), "")
        rewritten = ms.gen_client.chat_completion(model=ms.LLM_MODEL,
                                                  messages=prompts_low0.rewrite_messages(question, first, terms),
                                                  max_tokens=prompts.MAX_TOKENS, temperature=prompts.RETRY_TEMPERATURE,
                                                  reasoning_effort="low")
        if rewritten and not prompts.degenerate_reason(rewritten):
            result["response"] = rewritten
            result["ends_with_question"] = prompts.ends_with_question(rewritten)
            check.update(rewritten=True, first_response=first, terms_final=technical_terms(rewritten))
        else:
            check["rewrite_failed"] = prompts.degenerate_reason(rewritten) or "empty"
    check["rewrite_sec"] = round(time.perf_counter() - t, 2)
    result["low0_check"] = check
    # 実験アプリ（experiment.py）は決まった項目だけを DB に残すため、推定の過程（estimation_trace）と時間（timings_sec）にも入れる
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["low0_check"] = check
    if isinstance(result.get("timings_sec"), dict):
        result["timings_sec"]["low0_check"] = check["rewrite_sec"]
    return result


ms.run_query = run_query

_orig_server_info = ms.server_info


def server_info() -> dict:
    info = _orig_server_info()
    info["server"] = "Test_system/model_server_low0.py（model_server.py ＋ 理解度「低」の強化プロンプト）"
    info["low0"] = {"version": prompts_low0.LOW0_VERSION, "term_min": LOW0_TERM_MIN}
    info["source_hashes"]["prompts_low0.py"] = ms._sha256(os.path.join(HERE, "prompts_low0.py"))
    info["source_hashes"]["model_server_low0.py"] = ms._sha256(os.path.abspath(__file__))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
