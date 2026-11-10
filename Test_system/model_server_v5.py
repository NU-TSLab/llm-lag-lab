# ▶️ model_server_v5.py
# - model_server_v4.py に、対話の文脈を使った専門語彙難易度の補正（estimation_context.py）を足した起動用ファイル（2026-11-10）
# - 既存の model_server.py・model_server_v3.py・model_server_v4.py・estimation_v2.py は変更しない。読み込んだあとに差し替える
#   理解度推定（estimation_method = v2_jreadability_newdict のときだけ）：
#     意味を尋ねている語（「〜とは何ですか」）を専門語彙の平均から除いてから分類する（EXP_CONTEXT_MODE=all のときは応答に出てきた語も除く）
#     履歴は /query の history から取る。/estimate は history があれば使い、なければ補正なし（trace.specialized.context.history_available = False）
#   結果は推定の過程（estimation_trace.specialized.context）に残る。補正前の値は score_without_context
# - 環境変数（確認用。本番では設定しない）
#   EXP_CONTEXT_MODE = asked（既定：意味を尋ねている語だけ除く）／all（応答に出てきた語も除く）／off（補正なし）… 比較用
#   既定を asked にした理由（2026-11-10 の検証、20261110_context_vocab/out/compare_methods.txt）：
#     all にすると、応答の語を使った「高」の質問まで専門語彙が 0 になり「高」に上がりにくい。
#     「語がなくなったら文章難易度だけで判定」（A）は「中」を「高」と誤る数が増え、全体の一致も下がった
#   ほかは model_server_v3.py・model_server_v4.py と同じ（EXP_ALLOW_FORCE_LEVEL=1 で理解度を固定できる）

import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import model_server_v4 as v4  # noqa: E402  （model_server・v3・v4 の差し替えを行う）
import estimation_context  # noqa: E402
import estimation_trace  # noqa: E402
import estimation_v2  # noqa: E402
from flask import request  # noqa: E402

v3, ms = v4.v3, v4.ms
CONTEXT_MODE = os.getenv("EXP_CONTEXT_MODE", "asked")
assert CONTEXT_MODE in ("all", "asked", "off"), CONTEXT_MODE
CONTEXT_ON = CONTEXT_MODE != "off"
assert ms.ESTIMATION_METHOD == estimation_v2.METHOD, "model_server_v5.py は estimation_method = v2_jreadability_newdict のときだけ使う"
_vocab = ms.vocab_v2


def _request_history():
    try:
        data = request.get_json(silent=True) or {}
    except RuntimeError:  # リクエストの外
        return None
    h = data.get("history")
    return h if isinstance(h, list) else None


def estimate_comprehension(user_input: str) -> dict:
    """model_server.estimate_comprehension（v2 の部分）と同じ。専門語彙を文脈で補正してから分類する（LLM の分類は 1 回だけ）"""
    t0 = time.perf_counter()
    sentence = estimation_v2.sentence_trace(user_input)
    extraction, specialized = _vocab.trace(user_input)
    if CONTEXT_ON:
        specialized = estimation_context.apply(specialized, user_input, _request_history(),
                                               exclude_echo=CONTEXT_MODE == "all")
    sentence_score, vocab_score = float(sentence["score"]), float(specialized["score"])
    prompt = ms.difficulty_prompt(sentence_score, vocab_score)
    comprehension, raw = ms.classify_comprehension(sentence_score, vocab_score)
    return {
        "comprehension": comprehension, "sentence_score": sentence_score, "vocab_score": vocab_score,
        "specialized_terms": extraction["terms"], "classification_raw": raw,
        "trace": {
            "version": estimation_v2.TRACE_VERSION + (f"+{estimation_context.CONTEXT_VERSION}:{CONTEXT_MODE}" if CONTEXT_ON else ""),
            "method": ms.ESTIMATION_METHOD, "input": user_input,
            "sentence": sentence, "extraction": extraction, "specialized": specialized,
            "classification": {"prompt": prompt, "raw": raw, "result": comprehension,
                               "parsed": bool(re.search(r"理解度\s*[:]?\s*(低|中|高)", raw)),
                               "reference": estimation_trace.rule_reference(sentence_score, vocab_score)},
            "duration_sec": round(time.perf_counter() - t0, 2),
        },
    }


v3._orig_estimate = estimate_comprehension  # v3 の estimate_comprehension（理解度の固定）はこれを呼ぶ

_v4_server_info = ms.server_info


def server_info() -> dict:
    info = _v4_server_info()
    info["server"] = "Test_system/model_server_v5.py（model_server.py ＋ prompts_v3 ＋ prompts_v4 ＋ estimation_context）"
    info["context_exclude"] = {"mode": CONTEXT_MODE, "version": estimation_context.CONTEXT_VERSION}
    for f in ("estimation_context.py", "model_server_v5.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
