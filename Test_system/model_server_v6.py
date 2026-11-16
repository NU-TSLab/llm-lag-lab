# ▶️ model_server_v6.py
# - model_server_v5.py（文脈の補正 asked）に、初学者に合わせた推定の基準（estimation_novice.py）を足した起動用ファイル（2026-11-16）
# - 既存の model_server*.py・estimation_*.py は変更しない。読み込んだあとに差し替える
# - 変えた点（詳しくは estimation_novice.py）
#   1. 文章難易度の初級の境目を jReadability 4.5 → 3.5
#   2. 「簡単に」「分からない」など易しい説明の依頼の言葉があり、専門語彙 < 2 なら「低」
#   3. ルールで「低」に決まるときは LLM の分類を呼ばない（trace.classification.raw は "rule: 低"）
# - 応答のプロンプト・検索・文脈の補正などは model_server_v5.py と同じ
# - 起動：EXP_MODEL_PORT=3101 ../rakuten-env/bin/python model_server_v6.py

import os
import re
import time

import model_server_v5 as v5  # noqa: E402  （model_server・v3・v4・v5 の差し替えを行う）
import estimation_context  # noqa: E402
import estimation_novice as nov  # noqa: E402
import estimation_trace  # noqa: E402
import estimation_v2  # noqa: E402

v3, ms = v5.v3, v5.ms
HERE = v5.HERE


def estimate_comprehension(user_input: str) -> dict:
    t0 = time.perf_counter()
    sentence = nov.sentence_trace(user_input)
    extraction, specialized = v5._vocab.trace(user_input)
    if v5.CONTEXT_ON:
        specialized = estimation_context.apply(specialized, user_input, v5._request_history(),
                                               exclude_echo=v5.CONTEXT_MODE == "all")
    sentence_score, vocab_score = float(sentence["score"]), float(specialized["score"])
    prompt = ms.difficulty_prompt(sentence_score, vocab_score)
    low = nov.rule_low(user_input, sentence_score, vocab_score)
    if low:
        comprehension, raw = "低", "rule: 低"
    else:
        comprehension, raw = ms.classify_comprehension(sentence_score, vocab_score)
    return {
        "comprehension": comprehension, "sentence_score": sentence_score, "vocab_score": vocab_score,
        "specialized_terms": extraction["terms"], "classification_raw": raw,
        "trace": {
            "version": estimation_v2.TRACE_VERSION + (f"+{estimation_context.CONTEXT_VERSION}:{v5.CONTEXT_MODE}" if v5.CONTEXT_ON else "")
                       + f"+{nov.NOVICE_VERSION}",
            "method": ms.ESTIMATION_METHOD, "input": user_input,
            "sentence": sentence, "extraction": extraction, "specialized": specialized,
            "classification": {"prompt": prompt, "raw": raw, "result": comprehension, "rule_low": low,
                               "parsed": bool(low) or bool(re.search(r"理解度\s*[:]?\s*(低|中|高)", raw)),
                               "reference": estimation_trace.rule_reference(sentence_score, vocab_score)},
            "duration_sec": round(time.perf_counter() - t0, 2),
        },
    }


v3._orig_estimate = estimate_comprehension  # v3 の estimate_comprehension（理解度の固定）はこれを呼ぶ

_v5_server_info = ms.server_info


def server_info() -> dict:
    info = _v5_server_info()
    info["server"] = "Test_system/model_server_v6.py（model_server_v5 ＋ estimation_novice）"
    info["novice_threshold"] = {"version": nov.NOVICE_VERSION, "low_jread_min": nov.LOW_JREAD_MIN,
                                "easy_vocab_lt": nov.EASY_VOCAB_LT}
    for f in ("estimation_novice.py", "model_server_v6.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
