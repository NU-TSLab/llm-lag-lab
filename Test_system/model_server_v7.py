# ▶️ model_server_v7.py
# - model_server_v6.py に、①推定の基準 第 2 版、②応答時間の短縮（目安 30 秒）、③応答の幅（9 本の研究の一覧）を足した起動用ファイル（2026-11-16）
# - 既存の model_server*.py・prompts*.py・estimation_*.py は変更しない。読み込んだあとにメモリ上で差し替える
# - 両条件で同じ処理を通す（応答時間の条件差を作らない）
#   ① 推定（estimation_novice_v2.py）：専門語彙 0 かつ jReadability 2.5 以上も「低」。中・高の分け方もルールにし、LLM を呼ばない
#   ② 応答時間：1 回の質問で LLM を呼ぶのは、ふつうは応答の生成の 1 回だけにする
#      - 状態要約（state_summary）の LLM 呼び出しをやめる（推定あり条件のプロンプトの「ユーザーの状態（参考）」は「（なし）」になる）
#      - 検索の質問の書き換え（指示語の補い・専門用語の補い）を LLM ではなく、
#        「直前のユーザーの質問と合わせた文でも検索する」「日常の言葉 → 論文の用語の対応表で補って検索する」にする
#      - 作り直し（断った応答・「低」の書き直し）は、そこまでの経過が EXP_RETRY_BUDGET_SEC（既定 12 秒）未満のときだけ行う
#   ③ 応答の幅（prompts_v5.py）：共通プロンプトに 9 本の研究の一覧を入れ、「記録がありません」と断らずに答えさせる。
#      断った応答になったら（時間に余裕があるときだけ）1 回作り直す（用語の質問も、そうでない質問も同じ）
# - 起動：EXP_MODEL_PORT=3101 ../rakuten-env/bin/python model_server_v7.py

import os
import re
import threading
import time

import prompts  # noqa: E402
import prompts_v4  # noqa: E402
import prompts_v5  # noqa: E402
import model_server_v6 as v6  # noqa: E402  （model_server・v3・v4・v5・v6 の差し替えを行う）
import estimation_context  # noqa: E402
import estimation_novice as nov  # noqa: E402
import estimation_novice_v2 as nov2  # noqa: E402
import estimation_trace  # noqa: E402
import estimation_v2  # noqa: E402

v5, v3, ms = v6.v5, v6.v3, v6.ms
v4 = v5.v4
HERE = v6.HERE
V7_VERSION = "v7-2026-11-16a"
RETRY_BUDGET_SEC = float(os.getenv("EXP_RETRY_BUDGET_SEC", "12"))

# ---------- ③ 共通プロンプト（両条件・すべての理解度で同じ） ----------
prompts.COMMON_SYSTEMS[ms.PROMPT_KEY] = prompts_v5.COMMON_SYSTEM_V5  # メモリ上だけ
_v6_prompt_version = prompts.prompt_version
prompts.prompt_version = lambda version="v1": f"{_v6_prompt_version(version)}+{prompts_v5.V5_VERSION}+{V7_VERSION}"

_t = threading.local()


def _elapsed() -> float:
    return time.perf_counter() - getattr(_t, "t0", time.perf_counter())


# ---------- ① 推定（LLM を呼ばない） ----------
def estimate_comprehension(user_input: str) -> dict:
    t0 = time.perf_counter()
    sentence = nov.sentence_trace(user_input)
    extraction, specialized = v5._vocab.trace(user_input)
    if v5.CONTEXT_ON:
        specialized = estimation_context.apply(specialized, user_input, v5._request_history(),
                                               exclude_echo=v5.CONTEXT_MODE == "all")
    sentence_score, vocab_score = float(sentence["score"]), float(specialized["score"])
    jread = (sentence.get("jreadability") or {}).get("score")
    comprehension, why = nov2.classify(user_input, sentence_score, vocab_score, jread)
    raw = f"rule: {comprehension}"
    return {
        "comprehension": comprehension, "sentence_score": sentence_score, "vocab_score": vocab_score,
        "specialized_terms": extraction["terms"], "classification_raw": raw,
        "trace": {
            "version": estimation_v2.TRACE_VERSION + (f"+{estimation_context.CONTEXT_VERSION}:{v5.CONTEXT_MODE}" if v5.CONTEXT_ON else "")
                       + f"+{nov.NOVICE_VERSION}+{nov2.NOVICE_V2_VERSION}",
            "method": ms.ESTIMATION_METHOD, "input": user_input,
            "sentence": sentence, "extraction": extraction, "specialized": specialized,
            "classification": {"prompt": None, "raw": raw, "result": comprehension, "rule": why, "llm_called": False,
                               "parsed": True, "reference": estimation_trace.rule_reference(sentence_score, vocab_score)},
            "duration_sec": round(time.perf_counter() - t0, 2),
        },
    }


v3._orig_estimate = estimate_comprehension


# ---------- ② 状態要約・書き換えの LLM 呼び出しをやめる ----------
class _NoStateLLM:
    """ms.llm の代わり。状態要約は作らない（空文字）。呼ばれた回数だけ数える"""
    calls = 0

    def generate_state(self, prompt: str) -> str:
        _NoStateLLM.calls += 1
        return ""


ms.llm = _NoStateLLM()

# 日常の言葉 → 論文の用語（検索の補いだけに使う。応答のプロンプトには入れない）
LAY_TO_TERMS = [
    (r"ずれ|ずら|タイミング", "オフセット"),
    (r"青の(長さ|時間|割合)|青信号の(長さ|時間)", "青時間 スプリット"),
    (r"ひと回り|一周|周期", "サイクル長"),
    (r"遺伝|進化|レシピ|交叉|突然変異|ＧＡ|GA", "遺伝的アルゴリズム GA 個体 世代"),
    (r"ＡＩ|AI|人工知能|学習|ごほうび|得点|ポイント|DQN|ＤＱＮ", "DQN 深層強化学習 エージェント 報酬"),
    (r"列|並んで|待って(いる|る)車|待ち行列", "滞留長 予測"),
    (r"通り抜け|かかる時間|旅行", "平均旅行時間 ATT"),
    (r"渋滞|混む|混雑|待ち時間|止ま", "遅れ時間 停車台数"),
    (r"かたまり|まとめて走|車の列をまとめ", "車群 走行パターン"),
    (r"上り|下り|行きと帰り", "上下需要率"),
    (r"最初の候補|はじめの候補|最初に用意", "初期個体群"),
    (r"背景|なぜ必要|目的|何のため", "背景 目的 渋滞 信号制御"),
    (r"結果|どうなった|分かった|わかった|効果", "まとめ 結果 ATT 短縮"),
]


def _lay_expand(text: str) -> list[str]:
    out = []
    for pat, terms in LAY_TO_TERMS:
        if re.search(pat, text or "") and terms not in out:
            out.append(terms)
    return out


def process_query_v7(history: list, user_input: str) -> dict:
    """model_server.process_query_v2 と同じ形を返す。LLM は使わない
    1. 質問のまま検索
    2. 前に会話があり、指示語・省略がありそうなら、直前のユーザーの質問と合わせた文でも検索
    3. 最も近い資料の類似度が expand_below_similarity 未満なら、日常の言葉に対応する論文の用語を足した文でも検索"""
    info = {"version": V7_VERSION, "llm": False, "coref": None, "expand": None, "search_queries": []}
    prior_users = [(t.get("content") or "").strip() for t in history[:-1] if t.get("role") == "user"]
    found = {}

    def search(q, source):
        ms._merge_candidates(found, ms.search_similar(ms.embedder.encode(q), ms.MAX_RESULTS, ms.SEARCH_PDF_NAMES), source)
        info["search_queries"].append(q)

    search(user_input, "original")
    reason = None
    if prior_users and ms.DEMONSTRATIVE.search(user_input):
        reason = "指示語あり"
    elif prior_users and len(user_input) <= ms.SHORT_QUERY_CHARS:
        reason = "短い質問（省略の可能性）"
    if reason:
        q = f"{prior_users[-1]} {user_input}"
        search(q, "context")
        info["coref"] = {"reason": reason, "output": q, "accepted": True, "method": "直前の質問と合わせて検索"}
    else:
        info["coref"] = {"reason": "指示語・省略なし" if prior_users else "最初の質問", "accepted": False, "skipped": True}
    top = max((v[1] for v in found.values()), default=0.0)
    if top < float(ms.PIPELINE["expand_below_similarity"]):
        terms = _lay_expand(user_input + " " + (prior_users[-1] if reason else ""))
        if terms:
            q = f"{user_input} {' '.join(terms)}"
            search(q, "expanded")
            info["expand"] = {"reason": f"最も近い資料の類似度 {top:.3f} < {ms.PIPELINE['expand_below_similarity']}",
                              "output": q, "new_terms": terms, "accepted": True, "method": "対応表"}
        else:
            info["expand"] = {"reason": f"類似度 {top:.3f}、対応表に当てはまる言葉なし", "accepted": False}
    else:
        info["expand"] = {"reason": f"最も近い資料の類似度 {top:.3f} ≥ {ms.PIPELINE['expand_below_similarity']}",
                          "accepted": False, "skipped": True}
    candidates = sorted(found.values(), key=lambda x: -x[1])[:ms.MAX_RESULTS]
    return {"clarified_query": user_input, "hint": None, "candidates": candidates, "info": info}


ms.process_query_v2 = process_query_v7

# ---------- ② 作り直しは時間に余裕があるときだけ ----------
_v3_low_problems = v3.low_problems


def low_problems(text: str):
    problems, info = _v3_low_problems(text)
    if problems and _elapsed() >= RETRY_BUDGET_SEC and not getattr(_t, "low_checked", False):
        info = dict(info, skipped_for_time=round(_elapsed(), 1))
        problems = []
    _t.low_checked = True  # 2 回目（書き直し後の確認）は記録だけ
    return problems, info


v3.low_problems = low_problems
prompts_v4.is_refusal = lambda text: False  # v4 の用語の質問だけの作り直しは使わず、下で（時間に余裕があるときだけ）まとめて行う

_v4_inner = v3._orig_run_query  # model_server_v4.run_query_with_definition


def run_query_inner(history: list, condition: str) -> dict:
    result = _v4_inner(history, condition)
    chk = {"version": prompts_v5.V5_VERSION, "refused_first": False, "retried": False}
    t = time.perf_counter()
    if prompts_v5.is_refusal(result["response"]):
        chk["refused_first"] = True
        chk["first_response"] = result["response"]
        msgs = getattr(v4._local, "messages", None)
        if msgs and _elapsed() < RETRY_BUDGET_SEC:
            msgs = [dict(m) for m in msgs]
            msgs[-1]["content"] += prompts_v5.REFUSAL_NUDGE
            again = ms.gen_client.chat_completion(model=ms.LLM_MODEL, messages=msgs, max_tokens=prompts.MAX_TOKENS,
                                                  temperature=prompts.RETRY_TEMPERATURE, reasoning_effort="low")
            if again and not prompts.degenerate_reason(again):
                result["response"] = again
                chk["retried"] = True
                chk["still_refused"] = prompts_v5.is_refusal(again)
        else:
            chk["skipped_for_time"] = round(_elapsed(), 1)
    chk["sec"] = round(time.perf_counter() - t, 2)
    result["refusal_check"] = chk
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["refusal_check"] = chk
    if isinstance(result.get("timings_sec"), dict):
        result["timings_sec"]["refusal_retry"] = chk["sec"]
    return result


v3._orig_run_query = run_query_inner

_v3_run_query = ms.run_query  # model_server_v3.run_query（「低」の書き直し・後処理）


def run_query(history: list, condition: str) -> dict:
    _t.t0, _t.low_checked = time.perf_counter(), False
    calls0 = _NoStateLLM.calls
    result = _v3_run_query(history, condition)
    result["v7"] = {"version": V7_VERSION, "retry_budget_sec": RETRY_BUDGET_SEC, "state_llm_skipped": _NoStateLLM.calls - calls0,
                    "total_sec": round(_elapsed(), 2)}
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["v7"] = result["v7"]
    return result


ms.run_query = run_query

_v6_server_info = ms.server_info


def server_info() -> dict:
    info = _v6_server_info()
    info["server"] = "Test_system/model_server_v7.py（model_server_v6 ＋ estimation_novice_v2 ＋ prompts_v5 ＋ LLM 呼び出しの削減）"
    info["v7"] = {"version": V7_VERSION, "retry_budget_sec": RETRY_BUDGET_SEC, "estimation": nov2.NOVICE_V2_VERSION,
                  "prompt": prompts_v5.V5_VERSION}
    for f in ("estimation_novice_v2.py", "prompts_v5.py", "model_server_v7.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE, f))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
