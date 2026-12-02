# ▶️ model_server_v10.py
# - 次の実験（app_v7.py）用のモデルサーバー（2026-12-02）。model_server_v8.py（11/19 の実験で使った版）をそのまま読み込み、
#   メモリ上で差し替える。既存の model_server*.py・prompts*.py・estimation_*.py は変更しない。どの処理も両条件で同じ
#
# 1. 作り話（ハルシネーション）をなくす
#    a. 応答の指示文を prompts_v7.py に替える（07_プロンプト修正案 ＋ 08 の堅牢性テストで残った問題への対応）
#       範囲外の質問・関係のない質問・指示の上書きには、推測せず決まった一文で答える。数値・名前は資料にあるものだけ
#    b. 論文の「参考文献」の部分を、LLM に渡す資料から外す（参考文献の著者・年・数値を研究の内容と取り違えるのを防ぐ）
#    c. 資料・研究の一覧・質問・会話のどこにもない数値が答えに入っていたら、1 回だけ作り直す（作り直しても残れば、少ない方を使う）
#    d. 「資料には書かれていません」と断ったのに、質問に関係する資料が見つかっていたときだけ 1 回作り直す
#       （関係する資料がないときの断りは正しいので作り直さない）
#       範囲外の決まった一文だけで答えたときも、関係する資料が見つかっていれば、範囲外かをもう一度判断させる（範囲外なら同じ一文に戻る）
#       確認用ポートの試し（2026-12-02）で、「この研究で、車が通り抜ける時間はどのくらい短くなった？」（推定なし）に範囲外の一文で答えたため
#    e. LLM サーバーのエラーは 1 回だけ送り直す
#    f. 「低」の書き直し（推定ありだけ LLM をもう 1 回呼ぶ）を止める（07 の修正案どおり。条件で待ち時間が変わらないように）
#    g. 長さの指定をなくしたので、最大トークン数を 700 → 1000 にする（答えが途中で切れないように）
#    h. 後処理：記号の後に空白のない箇条書き（「-突然変異の…」）の記号も消す
# 2. 一度出てきた専門語彙を、理解度の推定から除く（estimation_seen.py）
#    それより前の質問文・応答文に出てきた語は、専門語彙難易度の平均から除く。chat1 で出た語も chat2 で除く
#    （アプリ app_v7.py が、LLM に渡す履歴とは別に、その参加者のそれまでの全発話を seen_history で送る）
# - 置き場所：Test_system/experiment_v7_20261202/2_model_server/（prompts_v7.py・estimation_seen.py も同じフォルダ。既存の model_server_v8.py などは Test_system から読み込む）
# - 起動：../start_v7.sh（アプリと一緒に起動）。モデルサーバーだけなら Test_system で
#         EXP_MODEL_PORT=3101 ../rakuten-env/bin/python experiment_v7_20261202/2_model_server/model_server_v10.py
#   確認用：EXP_MODEL_PORT=3102（本番の 3101 と同時に動かせる）

import os
import re
import sys
import threading
import time
import unicodedata

HERE_V10 = os.path.dirname(os.path.abspath(__file__))             # …/experiment_v7_20261202/2_model_server
TS = os.path.dirname(os.path.dirname(HERE_V10))                    # …/Test_system（model_server_v8.py などがある）
sys.path.insert(0, TS)
sys.path.insert(0, HERE_V10)

import model_server_v8 as v8  # noqa: E402  （model_server・v3〜v8 の差し替えを読み込む）
import estimation_seen  # noqa: E402
import estimation_novice as nov  # noqa: E402
import estimation_novice_v2 as nov2  # noqa: E402
import estimation_trace  # noqa: E402
import estimation_v2  # noqa: E402
import prompts  # noqa: E402
import prompts_low0  # noqa: E402
import prompts_v3  # noqa: E402
import prompts_v5  # noqa: E402
import prompts_v7 as p7  # noqa: E402
from flask import request  # noqa: E402

v7 = v8.v7
ms, v3, v4, v5 = v7.ms, v7.v3, v7.v4, v7.v5
HERE = v7.HERE
V10_VERSION = "v10-2026-12-02c"
RETRY_BUDGET_SEC = float(os.getenv("EXP_V10_RETRY_BUDGET_SEC", "45"))  # 作り直しは、ここまでの経過がこれ未満のときだけ
MAX_TOKENS_V10 = 1000

# ---------- 1a. 応答の指示文 ----------
prompts.COMMON_SYSTEMS[ms.PROMPT_KEY] = p7.COMMON_SYSTEM_V7
prompts_v3.system_prompt = p7.system_prompt          # 推定なし・推定あり（低・中・高）のシステムへの指示
prompts_low0.LOW_REMINDER = p7.LOW_REMINDER_V7
prompts_v3.MID_REMINDER = p7.MID_REMINDER_V7
prompts_v5.REFUSAL_NUDGE = p7.REFUSAL_NUDGE_V7
_pv = prompts.prompt_version
prompts.prompt_version = lambda version="v1": f"{_pv(version)}+{p7.V7_PROMPT_VERSION}+{V10_VERSION}"

# ---------- 1f・1g ----------
v3.low_problems = lambda text: ([], {"rewrite": "disabled_v10"})
prompts.MAX_TOKENS = MAX_TOKENS_V10

# ---------- 1b. 参考文献を資料から外す ----------
# データベースのチャンクでは、参考文献は「## 参考文献」「### 文献」「## 参 考 文 献」の見出しで始まる（9 本すべて確認済み）
_REF_HEAD = re.compile(r"^\s*#{1,6}\s*(参\s*考\s*文\s*献|文\s*献)\s*$")
_NEXT_SECTION = re.compile(r"^\s*(#{1,6}\s|!\[)")


def strip_references(text: str) -> tuple[str, bool]:
    """参考文献の見出しから、次の見出し・図までを取り除く。（残りの本文, 取り除いたか）"""
    out, skipping, removed = [], False, False
    for line in (text or "").splitlines():
        if _REF_HEAD.match(line):
            skipping, removed = True, True
            continue
        if skipping and _NEXT_SECTION.match(line):
            skipping = False
        if not skipping:
            out.append(line)
    return "\n".join(out).strip(), removed


_t10 = threading.local()
_orig_user_message = prompts.user_message


def user_message(query, chunks, clarified):
    kept, removed = [], 0
    for text, src in chunks:
        cleaned, cut = strip_references(text)
        removed += int(cut)
        if cleaned:
            kept.append((cleaned, src))
    if getattr(_t10, "info", None) is not None:
        _t10.info["references_removed"] = _t10.info.get("references_removed", 0) + removed
    return _orig_user_message(query, kept, clarified)


prompts.user_message = user_message  # prompts_v3.build_messages は prompts.user_message を呼ぶ

# ---------- 1e. LLM サーバーのエラーは 1 回だけ送り直す ----------
_gen_call = ms.gen_client.chat_completion


def chat_completion(*args, **kwargs):
    try:
        return _gen_call(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        if getattr(_t10, "info", None) is not None:
            _t10.info.setdefault("llm_errors", []).append(f"{type(e).__name__}: {str(e)[:200]}")
        time.sleep(2)
        return _gen_call(*args, **kwargs)


ms.gen_client.chat_completion = chat_completion

# ---------- 1h. 後処理 ----------
_v3_clean = prompts_v3.clean_response


def clean_response(text: str):
    s, fixes = _v3_clean(text)
    t = re.sub(r"(?m)^\s*[-*＊•・]\s*(?=\S)", "", s)
    if t != s:
        fixes = fixes + ["bullet_nospace"]
    return t, fixes


prompts_v3.clean_response = clean_response

# ---------- 1c・1d. 数値の確かめと、断りの作り直し ----------
_NUM = re.compile(r"(?<![\d.])\d+(?:\.\d+)?")
_UNIT_AFTER = re.compile(r"\s*(%|割|秒|s\b|m\b|台|世代|次元|km|分|時間|回|個|本|人|年|倍|サイクル|エピソード)")


def _norm_num_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"(?<=\d),(?=\d{3})", "", t)  # 150,051 → 150051


def _numbers(text: str) -> list[str]:
    """答えの中の、確かめる数値。1 桁の整数は単位が付くときだけ（「2つ」「1回目」のような言い回しは対象にしない）"""
    t = _norm_num_text(text)
    out = []
    for m in _NUM.finditer(t):
        n = m.group(0)
        if "." not in n and len(n) == 1 and not _UNIT_AFTER.match(t, m.end()):
            continue
        if n not in out:
            out.append(n)
    return out


def ungrounded_numbers(response: str, messages: list[dict]) -> list[str]:
    source = _norm_num_text("\n".join(m.get("content") or "" for m in messages))
    have = set(_NUM.findall(source))
    return [n for n in _numbers(response) if n not in have and n.rstrip("0").rstrip(".") not in have]


# prompts_v5.REFUSAL_RE が拾わない言い回し（確認用ポートの試しで「数値は資料には示されていません」がすり抜けた）
_REFUSAL_EXTRA = re.compile(r"(資料|論文|研究|一覧)[^。]{0,30}(示されて|載って|含まれて|述べられて|書いて|触れられて|言及されて)(い)?(ません|いない|おらず)")


def is_refusal(text: str) -> bool:
    t = (text or "").strip()
    if not t or p7.OUT_OF_SCOPE_SENTENCE in t:
        return False  # 範囲外の決まった一文は断りと見なさない
    return bool(prompts_v5.REFUSAL_RE.search(t) or _REFUSAL_EXTRA.search(t)) or p7.NOT_WRITTEN_SENTENCE in t


def is_out_of_scope_only(text: str) -> bool:
    """範囲外の決まった一文だけの答え（前後に短い言葉が付いたものを含む）"""
    t = (text or "").strip()
    return p7.OUT_OF_SCOPE_SENTENCE in t and len(t) <= len(p7.OUT_OF_SCOPE_SENTENCE) + 15


def relevant_found(result: dict) -> bool:
    """質問に関係する資料（類似度がしきい値以上で応答に使ったもの）が見つかっていたか"""
    return any(r.get("used") and r.get("kind") != "neighbor" for r in (result.get("retrieved") or []))


def _regenerate(msgs: list[dict], nudge: str) -> str:
    msgs = [dict(m) for m in msgs]
    msgs[-1]["content"] += nudge
    try:
        again = ms.gen_client.chat_completion(model=ms.LLM_MODEL, messages=msgs, max_tokens=prompts.MAX_TOKENS,
                                              temperature=prompts.RETRY_TEMPERATURE, reasoning_effort="low")
    except Exception as e:  # noqa: BLE001
        # 2026-12-02 予備実験：作り直しで LLM サーバーが 500（崩れた出力）を返すと、できていた最初の回答まで捨てて
        # 「応答の生成に失敗しました」になっていた。作り直しの失敗では最初の回答を残す（呼び出し側は "" なら置き換えない）
        if getattr(_t10, "info", None) is not None:
            _t10.info.setdefault("regenerate_failed", []).append(f"{type(e).__name__}: {str(e)[:200]}")
        return ""
    return "" if (not again or prompts.degenerate_reason(again)) else again


_v4_inner = v7._v4_inner  # model_server_v4.run_query_with_definition（→ model_server.run_query）


def run_query_inner(history: list, condition: str) -> dict:
    """v7.run_query_inner（断りの作り直し）の代わり。v3 の run_query（後処理）はこの結果に対して行う"""
    result = _v4_inner(history, condition)
    msgs = getattr(v4._local, "messages", None) or []
    chk = {"version": V10_VERSION, "refused_first": False, "refusal_retried": False, "ungrounded_first": [],
           "number_retried": False}
    t = time.perf_counter()
    # 1d'. 範囲外の一文だけで答えたが、関係する資料が見つかっていた：範囲外かをもう一度判断させる（範囲外なら同じ一文に戻る）
    if is_out_of_scope_only(result["response"]):
        chk["out_of_scope_first"] = True
        chk["relevant_found"] = relevant_found(result)
        if chk["relevant_found"] and msgs and v7._elapsed() < RETRY_BUDGET_SEC:
            again = _regenerate(msgs, p7.OUT_OF_SCOPE_RECHECK_V7)
            if again:
                chk.update(out_of_scope_rechecked=True, out_of_scope_first_response=result["response"],
                           still_out_of_scope=is_out_of_scope_only(again))
                result["response"] = again
    # 1d. 断りの作り直し：関係する資料が見つかっていたときだけ
    elif is_refusal(result["response"]):
        chk["refused_first"] = True
        chk["relevant_found"] = relevant_found(result)
        if chk["relevant_found"] and msgs and v7._elapsed() < RETRY_BUDGET_SEC:
            chk["first_response"] = result["response"]
            again = _regenerate(msgs, p7.REFUSAL_NUDGE_V7)
            if again:
                result["response"] = again
                chk["refusal_retried"] = True
                chk["still_refused"] = is_refusal(again)
        elif chk["relevant_found"]:
            chk["refusal_skipped_for_time"] = round(v7._elapsed(), 1)
    # 1c. 数値の確かめ
    bad = ungrounded_numbers(result["response"], msgs) if msgs else []
    chk["ungrounded_first"] = bad
    if bad and v7._elapsed() < RETRY_BUDGET_SEC:
        again = _regenerate(msgs, p7.NUMBER_NUDGE_V7.format(numbers="、".join(bad)))
        if again:
            bad2 = ungrounded_numbers(again, msgs)
            chk.update(number_retried=True, ungrounded_after=bad2, number_first_response=result["response"])
            if len(bad2) <= len(bad):
                result["response"] = again
    elif bad:
        chk["number_skipped_for_time"] = round(v7._elapsed(), 1)
    chk["sec"] = round(time.perf_counter() - t, 2)
    result["v10_check"] = chk
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["v10_check"] = chk
    if isinstance(result.get("timings_sec"), dict):
        result["timings_sec"]["v10_retry"] = chk["sec"]
    return result


v3._orig_run_query = run_query_inner


# ---------- 2. 一度出てきた専門語彙を推定から除く ----------
def _request_seen_history():
    """アプリが送るその参加者のそれまでの全発話（seen_history。chat1・chat2 を通して）。なければ LLM に渡す履歴（history）"""
    try:
        data = request.get_json(silent=True) or {}
    except RuntimeError:  # リクエストの外
        return None, None
    seen = data.get("seen_history")
    if isinstance(seen, list):
        return seen, "seen_history"
    h = data.get("history")
    return (h, "history") if isinstance(h, list) else (None, None)


def estimate_comprehension(user_input: str) -> dict:
    """model_server_v7.estimate_comprehension と同じ（LLM を呼ばない規則で分類）。専門語彙の文脈の補正だけを estimation_seen に替える"""
    t0 = time.perf_counter()
    sentence = nov.sentence_trace(user_input)
    extraction, specialized = v5._vocab.trace(user_input)
    hist, hist_source = _request_seen_history()
    specialized = estimation_seen.apply(specialized, user_input, hist)
    specialized["context"]["history_source"] = hist_source
    sentence_score, vocab_score = float(sentence["score"]), float(specialized["score"])
    jread = (sentence.get("jreadability") or {}).get("score")
    comprehension, why = nov2.classify(user_input, sentence_score, vocab_score, jread)
    raw = f"rule: {comprehension}"
    return {
        "comprehension": comprehension, "sentence_score": sentence_score, "vocab_score": vocab_score,
        "specialized_terms": extraction["terms"], "classification_raw": raw,
        "trace": {
            "version": f"{estimation_v2.TRACE_VERSION}+{estimation_seen.SEEN_VERSION}+{nov.NOVICE_VERSION}+{nov2.NOVICE_V2_VERSION}",
            "method": ms.ESTIMATION_METHOD, "input": user_input,
            "sentence": sentence, "extraction": extraction, "specialized": specialized,
            "classification": {"prompt": None, "raw": raw, "result": comprehension, "rule": why, "llm_called": False,
                               "parsed": True, "reference": estimation_trace.rule_reference(sentence_score, vocab_score)},
            "duration_sec": round(time.perf_counter() - t0, 2),
        },
    }


v3._orig_estimate = estimate_comprehension  # v3 の estimate_comprehension（理解度の固定）はこれを呼ぶ

# ---------- 記録 ----------
_v8_run_query = ms.run_query


def run_query(history: list, condition: str) -> dict:
    _t10.info = {}
    try:
        result = _v8_run_query(history, condition)
    finally:
        info, _t10.info = _t10.info, None
    result["v10"] = {"version": V10_VERSION, **info}
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["v10"] = result["v10"]
    return result


ms.run_query = run_query

_v8_server_info = ms.server_info


def server_info() -> dict:
    info = _v8_server_info()
    info["server"] = ("Test_system/experiment_v7_20261202/2_model_server/model_server_v10.py（model_server_v8 ＋ prompts_v7（作り話の防止）＋ 数値の確かめ・参考文献の除外 ＋ "
                      "estimation_seen（一度出てきた専門語彙を推定から除く））")
    info["v10"] = {"version": V10_VERSION, "prompt": p7.V7_PROMPT_VERSION, "estimation_seen": estimation_seen.SEEN_VERSION,
                   "retry_budget_sec": RETRY_BUDGET_SEC, "max_tokens": prompts.MAX_TOKENS, "low_rewrite": "disabled"}
    for f in ("model_server_v10.py", "prompts_v7.py", "estimation_seen.py"):
        info["source_hashes"][f] = ms._sha256(os.path.join(HERE_V10, f))
    return info


ms.server_info = server_info

# 差し替えが効いているかを、実際の組み立て関数で確かめる（起動時に失敗すれば止まる）
_chk = {}
for _cond, _lv in (("without", None), ("with", "低"), ("with", "中"), ("with", "高")):
    _m = prompts.build_messages(_cond, "確認の質問", [("本文\n## 参考文献\n[1] 著者「題名」(2003)", "例")], None, [], _lv, None,
                                ms.PROMPT_KEY)
    _chk[f"{_cond}_{_lv}"] = (p7.OUT_OF_SCOPE_SENTENCE in _m[0]["content"], "断らずに答えてください" not in _m[0]["content"],
                              ("［ユーザーに合わせた説明の難しさ］" in _m[0]["content"]) == (_cond == "with"),
                              "著者「題名」" not in _m[-1]["content"])
assert all(all(v) for v in _chk.values()), _chk

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
