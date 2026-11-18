# ▶️ model_server_v9.py
# - model_server_v8.py（v7 ＋ 対話履歴の流れ）に、v5 の実験（app_v5.py）用の 3 点を足した起動用ファイル（2026-11-18）
# - 既存の model_server*.py・prompts*.py は変更しない。読み込んだあとにメモリ上で差し替える。3 点とも両条件で同じ
#   1. 研究をしぼる：/query に papers（例 ["16_0010.pdf"]）があれば、その論文だけを検索し、共通プロンプトの
#      「『この研究』＝ 9 本の研究のまとまり」を「『この研究』＝ 今回の研究」に置き換える（9 本の一覧は背景として残す）
#      本実験（instance_v3）で、別の研究の数値を混ぜた回答（#164・#246・#255）があったため
#   2. 回答の決まりを足す（本実験の回答の確認で見つかった問題）
#      - 資料にない「実際の道路で試した・導入された」を作らない（#8・#89・#226・#342・#352）
#      - 回答に「資料」「資料1」「一覧の1-1」などの言葉を使わない（39 件）
#      - テストの答え・予想問題を作らない（#100・#102・#115・#116・#328〜#330）
#   3. テストの問題や答えそのものを聞く質問（アプリが test_seeking を付けて送る）には、LLM を呼ばずに決まった文で返す
#      理解度の推定（LLM なし）は記録する。estimation_trace.v9.test_seeking に理由を残す
# - 起動：EXP_MODEL_PORT=3101 ../rakuten-env/bin/python model_server_v9.py

import os
import threading
import time

from flask import request

import model_server_v8 as v8  # noqa: E402  （model_server・v3〜v8 の差し替えを行う）
import prompts  # noqa: E402

ms, v7 = v8.ms, v8.v7
HERE = v8.HERE
V9_VERSION = "v9-2026-11-18a"

# 1. 今回の研究（papers の論文名 → 研究の呼び方。共通プロンプトの 9 本の一覧の番号に合わせる）
FOCUS = {
    "16_0010.pdf": "1-1 初期個体群の作り方の研究（GA でオフセットを探すときに、最初の候補（初期個体群）の作り方を工夫した研究）",
    "16_2023005.pdf": "2. DQN で青の長さを決める研究（複数の交差点で、車の量の変化に合わせて AI が青の時間をその場で決める研究）",
}
CATALOG_THIS = "ユーザーが「この研究」と言うときは、次の9本の研究のまとまりを指します。"
RULE_THIS = "- 「この研究」「研究では」と聞かれたら、上の9本の研究のまとまりとして答えてください。"
FOCUS_BLOCK = """

［今回の研究］
この質問の時間でユーザーが学んでいるのは、上の一覧のうち「{focus}」です。ユーザーが「この研究」「研究では」と言うときは、この研究を指します。
- この研究について答えてください。ほかの研究の話は、ユーザーが聞いたときだけ短く触れ、ほかの研究の数値や条件をこの研究の話に混ぜないでください。"""
RULES_V9 = """
［答え方の追加の規則（v9）］
- ［資料］や上の一覧に書かれていない実験・試し方・結果（「実際の道路で試した」「町に導入された」など）を作ってはいけません。書かれていないことを聞かれたら、この研究はコンピュータの中で試した研究だと伝えてください。
- 回答の中で「資料」「資料1」「一覧の1-1」のような、参照の番号や言葉を使わないでください。「この研究では」のように書いてください。
- テストの問題や答えを予想したり、問題の形（選択肢など）で答えたりしないでください。"""
TEST_SEEKING_REPLY = ("この質問の時間では、テストの問題や答えそのものにはお答えできません。"
                      "画面に出ている3つの問いについて、分からないところや知りたいところを質問してください。")

_base_common = prompts.COMMON_SYSTEMS[ms.PROMPT_KEY]
assert CATALOG_THIS in _base_common and RULE_THIS in _base_common
prompts.COMMON_SYSTEMS[ms.PROMPT_KEY] = _base_common + RULES_V9  # papers がないとき（9 本のまとまり）
_v8_prompt_version = prompts.prompt_version
prompts.prompt_version = lambda version="v1": f"{_v8_prompt_version(version)}+{V9_VERSION}"
_scope = threading.Lock()


def _focused_common(focus: str) -> str:
    return (_base_common.replace(CATALOG_THIS, "ユーザーが学んでいる研究は、下の［今回の研究］に書いた1本です。次の9本は同じ研究室の研究で、背景として使ってください。")
            .replace(RULE_THIS, "- 「この研究」「研究では」と聞かれたら、下の［今回の研究］として答えてください。")
            + FOCUS_BLOCK.format(focus=focus) + RULES_V9)


def _request_data() -> dict:
    try:
        return request.get_json(silent=True) or {}
    except RuntimeError:  # リクエストの外（確認用の直接呼び出し）
        return {}


def _test_seeking_result(history: list, condition: str, reason: str) -> dict:
    user_input = next((h.get("content") or "" for h in reversed(history) if h.get("role") == "user"), "").strip()
    est = v7.estimate_comprehension(user_input)
    trace = dict(est["trace"], v9={"version": V9_VERSION, "test_seeking": reason, "llm_called": False})
    return {"condition": condition, "response": TEST_SEEKING_REPLY, "prompt_version": prompts.prompt_version(ms.PROMPT_KEY),
            "pipeline_version": ms.PIPELINE_VERSION, "query_processing": {"version": V9_VERSION, "test_seeking": reason},
            "regenerated": None, "degenerate": None, "ends_with_question": False,
            "comprehension_used_in_response": False, "comprehension": est["comprehension"],
            "estimation_method": ms.ESTIMATION_METHOD, "vocab_score": est["vocab_score"],
            "specialized_terms": est["specialized_terms"], "classification_raw": est["classification_raw"],
            "sentence_score": est["sentence_score"], "estimation_trace": trace, "state_summary": None,
            "clarified_query": user_input, "retrieved": [], "timings_sec": {"total": 0.0}}


_v8_run_query = ms.run_query


def run_query(history: list, condition: str) -> dict:
    data = _request_data()
    papers = [p for p in (data.get("papers") or []) if isinstance(p, str)]
    reason = data.get("test_seeking")
    if reason:
        return _test_seeking_result(history, condition, str(reason))
    t0 = time.perf_counter()
    with _scope:  # 検索の範囲・共通プロンプトはモジュールの値なので、1 件ずつ差し替える（/query は _lock の中で呼ばれる）
        saved_names, saved_common = ms.SEARCH_PDF_NAMES, prompts.COMMON_SYSTEMS[ms.PROMPT_KEY]
        focus = FOCUS.get(papers[0]) if len(papers) == 1 else None
        try:
            if papers:
                ms.SEARCH_PDF_NAMES = papers
            if focus:
                prompts.COMMON_SYSTEMS[ms.PROMPT_KEY] = _focused_common(focus)
            result = _v8_run_query(history, condition)
        finally:
            ms.SEARCH_PDF_NAMES, prompts.COMMON_SYSTEMS[ms.PROMPT_KEY] = saved_names, saved_common
    info = {"version": V9_VERSION, "papers": papers or None, "focus": focus, "sec": round(time.perf_counter() - t0, 2)}
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["v9"] = info
    return result


ms.run_query = run_query

_v8_server_info = ms.server_info


def server_info() -> dict:
    info = _v8_server_info()
    info["server"] = "Test_system/model_server_v9.py（model_server_v8 ＋ 研究をしぼる・回答の決まり・テストの答えを聞く質問への決まった返事）"
    info["v9"] = {"version": V9_VERSION, "focus": FOCUS}
    info["source_hashes"]["model_server_v9.py"] = ms._sha256(os.path.join(HERE, "model_server_v9.py"))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
