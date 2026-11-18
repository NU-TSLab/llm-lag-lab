# ▶️ model_server_v8.py
# - model_server_v7.py に「対話履歴から話の流れを見て答える」仕組みを足した起動用ファイル（2026-11-18）
# - 既存の model_server*.py・prompts*.py・main_level_2.py・ldst_state_tracker.py は変更しない。読み込んだあとにメモリ上で差し替える
# - 仕組みは ../main_level_2.py と同じ 2 段階（LLM を 2 回呼ぶ）
#   1. LDST 状態要約：直近 3 往復の履歴 ＋ 最新の発話から、ユーザーの目的・関心・話題を要約する
#      （ldst_state_tracker.LDSTStateTracker.get_prompt と同じ形 → prompter「ldst_custom」→ GPTStateLLM と同じ system 文）
#   2. 質問の明確化：要約 ＋ 現在の質問から、曖昧な質問（「それ」「さっきの」など）を具体的な 1 文に書き換える（main_level_2 と同じ文面）
#   → 明確化した質問で検索する（v7 の検索：元の質問・直前の質問と合わせた文・対応表で補った文 も残す）
#   → 応答の生成には、明確化した質問を［質問の意図（補足）］、要約を［これまでの話の流れ（参考）］として渡す（直近 6 件の履歴も v7 と同じく渡す）
# - main_level_2 との違い（両条件を同じにするため）
#   a. 要約には「理解度」を含めない（main_level_2 は理解状況も要約する）。推定なし条件に理解度の情報が入らないように、両条件とも
#      「目的・関心・話題」だけを要約し、同じ要約を同じ場所に入れる。推定あり条件の［ユーザーの状態（参考）］は v7 と同じ「（なし）」のまま
#   b. その時間（chat1／chat2）の最初の質問は、履歴がないので 1・2 を行わない（LLM を呼ばない）
#   c. 応答の作り直し（v7 の EXP_RETRY_BUDGET_SEC）は、1・2 にかかった時間を除いて数える（作り直すかどうかの判断は v7 と同じ）
#   d. 要約・明確化の文面に、内容や範囲を広げないための決まりを足した（STATE_RULES・CLARIFY_RULES。理由は定義のところ）
# - 記録：query_processing.info.flow に要約・明確化した質問・かかった時間を残す（DB の exchanges のメタ情報に入る）
# - 起動：EXP_MODEL_PORT=3101 ../rakuten-env/bin/python model_server_v8.py   （v7 と同時に同じポートでは起動しない）

import os
import re
import threading
import time

import model_server_v7 as v7  # noqa: E402  （model_server・v3〜v7 の差し替えを行う）
import prompts  # noqa: E402

ms, v4 = v7.ms, v7.v4
HERE = v7.HERE
V8_VERSION = "v8-2026-11-18c"
FLOW_TURNS = 3            # main_level_2（LDSTStateTracker.get_prompt）と同じ：直近 3 往復
FLOW_MAX_TOKENS = 600     # gpt-oss は推論にもトークンを使うため、要約が途中で切れない余裕をとる
CLARIFY_MAX_CHARS = 200   # これより長い書き換えは使わない（元の質問で検索・応答する）

# main_level_2.py と同じ指示（「理解状況」は除く：上の a）
STATE_INSTRUCTION = "以下の対話履歴と現在の発話から、ユーザーの目的、興味、話題などを自然言語で簡潔に要約してください。"
# ldst_state_tracker.get_prompt と同じ形（理解度スコアの文は除く：上の a）
STATE_INPUT = ("以下はユーザーとアシスタントの対話履歴です。\n{history}\n最新のユーザー発話: {query}\n"
               "この対話からユーザーの意図や現在の状態（スロット、目的、話題など）を推定してください。\n"
               "{rules}\n状態:")
# d. 2026-11-18 の試し（4 件）で、要約に「次に提供すべき情報」の提案が入り、明確化で質問にない観点（「計算コストの観点で」など）が
#    足され、応答が長くなり資料にない推測が混ざった。そのため main_level_2 の文面に次の決まりだけを足す（2 段階の仕組みは同じ）
STATE_RULES = ("規則: 2〜3文で、今の話題と、最新の発話でユーザーが知りたいことだけを書いてください。"
               "次に何を説明すべきかの提案や、会話にない情報は書かないでください。")
CLARIFY_RULES = ("規則:\n- 指示語（「それ」「その方法」など）や省略された言葉を、直前までの対話内容の言葉で補うだけにしてください。\n"
                 "- 質問にない観点・条件・例を付け足したり、質問の範囲を広げたりしてはいけません。\n"
                 "- 書き換える必要がなければ、現在の質問をそのまま出力してください。\n")
# gpt_state_generator_oss.GPTStateLLM と同じ system 文
STATE_SYSTEM = ("あなたは対話履歴を要約し、ユーザーの状態や意図を整理するアシスタントです。"
                "重要なポイントを簡潔な日本語でまとめてください。")
# main_level_2.py の明確化と同じ文面
CLARIFY_TEMPLATE = ("直前までの対話内容:\n{summary}\n\n現在のユーザーの質問:\n「{query}」\n\n"
                    "この質問が曖昧な場合、内容が明確になるように具体的に書き換えてください。\n"
                    "{rules}"
                    "明確な質問を1文だけ出力してください。")
FLOW_BLOCK = ("\n\n［これまでの話の流れ（参考）］\n{summary}\n"
              "（話の流れは、質問が何を指しているか・どこまで説明したかを知るためだけに使い、答えの根拠には［資料］だけを使ってください）")

# 要約から「次は〜を説明するとよい」のような、応答への提案の文を取り除く（規則を足しても残ることがあったため）
SUGGESTION = re.compile(r"(次に|次は|今後|これから).{0,60}(と(良|よ)い|べき|必要があ|ましょう|が望まし)|説明すると(良|よ)い|提供すべき")


def clean_summary(text: str) -> tuple[str, list[str]]:
    kept, dropped, in_section = [], [], False
    for line in (text or "").splitlines():
        if in_section and re.match(r"\s*([-・]|\*(?!\*)|\d+[.．)])", line):
            dropped.append(line.strip())  # 提案の見出しの下の箇条書き
            continue
        in_section = False
        if re.fullmatch(r"[\s*#]*(次に|次は|今後)?[^。]{0,12}(提供すべき|説明すべき|提案)[^。]{0,12}[\s*:：]*", line):
            dropped.append(line.strip())
            in_section = True
            continue
        parts = re.split(r"(?<=。)", line)
        keep = [x for x in parts if not SUGGESTION.search(x)]
        dropped += [x.strip() for x in parts if SUGGESTION.search(x)]
        line = "".join(keep).rstrip()
        if line.strip() and not re.fullmatch(r"[\s*#\-・:：]*(次に提供すべき情報|提案)?[\s*:：]*", line):
            kept.append(line)
    return "\n".join(kept).strip(), dropped


_t8 = threading.local()


def _llm(prompt: str, system: str = STATE_SYSTEM) -> str:
    out = ms.gen_client.chat_completion(
        model=ms.LLM_MODEL, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        max_tokens=FLOW_MAX_TOKENS, temperature=0.2, reasoning_effort="low")
    return (out or "").strip()


def _history_text(history: list) -> str:
    """history[:-1] から直近 FLOW_TURNS 往復を、ldst_state_tracker と同じ「ユーザー: … / アシスタント: …」の形にする"""
    turns, cur = [], None
    for t in history[:-1]:
        role, text = t.get("role"), (t.get("content") or "").strip()
        if role == "user":
            cur = {"user": text, "assistant": ""}
            turns.append(cur)
        elif role == "assistant" and cur is not None:
            cur["assistant"] = text
    return "\n".join(f"ユーザー: {x['user']}\nアシスタント: {x['assistant']}" for x in turns[-FLOW_TURNS:])


def dialogue_flow(history: list, user_input: str) -> dict:
    """main_level_2 の 1（LDST 状態要約）と 2（明確化）。失敗しても応答は作る（元の質問のまま）"""
    t0 = time.perf_counter()
    info = {"version": V8_VERSION, "summary": None, "clarified": None, "used_clarified": False}
    hist = _history_text(history)
    if not hist:
        info.update(skipped="最初の質問（履歴なし）", sec=0.0)
        return info
    try:
        state_prompt = ms.prompter.generate_prompt(instruction=STATE_INSTRUCTION,
                                                   input=STATE_INPUT.format(history=hist, query=user_input, rules=STATE_RULES))
        state_prompt = state_prompt.replace("・理解度", "")  # ldst_custom テンプレートの文言（上の a）
        summary, dropped = clean_summary(_llm(state_prompt))
        info["summary"] = summary or None
        if dropped:
            info["summary_dropped"] = dropped
        info["summary_sec"] = round(time.perf_counter() - t0, 2)
        if summary:
            t1 = time.perf_counter()
            clarified = ms._clean_one_line(_llm(CLARIFY_TEMPLATE.format(summary=summary, query=user_input, rules=CLARIFY_RULES)))
            clarified = clarified.strip("「」\"' ")
            info["clarify_sec"] = round(time.perf_counter() - t1, 2)
            info["clarified"] = clarified or None
            if clarified and len(clarified) <= CLARIFY_MAX_CHARS and clarified != user_input:
                info["used_clarified"] = True
            elif clarified and len(clarified) > CLARIFY_MAX_CHARS:
                info["rejected"] = f"長すぎる（{len(clarified)} 字）"
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
    info["sec"] = round(time.perf_counter() - t0, 2)
    return info


_v7_process_query = v7.process_query_v7


def process_query_v8(history: list, user_input: str) -> dict:
    flow = dialogue_flow(history, user_input)
    _t8.summary = flow.get("summary")
    # c. 作り直しの時間の判断（v7）からは、要約・明確化にかかった時間を除く
    if hasattr(v7._t, "t0") and flow.get("sec"):
        v7._t.t0 += flow["sec"]
    qp = _v7_process_query(history, user_input)
    if flow["used_clarified"]:
        q = flow["clarified"]
        found = {c[2]["doc_id"]: c for c in qp["candidates"]}
        extra = ms.search_similar(ms.embedder.encode(q), ms.MAX_RESULTS, ms.SEARCH_PDF_NAMES)
        ms._merge_candidates(found, extra, "clarified")
        qp["info"]["search_queries"].append(q)
        qp["candidates"] = sorted(found.values(), key=lambda x: -x[1])[:ms.MAX_RESULTS]
        qp["clarified_query"] = q
        qp["hint"] = q
    qp["info"]["flow"] = flow
    qp["info"]["version"] = f"{qp['info'].get('version')}+{V8_VERSION}"
    return qp


ms.process_query_v2 = process_query_v8

# 応答のプロンプト：両条件とも、最後の質問のメッセージに［これまでの話の流れ（参考）］を足す
_v4_build_messages = prompts.build_messages


def build_messages(condition, query, chunks, clarified, history, level=None, state_summary=None, version="v1"):
    msgs = _v4_build_messages(condition, query, chunks, clarified, history, level, state_summary, version)
    summary = getattr(_t8, "summary", None)
    if summary:
        # 同じリストの要素を置き換える（v4・v7 の作り直しも、このリストを使う）
        msgs[-1] = dict(msgs[-1], content=msgs[-1]["content"] + FLOW_BLOCK.format(summary=summary))
    return msgs


prompts.build_messages = build_messages
_v6_prompt_version = prompts.prompt_version
prompts.prompt_version = lambda version="v1": f"{_v6_prompt_version(version)}+{V8_VERSION}"

_v7_run_query = ms.run_query


def run_query(history: list, condition: str) -> dict:
    _t8.summary = None
    result = _v7_run_query(history, condition)
    flow = (result.get("query_processing") or {}).get("flow")  # query_processing = process_query の info
    if isinstance(result.get("timings_sec"), dict) and flow:
        result["timings_sec"]["dialogue_flow"] = flow.get("sec")
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["v8"] = {"version": V8_VERSION, "flow": flow}
    if flow and flow.get("summary"):
        result["state_summary"] = flow["summary"]  # 管理者画面・DB で見られるように（v7 では空）
    return result


ms.run_query = run_query

_v7_server_info = ms.server_info


def server_info() -> dict:
    info = _v7_server_info()
    info["server"] = "Test_system/model_server_v8.py（model_server_v7 ＋ 対話履歴の流れ：LDST 状態要約と質問の明確化、main_level_2 と同じ方法）"
    info["v8"] = {"version": V8_VERSION, "flow_turns": FLOW_TURNS, "flow_max_tokens": FLOW_MAX_TOKENS}
    info["source_hashes"]["model_server_v8.py"] = ms._sha256(os.path.join(HERE, "model_server_v8.py"))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
