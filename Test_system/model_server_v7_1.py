# ▶️ model_server_v7_1.py
# - model_server_v7.py（本実験 instance_v3 で使った版）に、1 点だけを足した起動用ファイル（2026-11-19）。
#   既存の model_server*.py・prompts*.py は変更しない。読み込んだあとにメモリ上で差し替える。両条件で同じ
# - 足したこと：「もっとわかりやすく説明して」「簡単にして」のような、直前の回答の言い直しの頼み（新しい話題を含まない短い発話）への対応
#   本実験（instance_v3）で起きたこと：
#     「わかりやすく説明できる？」→「はい、わかりやすく説明できます。」だけ（P032）
#     「もっとわかりやすくできる？」「もっとかんたんにして」→ 研究室全体の紹介にそれ、専門用語が増えた（P026）
#   原因：頼みの文そのもので検索するため話題がそれる。なし条件では、言い直しの頼みを応答に反映する指示がない
#   v7.1 の対応（言い直しの頼みと判定したときだけ。ほかの質問は v7 とまったく同じ）
#     1. 検索：頼みの文ではなく、直前のユーザーの質問で検索する（v7 と同じ検索の手順を、質問だけ替えて通す）
#     2. 応答：最後のメッセージに「直前の回答を、同じ内容のまま、もっと分かりやすく言い直す」指示を足す（両条件で同じ文）
#   LLM を呼ぶ回数は増えない（判定は規則だけ）。理解度推定は v7 と同じく、参加者の発話そのもので行う
# - 起動：EXP_MODEL_PORT=3101 ../rakuten-env/bin/python model_server_v7_1.py

import os
import re
import threading

import model_server_v7 as v7  # noqa: E402  （model_server・v3〜v7 の差し替えを行う）
import prompts  # noqa: E402

ms = v7.ms
HERE = v7.HERE
V71_VERSION = "v7.1-2026-11-19a"

# 言い直しの頼み：やさしさの頼みを含み、それを除くと中身（新しい話題）がほとんど残らない短い発話
ASK = re.compile(r"(わかりやすく|分かりやすく|解りやすく|簡単に|かんたんに|易しく|やさしく|噛み砕|かみ砕|かみくだ|簡潔に|"
                 r"(難しい|むずかしい|むずい)|(わから|分から|わかん)(ない|なかった|ん)|(わかる|分かる)よう|"
                 r"専門用語(を)?(使わず|使わない|なし|無し|抜き)|(言い|説明し|解説し)直|言いかえ|言い換え|たとえ(て|で|を)|例え(て|で|を)|具体例)")
TERM_Q = re.compile(r"って(どういう|何|なに|なん)|とは|の意味")  # 「車をまとめるってどういうこと？よくわかんない」は、言葉の意味を聞く質問
FILLER = re.compile(r"(もっと|もう少し|もうちょっと|ちょっと|少し|さらに|もう一度|もう一回|一度|今の|いまの|さっきの|先ほどの|"
                    r"その|それ|これ|あれ|説明|解説|内容|回答|答え|話|言い直|言いかえ|言い換え|教えて|して|してほしい|ほしい|欲しい|"
                    r"ください|下さい|できる|できます|でき|ますか|ません|か|く|に|を|は|が|の|で|も|と|ね|よ|な|って|って何|"
                    r"お願い|おねがい|します|です|だ|けど|けれど|よく|全然|ぜんぜん|まだ|意味|笑|w+|"
                    r"専門用語|用語|言葉|使わず|使わない|具体例|具体的|例|あげ|挙げ|ながら|同じ|直|小学生|中学生|子ども|子供|素人|初心者|"
                    r"一言|短く|まとめ|[、。！？!?\s・…ー〜~])")
MAX_CHARS = 40
CONTENT = re.compile(r"[ァ-ヶ一-龥々A-Za-z0-9Ａ-Ｚａ-ｚ０-９]")  # 頼みの言葉を除いたあとに残る、中身の文字（漢字・カタカナ・英数字）
MAX_REST_CONTENT = 1


def _is_request(text: str) -> bool:
    text = (text or "").strip()
    if not text or len(text) > MAX_CHARS or not ASK.search(text) or TERM_Q.search(text):
        return False
    # 「オフセットを簡単に教えて」「ATTを分かりやすく」のように、新しい言葉を含むものは普通の質問として扱う
    return len(CONTENT.findall(FILLER.sub("", ASK.sub("", text)))) <= MAX_REST_CONTENT
REPHRASE_BLOCK = ("\n\n［この発話について］\nユーザーは、直前の回答（「{prev}」への回答）が分かりにくかったので、"
                  "同じ内容を、もっと分かりやすく言い直してほしいと頼んでいます。"
                  "直前の回答と同じ話題・同じ内容のまま、専門用語はできるだけ使わずに（使うときは短く意味を添えて）、"
                  "身近なたとえを使い、短い文で言い直してください。新しい話題や別の研究の話は足さないでください。"
                  "「説明できます」とだけ答えず、言い直した説明そのものを書いてください。")

_t71 = threading.local()


def rephrase_request(history: list, user_input: str) -> str | None:
    """言い直しの頼みなら直前のユーザーの質問を返す。違えば None"""
    if not _is_request(user_input):
        return None
    prior = [(t.get("content") or "").strip() for t in history[:-1] if t.get("role") == "user"]
    has_answer = any(t.get("role") == "assistant" and (t.get("content") or "").strip() for t in history[:-1])
    if not prior or not has_answer:
        return None
    # 直前の質問も言い直しの頼みなら、さらに前の中身のある質問をたどる
    for q in reversed(prior):
        if not _is_request(q):
            return q
    return None


_v7_process_query = v7.process_query_v7


def process_query_v71(history: list, user_input: str) -> dict:
    prev = rephrase_request(history, user_input)
    _t71.prev = prev
    if prev is None:
        return _v7_process_query(history, user_input)
    # 検索だけ直前の質問で行う（v7 と同じ手順。履歴は「直前の質問」が最後のユーザー発話になる形にする）
    idx = max(i for i, t in enumerate(history[:-1]) if t.get("role") == "user" and (t.get("content") or "").strip() == prev)
    qp = _v7_process_query(history[:idx + 1], prev)
    qp["clarified_query"] = prev
    qp["hint"] = None
    qp["info"]["rephrase"] = {"version": V71_VERSION, "request": user_input, "search_with": prev}
    qp["info"]["version"] = f"{qp['info'].get('version')}+{V71_VERSION}"
    return qp


ms.process_query_v2 = process_query_v71

_v7_build_messages = prompts.build_messages


def build_messages(condition, query, chunks, clarified, history, level=None, state_summary=None, version="v1"):
    msgs = _v7_build_messages(condition, query, chunks, clarified, history, level, state_summary, version)
    prev = getattr(_t71, "prev", None)
    if prev:
        # 同じリストの要素を置き換える（v4・v7 の作り直しも、このリストを使う）
        msgs[-1] = dict(msgs[-1], content=msgs[-1]["content"] + REPHRASE_BLOCK.format(prev=prev[:80]))
    return msgs


prompts.build_messages = build_messages

# 推定あり「低」の確かめ（model_server_v3）：専門用語が残ると、回答を書き直す LLM に「質問」と回答だけを渡す。
# 言い直しの頼みでは「質問」が「もっとわかりやすく説明して」だけになり、話題が分からないまま、
# 回答に残った用語（例「走行時間」）を説明する回答に書き換わった（確認用ポートで 4 回中 1 回）→ 直前の質問を添える
import prompts_v3  # noqa: E402

_v3_low_rewrite_messages = prompts_v3.low_rewrite_messages


def low_rewrite_messages(question: str, answer: str, problems: list[str]) -> list[dict]:
    prev = getattr(_t71, "prev", None)
    if prev:
        question = f"{prev}（このあと、ユーザーは「{question}」と頼んだ。同じ話題・同じ内容のまま、分かりやすく言い直す）"
    return _v3_low_rewrite_messages(question, answer, problems)


prompts_v3.low_rewrite_messages = low_rewrite_messages
_v7_prompt_version = prompts.prompt_version
prompts.prompt_version = lambda version="v1": f"{_v7_prompt_version(version)}+{V71_VERSION}"

_v7_run_query = ms.run_query


# 言い直しの頼みに、言い直さずに聞き返す・断るだけの短い返事（確認用ポートで 6 回中 1 回「申し訳ありませんが、内容がはっきりしません。」）
NON_ANSWER = re.compile(r"申し訳|はっきりしません|具体的に教えて|もう少し詳しく教えて|説明できます。?$|お答えできません")
NON_ANSWER_MAX_CHARS = 60


def run_query(history: list, condition: str) -> dict:
    retried = False
    while True:
        _t71.prev = None
        try:
            result = _v7_run_query(history, condition)
        finally:
            prev, _t71.prev = getattr(_t71, "prev", None), None
        text = (result.get("response") or "").strip()
        if prev and not retried and len(text) <= NON_ANSWER_MAX_CHARS and NON_ANSWER.search(text):
            retried, first = True, text  # 1 回だけ作り直す（この場合だけ待ち時間が延びる）
            continue
        break
    if isinstance(result.get("estimation_trace"), dict):
        result["estimation_trace"]["v7_1"] = {"version": V71_VERSION, "rephrase_of": prev,
                                              "retried_non_answer": first if retried else None}
    return result


ms.run_query = run_query

_v7_server_info = ms.server_info


def server_info() -> dict:
    info = _v7_server_info()
    info["server"] = "Test_system/model_server_v7_1.py（model_server_v7 ＋ 言い直しの頼みへの対応）"
    info["v7_1"] = {"version": V71_VERSION}
    info["source_hashes"]["model_server_v7_1.py"] = ms._sha256(os.path.join(HERE, "model_server_v7_1.py"))
    return info


ms.server_info = server_info

if __name__ == "__main__":
    ms.app.run(host="127.0.0.1", port=int(os.getenv("EXP_MODEL_PORT", "3101")), threaded=True)
