# ▶️ prompts_v3.py
# - 応答プロンプトの修正版（2026-11-09）。既存の prompts.py・prompts_low0.py は変更せず、model_server_v3.py が使う
#   問題点 6：理解度「低」の応答の文が長く難しい → 一文の長さと文の数を指定し、生成後に確かめて書き直す
#   問題点 8：理解度「中」の応答が初学者には難しい → 「学び始めたばかりの人」向けに、専門用語 2 語まで・必ず意味を添える
#   問題点 9：Markdown や「資料1」が応答に出る → 両条件で同じ機械的な後処理（clean_response）をかける
# - 共通プロンプト・「高」・推定なし条件の文面は prompts.py のまま

import re

import prompts
import prompts_low0

V3_VERSION = "v3-2026-11-09a"

LOW_INSTRUCTION = prompts_low0.LOW_INSTRUCTION + (
    "\n- 一文は40字くらいまでにして、3〜5文で答えてください。長くなる文は二つに分けてください。")

MID_INSTRUCTION = (
    "このユーザーは、この分野を学び始めたばかりの人です。\n"
    "- 専門用語は、回答全体で2語までにしてください。使うときは、その語が初めて出てくるところで、一言で意味を添えてください"
    "（例：「オフセット、つまりとなりの信号と青になるタイミングのずれ」）。\n"
    "- 英字の略語や英語の手法名（GA、DQN、ATT、CNN-LSTM など）は使わず、日本語で言い換えてください。\n"
    "- それ以外の専門用語は、日常の言葉に言い換えてください。\n"
    "- 仕組みと、その結果どうなるかを説明してください。数値は、質問に答えるのに必要なものを一つまでにしてください。\n"
    "- 一文は50字くらいまでにしてください。")

MID_ADAPT_TEMPLATE = """
［ユーザーに合わせた説明の難しさ］
このユーザーの理解度は「中」と推定されています。
{instruction}
上の規則（3〜5文の長さ・末尾に問いかけを付けないこと・資料にないことを足さないこと）は守ってください。
資料の内容を分かりやすい言葉に言い換えることは、資料に基づいて答えることに含まれます。
［ユーザーの状態（参考）］
{state}"""

MID_REMINDER = "\n\n［答え方の注意］専門用語は2語までにして、使うときは必ず一言で意味を添えてください。英字の略語は使わないでください。"

LOW_REWRITE_SYSTEM = prompts_low0.REWRITE_SYSTEM.replace(
    "- 3〜5文で、一文を短くしてください。", "- 3〜5文で、一文は40字くらいまでにしてください。長い文は二つに分けてください。")
assert LOW_REWRITE_SYSTEM != prompts_low0.REWRITE_SYSTEM


def low_rewrite_messages(question: str, answer: str, problems: list[str]) -> list[dict]:
    return [{"role": "system", "content": LOW_REWRITE_SYSTEM},
            {"role": "user", "content": f"［ユーザーの質問］\n{question}\n\n［書き直す回答］\n{answer}\n\n"
                                        f"［直すところ］\n" + "\n".join(f"- {p}" for p in problems)}]


def system_prompt(condition: str, level: str | None = None, state_summary: str | None = None,
                  version: str = "v1") -> str:
    state = (state_summary or "").strip() or "（なし）"
    if condition == "with" and level == "低":
        return prompts.COMMON_SYSTEMS[version] + prompts_low0.LOW_ADAPT_TEMPLATE.format(instruction=LOW_INSTRUCTION, state=state)
    if condition == "with" and level == "中":
        return prompts.COMMON_SYSTEMS[version] + MID_ADAPT_TEMPLATE.format(instruction=MID_INSTRUCTION, state=state)
    return prompts.system_prompt(condition, level, state_summary, version)


def build_messages(condition: str, query: str, chunks, clarified, history: list[dict], level: str | None = None,
                   state_summary: str | None = None, version: str = "v1") -> list[dict]:
    """prompts.build_messages と同じ形。推定あり条件の「低」「中」だけ文面と末尾の念押しを変える"""
    recent = [{"role": t["role"], "content": t["content"]} for t in history
              if t.get("role") in ("user", "assistant") and (t.get("content") or "").strip()][-prompts.HISTORY_TURNS:]
    user = prompts.user_message(query, chunks, clarified)
    if condition == "with" and level == "低":
        user += prompts_low0.LOW_REMINDER
    elif condition == "with" and level == "中":
        user += MID_REMINDER
    return ([{"role": "system", "content": system_prompt(condition, level, state_summary, version)}]
            + recent + [{"role": "user", "content": user}])


# ---------- 問題点 9：両条件で同じ後処理 ----------
_REF = r"［?\[?資料\s*\d+\s*］?\]?"
_REF_LIST = rf"{_REF}(?:\s*(?:と|や|、|・|,|及び|および)\s*{_REF})*"


def clean_response(text: str) -> tuple[str, list[str]]:
    """Markdown の記法と資料番号の言及を取り除く。（直した文, 直した種類）"""
    fixes = []
    t = text or ""
    s = re.sub(r"\s?\*\*(.+?)\*\*\s?(?=[぀-ゟ、。])", r"\1", t)  # 「**停止オフセット** と」→「停止オフセットと」
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s); s = re.sub(r"__(.+?)__", r"\1", s)
    if s != t: fixes.append("bold")
    t = s
    s = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)
    if s != t: fixes.append("heading")
    t = s
    s = re.sub(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+", "", t)
    if s != t: fixes.append("bullet")
    t = s
    lines = [ln for ln in t.splitlines() if not re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", ln)]
    s = "\n".join(re.sub(r"^\s*\|\s*|\s*\|\s*$", "", ln).replace(" | ", "、") if ln.count("|") >= 2 else ln for ln in lines)
    if s != t: fixes.append("table")
    t = s
    # 「（資料1）」のような添え書きは消し、本文中の「資料1 と資料2 では」は「資料では」にする
    s = re.sub(rf"[（(]\s*{_REF_LIST}\s*[)）]", "", t)
    s = re.sub(_REF_LIST, "資料", s)
    if s != t: fixes.append("source_number")
    t = s
    s = re.sub(r"[ \t]+\n", "\n", t); s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s, fixes


# ---------- 問題点 6：「低」の応答の確かめ ----------
LOW_MAX_SENTENCE_CHARS = 60   # これより長い文があれば書き直す（指示は 40 字くらい。少し余裕をとる）
LOW_MAX_SENTENCES = 6


def sentences(text: str) -> list[str]:
    return [x for x in re.split(r"(?<=[。！？!?])\s*|\n+", text or "") if x.strip()]
