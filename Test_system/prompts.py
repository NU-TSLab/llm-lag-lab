# ▶️ prompts.py
# - 実験用の応答プロンプト（既存の response_generator_oss.py の人格プロンプトは使わない）
# - 両条件で同じ「共通プロンプト」を使い、推定あり条件だけ「理解度に応じた難しさの指示」を加える
# - プロンプトを変えたら PROMPT_VERSION を上げる（参加者ごとの記録に残り、結果を区別できる）
# - v1 = 2026-11-06 より前のプロンプト（比較・再現用にそのまま残す）、v2 = 2026-11-06 の改善版。
#   どちらを使うかは model_config.json の pipelines.<版>.prompt で決まる

import re

PROMPT_VERSIONS = {"v1": "exp-2026-10-21c", "v2": "exp-2026-11-06a"}
PROMPT_VERSION = PROMPT_VERSIONS["v1"]  # 旧来の参照用（実際の版は prompt_version() で取る）

# 両条件で共通。会話を引き延ばす指示（末尾の問いかけ・話題の提案）は入れない
COMMON_SYSTEM = """あなたは研究室の論文データベースに基づいて、ユーザーの質問に答えるアシスタントです。
次の規則に従って日本語で答えてください。
- 質問に直接答えてください。不要な前置き・質問の繰り返し・まとめの言い直しは書かないでください。
- 回答は3〜5文程度を目安に、質問に答えるのに必要な情報を過不足なく含めてください。
- 回答の末尾に、次の質問を促す文・感想を尋ねる文・新しい話題の提案を付けないでください。
- 研究の内容は［資料］に書かれていることだけを根拠にしてください。資料にないことを推測で補ってはいけません。
- ［資料］に答えが見つからない場合は、推測で答えず、資料にその情報が見つからないことを一文で伝えてください。
- あいさつなど研究と関係のない発話には、資料には触れずに一文で簡単に応じてください。
- 質問の意味が複数にとれて答えを一つに決められない場合に限り、確認の質問を一つだけしてください。
- 画面は装飾を表示できないため、Markdown の記法（**、#、- や * による箇条書き、表）は使わず、普通の文章で書いてください。
- 回答の中に「資料1」「［資料2］」のような資料の番号を書かないでください。出典を示す場合は論文名で書いてください。"""

# v2：資料に一部しか書かれていないときに全体を断らない／別の論文の数値を混ぜない／補足は意図の理解だけに使う
COMMON_SYSTEM_V2 = COMMON_SYSTEM.replace(
    "- ［資料］に答えが見つからない場合は、推測で答えず、資料にその情報が見つからないことを一文で伝えてください。",
    "- ［資料］から言えることは、質問に関係する範囲で答えてください。資料に書かれていない部分があるときは、推測で補わず、"
    "その部分だけ資料に見つからないことを短く伝えてください。質問に関係する内容が資料にまったくない場合に限り、"
    "資料にその情報が見つからないことを一文で伝えてください。\n"
    "- 数値や実験の結果を述べるときは、同じ論文（同じ出典）の記述だけを使い、別の論文の数値を混ぜないでください。\n"
    "- ［質問の意図（補足）］がある場合は、質問が何を指しているかを知るためだけに使ってください。")
assert COMMON_SYSTEM_V2 != COMMON_SYSTEM
COMMON_SYSTEMS = {"v1": COMMON_SYSTEM, "v2": COMMON_SYSTEM_V2}

# 推定あり条件だけで加える。長さは変えず（共通の3〜5文）、言葉の難しさと説明の詳しさだけを合わせる
LEVEL_INSTRUCTIONS = {
    "低": ("この分野を初めて学ぶ人に向けて説明してください。専門用語（例：閉そく、オフセット、遺伝的アルゴリズム）は"
           "使わずに日常の言葉で言い換え、どうしても必要な用語は一語だけ「〜という仕組み」のように意味を添えて使ってください。"
           "細かい数値や手法名には触れず、何のためのもので、何がうれしいのかという要点を伝えてください。"
           "身近なたとえを一つまで使ってかまいません。"),
    "中": ("大学で工学を学んでいる人に向けて説明してください。専門用語は使ってかまいませんが、"
           "初めて出てくる用語には短い説明を添えてください。仕組みと、その結果どうなるかを説明してください。"),
    "高": ("この分野の研究者に向けて説明してください。専門用語は説明を付けずにそのまま使い、"
           "手法・条件・数値・結果など論文の記述に沿って具体的に述べてください。一般的な前置きの説明は省いてください。"),
}

ADAPT_TEMPLATE = """
［ユーザーに合わせた説明の難しさ］
このユーザーの理解度は「{level}」と推定されています。{instruction}
上の規則（長さ・末尾に問いかけを付けないこと・資料だけを根拠にすること）はそのまま守ってください。
［ユーザーの状態（参考）］
{state}"""

GEN_TEMPERATURE = 0.3   # 応答のぶれ・崩れを抑えるため既存（0.4）より下げる
RETRY_TEMPERATURE = 0.2
MAX_TOKENS = 700        # gpt-oss は推論にもトークンを使うため、3〜5文の回答が途中で切れない余裕をとる
HISTORY_TURNS = 6       # 応答生成に渡す直近の履歴（発話の数）。両条件で同じ


def prompt_version(version: str = "v1") -> str:
    return PROMPT_VERSIONS[version]


def system_prompt(condition: str, level: str | None = None, state_summary: str | None = None,
                  version: str = "v1") -> str:
    common = COMMON_SYSTEMS[version]
    if condition == "with":
        return common + ADAPT_TEMPLATE.format(
            level=level, instruction=LEVEL_INSTRUCTIONS[level], state=(state_summary or "").strip() or "（なし）")
    return common


def user_message(query: str, chunks: list[tuple[str, str]], clarified: str | None) -> str:
    """chunks = [(本文, 出典), ...]。答えるのは参加者自身の質問。明確化した質問は補足としてだけ渡す"""
    docs = "\n\n".join(f"［資料{i}］（出典：{src or '不明'}）\n{text.strip()}" for i, (text, src) in enumerate(chunks, start=1)) \
        if chunks else "（この質問に該当する資料は見つかりませんでした）"
    hint = f"\n\n［質問の意図（補足）］\n{clarified.strip()}" if clarified and clarified.strip() != query.strip() else ""
    return f"［資料］\n{docs}\n\n［質問］\n{query}{hint}"


def build_messages(condition: str, query: str, chunks: list[tuple[str, str]], clarified: str | None,
                   history: list[dict], level: str | None = None, state_summary: str | None = None,
                   version: str = "v1") -> list[dict]:
    """history は今回の質問より前のやり取り（role = user / assistant）"""
    recent = [{"role": t["role"], "content": t["content"]} for t in history
              if t.get("role") in ("user", "assistant") and (t.get("content") or "").strip()][-HISTORY_TURNS:]
    return ([{"role": "system", "content": system_prompt(condition, level, state_summary, version)}]
            + recent + [{"role": "user", "content": user_message(query, chunks, clarified)}])


def degenerate_reason(text: str) -> str | None:
    """崩れた応答を検出する（該当すれば理由、問題なければ None）"""
    t = (text or "").strip()
    if len(t) < 8:
        return "too_short"
    if "�" in t:
        return "replacement_char"
    if re.search(r"I'?m stuck", t, re.I):
        return "stuck_marker"
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 4 and max(lines.count(ln) for ln in set(lines)) >= 3:
        return "repeated_lines"
    body = "\n".join(ln for ln in t.splitlines() if not re.fullmatch(r"[\s|:\-=_*]+", ln))  # 表の区切り線などは除く
    if re.search(r"(.{2,4})\1{5,}", body):
        return "repeated_chars"
    jp = len(re.findall(r"[぀-ヿ一-鿿]", t))
    if jp / max(1, len(t)) < 0.2:
        return "not_japanese"
    return None


def ends_with_question(text: str) -> bool:
    """回答の最後の文が問いかけで終わっているか（プロンプトが守られているかの確認用）"""
    t = (text or "").strip().rstrip("」』）)")
    return t.endswith(("？", "?", "か。", "でしょうか", "ませんか"))
