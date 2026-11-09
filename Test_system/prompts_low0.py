# ▶️ prompts_low0.py
# - 理解度「低」の応答プロンプトの強化版（2026-11-09）。既存の prompts.py は変更せず、model_server_low0.py が
#   起動時に prompts.build_messages を差し替えて使う
# - 変えるのは推定あり条件で理解度が「低」のときだけ。中・高、推定なし条件、共通プロンプトは prompts.py のまま
# - 目標：専門用語ゼロ。プロンプトで禁止したうえで、生成後に新しい専門用語辞書（difficulty_v2）で確かめ、
#   残っていれば 1 回だけ日常の言葉に書き換えさせる（model_server_low0.py）

import prompts

LOW0_VERSION = "low0-2026-11-09a"

LOW_INSTRUCTION = (
    "このユーザーはこの分野を初めて学ぶ人です。中学生でも分かる日常の言葉だけで説明してください。\n"
    "- 専門用語は一つも使わないでください。資料に出てくる専門用語・手法名・略語・英字の名前（例：オフセット、スプリット、"
    "サイクル長、現示、青時間、遺伝的アルゴリズム、GA、突然変異、交叉、世代、個体、DQN、深層学習、強化学習、ATT、"
    "平均旅行時間、遅れ時間、車群、滞留長、交通流、シミュレーション、アルゴリズム、最適化、パラメータ、モデル）は、"
    "すべて日常の言葉に言い換えてください。かっこ書きで用語を添えることもしないでください。\n"
    "- 言い換えの例：オフセット → となりの信号と青になるタイミングをずらすこと／遺伝的アルゴリズム → よさそうな組み合わせを"
    "少しずつ変えながら、よりよいものを探していく計算のやり方／平均旅行時間 → 車が目的地に着くまでにかかる時間／"
    "シミュレーション → コンピュータの中で車の流れを再現して試すこと／最適化 → いちばんよい形を探すこと。\n"
    "- 資料の内容を日常の言葉に言い換えることは、資料に基づいて答えることに含まれます。言い換えても意味は変えず、"
    "資料にないことは足さないでください。\n"
    "- 細かい数値・手法の名前・論文の名前は出さず、何のための研究で、何がうれしいのかという要点を伝えてください。\n"
    "- 一文を短くし、「〜を実現する」「〜を図る」「〜が示唆される」のような硬い言い回しは使わないでください。\n"
    "- 身近なたとえを一つまで使ってかまいません。")

LOW_ADAPT_TEMPLATE = """
［ユーザーに合わせた説明の難しさ］
このユーザーの理解度は「低」と推定されています。
{instruction}
上の規則（3〜5文の長さ・末尾に問いかけを付けないこと・資料にないことを足さないこと）は守ってください。
ただし「専門用語を一つも使わない」ことは、ほかのどの規則よりも優先してください。
［ユーザーの状態（参考）］
{state}"""

# 質問の直後（ユーザーメッセージの末尾）に付ける念押し
LOW_REMINDER = "\n\n［答え方の注意］専門用語・手法の名前・略語を一つも使わず、中学生でも分かる日常の言葉だけで答えてください。"

# 生成後に専門用語が残っていたときの書き換え
REWRITE_SYSTEM = (
    "あなたは、研究の説明を、この分野を初めて学ぶ人向けに書き直す編集者です。\n"
    "次の規則に従って、与えられた回答を日本語で書き直してください。\n"
    "- 専門用語・手法の名前・略語・英字の名前を一つも使わず、中学生でも分かる日常の言葉に言い換えてください。"
    "かっこ書きで用語を添えることもしないでください。\n"
    "- 「言い換える語」に挙げた語は、必ず別の日常の言葉にしてください。\n"
    "- 意味は変えず、新しい情報は足さないでください。細かい数値や論文の名前は省いてかまいません。\n"
    "- 3〜5文で、一文を短くしてください。末尾に問いかけを付けないでください。\n"
    "- Markdown の記法（**、#、箇条書き、表）は使わず、普通の文章で書いてください。\n"
    "- 書き直した回答だけを出力してください。")


def rewrite_messages(question: str, answer: str, terms: list[str]) -> list[dict]:
    return [{"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": f"［ユーザーの質問］\n{question}\n\n［書き直す回答］\n{answer}\n\n"
                                        f"［言い換える語］\n{'、'.join(terms)}"}]


def system_prompt(condition: str, level: str | None = None, state_summary: str | None = None,
                  version: str = "v1") -> str:
    if condition == "with" and level == "低":
        return prompts.COMMON_SYSTEMS[version] + LOW_ADAPT_TEMPLATE.format(
            instruction=LOW_INSTRUCTION, state=(state_summary or "").strip() or "（なし）")
    return prompts.system_prompt(condition, level, state_summary, version)


def build_messages(condition: str, query: str, chunks, clarified, history: list[dict], level: str | None = None,
                   state_summary: str | None = None, version: str = "v1") -> list[dict]:
    """prompts.build_messages と同じ形。理解度「低」のときだけシステムプロンプトと末尾の念押しを変える"""
    recent = [{"role": t["role"], "content": t["content"]} for t in history
              if t.get("role") in ("user", "assistant") and (t.get("content") or "").strip()][-prompts.HISTORY_TURNS:]
    user = prompts.user_message(query, chunks, clarified)
    if condition == "with" and level == "低":
        user += LOW_REMINDER
    return ([{"role": "system", "content": system_prompt(condition, level, state_summary, version)}]
            + recent + [{"role": "user", "content": user}])
