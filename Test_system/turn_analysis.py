# ▶️ turn_analysis.py
# - 対話の分析（管理画面から後で実行。応答には関係しない）。model_server.py の /analyze_turn から呼ぶ
#   1. 発話の種類：ユーザの発話を、直前の応答との関係で 5 種類に分ける（LLM・temperature 0）
#      再質問 = 用語の聞き返し（term）＋ 言い換え・説明の依頼（rephrase）。応答が分からずに追加の説明を求める発話
#   2. 応答の難しさ：ユーザの発話の理解度推定と同じ計算（estimation_trace.py：文章難易度・専門語彙難易度）を
#      応答文に当てはめる。低/中/高 は分類 LLM ではなく、分類プロンプトに書かれた 6:4 の加重平均の基準で決める
#      （分類プロンプトは「ユーザーの理解度」を推定する文言のため、応答文には使わない）
# - 分類のしかたや計算を変えたら ANALYSIS_VERSION を上げる

import re

# estimation_trace（埋め込み・DB・GiNZA を使う）はモデルサーバーでだけ必要なので、使うときに読み込む。
# 実験アプリは TURN_TYPES などの定義だけを使う

ANALYSIS_VERSION = "analysis-2026-11-06a"

TURN_TYPES = {
    "new": "新しい質問",
    "term": "用語の聞き返し",
    "rephrase": "言い換え・説明の依頼",
    "deepen": "掘り下げ",
    "other": "その他",
}
REQUESTION_TYPES = ("term", "rephrase")  # 再質問として数える種類

TURN_TYPE_PROMPT = """対話システムとユーザの会話について、［ユーザの発話］が［直前のシステムの回答］に対してどのような発話かを分類してください。

分類（どれか一つ）:
- new: 新しい質問。直前の回答とは別の内容や話題について尋ねている。会話の最初の質問もこれに含める。
- term: 用語の聞き返し。直前の回答に出てきた言葉や用語の意味を尋ねている（例：「〇〇とは何ですか？」の〇〇が直前の回答に出てきた語）。
- rephrase: 言い換え・説明の依頼。直前の回答が分からなかったため、もっと易しく・別の言い方で説明してほしいと頼んでいる。
  または、直前の回答の内容を自分が正しく理解したかを確かめている（例：「つまり〜ということですか？」）。
- deepen: 掘り下げ。直前の回答の内容を受けて、その理由・詳細・具体例・関連する事柄をさらに尋ねている。
  「もう少し詳しく」「具体的には？」も、分からないと言っていなければこれに含める。
- other: あいさつ、お礼、感想、研究と関係のない発話。

［直前のシステムの回答］
{prev}

［ユーザの発話］
{user}

出力は分類の記号（new / term / rephrase / deepen / other）を一つだけ、1行で書いてください。"""

PREV_MAX_CHARS = 1500  # 分類に渡す直前の回答の長さの上限


def turn_type_messages(user_text: str, prev_assistant: str | None) -> str:
    prev = (prev_assistant or "").strip()[:PREV_MAX_CHARS] or "（なし：この段階の最初の発話）"
    return TURN_TYPE_PROMPT.format(prev=prev, user=user_text.strip())


def parse_turn_type(raw: str) -> str | None:
    m = re.search(r"\b(new|term|rephrase|deepen|other)\b", (raw or "").lower())
    return m.group(1) if m else None


def weighted_level(sentence: float, vocab: float) -> tuple[float, str]:
    """分類プロンプトの 6:4 加重平均の基準（0〜1 低・1〜2 中・2〜3 高）。estimation_trace.rule_reference と同じ式"""
    import estimation_trace
    ref = estimation_trace.rule_reference(sentence, vocab)
    return ref["weighted_value"], ref["weighted_rule"]


def response_difficulty(text: str, embedder, difficulty_db_url: str) -> dict:
    """応答文の難しさ。ユーザの発話と同じ手順：近い例文5件の難易度の平均（文章）＋ GiNZA で取り出した語の専門語彙難易度。
    呼び出し側で埋め込みモデルのロックを取ること"""
    import estimation_trace
    sentence = estimation_trace.sentence_trace(text, embedder, difficulty_db_url)
    extraction = estimation_trace.term_extraction_trace(text)
    specialized = estimation_trace.specialized_trace(extraction["terms"], embedder)
    s, v = float(sentence["score"]), float(specialized["score"])
    w, level = weighted_level(s, v)
    return {"sentence_score": s, "vocab_score": v, "weighted": w, "level": level,
            "trace": {"version": estimation_trace.TRACE_VERSION, "sentence": sentence,
                      "extraction": extraction, "specialized": specialized,
                      "rule": estimation_trace.rule_reference(s, v)}}
