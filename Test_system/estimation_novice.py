# ▶️ estimation_novice.py
# - 初学者に合わせた理解度推定の基準（2026-11-16）。model_server_v6.py が使う。既存の estimation_v2.py・estimation_context.py は変更しない
# - 変えた点は 2 つだけ（ほかは model_server_v5.py と同じ：専門語彙・文脈の補正・LLM の分類）
#   1. 文章難易度の初級の境目：jReadability 4.5 以上 → 3.5 以上（中級と上級の境目 2.5 は同じ）
#   2. 説明を易しくしてほしいという依頼の言葉（「簡単に」「分からない」「横文字が多い」など）があり、
#      専門語彙難易度が 2 未満なら「低」にする
# - 根拠（2026-11-16、確認用の質問 142 問・ルールどおりに当てはめた場合）
#   想定低 → 低  4.5：15/48 → 3.5＋依頼の言葉：26/48
#   想定高 → 低  4.5：1/52  → 3.5＋依頼の言葉：2/52（高の質問を低と誤る数はほとんど増えない）
#   想定中 → 低  4.5：4/42  → 3.5＋依頼の言葉：15/42（中と低の区別は甘くなる。参加者は初学者だけなので、低を拾うことを優先）
#   初学者の実際の質問（人 71 件）：低 25 → 34、エージェントの予備実験（100 件）：低 10 → 70
# - ルールで「低」になる入力は、LLM の分類を呼ばない（これまでの LLM の分類は、ルールが低のとき必ず低だった：142 問中 20/20）
#   それ以外は今までと同じ分類プロンプト（model_server.difficulty_prompt）を LLM が判定する

import re

import estimation_v2

NOVICE_VERSION = "novice-2026-11-16a"
LOW_JREAD_MIN = 3.5          # これ以上 → 初級（1）。estimation_v2 は 4.5
HIGH_JREAD_LT = 2.5          # これ未満 → 上級（3）。estimation_v2 と同じ
LOW_SENTENCE_MAX = 1.5       # 分類プロンプトの「低」の基準（文章 ≤ 1.5 かつ 専門語彙 ≤ 1）
LOW_VOCAB_MAX = 1.0
EASY_VOCAB_LT = 2.0          # 依頼の言葉があっても、専門語彙がこれ以上なら低にしない

# 説明を易しくしてほしい・分からないという依頼の言葉（「難しいのはなぜ」のような内容の質問は拾わない）
EASY_REQUEST = re.compile(
    r"(簡単に|かんたんに|簡単な言葉|やさしく|易しく|優しく|わかりやすく|分かりやすく|わかりやすい言葉|分かりやすい言葉|"
    r"わかりません|分かりません|わからない|分からない|わかんない|ピンと(来|こ)|"
    r"難しくて|難しすぎ|難しいので|難しいです|むずかし(くて|すぎ|いです)|"
    r"横文字|カタカナ(が|の言葉)|専門用語(が多|を使わず|なし|抜き)|素人|初心者|子ども(に|でも)|噛み砕|かみくだ)")


def easy_request(text: str) -> str | None:
    m = EASY_REQUEST.search(text or "")
    return m.group(0) if m else None


def sentence_level(x: float) -> int:
    return 1 if x >= LOW_JREAD_MIN else (2 if x >= HIGH_JREAD_LT else 3)


def sentence_trace(text: str) -> dict:
    """estimation_v2.sentence_trace と同じ計算で、初級の境目だけ 3.5 にする"""
    t = estimation_v2.sentence_trace(text)
    x = (t.get("jreadability") or {}).get("score")
    if x is None:
        return t
    lv = sentence_level(x)
    t = dict(t, score=float(lv))
    t["jreadability"] = dict(t["jreadability"], level=lv, level_v2=t["jreadability"]["level"])
    t["formula"] = (f"jReadability = {x:.3f}（{t['jreadability']['band']}）→ {estimation_v2.JREAD_LEVEL_LABEL[lv]} = {lv}"
                    f"（初学者向けの基準 {NOVICE_VERSION}：初級 {LOW_JREAD_MIN} 以上 = 1、中級 {HIGH_JREAD_LT} 以上 = 2、"
                    f"上級 {HIGH_JREAD_LT} 未満 = 3）")
    return t


def rule_low(text: str, sentence_score: float, vocab_score: float) -> dict | None:
    """ルールで「低」に決まる場合はその理由。決まらなければ None（LLM の分類に回す）"""
    if sentence_score <= LOW_SENTENCE_MAX and 0 <= vocab_score <= LOW_VOCAB_MAX:
        return {"rule": "threshold", "note": f"文章 {sentence_score:g} ≤ {LOW_SENTENCE_MAX} かつ 専門語彙 {vocab_score:g} ≤ {LOW_VOCAB_MAX}"}
    w = easy_request(text)
    if w and vocab_score < EASY_VOCAB_LT:
        return {"rule": "easy_request", "matched": w, "note": f"易しい説明の依頼（「{w}」）かつ 専門語彙 {vocab_score:g} < {EASY_VOCAB_LT}"}
    return None
