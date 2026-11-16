# ▶️ estimation_novice_v2.py
# - 初学者に合わせた理解度推定の基準 第 2 版（2026-11-16）。model_server_v7.py が使う。estimation_novice.py は変更しない
# - estimation_novice.py（初級の境目 3.5・易しい説明の依頼の言葉）に、次の 2 点を足す
#   1. 専門語彙難易度が 0（文脈で除いたあと）で、jReadability が 2.5 以上なら「低」
#      理由：予備実験 2 で「中」と推定された 17 件のうち 10 件は、専門語が 0 なのに長い話し言葉の文で jReadability が 3.5 に届かなかった
#   2. 「中」と「高」の分け方を LLM ではなくルールにする（応答時間を短くするため。LLM の呼び出しを 1 回減らす）
#      高：専門語彙 ≥ 1.2、または 文章難易度 3（jReadability 2.5 未満）かつ 専門語彙 > 0.5。それ以外は中
# - 根拠（確認用の質問 142 問。低/中/高 の順に、推定された数）
#   想定低 48 問 → 39 / 9 / 0、想定中 42 問 → 21 / 15 / 6、想定高 52 問 → 2 / 13 / 37（一致 91/142 = 64%）
#   これまでの LLM の分類（estimation_v2 の基準）：想定低 → 15 / 33 / 0、想定中 → 4 / 35 / 3、想定高 → 2 / 30 / 20（一致 70/142 = 49%）

import estimation_novice as nov

NOVICE_V2_VERSION = "novice-2026-11-16b"
NOVOCAB_LOW_JREAD_MIN = 2.5   # 専門語彙 0 のとき、jReadability がこれ以上なら低
HIGH_VOCAB_MIN = 1.2          # 専門語彙がこれ以上なら高
HIGH_VOCAB_WITH_HARD_SENTENCE = 0.5   # 文章難易度 3 のとき、専門語彙がこれより大きければ高


def classify(text: str, sentence_score: float, vocab_score: float, jread: float | None) -> tuple[str, dict]:
    """（理解度, 理由）。LLM は呼ばない"""
    low = nov.rule_low(text, sentence_score, vocab_score)
    if low:
        return "低", low
    if vocab_score == 0 and jread is not None and jread >= NOVOCAB_LOW_JREAD_MIN:
        return "低", {"rule": "no_vocab", "note": f"専門語彙 0 かつ jReadability {jread:.2f} ≥ {NOVOCAB_LOW_JREAD_MIN}"}
    if vocab_score >= HIGH_VOCAB_MIN:
        return "高", {"rule": "high_vocab", "note": f"専門語彙 {vocab_score:g} ≥ {HIGH_VOCAB_MIN}"}
    if sentence_score >= 3 and vocab_score > HIGH_VOCAB_WITH_HARD_SENTENCE:
        return "高", {"rule": "high_sentence", "note": f"文章 {sentence_score:g} = 3 かつ 専門語彙 {vocab_score:g} > {HIGH_VOCAB_WITH_HARD_SENTENCE}"}
    return "中", {"rule": "mid", "note": "低・高のどちらにも当てはまらない"}
