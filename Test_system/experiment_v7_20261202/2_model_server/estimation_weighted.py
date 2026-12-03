# ▶️ estimation_weighted.py（2026-12-03。model_server_v14.py が使う）
# - 統合（文章難易度と専門語彙難易度から 低・中・高 を決める）を、main_level_2 の分類プロンプトに書かれた 2 つの決め方のうち
#   「6:4 で加重平均し、0〜1 なら低、1〜2 なら中、2〜3 なら高」の方で計算する（v12 はもう一方の箇条書きの基準）
#     値 = 0.6 × 文章難易度 ＋ 0.4 × 専門語彙難易度
#     低：値 ≤ 低の境（EXP_WEIGHTED_LOW_MAX。既定 1.0 = プロンプトの文言どおり。1.2 も試した）
#     高：値 ≥ 2.0
#     それ以外：中
# - 文章難易度・専門語彙難易度の計算（一度出てきた語を除くことも）は v12 と同じ。変わるのは 3 段階に分ける所だけ
# - 境ちょうどの値は 低 にする（プロンプトの「0〜1 なら低」）。値は小数第 3 位で丸めてから比べる（0.6 × 2.0 などの計算誤差を避ける）
import os

import estimation_main_level_2 as ml2

#
# - 2026-12-03b：EXP_WEIGHTED_MODE=mixed（混合）を足した（既定は weighted。v14 の動きは変わらない）
#     混合：「高」は今の箇条書きの基準（文章 > 2.4 または 専門語彙 ≥ 2）、それ以外は 加重平均 ≤ 低の境 なら「低」、残りは「中」
#     （加重平均だけだと、専門語彙が 0 の文は文章が 3.0 でも「高」にならないため）
WEIGHTED_VERSION = "weighted-2026-12-03b"
W_SENTENCE, W_VOCAB = 0.6, 0.4
LOW_MAX = float(os.getenv("EXP_WEIGHTED_LOW_MAX", "1.0"))
HIGH_MIN = 2.0
MODE = os.getenv("EXP_WEIGHTED_MODE", "weighted")
assert MODE in ("weighted", "mixed"), MODE


def level(sentence: float, vocab: float, low_max: float = LOW_MAX, mode: str = MODE) -> tuple[str, float]:
    w = round(W_SENTENCE * sentence + W_VOCAB * vocab, 3)
    if mode == "mixed":
        if sentence > 2.4 or vocab >= 2:
            return "高", w
        return ("低" if w <= low_max else "中"), w
    return ("低" if w <= low_max else ("高" if w >= HIGH_MIN else "中")), w


def classify_weighted(sentence: float, vocab: float) -> tuple[str, str, dict]:
    """ml2.classify_rule と同じ形で返す（ml2.estimate の integrate="rule" から呼ばれる）"""
    lv, w = level(sentence, vocab)
    ref = ml2.et.rule_reference(sentence, vocab)
    if MODE == "mixed":
        detail = (f"混合：高 = 文章 > 2.4 または 専門語彙 ≥ 2（{sentence:.2f} / {vocab:.2f}）／低 = "
                  f"{W_SENTENCE} × {sentence:.2f} + {W_VOCAB} × {vocab:.2f} = {w:.3f} ≤ {LOW_MAX:g}／それ以外 中")
    else:
        detail = (f"{W_SENTENCE} × {sentence:.2f} + {W_VOCAB} × {vocab:.2f} = {w:.3f}"
                  f"（低 ≤ {LOW_MAX:g}・高 ≥ {HIGH_MIN:g}・それ以外 中）")
    return lv, f"{MODE}: {lv}", {"llm_called": False, "parsed": True, "rule": detail, "version": WEIGHTED_VERSION, "mode": MODE,
                                 "weighted_value": w, "low_max": LOW_MAX, "threshold_rule_v12": ref["threshold_rule"]}
