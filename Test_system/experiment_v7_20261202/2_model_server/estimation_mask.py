# ▶️ estimation_mask.py（2026-12-03。model_server_v13.py が使う）
# - v12 の推定（estimation_main_level_2.estimate、data_v2・rule）に 1 つだけ足す：
#   一度出てきた語・意味を尋ねている語を、専門語彙難易度だけでなく、文章難易度の計算からも除く
# - 起きていたこと（12/02 の予備実験）：v12 は除いた語を専門語彙の平均から外すだけで、文章難易度は元の文のまま近い例文を探していた。
#   そのため「遺伝的アルゴリズムって何？」のような短い用語の質問でも、語に引っ張られて専門的な例文が近くなり、文章難易度 2.6 →「高」になった
# - 決まり：
#   1. 伏せる語 = 一度出てきた語・意味を尋ねている語として専門語彙から除いた語
#      ＋ 意味を尋ねている語（estimation_context.asked_term）のうち、除いた語を含むもの（例：「遺伝的アルゴリズム」）
#      （12/03a では意味を尋ねている語を常に伏せていたが、「どんな研究を行ってるの？」→「それってるの？」のように語でない部分まで伏せたので、b で絞った）
#   2. 文の中のその語を「それ」に置き換えてから、v12 と同じく近い例文 5 件の平均を出す
#      - 語が複合語の一部なら、続いている漢字・カタカナ・英数字ごと置き換える（例：「アルゴリズム」→「遺伝的アルゴリズム」ごと）
#      - 「」『』で囲まれていれば、かっこごと置き換える
#   3. 伏せる語がなければ、v12 と同じ文・同じ値になる。専門語彙難易度と統合（基準の計算）は v12 と同じ
#   伏せる前の文章難易度も記録に残す（trace.sentence.score_without_mask）
import re

import estimation_main_level_2 as ml2
import estimation_context

MASK_VERSION = "mask-2026-12-03b"
PLACEHOLDER = "それ"
# 複合語として続く文字：英数字・漢字・カタカナ・ギリシャ文字・ハイフン類（‐‑–—－-）。英単語どうしの間の空白（Deep Q-Network）も続きとみなす
_C = r"0-9A-Za-z０-９Ａ-Ｚａ-ｚ一-龥々〆ヵヶァ-ヴー・α-ωΑ-Ω\-‐‑–—－"
_RUN_PRE = r"(?:[0-9A-Za-z]+[ 　])*[" + _C + "]*"
_RUN_POST = r"[" + _C + r"]*(?:[ 　][0-9A-Za-z]+)*"


def mask_text(text: str, terms: list[str]) -> tuple[str, list[str]]:
    """text の中の terms を PLACEHOLDER に置き換える。返り値：置き換えた文、実際に置き換えた部分
    かっこは、語の前後が対になっているとき（「語」『語』）だけ一緒に置き換える"""
    out, replaced = text, []
    for t in sorted({t for t in terms if t and len(t) >= ml2.MIN_TERM_CHARS}, key=len, reverse=True):
        run = _RUN_PRE + re.escape(t) + _RUN_POST
        pat = re.compile(f"「{run}」|『{run}』|{run}", re.IGNORECASE)

        def rep(m):
            replaced.append(m.group(0))
            return PLACEHOLDER
        out = pat.sub(rep, out)
    return out, replaced


def estimate(user_input: str, history: list | None, *, embedder, data: ml2.DataV2) -> dict:
    est = ml2.estimate(user_input, history, embedder=embedder, db_url=None, data=data, integrate="rule")
    tr = est["trace"]
    excluded = [e["term"] for e in tr["specialized"]["context"]["excluded"]]
    asked = estimation_context.asked_term(user_input)
    # 意味を尋ねている語は、専門語彙として除いた語を含むときだけ伏せる（「交通の研究って」「言ってることって」のような、語でない部分を伏せない）
    terms = excluded + ([asked] if asked and any(e and e.lower() in asked.lower() for e in excluded) else [])
    masked, replaced = mask_text(user_input, terms)
    info = {"version": MASK_VERSION, "placeholder": PLACEHOLDER, "terms": terms, "asked_term": asked,
            "replaced": replaced, "masked_input": masked, "score_without_mask": est["sentence_score"]}
    if masked != user_input:
        sentence = ml2.sentence_trace_v2(masked, embedder, data)
        s, v = float(sentence["score"]), est["vocab_score"]
        level, raw, cinfo = ml2.classify_rule(s, v)
        sentence["mask"] = info
        tr["sentence"] = sentence
        tr["classification"] = {"prompt": None, "raw": raw, "result": level, **cinfo,
                                "reference": ml2.et.rule_reference(s, v)}
        est.update(comprehension=level, sentence_score=s, classification_raw=raw)
    else:
        tr["sentence"]["mask"] = info
    tr["version"] += f"+{MASK_VERSION}"
    tr["method"] = "main_level_2(data_v2, rule, mask)"
    return est
