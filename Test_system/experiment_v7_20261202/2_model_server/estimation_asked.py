# ▶️ estimation_asked.py（2026-12-03。model_server_v16.py が使う）
# - 補正 a：意味を尋ねている語（「〇〇って何」「〇〇とは何ですか」など）を、文のどこにあっても拾う
#   それまで（estimation_context.asked_term）は、文の頭にある形だけ・60 字以下の文だけを見ていたため、次のような取りこぼしがあった
#     「テストに出てきた「可変分解能」って何ですか？」          → 拾えない（文頭に「テストに出てきた」）
#     「3つ目の研究の深層強化学習って何ですか？」              → 「3つ目の研究の深層強化学習」を 1 語として拾う
#     「…よく分かりました。もう一つ、「深層強化学習」というのは何ですか？…」 → 拾えない（60 字を超える・文頭でない）
# - 拾い方（それまでの拾い方で拾えた語も残す。足すだけ）：
#     語  =「」『』の中身、または「って／とは／というのは／ていうのは／の意味」の直前に続く 漢字・カタカナ・英数字（2〜30 字）
#     その後に（読点・空白をはさんで）何・なに・なん（です／だ／な／の）・どういう・どんな・どのよう・意味 が続くもの
#     ただし「何と／何を／何が／何で（何です は可）」は意味を尋ねていない（例：「従来手法って何と比べたの？」）ので拾わない
# - 拾った語の使い道はそれまでと同じ：
#     専門語彙難易度：拾った語と重なる語（どちらかがどちらかを含む）を平均から除く（estimation_main_level_2.apply_seen）
#     文章難易度（④）：拾った語のうち、専門語彙から除いた語を含むものを「それ」に伏せる（estimation_mask と同じ決まり）
# - 辞書を引いて伏せる語を増やす（補正 b）、テストに出た語を一度出てきた語とみなす（補正 c）は入れていない
import re

import estimation_context
import estimation_main_level_2 as ml2
import estimation_mask

ASKED_VERSION = "asked-2026-12-03a"
SEP = "、"  # apply_seen には 1 つの文字列で渡す（語どうしをつないだもの。語の中に「、」は入らない）
_ORIG_ASKED_TERM = estimation_context.asked_term
_LOOSE = re.compile(
    r"(?:[「『](?P<q>[^「」『』]{2,30})[」』]|(?P<r>[" + estimation_mask._C + r"]{2,30}))\s*"
    r"(?:とは|って|というのは|ていうのは|の意味)[、,\s]*"
    r"(?:何(?![とをが]|で(?!す))|なに|なん(?:です|だ|な|の)|どういう|どんな|どのよう|意味)")


def asked_terms(question: str) -> list[str]:
    """意味を尋ねている語（文の中のすべて。それまでの拾い方で拾えた語が先頭）"""
    q = question or ""
    out = []
    old = _ORIG_ASKED_TERM(q)
    if old:
        out.append(old)
    for m in _LOOSE.finditer(q):
        t = (m.group("q") or m.group("r")).strip()
        if t and t not in estimation_context._NOT_TERMS and t not in out:
            out.append(t)
    return out


def asked_term_joined(question: str) -> str | None:
    """estimation_context.asked_term の代わり（apply_seen が使う）。複数あれば SEP でつなぐ"""
    ts = asked_terms(question)
    return SEP.join(ts) if ts else None


def install() -> None:
    """estimation_main_level_2.apply_seen が拾い方 a を使うようにする（このプロセスの中だけ）"""
    estimation_context.asked_term = asked_term_joined


def estimate(user_input: str, history: list | None, *, embedder, data: ml2.DataV2) -> dict:
    """estimation_mask.estimate と同じ。意味を尋ねている語を asked_terms（複数）にしたところだけが違う。install() してから呼ぶ"""
    est = ml2.estimate(user_input, history, embedder=embedder, db_url=None, data=data, integrate="rule")
    tr = est["trace"]
    excluded = [e["term"] for e in tr["specialized"]["context"]["excluded"]]
    asked = asked_terms(user_input)
    terms = excluded + [a for a in asked if any(e and e.lower() in a.lower() for e in excluded)]
    masked, replaced = estimation_mask.mask_text(user_input, terms)
    info = {"version": estimation_mask.MASK_VERSION, "asked_version": ASKED_VERSION, "placeholder": estimation_mask.PLACEHOLDER,
            "terms": terms, "asked_terms": asked, "asked_term_before_a": _ORIG_ASKED_TERM(user_input),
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
    tr["version"] += f"+{estimation_mask.MASK_VERSION}+{ASKED_VERSION}"
    tr["method"] = "main_level_2(data_v2, rule, mask, asked_a)"
    return est
