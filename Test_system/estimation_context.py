# ▶️ estimation_context.py
# - 対話の文脈を使った専門語彙難易度の補正（2026-11-10）。既存の estimation_v2.py は変更しない。model_server_v5.py が使う
# - 考え方：専門語彙難易度は「ユーザーがその語を事前に知っているか」の手がかり。
#   次の語は、使っていても事前知識の手がかりにならないので、平均から除く（値は記録に残す）
#   1. 応答の語のくり返し：それより前のシステムの応答に出てきた語（例：応答で「遺伝的アルゴリズム」と説明 → 次の質問「遺伝的アルゴリズムとは何ですか？」）
#   2. 意味を尋ねている語：「〜とは何ですか」「〜って何」のように意味を尋ねている語（知らないから尋ねている）
#   ユーザー自身がそれより前に自分から使った語（システムの応答に出ていない語）は、事前知識の手がかりなので除かない
# - 除くのは値が 0 より大きい語だけ（一般語の 0 は、除いても除かなくても事前知識の判断に関係しないため、今の平均のしかたのまま）

import re
import unicodedata

import estimation_v2

CONTEXT_VERSION = "ctx-2026-11-10a"
MIN_TERM_CHARS = 2   # 1 文字の語は、応答にたまたま含まれることが多いので対象にしない


# 意味を尋ねている語（prompts_v4.definition_term と同じ形に「どのような」を足したもの。prompts_v4.py は本番で使われているため変えない）
_DEF_RE = re.compile(r"^(?:そもそも|ところで|では|じゃあ)?[、,\s]*[「『]?(?P<term>[^「」『』、。？?\s]{2,30}?)[」』]?\s*"
                     r"(?:とは|って|というのは|ていうのは|の意味)")
_DEF_TAIL = re.compile(r"(とは|って|というのは|ていうのは|の意味)")
_DEF_ASK = re.compile(r"(何|なに|なん|どういう|どんな|どのよう|意味|教えて|説明)")
_NOT_TERMS = {"それ", "これ", "あれ", "その", "この", "あの", "そういうの"}


def asked_term(question: str) -> str | None:
    """「〜とは何ですか」「〜って何」「〜とはどのような…」のように意味を尋ねている語（なければ None）"""
    q = (question or "").strip()
    if len(q) > 60 or not _DEF_TAIL.search(q) or not _DEF_ASK.search(q):
        return None
    m = _DEF_RE.search(q)
    term = m.group("term").strip("「」『』") if m else None
    return None if not term or term in _NOT_TERMS else term


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").lower()


def prior_assistant_texts(history: list | None) -> list[str]:
    """今回の質問より前のシステムの応答（history の最後がユーザーの今回の質問）"""
    if not isinstance(history, list):
        return []
    turns = list(history)
    if turns and turns[-1].get("role") == "user":
        turns = turns[:-1]
    return [t.get("content") or "" for t in turns if isinstance(t, dict) and t.get("role") == "assistant"]


def apply(specialized: dict, user_input: str, history: list | None, exclude_echo: bool = True) -> dict:
    """estimation_v2.VocabScorer.trace の specialized を、文脈で除く語を除いて計算し直す（新しい dict を返す）"""
    assistant = [_norm(t) for t in prior_assistant_texts(history)]
    asked = asked_term(user_input)
    asked_n = _norm(asked) if asked else None
    steps, kept, excluded = [], [], []
    for st in specialized["terms"]:
        st = dict(st)
        term_n = _norm(st.get("term"))
        v = st.get("value") or 0
        reason = None
        if v > 0 and len(term_n) >= MIN_TERM_CHARS:
            if asked_n and (term_n in asked_n or asked_n in term_n):
                reason = "asked"
                st["context_note"] = f"意味を尋ねている語（「{asked}」とは）→ 平均から除く"
            elif exclude_echo and any(term_n in a for a in assistant):
                reason = "echo"
                st["context_note"] = "それより前のシステムの応答に出てきた語 → 平均から除く"
        if reason:
            st["context_excluded"] = reason
            excluded.append({"term": st["term"], "value": v, "reason": reason})
        else:
            kept.append(v)
        steps.append(st)
    w = estimation_v2._weight
    avg = round(float(sum(v * w(v) for v in kept) / sum(w(v) for v in kept)), 2) if kept else 0.0
    formula = (f"Σ(値×重み) / Σ重み = ({' + '.join(f'{v:g}×{w(v):.3f}' for v in kept)}) / "
               f"({' + '.join(f'{w(v):.3f}' for v in kept)}) = {avg:.2f}") if kept else "対象語なし → 0"
    if excluded:
        formula += "（文脈で除いた語：" + "、".join(f"{e['term']}（{e['value']:g}）" for e in excluded) + "）"
    out = dict(specialized, score=avg, terms=steps, formula=formula,
               mean_terms=[{"value": v, "weight": round(w(v), 4)} for v in kept])
    out["context"] = {"version": CONTEXT_VERSION, "exclude_echo": exclude_echo, "history_available": history is not None,
                      "assistant_turns": len(assistant), "asked_term": asked, "excluded": excluded,
                      "score_without_context": specialized["score"]}
    return out
