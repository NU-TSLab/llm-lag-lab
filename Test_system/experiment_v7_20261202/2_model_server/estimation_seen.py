# ▶️ estimation_seen.py
# - 一度出てきた専門語彙を、理解度の推定（専門語彙難易度）から除く（2026-12-02）。model_server_v10.py が使う
#   既存の estimation_context.py・estimation_v2.py は変更しない
# - 起きていたこと（11/17・11/19 の実験）：参加者が、直前の応答文に出てきた専門用語をそのまま使って質問すると、
#   その語の難しさで専門語彙難易度が上がり、推定が「高」寄りになった（推定ありで ρ = 0.27、04_実験設計案_v3.md 4.6）
# - 決まり：今回の発話より前に、その参加者の
#     ・質問文（ユーザーの発話）
#     ・応答文（システムの応答）
#   のどちらかに一度でも出てきた語は、専門語彙難易度の平均から除く（値は記録に残す）。
#   1回目の質問（chat1）だけでなく、2回目の質問（chat2）でも、1回目に出てきた語は除く（アプリが seen_history で送る）
#   ほかに、estimation_context と同じく「〜とは何ですか」で意味を尋ねている語も除く（知らないから尋ねている）
# - 除くのは値が 0 より大きい語だけ（一般語の 0 は平均のしかたに関係しないため）。1 文字の語は対象にしない
# - 除いた結果、対象の語がなくなったら専門語彙難易度は 0（estimation_context と同じ。推定は文章難易度で決まる）

import os
import sys
import unicodedata

# 既存の estimation_context.py・estimation_v2.py は Test_system にある（このファイルは experiment_v7_20261202/2_model_server/）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import estimation_context
import estimation_v2

SEEN_VERSION = "seen-2026-12-02a"
MIN_TERM_CHARS = estimation_context.MIN_TERM_CHARS


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").lower().replace(" ", "").replace("　", "")


def prior_texts(history: list | None) -> tuple[list[str], list[str]]:
    """今回の発話より前の（ユーザーの発話, システムの応答）。history の最後がユーザーの今回の発話"""
    if not isinstance(history, list):
        return [], []
    turns = [t for t in history if isinstance(t, dict)]
    if turns and turns[-1].get("role") == "user":
        turns = turns[:-1]
    users = [t.get("content") or "" for t in turns if t.get("role") == "user"]
    assistants = [t.get("content") or "" for t in turns if t.get("role") == "assistant"]
    return users, assistants


def apply(specialized: dict, user_input: str, history: list | None) -> dict:
    """estimation_v2.VocabScorer.trace の specialized を、一度出てきた語・意味を尋ねている語を除いて計算し直す（新しい dict）"""
    users, assistants = prior_texts(history)
    users_n = [_norm(t) for t in users]
    assistants_n = [_norm(t) for t in assistants]
    asked = estimation_context.asked_term(user_input)
    asked_n = _norm(asked) if asked else None
    steps, kept, excluded = [], [], []
    for st in specialized["terms"]:
        st = dict(st)
        term_n = _norm(st.get("term"))
        v = st.get("value") or 0
        reasons = []
        if v > 0 and len(term_n) >= MIN_TERM_CHARS:
            if any(term_n in t for t in users_n):
                reasons.append("seen_user")
            if any(term_n in t for t in assistants_n):
                reasons.append("seen_assistant")
            if asked_n and (term_n in asked_n or asked_n in term_n):
                reasons.append("asked")
        if reasons:
            notes = {"seen_user": "それより前の質問文に出てきた語", "seen_assistant": "それより前の応答文に出てきた語",
                     "asked": f"意味を尋ねている語（「{asked}」とは）"}
            st["context_excluded"] = "+".join(reasons)
            st["context_note"] = "・".join(notes[r] for r in reasons) + " → 平均から除く"
            excluded.append({"term": st["term"], "value": v, "reason": st["context_excluded"]})
        else:
            kept.append(v)
        steps.append(st)
    w = estimation_v2._weight
    avg = round(float(sum(v * w(v) for v in kept) / sum(w(v) for v in kept)), 2) if kept else 0.0
    formula = (f"Σ(値×重み) / Σ重み = ({' + '.join(f'{v:g}×{w(v):.3f}' for v in kept)}) / "
               f"({' + '.join(f'{w(v):.3f}' for v in kept)}) = {avg:.2f}") if kept else "対象語なし → 0"
    if excluded:
        formula += "（一度出てきた語・意味を尋ねている語として除いた語：" + "、".join(f"{e['term']}（{e['value']:g}）" for e in excluded) + "）"
    out = dict(specialized, score=avg, terms=steps, formula=formula,
               mean_terms=[{"value": v, "weight": round(w(v), 4)} for v in kept])
    out["context"] = {"version": SEEN_VERSION, "mode": "seen", "history_available": history is not None,
                      "prior_user_turns": len(users), "prior_assistant_turns": len(assistants),
                      "asked_term": asked, "excluded": excluded, "score_without_context": specialized["score"]}
    return out
