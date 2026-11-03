# ▶️ specialized_v2.py（2026-11-03）
# - 専門語彙難易度の改善版（既存 specialized_utils.py は変更しない）
# - 抽出：GiNZAの品詞から複合名詞を組み立てる（固有表現だけで打ち切らない）
# - 照合：崩れた辞書語を除外 / 一般語判定を決定的にし完全一致にも適用 / 1語ゼロ化を廃止

import re

import numpy as np

from lib import connect_ro, embed, vec_literal, cos, nfkc

SIM_MIN = 0.85          # 類似一致を採用する最低cos類似度（旧0.50）
GENERAL_MAX = 2         # vocab_difficulty の最小値がこれ以下なら一般語

# 品詞で落とせない形式名詞・疑問表現
STOP = {
    "こと", "もの", "ため", "ところ", "よう", "とき", "方", "際", "場合", "程度", "一緒",
    "しかた", "仕方", "何", "なに", "なん", "どれ", "それ", "これ", "あれ", "どこ", "ほう",
}

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("ja_ginza")
    return _nlp


def _is_part(tok):
    """複合名詞の構成要素になれるトークンか"""
    tag = tok.tag_
    if "代名詞" in tag or "数詞" in tag or "副詞可能" in tag or "助数詞" in tag:
        return False
    if tok.pos_ in {"NOUN", "PROPN"}:
        return True
    return tag.startswith("接尾辞-名詞的") or tag.startswith("接頭辞")


def extract_terms_v2(text):
    """[(複合名詞, [構成要素...]), ...] を返す"""
    doc = _get_nlp()(text)
    spans, cur = [], []
    for tok in doc:
        if _is_part(tok):
            cur.append(tok)
        else:
            if cur:
                spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)

    out, seen = [], set()
    for sp in spans:
        # 先頭・末尾の接尾辞/接頭辞だけ残った場合は落とす
        while sp and sp[0].tag_.startswith("接尾辞"):
            sp = sp[1:]
        while sp and sp[-1].tag_.startswith("接頭辞"):
            sp = sp[:-1]
        if not sp:
            continue
        term = nfkc("".join(t.text for t in sp))
        parts = [nfkc(t.text) for t in sp if t.pos_ in {"NOUN", "PROPN"}]
        if term in STOP or len(term) < 2 or term in seen:
            continue
        seen.add(term)
        out.append((term, [p for p in parts if p not in STOP and len(p) >= 2]))
    return out


class SpecializedScorer:
    def __init__(self):
        self.conn = connect_ro()
        self.cur = self.conn.cursor()
        self._general = {}

    # --- 一般語判定：全コーパスの最小値で決める（ORDER BY なしの LIMIT 1 をやめる）
    def prefetch_general(self, lemmas):
        need = [l for l in set(lemmas) if l not in self._general]
        if not need:
            return
        self.cur.execute(
            "SELECT lemma, min(difficulty) FROM vocab_difficulty WHERE lemma = ANY(%s) GROUP BY lemma",
            (need,),
        )
        found = dict(self.cur.fetchall())
        for l in need:
            self._general[l] = found.get(l)

    def general_min(self, lemma):
        self.prefetch_general([lemma])
        return self._general[lemma]

    def is_general(self, lemma):
        m = self.general_min(lemma)
        return m is not None and m <= GENERAL_MAX

    # --- 辞書照合
    def _exact(self, term):
        self.cur.execute("SELECT term, freq_level FROM technical_terms WHERE lower(term) = lower(%s)", (term,))
        return self.cur.fetchone()

    def _similar(self, term):
        v = embed(term)
        # 空白・改行を含む崩れた登録語（PDF抽出由来）は候補にしない。同距離はid順で固定
        self.cur.execute(
            """
            SELECT id, term, freq_level, embedding FROM technical_terms
            WHERE term !~ '[[:space:]]'
            ORDER BY embedding <-> %s::vector, id
            LIMIT 1
            """,
            (vec_literal(v),),
        )
        row = self.cur.fetchone()
        if not row:
            return None
        emb = row[3]
        if isinstance(emb, str):
            emb = [float(x) for x in emb.strip("[]").split(",")]
        return row[1], row[2], cos(v, emb)

    def score_term(self, term):
        """(採用難易度 or None, 経路の説明)"""
        gmin = self.general_min(term)
        if gmin is not None and gmin <= GENERAL_MAX:
            return None, f"一般語(最小難易度{gmin})"
        row = self._exact(term)
        if row:
            return float(row[1]), f"完全一致 '{row[0]}' → {row[1]}"
        sim = self._similar(term)
        if sim is None:
            return None, "辞書候補なし"
        near, lvl, s = sim
        if s < SIM_MIN:
            return None, f"類似度不足 '{near}' sim={s:.2f}"
        if self.is_general(near):
            return None, f"類似先が一般語 '{near}' sim={s:.2f}"
        d = 1.0 + (float(lvl) - 1.0) * s        # 旧方式と同じ減衰式
        return round(d, 2), f"類似一致 '{near}' sim={s:.2f} → {d:.2f}"

    def score(self, text):
        terms = extract_terms_v2(text)
        self.prefetch_general([t for t, _ in terms] + [p for _, ps in terms for p in ps])
        adopted, trace = [], []
        for term, parts in terms:
            d, why = self.score_term(term)
            trace.append(f"{term}: {why}")
            if d is not None:
                adopted.append(d)
                continue
            # 複合語として見つからない場合だけ、構成要素で照合する
            if len(parts) >= 2 and not why.startswith("一般語"):
                for p in parts:
                    dp, whyp = self.score_term(p)
                    trace.append(f"  └ {p}: {whyp}")
                    if dp is not None:
                        adopted.append(dp)
        # 採用語（専門語）だけの平均。専門語がなければ0
        val = round(float(np.mean(adopted)), 2) if adopted else 0.0
        return val, [t for t, _ in terms], trace
