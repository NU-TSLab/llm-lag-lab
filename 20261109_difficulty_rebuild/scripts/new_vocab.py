# 新しい専門語彙難易度（辞書は out/new_technical_terms.* を読む）。既存の specialized_utils.py は使わない・変えない
import os, re, json, numpy as np
import common
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
WEIGHT_GAMMA = 0.35        # 平均の重み (値 + 1) ** 0.35（前と同じ）
GENERAL_BAND_MAX = 3       # 辞書にない語で、BCCWJ の段階がこれ以下なら一般語（0）
NN_MIN = 0.85              # 辞書にない語を、近い辞書の語で代用するときの類似度の下限（前は 0.50）
SKIP_POS2 = {"代名詞", "数詞", "助動詞語幹"}
FORMAL = {"こと", "もの", "ため", "の", "ん", "よう", "ところ", "わけ", "はず", "とき", "時", "事", "物", "為", "訳", "所", "方", "感じ", "辺", "上", "中", "等", "など", "ほう"}

class VocabScorer:
    def __init__(self, embedder=None, dict_prefix="new_technical_terms"):
        rows = json.load(open(os.path.join(OUT, dict_prefix + ".json"), encoding="utf-8"))
        self.level = {r["term"]: r["level"] for r in rows}
        self.terms = [r["term"] for r in rows]
        self.emb = None
        p = os.path.join(OUT, dict_prefix + "_emb.npy")
        if os.path.exists(p):
            e = np.load(p); self.emb = e / np.linalg.norm(e, axis=1, keepdims=True)
        self.embedder = embedder
        self.bccwj = common.load_bccwj()
        self.maxlen = max(len(t) for t in self.terms)

    def _nn(self, s):
        if self.emb is None or self.embedder is None: return None, 0.0
        v = np.array(self.embedder.encode(s)); v = v / np.linalg.norm(v)
        sims = self.emb @ v; i = int(np.argmax(sims))
        return self.terms[i], float(sims[i])

    def _token_skip(self, t):
        f = t.feature
        return (f.pos2 in SKIP_POS2 or f.pos1 in ("接頭辞", "接尾辞") or t.surface in FORMAL
                or (f.lemma or "") in FORMAL or (len(t.surface) == 1 and re.fullmatch(r"[ぁ-んァ-ヶー]", t.surface)))

    def terms_of(self, text):
        """まとまり（連続する名詞）ごとに、辞書との最長一致で語を切り出す"""
        _, spans, _ = common.noun_spans(text)
        out = []
        for sp in spans:
            i = 0
            while i < len(sp):
                hit = None
                for j in range(len(sp), i, -1):                       # 最長一致
                    s = common.norm("".join(t.surface for t in sp[i:j]))
                    if s in self.level and (j - i > 1 or not self._token_skip(sp[i])):
                        hit = (s, j); break
                if hit:
                    out.append({"term": hit[0], "tokens": hit[1] - i, "kind": "dict"}); i = hit[1]; continue
                t = sp[i]; i += 1
                if self._token_skip(t) or re.fullmatch(r"[・ー]+", t.surface): continue
                out.append({"term": common.norm(t.surface), "tokens": 1, "kind": "token", "lemma": common.lemma(t)})
        return out

    def score(self, text):
        steps = []
        for x in self.terms_of(text):
            s = x["term"]
            if x["kind"] == "dict":
                v = self.level[s]; steps.append({**x, "result": "exact", "value": v, "note": f"新しい辞書に一致（難易度 {v}）"}); continue
            p, band = self.bccwj.get(x.get("lemma") or s, self.bccwj.get(s, (0.0, None)))
            if band is not None and band <= GENERAL_BAND_MAX:
                steps.append({**x, "result": "general", "value": 0, "bccwj_band": band, "note": f"一般語（BCCWJ の段階 {band}）→ 0"}); continue
            near, sim = self._nn(s)
            if near is not None and sim >= NN_MIN:
                L = self.level[near]
                v = 0.0 if L == 0 else round(1.0 + (L - 1.0) * sim, 2)
                steps.append({**x, "result": "similar", "matched": near, "similarity": round(sim, 4), "value": v,
                              "note": f"近い語「{near}」（難易度 {L}）、類似度 {sim:.3f}"}); continue
            steps.append({**x, "result": "no_match", "matched": near, "similarity": round(sim, 4), "value": 0,
                          "note": "辞書に近い語がなく、一般語でもない（分野の外の語）→ 0"})
        vals = [s["value"] for s in steps]
        w = [(v + 1) ** WEIGHT_GAMMA for v in vals]
        avg = round(float(sum(v * k for v, k in zip(vals, w)) / sum(w)), 2) if vals else 0.0
        return {"score": avg, "terms": steps}
