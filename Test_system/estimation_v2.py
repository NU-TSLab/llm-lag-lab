# ▶️ estimation_v2.py
# - 理解度推定の新しい方法（2026-11-09。20261109_difficulty_rebuild で作った辞書と計算をシステムに入れたもの）
#   ① 文章難易度：入力文に jReadability（Lee & Hasebe の式）を直接当てはめ、初級 = 1・中級 = 2・上級 = 3
#      （例文の近傍は使わない。例文の難易度を決めた基準と同じ判定を、入力文そのものに行う）
#   ② 専門語彙難易度：新しい専門用語辞書（difficulty_v2/new_technical_terms.json・4,035 語・難易度 0〜3）
#      - 連続する名詞のまとまりを UniDic で取り出し、辞書との最長一致で語を切り出す（遺伝的アルゴリズム・突然変異）
#      - 代名詞・数詞・接頭辞・接尾辞・形式名詞（こと・ため など）は数えない
#      - 辞書にない語は、その語自身を BCCWJ の語彙表で引き、段階 3 以下なら一般語として 0
#      - それ以外は、辞書で最も近い語（類似度 0.85 以上）の難易度 L から 1 + (L − 1) × 類似度（L = 0 なら 0）
#      - 「完全一致 0 語・0 より大きい語が 1 語以下なら全体を 0」の規則（low-robust）は使わない
#      - 平均は前と同じ：重み (値 + 1) ^ 0.35 の加重平均。一般語の 0 も平均に入れる（前と同じ扱い）
#   ③ 低・中・高の分類は前と同じ（model_server.difficulty_prompt を LLM が判定）
# - 記録（trace）の形は estimation_trace.py と同じキーをそろえ、管理者画面・CSV 出力がそのまま動くようにする
# - 辞書・語彙表・ライブラリ（jreadability・fugashi・unidic-lite）は Test_system/difficulty_v2/ に置く

import json
import os
import re
import sys
import unicodedata
import csv
import io

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "difficulty_v2")
sys.path.append(os.path.join(DATA_DIR, "pylib"))  # 末尾に足す（rakuten-env のパッケージを上書きしない）

import unidic_lite  # noqa: E402
from fugashi import Tagger  # noqa: E402
from jreadability import compute_readability  # noqa: E402

TRACE_VERSION = "trace-v2-2026-11-09a"
METHOD = "v2_jreadability_newdict"

# ---------- ① 文章難易度（jReadability） ----------
JREAD_BANDS = [(5.5, "初級前半"), (4.5, "初級後半"), (3.5, "中級前半"), (2.5, "中級後半"), (1.5, "上級前半"), (-99, "上級後半")]
JREAD_LEVEL_LABEL = {1: "初級", 2: "中級", 3: "上級"}
JREAD_FALLBACK_LEVEL = 2  # 語が取れず判定できない入力（記号だけなど）は中級として扱う

# ---------- ② 専門語彙難易度 ----------
WEIGHT_GAMMA = 0.35        # 平均の重み (値 + 1) ** 0.35（前と同じ）
GENERAL_BAND_MAX = 3       # 辞書にない語で、BCCWJ の段階がこれ以下なら一般語（0）
NN_MIN = 0.85              # 辞書にない語を、近い辞書の語で代用するときの類似度の下限（前は 0.50）
MAX_SPAN_TOKENS = 4
SKIP_POS2 = {"代名詞", "数詞", "助動詞語幹"}
FORMAL = {"こと", "もの", "ため", "の", "ん", "よう", "ところ", "わけ", "はず", "とき", "時", "事", "物", "為", "訳",
          "所", "方", "感じ", "辺", "上", "中", "等", "など", "ほう"}

TAGGER = Tagger(f'-d "{unidic_lite.DICDIR}"')


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip()


def jread_band(x: float) -> str:
    return next(b for t, b in JREAD_BANDS if x >= t)


def jread_level(x: float) -> int:
    return 1 if x >= 4.5 else (2 if x >= 2.5 else 3)


def sentence_trace(text: str) -> dict:
    """文章難易度：jReadability の判定値 → 初級 1・中級 2・上級 3"""
    try:
        x = round(float(compute_readability(text, TAGGER)), 3)
        if not np.isfinite(x):
            raise ValueError("判定値が数値になりません")
    except Exception as e:  # 語が 1 つも取れないなど
        lv = JREAD_FALLBACK_LEVEL
        return {"score": float(lv), "method": "jreadability", "top_k": 0, "neighbors": [],
                "jreadability": {"score": None, "band": None, "level": lv, "error": f"{type(e).__name__}: {e}"},
                "formula": f"jReadability を計算できない（{type(e).__name__}）→ {JREAD_LEVEL_LABEL[lv]}として {lv}"}
    lv, band = jread_level(x), jread_band(x)
    return {"score": float(lv), "method": "jreadability", "top_k": 0, "neighbors": [],
            "jreadability": {"score": x, "band": band, "level": lv},
            "formula": f"jReadability = {x:.3f}（{band}）→ {JREAD_LEVEL_LABEL[lv]} = {lv}"
                       f"（初級：4.5 以上 = 1、中級：2.5 以上 4.5 未満 = 2、上級：2.5 未満 = 3）"}


def _load_bccwj() -> dict:
    """lemma → (最大の pmw, 段階 1〜5)。同じ lemma が品詞違いで複数あるときは pmw の大きい方"""
    d = {}
    with io.open(os.path.join(DATA_DIR, "bccwj_frequency.csv"), encoding="cp932", errors="replace") as f:
        for r in csv.DictReader(f):
            p, k = float(r["pmw"]), r["lemma"]
            if k not in d or p > d[k][0]:
                d[k] = (p, int(r["difficulty"]))
    return d


def _is_noun_part(tok) -> bool:
    f = tok.feature
    if tok.surface.strip() == "":
        return False
    if f.pos1 == "名詞" and f.pos2 != "数詞":
        return True
    if f.pos1 == "接尾辞" and f.pos2 in ("名詞的", "形状詞的"):   # 〜率・〜機・〜的
        return True
    if f.pos1 == "接頭辞":
        return True
    if f.pos1 == "記号" and tok.surface == "・":
        return True
    return bool(re.fullmatch(r"[A-Za-zＡ-Ｚａ-ｚ]+", tok.surface))  # GA・DQN など


def _is_person(tok) -> bool:
    return tok.feature.pos2 == "固有名詞" and tok.feature.pos3 == "人名"


def _noun_spans(text: str) -> list:
    """連続する名詞（接頭辞・名詞的接尾辞、名詞の前の形状詞・漢字だけの副詞を含む）のまとまり"""
    toks = list(TAGGER(_norm(text)))
    spans, cur = [], []
    for i, t in enumerate(toks + [None]):
        nxt = toks[i + 1] if t is not None and i + 1 < len(toks) else None
        ok = t is not None and _is_noun_part(t) and not _is_person(t)
        if t is not None and not ok and nxt is not None and _is_noun_part(nxt) and (
                t.feature.pos1 == "形状詞" or (t.feature.pos1 == "副詞" and re.fullmatch(r"[一-龥]+", t.surface))):
            ok = True  # 最適オフセット・突然変異
        if ok:
            cur.append(t)
            continue
        if cur:
            spans.append(cur)
            cur = []
    return spans


def _weight(v: float) -> float:
    return (v + 1) ** WEIGHT_GAMMA


class VocabScorer:
    def __init__(self, embedder):
        with open(os.path.join(DATA_DIR, "new_technical_terms.json"), encoding="utf-8") as f:
            rows = json.load(f)
        self.level = {r["term"]: int(r["level"]) for r in rows}
        self.terms = [r["term"] for r in rows]
        e = np.load(os.path.join(DATA_DIR, "new_technical_terms_emb.npy")).astype(np.float32)
        self.emb = e / np.linalg.norm(e, axis=1, keepdims=True)
        self.embedder = embedder
        self.bccwj = _load_bccwj()

    def _nn(self, s: str):
        v = np.asarray(self.embedder.encode(s), dtype=np.float32)
        v = v / np.linalg.norm(v)
        sims = self.emb @ v
        i = int(np.argmax(sims))
        return self.terms[i], float(sims[i])

    def _token_skip(self, t) -> bool:
        f = t.feature
        return (f.pos2 in SKIP_POS2 or f.pos1 in ("接頭辞", "接尾辞") or t.surface in FORMAL
                or (f.lemma or "") in FORMAL or bool(len(t.surface) == 1 and re.fullmatch(r"[ぁ-んァ-ヶー]", t.surface)))

    def extract(self, text: str) -> dict:
        """まとまりごとに、辞書との最長一致で語を切り出す"""
        spans = _noun_spans(text)
        out, skipped = [], []
        for sp in spans:
            i = 0
            while i < len(sp):
                hit = None
                for j in range(min(len(sp), i + 12), i, -1):  # 最長一致
                    s = _norm("".join(t.surface for t in sp[i:j]))
                    if s in self.level and (j - i > 1 or not self._token_skip(sp[i])):
                        hit = (s, j)
                        break
                if hit:
                    out.append({"term": hit[0], "kind": "dict"})
                    i = hit[1]
                    continue
                t = sp[i]
                i += 1
                if self._token_skip(t) or re.fullmatch(r"[・ー]+", t.surface):
                    skipped.append(t.surface)
                    continue
                out.append({"term": _norm(t.surface), "kind": "token", "lemma": t.feature.lemma or t.surface})
        return {"items": out, "spans": ["".join(t.surface for t in sp) for sp in spans], "skipped": skipped}

    def trace(self, text: str) -> tuple[dict, dict]:
        ex = self.extract(text)
        steps, exact_hits = [], 0
        for x in ex["items"]:
            s = x["term"]
            step = {"term": s, "clean": s}
            if x["kind"] == "dict":
                v = self.level[s]
                exact_hits += 1
                step.update(result="exact", matched=s, freq_level=v, value=v,
                            note=f"新しい辞書に一致（難易度 {v}）→ {v}")
                steps.append(step)
                continue
            _, band = self.bccwj.get(x.get("lemma") or s, self.bccwj.get(s, (0.0, None)))
            step["general_vocab_level"] = band
            if band is not None and band <= GENERAL_BAND_MAX:
                step.update(result="general", value=0, note=f"辞書になく、一般語（BCCWJ の段階 {band} ≤ {GENERAL_BAND_MAX}）→ 0")
                steps.append(step)
                continue
            near, sim = self._nn(s)
            L = self.level[near]
            step.update(matched=near, similarity=round(sim, 4), freq_level=L)
            if sim >= NN_MIN:
                v = 0.0 if L == 0 else round(1.0 + (L - 1.0) * sim, 2)
                step.update(result="similar", value=v,
                            note=(f"近い語「{near}」は一般語（難易度 0）、類似度 {sim:.3f} → 0" if L == 0 else
                                  f"近い語「{near}」（難易度 {L}）、類似度 {sim:.3f} → 1 + ({L} − 1) × {sim:.3f} = {v:.2f}"))
            else:
                step.update(result="low_similarity", value=0,
                            note=f"辞書にも BCCWJ の一般語にもなく、近い語「{near}」との類似度 {sim:.2f} < {NN_MIN} → 0")
            steps.append(step)

        vals = [st["value"] for st in steps]
        wsum = sum(_weight(v) for v in vals)
        avg = round(float(sum(v * _weight(v) for v in vals) / wsum), 2) if vals else 0.0
        formula = (f"Σ(値×重み) / Σ重み = ({' + '.join(f'{v:g}×{_weight(v):.3f}' for v in vals)}) / "
                   f"({' + '.join(f'{_weight(v):.3f}' for v in vals)}) = {avg:.2f}") if vals else "対象語なし → 0"
        extraction = {"terms": [x["term"] for x in ex["items"]], "method": "名詞のまとまり（UniDic）から新しい辞書との最長一致",
                      "entities": [], "noun_chunks": ex["spans"], "noun_tokens": [], "tokens": [],
                      "skipped": ex["skipped"]}
        specialized = {"score": avg, "terms": steps, "exact_hits": exact_hits, "low_robust_applied": False,
                       "mean_terms": [{"value": v, "weight": round(_weight(v), 4)} for v in vals],
                       "weight_formula": f"重み = (値 + 1) ^ {WEIGHT_GAMMA}", "formula": formula}
        return extraction, specialized
