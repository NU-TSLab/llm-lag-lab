# tt_estimation.py
# 理解度推定（低・中・高）。今の実験（Test_system の model_server_v15）と同じ組み立てを、このフォルダのデータだけで行う
#   1. 文章難易度（1〜3）：（2026-12-07b）専門語彙から除いた語を「それ」に置き換えてから計算する。
#      入力文を PLaMo で埋め込み、例文 341 文（data/sentence_examples.json、難易度 1〜3。
#      Test_system の 11/9 の例文の写し）から L2 距離の近い 5 文を選び、その難易度の平均
#   2. 専門語彙難易度（0〜3）：data/traffic_technical_terms.json（PDF/ の論文 10 本から作った辞書。scripts/05_extract_terms.py）
#      - 連続する名詞のまとまりを UniDic で取り出し、辞書との最長一致で語を切り出す
#      - 辞書に一致 → その level（語彙難易度 3 → 1、4 → 2、5・辞書になし → 3）
#      - 辞書になく、語彙難易度辞書（BCCWJ）で 2 以下の語 → 一般語として 0（辞書を作ったときの「3 以上が専門語彙」と合わせる）
#      - それ以外 → 辞書で最も近い語（類似度 0.85 以上）の level L から 1 + (L − 1) × 類似度（L = 0 なら 0）、近い語がなければ 0
#      - （2026-12-08b）data/general_words.txt の一般的な語（交差点・渋滞・所要時間・具体的など）は、辞書と似た語の探索から外し、値 0（一般語）
#      - 一度出てきた語は除く：その参加者のそれまでの質問文・応答文に出てきた語と、「〜って何」で意味を尋ねている語
#        （2026-12-08b）「AとBって何」「AとB、それぞれどういう意味」のように複数の語を一度に尋ねても、どの語も意味を尋ねている語とする
#        （2026-12-08）＋ それまでに出題された問題の問題文・選択肢に出てきた語（問題文を写しただけの語で点が上がらないように）
#      - 平均：重み (値 + 1) ^ 0.35 の加重平均（一般語の 0 も入れる）
#   3. 統合（混合・低の境 1.2。model_server_v15 と同じ）
#      高：文章 > 2.4 または 専門語彙 ≥ 2／低：0.6 × 文章 ＋ 0.4 × 専門語彙 ≤ 1.2／それ以外：中
import sys

sys.dont_write_bytecode = True

import csv
import io
import json
import pathlib
import re
import unicodedata

import numpy as np

APP = pathlib.Path(__file__).resolve().parent
DATA = APP / "data"
sys.path.append(str(APP / "pylib"))  # fugashi・unidic-lite（このフォルダに写したもの）
import unidic_lite  # noqa: E402
from fugashi import Tagger  # noqa: E402

VERSION = "tt-est-2026-12-08b"  # 08b：一般的な語の一覧（値 0）・複数の語の意味をまとめて尋ねる質問。12-08：出題された問題文・選択肢に出てきた語も除く（seen_question）。07b：文章難易度の計算でも、除いた語を伏せる
PLACEHOLDER = "それ"
# 複合語として続く文字（英数字・漢字・カタカナ・ギリシャ文字・ハイフン類）。英単語どうしの間の空白も続きとみなす
_C = r"0-9A-Za-z０-９Ａ-Ｚａ-ｚ一-龥々〆ヵヶァ-ヴー・α-ωΑ-Ω\-‐‑–—－"
_RUN_PRE = r"(?:[0-9A-Za-z]+[ 　])*[" + _C + "]*"
_RUN_POST = r"[" + _C + r"]*(?:[ 　][0-9A-Za-z]+)*"
TOP_K = 5
WEIGHT_GAMMA = 0.35
GENERAL_BAND_MAX = 2
NN_MIN = 0.85
MIN_TERM_CHARS = 2
HIGH_SENTENCE, HIGH_VOCAB = 2.4, 2.0
W_SENTENCE, W_VOCAB, LOW_MAX = 0.6, 0.4, 1.2
SKIP_POS2 = {"代名詞", "数詞", "助動詞語幹"}
FORMAL = {"こと", "もの", "ため", "の", "ん", "よう", "ところ", "わけ", "はず", "とき", "時", "事", "物", "為", "訳",
          "所", "方", "感じ", "辺", "上", "中", "等", "など", "ほう"}
# 意味を尋ねる部分の始まり。「とは」はひらがなの直後（「ということは」）では読まない。
# 「って」は動詞の「て」の形（「わかって」「よって」「使って」など）では読まない（「余りって」「伸びるって」は読む。今までどおり）。
# 「それぞれ」は、そのあとが意味を尋ねる形（何・〜意味・どういう〜ですか）のときだけ（「それぞれどのように変わりますか」は読まない）
_DEF_TAIL = re.compile(r"(?<![ぁ-ゖ])とは|(?<!わか)(?<!分か)(?<!よ)(?<!使)(?<!従)(?<!沿)(?<!違)(?<!言)(?<!向か)(?<!走)(?<!至)って"
                       r"|というのは|ていうのは|の意味"
                       r"|[、,]?\s*(?:は\s*)?それぞれ(?=\s*(?:は\s*)?(?:何|なに|なん|[^。？?]{0,12}意味"
                       r"|(?:どういう|どのような|どんな)[^、。？?]{0,10}?(?:です|でしょう)))")
_DEF_LEAD = re.compile(r"^(?:そもそも|ところで|では|じゃあ)?[、,\s]*")
_DEF_QUOTED = re.compile(r"[「『]([^「」『』]{1,30})[」』]")
_DEF_SPLIT = re.compile(r"\s*(?:、|，|,|と|や|および|及び)\s*")  # 英語の語の中の空白では区切らない
_DEF_ASK = re.compile(r"(何|なに|なん|どういう|どんな|どのよう|意味|教えて|説明)")
_NOT_TERMS = {"それ", "これ", "あれ", "その", "この", "あの", "そういうの"}

TAGGER = Tagger(f'-d "{unidic_lite.DICDIR}"')


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "").strip()


def norm_key(s: str) -> str:
    return norm(s).lower().replace(" ", "").replace("　", "")


def asked_terms(q: str) -> list[str]:
    """「〜とは何ですか」「〜って何」のように意味を尋ねている語の並び（なければ空）。
    （2026-12-08b）複数の語をまとめて尋ねる形も読む：「AとBって何」「A、B、Cとは」「AとB、それぞれどういう意味」「AやBの意味を教えて」
      - 尋ねている部分（「とは」「って」などより前）に「」『』で囲んだ語があれば、その語をすべて（「説明に出てきた『位相差』って」）
      - なければ、文頭から「とは」などの前までを「と」「、」「や」で区切った語（1 語なら今までと同じ）"""
    q = (q or "").strip()
    if len(q) > 80 or not _DEF_ASK.search(q):
        return []
    m = _DEF_TAIL.search(q)
    if not m:
        return []
    if m.group(0) != "の意味" and "それぞれ" not in m.group(0) and not _DEF_ASK.search(q[m.end():]) \
            and "教えて" not in q and "説明" not in q:
        return []
    head = q[:m.start()]
    quoted = _DEF_QUOTED.findall(head)
    if quoted:
        parts = quoted
    else:
        head = _DEF_LEAD.sub("", head).strip("「」『』、, 　")
        if not head or len(head) > 60 or re.search(r"[。？?！!]", head):
            return []
        parts = _DEF_SPLIT.split(head)
    out = []
    for t in parts:
        t = t.strip("「」『』、, 　")
        if 2 <= len(t) <= 30 and t not in _NOT_TERMS and t not in out:
            out.append(t)
    return out


def asked_term(q: str):
    """前からの呼び名（最初の 1 語。なければ None）"""
    a = asked_terms(q)
    return a[0] if a else None


def _is_noun_part(t) -> bool:
    f = t.feature
    if not t.surface.strip():
        return False
    if f.pos1 == "名詞" and f.pos2 != "数詞":
        return True
    if f.pos1 == "接尾辞" and f.pos2 in ("名詞的", "形状詞的"):
        return True
    if f.pos1 == "接頭辞":
        return True
    if f.pos1 == "記号" and t.surface == "・":
        return True
    return bool(re.fullmatch(r"[A-Za-zＡ-Ｚａ-ｚ]+", t.surface))


def noun_spans(text: str) -> list:
    toks = list(TAGGER(norm(text)))
    spans, cur = [], []
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        ok = _is_noun_part(t) and not (t.feature.pos2 == "固有名詞" and t.feature.pos3 == "人名")
        if not ok and nxt is not None and _is_noun_part(nxt) and (
                t.feature.pos1 == "形状詞" or (t.feature.pos1 == "副詞" and re.fullmatch(r"[一-龥]+", t.surface))):
            ok = True
        if ok:
            cur.append(t)
            continue
        if cur:
            spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    return spans


def mask_text(text: str, terms: list[str]) -> tuple[str, list[str]]:
    """text の中の terms を「それ」に置き換える（複合語の一部なら続く文字ごと、「」『』で囲まれていればかっこごと）。
    返り値：置き換えた文、実際に置き換えた部分"""
    out, replaced = text, []
    for t in sorted({t for t in terms if t and len(t) >= MIN_TERM_CHARS}, key=len, reverse=True):
        run = _RUN_PRE + re.escape(t) + _RUN_POST
        pat = re.compile(f"「{run}」|『{run}』|{run}", re.IGNORECASE)

        def rep(m):
            replaced.append(m.group(0))
            return PLACEHOLDER
        out = pat.sub(rep, out)
    return out, replaced


def load_general_words() -> set:
    """data/general_words.txt（# で始まる行は読まない。1 行に何語でも、空白区切り）"""
    out = set()
    for line in (DATA / "general_words.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.strip().startswith("#"):
            out.update(norm(w) for w in line.split())
    return out


def _weight(v: float) -> float:
    return (v + 1.0) ** WEIGHT_GAMMA


class Estimator:
    def __init__(self, embedder):
        self.embedder = embedder
        ex = json.load(open(DATA / "sentence_examples.json", encoding="utf-8"))
        self.ex_text = [e["text"] for e in ex]
        self.ex_diff = np.array([int(e["difficulty"]) for e in ex], dtype=np.float32)
        self.ex_emb = np.load(DATA / "sentence_examples_emb.npy").astype(np.float32)
        rows = json.load(open(DATA / "traffic_technical_terms.json", encoding="utf-8"))
        e = np.load(DATA / "traffic_technical_terms_emb.npy").astype(np.float32)
        # （08b）一般的な語は辞書から外す（似た語の探索の対象からも外す）。文に出てきたら値 0 の一般語として扱う
        self.general = load_general_words()
        keep = [i for i, r in enumerate(rows) if norm(r["term"]) not in self.general]
        self.removed_general = [r["term"] for r in rows if norm(r["term"]) in self.general]
        rows = [rows[i] for i in keep]
        e = e[keep]
        self.level = {r["term"]: int(r["level"]) for r in rows}
        self.terms = [r["term"] for r in rows]
        self.term_emb = e / np.linalg.norm(e, axis=1, keepdims=True)
        self.bccwj = {}
        with io.open(DATA / "bccwj_frequency.csv", encoding="cp932", errors="replace") as f:
            for r in csv.DictReader(f):
                p, k = float(r["pmw"]), r["lemma"]
                if k not in self.bccwj or p > self.bccwj[k][0]:
                    self.bccwj[k] = (p, int(r["difficulty"]))

    # ---------- 1. 文章難易度 ----------
    def sentence(self, vec) -> dict:
        v = np.asarray(vec, dtype=np.float32)
        d = np.linalg.norm(self.ex_emb - v, axis=1)
        idx = np.argsort(d)[:TOP_K]
        score = float(self.ex_diff[idx].mean())
        return {"score": round(score, 3), "neighbors": [{"text": self.ex_text[i], "difficulty": int(self.ex_diff[i]),
                                                          "distance": round(float(d[i]), 3)} for i in idx]}

    # ---------- 2. 専門語彙難易度 ----------
    def _skip(self, t) -> bool:
        f = t.feature
        return (f.pos2 in SKIP_POS2 or f.pos1 in ("接頭辞", "接尾辞") or t.surface in FORMAL or (f.lemma or "") in FORMAL
                or bool(len(t.surface) == 1 and re.fullmatch(r"[ぁ-んァ-ヶー]", t.surface)))

    def _items(self, text: str) -> list:
        out = []
        for sp in noun_spans(text):
            i = 0
            while i < len(sp):
                hit = None
                for j in range(min(len(sp), i + 12), i, -1):  # 辞書との最長一致
                    s = norm("".join(t.surface for t in sp[i:j]))
                    if (s in self.level or s in self.general) and (j - i > 1 or not self._skip(sp[i])):
                        hit = (s, j)
                        break
                if hit:
                    out.append({"term": hit[0], "kind": "general_list" if hit[0] in self.general else "dict"})
                    i = hit[1]
                    continue
                t = sp[i]
                i += 1
                if self._skip(t) or re.fullmatch(r"[・ー]+", t.surface):
                    continue
                out.append({"term": norm(t.surface), "kind": "token", "lemma": t.feature.lemma or t.surface})
        return out

    def _nn(self, s: str):
        v = np.asarray(self.embedder.encode(s), dtype=np.float32)
        v = v / np.linalg.norm(v)
        sims = self.term_emb @ v
        i = int(np.argmax(sims))
        return self.terms[i], float(sims[i])

    def vocab(self, text: str, prior_user: list[str], prior_assistant: list[str], question_texts=()) -> dict:
        asked = asked_terms(text)
        asked_n = [norm_key(a) for a in asked]
        users_n = [norm_key(t) for t in prior_user]
        asst_n = [norm_key(t) for t in prior_assistant]
        ques_n = [norm_key(t) for t in question_texts]
        steps, vals = [], []
        for x in self._items(text):
            s = x["term"]
            st = {"term": s}
            if x["kind"] == "general_list":
                st.update(result="general_list", value=0.0)
            elif x["kind"] == "dict":
                v = float(self.level[s])
                st.update(result="exact", value=v)
            else:
                _, band = self.bccwj.get(x.get("lemma") or s, self.bccwj.get(s, (0.0, None)))
                if band is not None and band <= GENERAL_BAND_MAX:
                    st.update(result="general", value=0.0, bccwj=band)
                else:
                    near, sim = self._nn(s)
                    L = self.level[near]
                    v = 0.0 if sim < NN_MIN or L == 0 else round(1.0 + (L - 1.0) * sim, 2)
                    st.update(result="similar" if sim >= NN_MIN else "low_similarity", value=v, matched=near,
                              similarity=round(sim, 4), bccwj=band)
            # 一度出てきた語・意味を尋ねている語は平均から除く（値が 0 より大きい語だけ）
            key = norm_key(s)
            reasons = []
            if st["value"] > 0 and len(key) >= MIN_TERM_CHARS:
                if any(key in t for t in users_n):
                    reasons.append("seen_user")
                if any(key in t for t in asst_n):
                    reasons.append("seen_assistant")
                if any(key in t for t in ques_n):
                    reasons.append("seen_question")
                if any(key in a or a in key for a in asked_n):
                    reasons.append("asked")
            if reasons:
                st["excluded"] = "+".join(reasons)
            else:
                vals.append(st["value"])
            steps.append(st)
        score = float(sum(v * _weight(v) for v in vals) / sum(_weight(v) for v in vals)) if vals else 0.0
        return {"score": round(score, 3), "terms": steps, "asked": "、".join(asked) or None, "asked_terms": asked}

    # ---------- 3. 統合 ----------
    @staticmethod
    def classify(sentence: float, vocab: float) -> tuple[str, float]:
        w = round(W_SENTENCE * sentence + W_VOCAB * vocab, 3)
        if sentence > HIGH_SENTENCE or vocab >= HIGH_VOCAB:
            return "高", w
        return ("低" if w <= LOW_MAX else "中"), w

    def estimate(self, text: str, vec, prior_user: list[str], prior_assistant: list[str], question_texts=()) -> dict:
        """question_texts：それまでに出題された問題の問題文・選択肢（今の問題を含む）。ここに出てきた語も専門語彙から除く"""
        v = self.vocab(text, prior_user, prior_assistant, question_texts)
        s = self.sentence(vec)
        # 伏せる語 = 専門語彙から除いた語（一度出てきた語・問題文に出てきた語・意味を尋ねている語）
        #          ＋ 意味を尋ねている語のうち、除いた語を含むもの（「交通の研究って」のような語でない部分は伏せない）
        excluded = [t["term"] for t in v["terms"] if t.get("excluded")]
        terms = excluded + [a for a in v.get("asked_terms", []) if any(e.lower() in a.lower() for e in excluded)]
        masked, replaced = mask_text(text, terms)
        mask = {"terms": terms, "replaced": replaced, "masked_input": masked, "score_without_mask": s["score"]}
        if masked != text:
            s = self.sentence(self.embedder.encode(masked))
        s["mask"] = mask
        level, w = self.classify(s["score"], v["score"])
        return {"version": VERSION, "level": level, "sentence": s, "vocab": v, "weighted": w,
                "rule": f"高：文章 > {HIGH_SENTENCE} または 専門語彙 ≥ {HIGH_VOCAB}／低：{W_SENTENCE}×文章 + {W_VOCAB}×専門語彙 ≤ {LOW_MAX}／それ以外 中"}
