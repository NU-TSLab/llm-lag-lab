# 共通：形態素解析（UniDic）・BCCWJ・語の候補の取り出し
import sys, os, csv, io, re, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pylib")); sys.path.insert(0, "/home/ts-lab/LLM/LLM_Main")
import unidic_lite
from fugashi import Tagger
TAGGER = Tagger(f'-d "{unidic_lite.DICDIR}"')
BCCWJ_CSV = "/home/ts-lab/LLM/LLM_Main/BCCWJ_______________.csv"  # 読むだけ

def load_bccwj():
    """lemma → (最大の pmw, その段階 1〜5)。同じ lemma が品詞違いで複数あるときは pmw の大きい方"""
    d = {}
    for r in csv.DictReader(io.open(BCCWJ_CSV, encoding="cp932", errors="replace")):
        p = float(r["pmw"]); k = r["lemma"]
        if k not in d or p > d[k][0]:
            d[k] = (p, int(r["difficulty"]))
    return d

def norm(s):
    return unicodedata.normalize("NFKC", s).strip()

CONTENT_POS = {"名詞", "接頭辞"}
def is_noun_part(tok):
    f = tok.feature
    if tok.surface.strip() == "": return False
    if f.pos1 == "名詞" and f.pos2 not in ("数詞",): return True
    if f.pos1 == "接尾辞" and f.pos2 in ("名詞的", "形状詞的"): return True   # 〜率・〜機・〜的
    if f.pos1 == "接頭辞": return True
    if f.pos1 == "記号" and tok.surface in ("・",): return True
    if re.fullmatch(r"[A-Za-zＡ-Ｚａ-ｚ]+", tok.surface): return True       # GA・DQN など
    return False

def is_person(tok):
    return tok.feature.pos2 == "固有名詞" and tok.feature.pos3 in ("人名",)

def noun_spans(text, max_tokens=4):
    """連続する名詞（接頭辞・名詞的接尾辞を含む）のまとまり。まとまりごとに、長さ1〜max_tokens の連続部分をすべて返す"""
    toks = [t for t in TAGGER(norm(text))]
    spans, cur = [], []
    for i, t in enumerate(toks + [None]):
        nxt = toks[i + 1] if t is not None and i + 1 < len(toks) else None
        ok = t is not None and is_noun_part(t) and not is_person(t)
        # 名詞の前に付く形状詞（最適オフセット）・漢字だけの副詞（突然変異）もまとまりに入れる
        if t is not None and not ok and nxt is not None and is_noun_part(nxt) and (
                t.feature.pos1 == "形状詞" or (t.feature.pos1 == "副詞" and re.fullmatch(r"[一-龥]+", t.surface))):
            ok = True
        if ok:
            cur.append(t); continue
        if cur:
            spans.append(cur); cur = []
    out = []
    for sp in spans:
        for i in range(len(sp)):
            for j in range(i + 1, min(len(sp), i + max_tokens) + 1):
                out.append(sp[i:j])
    return toks, spans, out

def lemma(tok):
    return tok.feature.lemma or tok.surface
