# 05_extract_terms.py
# 民法本則の条文から専門語彙の候補を複数方式で抽出し、頻度と特徴量を集計する。
#
# 抽出方式（methods）
#   definition : 定義表現「以下「X」という」「「X」とは」「X（…をいう。）」から抽出（最も確度が高い）
#   caption    : 条見出し（例：（心裡留保））に含まれる名詞連続
#   cvalue     : Sudachi(Cモード)の名詞連続（複合名詞）とその部分列を候補とし、C-value で専門用語らしさを評価
#   ginza_ner  : 既存システムと同じ spaCy + ja_ginza の固有表現（比較用）
#   no_pattern : 「名詞＋の＋名詞」（例：善意の第三者）… 句と区別できないため候補として記録のみ
#
# 頻度（frequency）
#   本文＋条見出し中で、Sudachi Cモードの語境界に始点・終点が一致する出現の回数。
#   （「物」が「動物」「建物」の中で数えられるような部分一致の過大計数を防ぐ）
#
# 採否（is_selected）のルールは select_terms() に集約。結果は data/terms/ に CSV 出力。

import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict

import pandas as pd
from sudachipy import dictionary, tokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE_DIR, "data", "processed")
OUT = os.path.join(BASE_DIR, "data", "terms")
BCCWJ_CSV = os.path.join(os.path.dirname(BASE_DIR), "BCCWJ_______________.csv")  # 読み取りのみ

MODE_C = tokenizer.Tokenizer.SplitMode.C
MODE_A = tokenizer.Tokenizer.SplitMode.A
KANSUJI = "〇一二三四五六七八九十百千"

# 条項参照・法令番号（抽出の前に区切り記号へ置換）
RE_REF = re.compile(
    rf"(?:前|次|同|本|各)?(?:第[{KANSUJI}]+(?:条|項|号|編|章|節|款|目)(?:の[{KANSUJI}]+)*)+"
    r"(?:ただし書|本文|前段|後段|各号)?"
)
RE_LAWNO = re.compile(rf"（(?:明治|大正|昭和|平成|令和)[{KANSUJI}元]+年法律第[{KANSUJI}]+号）")
RE_LINE_LABEL = re.compile(rf"^(?:[０-９0-9]+|[{KANSUJI}]+|[イロハニホヘトチリヌルヲ])\u3000")
SEP = "\u3013"  # 〓

# 形式名詞・指示語・参照語など（候補の先頭/末尾から除去し、単独では採用しない）
STOP = set("""
場合 とき もの こと ため ところ 等 以下 以上 以内 前 後 他 その他 間 内 中 際 上 下 旨 限り 当該 同 各 前項 次項
前条 次条 本条 同条 同項 同号 前各号 各号 前段 後段 本文 ただし書 規定 適用 一部 全部 一方 双方 他方 自己 これ それ
本人 方 外 事 時 日 月 年 号 項 条 章 節 款 編 目 第 前二項 前三項 前二条 前三条 次条第 同法 本法 本章 本節
本款 前章 前節 前款 次章 次節 同章 同節 部分 範囲 目的 方法 事由 事項 事実 内容 程度 必要 一定 特定 相当 不特定 全て すべて
前号 次号 各項 同一 別段 例 為 他人 相手 相手方 以外 以前 以後 未満 定め 数人 各自 全員 互い
""".split())
# ※「相手方」「本人」「他人」は民法上の用語でもあるが、本文中では一般的な指示に多用されるため単独採用しない（報告書に明記）

DEFINITION_PATTERNS = [
    re.compile(r"以下(?:[^「」。]{0,20}において)?「([^」]+)」という"),
    re.compile(r"「([^」]+)」とは"),
    re.compile(r"([^、。（）「」\n\u3000]{1,25})（[^（）]*?をいう。）"),
]


def nfkc(s):
    return unicodedata.normalize("NFKC", s)


def clean_body(text):
    """行頭の項番号・号番号を除き、条項参照と法令番号を区切り記号に置換する。"""
    lines = [RE_LINE_LABEL.sub("", ln) for ln in text.split("\n")]
    t = "\n".join(lines)
    t = RE_LAWNO.sub(SEP, t)
    t = RE_REF.sub(SEP, t)
    return t


# ---------------- 名詞連続（複合名詞）の切り出し ----------------
def unit_kind(m):
    """名詞的単位の種別: noun / pre（接頭辞）/ suf（接尾辞）/ adj（形状詞）/ None（名詞的でない）
    形状詞は直後に名詞が続く場合のみ複合名詞の一部になる（例：不当+利得、不法+行為）。"""
    pos = m.part_of_speech()
    if pos[0] == "名詞" and pos[1] != "数詞":
        return "noun"
    if pos[0] == "接頭辞":
        return "pre"
    if pos[0] == "接尾辞" and pos[1] in ("名詞的", "形状詞的"):
        return "suf"
    if pos[0] == "形状詞" and pos[1] == "一般":
        return "adj"
    return None


def tokens_c(tok, text):
    return list(tok.tokenize(text, MODE_C))


def merge_dai_numeral(ms):
    """「第」+数詞+名詞/接尾辞（条項以外）を1単位に結合する（例：第三者・第三取得者）。
    戻り値の各要素: (surface, kind, begin, end)  kind は noun/pre/suf/None"""
    out, i = [], 0
    while i < len(ms):
        m = ms[i]
        if (m.surface() == "第" and i + 2 < len(ms) and ms[i + 1].part_of_speech()[1] == "数詞"
                and unit_kind(ms[i + 2]) and ms[i + 2].surface() not in "条項号編章節款目"):
            out.append(("第" + ms[i + 1].surface(), "pre", m.begin(), ms[i + 1].end()))
            i += 2
            continue
        out.append((m.surface(), unit_kind(m), m.begin(), m.end()))
        i += 1
    return out


def noun_sequences(units):
    """名詞的単位の連続を返す。各要素は [(surface, kind, begin, end), ...]"""
    seqs, cur = [], []
    for s, kind, b, e in units:
        if kind and SEP not in s:
            cur.append((s, kind, b, e))
        else:
            if cur:
                seqs.append(cur)
            cur = []
    if cur:
        seqs.append(cur)
    return seqs


def strip_stop(seq):
    """先頭・末尾の形式名詞/参照語を除き、接尾辞で始まる・接頭辞や形状詞で終わる形にならないよう整える。"""
    changed = True
    while changed and seq:
        changed = False
        if seq and (seq[0][0] in STOP or seq[0][1] == "suf" or (seq[0][1] in ("pre", "adj") and len(seq) == 1)):
            seq = seq[1:]
            changed = True
        if seq and (seq[-1][0] in STOP or seq[-1][1] in ("pre", "adj")):
            seq = seq[:-1]
            changed = True
    return seq


def join(seq):
    return "".join(x[0] for x in seq)


RE_DAI3_OK = re.compile(rf"第三(?![{KANSUJI}条項号編章節款目])")


def is_noise_term(t):
    if len(t) < 2:
        return "1文字語"
    if re.search(rf"[{KANSUJI}0-9０-９]", t) and not (RE_DAI3_OK.search(t) and
                                                    not re.search(rf"[{KANSUJI}0-9０-９]", RE_DAI3_OK.sub("", t))):
        return "数詞を含む"
    if SEP in t or re.search(r"[、。「」（）\s]", t):
        return "記号を含む"
    if re.fullmatch(r"[ぁ-ん]+", t):
        return "ひらがなのみ"
    if t in STOP:
        return "形式名詞・参照語"
    return None


# ---------------- 一般コーパス（BCCWJ） ----------------
def load_bccwj():
    df = pd.read_csv(BCCWJ_CSV, encoding="cp932")
    df = df[df["pos"].astype(str).str.startswith(("名詞", "接尾辞", "接頭辞"))]
    pmw = df.groupby("lemma")["pmw"].sum().to_dict()
    diff = df.groupby("lemma")["difficulty"].min().to_dict()
    return pmw, diff


def lookup_bccwj(tok, term, pmw, diff):
    """表記そのまま → Sudachi正規化形（取消し→取り消し 等）の順で BCCWJ を引く。"""
    if term in pmw:
        return pmw[term], diff[term]
    ms = list(tok.tokenize(term, MODE_C))
    if len(ms) == 1:
        for key in (ms[0].normalized_form(), ms[0].dictionary_form()):
            if key in pmw:
                return pmw[key], diff[key]
    return None, None


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = dictionary.Dictionary(dict="core").create()
    arts = [json.loads(l) for l in open(os.path.join(PROC, "articles.jsonl"), encoding="utf-8")]
    arts = [a for a in arts if not a["is_deleted"]]

    total_suw = 0                        # 本文＋見出しの短単位（Aモード）数：pmw 算出用
    segments = []                        # 頻度集計対象: (text, starts, ends, article_num)
    seq_counter = Counter()              # 本文の名詞連続（C-value 用）
    seq_units = {}
    indep_counter = Counter()            # 本文・見出しで「名詞連続そのもの」として出現した回数
    no_counter = Counter()
    caption_terms = defaultdict(set)
    definition_terms = defaultdict(set)
    ginza_counter = Counter()
    ginza_labels = defaultdict(set)

    def add_segment(text, art_num):
        nonlocal total_suw
        total_suw += sum(1 for m in tok.tokenize(text, MODE_A)
                         if m.part_of_speech()[0] not in ("補助記号", "空白"))
        ms = tokens_c(tok, text)
        segments.append((text, {m.begin() for m in ms}, {m.end() for m in ms}, art_num))
        return merge_dai_numeral(ms)

    for a in arts:
        # ---- 本文 ----
        body = clean_body(a["text"])
        units = add_segment(body, a["article_num"])
        for seq in noun_sequences(units):
            seq = strip_stop(seq)
            if not seq:
                continue
            key = join(seq)
            seq_counter[key] += 1
            indep_counter[key] += 1
            seq_units[key] = tuple((x[0], x[1]) for x in seq)
        # 名詞＋の＋名詞
        for i in range(1, len(units) - 1):
            if units[i][0] == "の" and units[i - 1][1] and units[i + 1][1]:
                j, left = i - 1, []
                while j >= 0 and units[j][1] and SEP not in units[j][0]:
                    left.insert(0, units[j]); j -= 1
                k, right = i + 1, []
                while k < len(units) and units[k][1] and SEP not in units[k][0]:
                    right.append(units[k]); k += 1
                l, r = strip_stop(left), strip_stop(right)
                if l and r and len(l) <= 3 and len(r) <= 3:
                    no_counter[join(l) + "の" + join(r)] += 1
        # 定義表現
        for pi, pat in enumerate(DEFINITION_PATTERNS):
            for m in pat.finditer(a["text"]):
                term = m.group(1)
                if pi == 2:
                    seqs = noun_sequences(merge_dai_numeral(tokens_c(tok, term)))
                    if not seqs or seqs[-1][-1][3] != len(term):
                        continue
                    last = strip_stop(seqs[-1])
                    if not last:
                        continue
                    term = join(last)
                definition_terms[nfkc(term)].add(a["article_title"])
        # ---- 条見出し（六法の文章の一部として頻度にも含める） ----
        if a["caption"]:
            cap = a["caption"].strip("（）")
            cu = add_segment(cap, a["article_num"])
            for seq in noun_sequences(cu):
                seq = strip_stop(seq)
                if seq:
                    caption_terms[join(seq)].add(a["caption"])
                    indep_counter[join(seq)] += 1

    # --- GiNZA（既存 specialized_utils と同じく doc.ents を全件。件数上限なし） ---
    import spacy
    nlp = spacy.load("ja_ginza")
    for a in arts:
        for e in nlp(a["text"]).ents:
            t = e.text.strip()
            if t:
                ginza_counter[t] += 1
                ginza_labels[t].add(e.label_)

    # --- C-value（本文の名詞連続とその部分列） ---
    cand_freq, cand_units = Counter(), {}
    for key, f in seq_counter.items():
        u = seq_units[key]
        n = len(u)
        for i in range(n):
            for j in range(i + 1, n + 1):
                sub = strip_stop(list(u[i:j]))
                if sub:
                    cand_freq[join(sub)] += f
                    cand_units[join(sub)] = tuple(x[0] for x in sub)
    longer = defaultdict(list)
    for k, u in cand_units.items():
        n = len(u)
        for i in range(n):
            for j in range(i + 1, n + 1):
                if (i, j) != (0, n):
                    s = "".join(u[i:j])
                    if s in cand_units:
                        longer[s].append(cand_freq[k])
    cvalue = {}
    for k, f in cand_freq.items():
        w = math.log2(len(cand_units[k]) + 1)
        cvalue[k] = w * (f - sum(longer[k]) / len(longer[k])) if longer[k] else w * f

    # --- 候補の統合 ---
    methods = defaultdict(set)
    for k in cand_freq:
        methods[k].add("cvalue")
    for k in caption_terms:
        methods[k].add("caption")
    for k in definition_terms:
        methods[k].add("definition")
    for k in ginza_counter:
        methods[k].add("ginza_ner")
    for k, f in no_counter.items():
        if f >= 2:
            methods[k].add("no_pattern")

    # --- 頻度（語境界一致の出現回数）と出現条数 ---
    def count_term(term):
        per_art = Counter()
        pat = re.compile(re.escape(term))
        for text, starts, ends, art in segments:
            for m in pat.finditer(text):
                if m.start() in starts and m.end() in ends:
                    per_art[art] += 1
        return sum(per_art.values()), len(per_art)

    bpmw, bdiff = load_bccwj()
    rows = []
    for term, ms in methods.items():
        freq, ac = count_term(term)
        u = cand_units.get(term)
        n_units = len(u) if u else len(noun_sequences(merge_dai_numeral(tokens_c(tok, term)))[0]) \
            if noun_sequences(merge_dai_numeral(tokens_c(tok, term))) else 0
        p, d = lookup_bccwj(tok, term, bpmw, bdiff) if n_units == 1 else (None, None)
        rows.append({
            "term": term,
            "frequency": freq,
            "article_count": ac,
            "methods": sorted(ms),
            "n_units": n_units,
            "independent_count": indep_counter.get(term, 0),
            "cvalue": round(cvalue[term], 3) if term in cvalue else None,
            "bccwj_pmw": p,
            "bccwj_difficulty": d,
            "minpo_pmw": round(freq / total_suw * 1e6, 3),
            "ginza_labels": sorted(ginza_labels.get(term, [])),
            "ginza_count": ginza_counter.get(term, 0),
            "no_count": no_counter.get(term, 0),
            "definition_in": sorted(definition_terms.get(term, [])),
            "caption_count": len(caption_terms.get(term, [])),
        })

    select_terms(rows)

    df = pd.DataFrame(rows).sort_values(["is_selected", "frequency"], ascending=[False, False])
    for col in ("methods", "ginza_labels", "definition_in"):
        df[col] = df[col].apply(lambda v: "|".join(v))
    df.to_csv(os.path.join(OUT, "candidates_all.csv"), index=False, encoding="utf-8-sig")
    df[df.is_selected].to_csv(os.path.join(OUT, "selected_terms.csv"), index=False, encoding="utf-8-sig")
    for m in METHODS:
        df[df["methods"].str.contains(m)].to_csv(os.path.join(OUT, f"method_{m}.csv"), index=False, encoding="utf-8-sig")

    stats = {
        "articles": len(arts),
        "total_suw": total_suw,
        "candidates": len(df),
        "selected": int(df.is_selected.sum()),
        "by_method_candidates": {m: int(df["methods"].str.contains(m).sum()) for m in METHODS},
        "by_method_selected": {m: int(df[df.is_selected]["methods"].str.contains(m).sum()) for m in METHODS},
        "exclude_reasons": df[~df.is_selected]["exclude_reason"].value_counts().to_dict(),
        "params": {"CVALUE_MIN": CVALUE_MIN, "SPEC_STRONG": SPEC_STRONG, "SPEC_WITH_CAPTION": SPEC_WITH_CAPTION},
    }
    json.dump(stats, open(os.path.join(OUT, "extract_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


# ---------------- 採否ルール ----------------
METHODS = ("definition", "caption", "cvalue", "ginza_ner", "no_pattern")
CVALUE_MIN = 3.0         # 複合名詞の C-value 下限
SPEC_STRONG = 30.0       # BCCWJ難易度2の単一語：特化度（民法pmw / BCCWJ pmw）がこれ以上なら採用
SPEC_WITH_CAPTION = 10.0 # 同：条見出しにも現れる語はこの値以上で採用


def select_terms(rows):
    for r in rows:
        t, ms = r["term"], set(r["methods"])
        r["is_selected"], r["exclude_reason"], r["specificity"] = False, None, None
        pmw = r["bccwj_pmw"] or 0.0
        spec = (r["minpo_pmw"] / pmw) if pmw else None
        r["specificity"] = round(spec, 2) if spec is not None else None

        noise = is_noise_term(t)
        if noise:
            r["exclude_reason"] = noise
        elif r["frequency"] == 0:
            r["exclude_reason"] = "本文・見出しに語として出現しない"
        elif "definition" in ms:
            r["is_selected"] = True
        elif ms <= {"ginza_ner"}:
            r["exclude_reason"] = "GiNZAのみ（他方式で未検出）"
        elif ms <= {"no_pattern", "ginza_ner"}:
            r["exclude_reason"] = "名詞＋の＋名詞（句との区別不可・要人手確認）"
        elif r["independent_count"] == 0:
            r["exclude_reason"] = "複合語の断片（単独の名詞連続として出現なし）"
        elif r["n_units"] >= 2:
            cv = r["cvalue"] or 0.0
            if cv >= CVALUE_MIN or "caption" in ms or (t.endswith("法") and not t.endswith("方法")):  # 「…法」は法令名として採用
                r["is_selected"] = True
            else:
                r["exclude_reason"] = f"複合名詞だがC-value<{CVALUE_MIN:g}かつ見出しなし"
        else:
            d = r["bccwj_difficulty"]
            if d == 1:
                r["exclude_reason"] = "一般語（BCCWJ難易度1）"
            elif d == 2:
                if spec >= SPEC_STRONG or ("caption" in ms and spec >= SPEC_WITH_CAPTION):
                    r["is_selected"] = True
                else:
                    r["exclude_reason"] = "一般語（BCCWJ難易度2・特化度不足）"
            elif r["frequency"] >= 2 or "caption" in ms:
                r["is_selected"] = True
            elif d is None or d >= 4:
                r["is_selected"] = True   # 出現1回でも一般コーパスで稀な語は採用
            else:
                r["exclude_reason"] = "単一語・出現1回・一般コーパスで稀でない"


if __name__ == "__main__":
    main()
