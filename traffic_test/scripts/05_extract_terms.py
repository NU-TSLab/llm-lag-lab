# 05_extract_terms.py
# 理解度推定用の専門用語辞書を、PDF/ の論文 10 本から作る。
#   1. 本文：02_clean_chunk.py で整形した work/clean/<名前>.md（PDF から取り出し、目次・参考文献・表の中の文字などを除いたもの）
#   2. 語の候補
#      (a) 固有表現抽出：GiNZA（spaCy の ja_ginza）の doc.ents。数・日時・人名・地名などのラベルは除く
#      (b) 複合名詞：UniDic（fugashi + unidic-lite）で連続する名詞のまとまり（最長のまとまり）と、その中の名詞 1 語ずつ
#          （GiNZA の固有表現抽出だけでは「需要率」「系統制御」「飽和交通流率」などが取れないため足す）
#      候補は UniDic で切り直し、名詞（名詞・接頭辞・名詞的な接尾辞）だけでできた語に限る（理解度推定の語の切り出し方と合わせる）
#   3. 語彙難易度：語彙難易度辞書（BCCWJ の語彙表、難易度 1〜5。ragdb の vocab_difficulty の BCCWJ と同じもの）で語そのものを引く
#      - 辞書で難易度 3 以上の語 → 専門語彙として入れる
#      - 辞書で難易度 1〜2 の語 → 入れない
#      - 辞書にない語（主に複合語）→ 3 以上とみなして入れる（2026-12-07 の指示。--missing で変えられる。下の MISSING_RULES）
#   4. 出力：work/terms/traffic_terms_all.csv（候補すべてと判定理由）、traffic_technical_terms.json / .csv（採用した語）
#      --embed で、採用した語の PLaMo 埋め込み traffic_technical_terms_emb.npy も作る（行の順は .json と同じ）
# 実行: nice -n 10 ../rakuten-env/bin/python scripts/05_extract_terms.py [--missing compound_max] [--min-freq 2] [--embed]   （traffic_test で）
import sys

sys.dont_write_bytecode = True  # ほかのフォルダ（difficulty_v2/pylib）に .pyc を作らない

import argparse
import collections as C
import csv
import io
import json
import pathlib
import re
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
LLM_MAIN = ROOT.parent
sys.path.append(str(LLM_MAIN / "Test_system" / "difficulty_v2" / "pylib"))  # fugashi・unidic-lite（読むだけ）
import unidic_lite  # noqa: E402
from fugashi import Tagger  # noqa: E402

BCCWJ_CSV = LLM_MAIN / "BCCWJ_______________.csv"  # 語彙難易度辞書（BCCWJ）。読むだけ
OUT = ROOT / "work" / "terms"
TAGGER = Tagger(f'-d "{unidic_lite.DICDIR}"')

# 固有表現のうち、専門用語にならないラベル（数・日時・量・人・場所・組織・順番など）
NER_DROP = {
    "Age", "Calorie", "Countx_Other", "Date", "Day_Of_Week", "Era", "Frequency", "ID_Number", "Intensity",
    "Latitude_Longtitude", "Measurement_Other", "Money", "Multiplication", "N_Animal", "N_Country", "N_Event",
    "N_Facility", "N_Flora", "N_Location_Other", "N_Natural_Object_Other", "N_Organization", "N_Person", "N_Product",
    "Numex_Other", "Ordinal_Number", "Percent", "Period_Day", "Period_Month", "Period_Time", "Period_Week",
    "Period_Year", "Periodx_Other", "Phone_Number", "Physical_Extent", "Point", "Rank", "School_Age", "Space",
    "Speed", "Temperature", "Time", "Time_Top_Other", "Timex_Other", "Volume", "Weight", "Postal_Address", "URL",
    "Email", "Person", "City", "Country", "Province", "County", "GPE_Other", "Domestic_Region", "Company",
    "Company_Group", "School", "Research_Institute", "Public_Institution", "Government", "Organization_Other",
    "Political_Organization_Other", "Political_Party", "International_Organization", "Nature_Color", "Book",
    "Magazine", "Newspaper", "Conference", "Academic",
}

STOP = {"Figure", "Fig", "Table", "Tab", "et", "al"}  # 図表の題・引用の英単語

MISSING_RULES = {
    # 辞書にない語（主に複合語。BCCWJ の語彙表は短い単位の語なので「交通容量」「交差点」などはない）の扱い
    "compound_max": "構成する語のうち最も難しい語の難易度を使う（例：飽和交通流率 → 飽和 3）",
    "hard": "辞書にない語はすべて難しい語（3 以上）とみなす",
    "drop": "辞書にない語は入れない（辞書で 3 以上とされた語だけ）",
}


def norm(s):
    return unicodedata.normalize("NFKC", s).strip()


def load_bccwj():
    """lemma → (pmw, 難易度)。同じ lemma が品詞違いで複数あるときは pmw の大きい方（よく使われる方）"""
    d = {}
    for r in csv.DictReader(io.open(BCCWJ_CSV, encoding="cp932", errors="replace")):
        p, k = float(r["pmw"]), r["lemma"]
        if k not in d or p > d[k][0]:
            d[k] = (p, int(r["difficulty"]))
    return d


def is_noun_part(t):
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
    return bool(re.fullmatch(r"[A-Za-z]+", t.surface))


def is_person_or_place(t):
    return t.feature.pos2 == "固有名詞" and t.feature.pos3 in ("人名", "地名")


def content_tokens(toks):
    """難易度を見る語（接頭辞・接尾辞・記号を除く）"""
    return [t for t in toks if t.feature.pos1 in ("名詞", "形状詞") or re.fullmatch(r"[A-Za-z]+", t.surface)]


def ok_term(s):
    if len(s) < 2 or len(s) > 20:
        return False
    if re.search(r"[0-9\s]", s):
        return False
    if re.fullmatch(r"[ぁ-んー・]+", s):
        return False
    if re.fullmatch(r"[A-Za-z]{1,2}", s):  # 記号の 1〜2 文字（a・Φ など）
        return False
    if re.search(r"[^A-Za-zぁ-んァ-ヶー・一-龥々]", s):
        return False
    if s in STOP:
        return False
    return True


def noun_spans(text):
    """連続する名詞のまとまり。Test_system/estimation_v2.py の _noun_spans と同じく、名詞の前の形状詞・漢字だけの副詞も入れる
    （有効青時間・最適サイクル長）"""
    toks = list(TAGGER(text))
    spans, cur = [], []
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        ok = is_noun_part(t) and not is_person_or_place(t)
        if not ok and nxt is not None and is_noun_part(nxt) and (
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


def trim_to_nouns(s):
    """固有表現を UniDic で切り直し、名詞のまとまりが一つだけのときにそれを使う（前後の助詞などは落とす。途中で切れる語は使わない）"""
    spans = noun_spans(s)
    return "".join(t.surface for t in spans[0]) if len(spans) == 1 else None


def text_lines(md):
    for line in md.splitlines():
        line = re.sub(r"^#+\s*", "", line).strip()
        line = line.strip("［］")
        if line:
            yield norm(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--missing", choices=list(MISSING_RULES), default="hard")  # 2026-12-07 の指示：辞書にない語は 3 以上扱い
    ap.add_argument("--min-freq", type=int, default=2, help="論文全体でこの回数以上出た語だけ")
    ap.add_argument("--embed", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    import spacy
    nlp = spacy.load("ja_ginza")

    files = sorted(p for p in (ROOT / "work" / "clean").glob("*.md") if not p.name.endswith(".auto.md"))
    freq, pdfs, src, labels = C.Counter(), C.defaultdict(set), C.defaultdict(set), C.defaultdict(C.Counter)
    for p in files:
        lines = list(text_lines(p.read_text(encoding="utf-8")))
        # (a) 固有表現抽出（GiNZA）
        for doc in nlp.pipe(lines, batch_size=64):
            for e in doc.ents:
                if e.label_ in NER_DROP:
                    continue
                s = trim_to_nouns(norm(e.text))
                if s and ok_term(s):
                    freq[s] += 1
                    pdfs[s].add(p.stem)
                    src[s].add("固有表現")
                    labels[s][e.label_] += 1
        # (b) 複合名詞（UniDic）
        for line in lines:
            for sp in noun_spans(line):
                whole = "".join(t.surface for t in sp)
                items = {whole} | {t.surface for t in sp if t.feature.pos1 == "名詞" or re.fullmatch(r"[A-Za-z]+", t.surface)}
                for s in items:
                    s = norm(s)
                    if ok_term(s):
                        freq[s] += 1
                        pdfs[s].add(p.stem)
                        src[s].add("複合名詞" if s == norm(whole) else "名詞")
        print(f"{p.name:24s} 候補 {len(freq)}", flush=True)

    bccwj = load_bccwj()
    rows = []
    for s, n in freq.items():
        toks = list(TAGGER(s))
        single = len(toks) == 1
        hit = bccwj.get(s) or (bccwj.get(toks[0].feature.lemma) if single and toks[0].feature.lemma else None)
        parts = [(t.surface, bccwj.get(t.surface) or bccwj.get(t.feature.lemma or "")) for t in content_tokens(toks)]
        parts_txt = " ".join(f"{a}:{b[1] if b else 'なし'}" for a, b in parts)
        if hit:
            diff, how = hit[1], "辞書"
        elif args.missing == "hard":
            diff, how = None, "辞書になし→難しい語とみなす"
        elif args.missing == "compound_max" and len(toks) > 1:
            ds = [b[1] if b else 5 for _, b in parts]  # 構成語が辞書にもないときは最も難しい 5
            diff, how = (max(ds) if ds else None), "辞書になし→構成語の最大"
        elif args.missing == "compound_max":
            diff, how = 5, "辞書になし（1 語）→ 5"
        else:
            diff, how = None, "辞書になし"
        adopt = n >= args.min_freq and ((diff is not None and diff >= 3) or how == "辞書になし→難しい語とみなす")
        reason = ("出現回数が少ない" if n < args.min_freq else
                  "採用" if adopt else "辞書になし" if diff is None else f"難易度 {diff}（3 未満）")
        rows.append({
            "term": s, "vocab_difficulty": diff, "difficulty_source": how, "adopted": adopt, "reason": reason,
            "freq": n, "n_pdfs": len(pdfs[s]), "pdfs": " ".join(sorted(pdfs[s])), "source": "・".join(sorted(src[s])),
            "ner_labels": " ".join(k for k, _ in labels[s].most_common(3)), "bccwj_pmw": hit[0] if hit else None,
            "parts": parts_txt,
        })
    rows.sort(key=lambda r: (not r["adopted"], -r["freq"]))
    fields = list(rows[0].keys())
    with open(OUT / "traffic_terms_all.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # 理解度推定（estimation_v2）が読む形：level は 0〜3。語彙難易度 3 → 1、4 → 2、5（と辞書になし）→ 3
    adopted = []
    for r in rows:
        if not r["adopted"]:
            continue
        d = r["vocab_difficulty"]
        level = {3: 1, 4: 2, 5: 3}.get(d, 3)
        adopted.append({"term": r["term"], "level": level, "vocab_difficulty": d, "level_source": r["difficulty_source"],
                        "freq": r["freq"], "n_pdfs": r["n_pdfs"], "source": r["source"], "parts": r["parts"]})
    adopted.sort(key=lambda r: (-r["level"], -r["freq"]))
    json.dump(adopted, open(OUT / "traffic_technical_terms.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    with open(OUT / "traffic_technical_terms.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(adopted[0].keys()))
        w.writeheader()
        w.writerows(adopted)
    print(f"候補 {len(rows)} 語 → 採用 {len(adopted)} 語（--missing {args.missing}, --min-freq {args.min_freq}）",
          dict(sorted(C.Counter(r["level"] for r in adopted).items())))

    if args.embed:
        import numpy as np
        import torch
        torch.set_num_threads(8)
        sys.path.insert(0, str(LLM_MAIN))
        from embedding_utils import PlamoEmbedder
        e = PlamoEmbedder()
        E = np.array([e.encode(r["term"]) for r in adopted], dtype=np.float32)
        np.save(OUT / "traffic_technical_terms_emb.npy", E)
        print("埋め込み", E.shape)


if __name__ == "__main__":
    main()
