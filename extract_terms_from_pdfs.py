
#
# 指定フォルダ内のPDFを、
#  1. PDF→テキスト抽出(pdfplumber)
#  2. クリーニング（NFKC＋改行処理＋最小限ノイズ除去）
#  3. NER（specialized_utilsと同じspaCy+ja_ginzaロジック）
#  4. specialized_utilsと同じ重複統合ロジックで用語整理
#  5. _normalize_term と同じ形で正規化したTerm単位で頻度集計
#  6. Term,Frequency のCSV出力

import os
import re
import csv
import unicodedata
from collections import Counter

import pdfplumber


# ============================================================
# ▼▼▼ ここから specialized_utils.py から持ってきた部分 ▼▼▼
#   （DB関連・難易度関連だけ削除して、NER＋重複処理はそのまま）
# ============================================================

DEBUG = os.getenv("SPECIALIZED_DEBUG", "0") == "1"

def _dprint(msg: str):
    if DEBUG:
        print(f"[SPECIALIZED] {msg}")


def extract_named_entities(text: str):
    """
    specialized_utils.py と同じ NER ロジック（spaCy + ja_ginza）:contentReference[oaicite:1]{index=1}
      - doc.ents を全部使う
      - それでも空なら 名詞句 / 名詞トークン fallback
      - dedupe_specialized_terms で重複統合
    """
    try:
        import spacy
        try:
            nlp = spacy.load("ja_ginza")
        except Exception:
            return simple_np_candidates(text)

        doc = nlp(text)

        # ラベル制限撤廃：全部取る
        ents = [ent.text for ent in doc.ents]

        # もしそれでも空なら名詞句・名詞fallback :contentReference[oaicite:2]{index=2}
        if not ents:
            noun_chunks = [ch.text for ch in getattr(doc, "noun_chunks", [])]
            noun_tokens = [
                t.text for t in doc
                if t.pos_ in {"NOUN", "PROPN"}
                and len(t.text) >= 2
                and not t.text.isdigit()
            ]
            ents = noun_chunks + noun_tokens

        ents = [e.strip() for e in ents if e.strip()]
        _dprint(f"NER terms(before dedupe)={ents}")

        # 重複・表記ゆれを統合（長い語優先）:contentReference[oaicite:3]{index=3}
        ents = dedupe_specialized_terms(ents)

        # 上限件数（必要なら）：ここでは20件に制限
        ents = ents[:20]

        _dprint(f"NER terms(after  dedupe)={ents}")
        return ents

    except Exception as e:
        cands = simple_np_candidates(text)
        _dprint(f"NER失敗({e.__class__.__name__}): fallback(before dedupe) -> {cands}")

        cands = dedupe_specialized_terms(cands)

        _dprint(f"fallback(after  dedupe) -> {cands}")
        return cands


def simple_np_candidates(text: str):
    tokens = re.split(r"[、。・,.\s/()［］\[\]{}<>「」『』【】…!:;?]+", text)
    cands = [t for t in tokens if len(t) >= 2 and not re.fullmatch(r"\d+", t)]
    stop = {"これ", "それ", "あれ", "こと", "もの", "ため", "ところ"}
    return [t for t in cands if t not in stop]


# ===== 重複除去系ユーティリティ（specialized_utilsと同じ） =====:contentReference[oaicite:4]{index=4}
from difflib import SequenceMatcher

def _normalize_term_internal(t: str) -> str:
    """
    specialized_utils._normalize_term と同じ処理
    （名称だけ被らないように internal にしておく）
    """
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"^[\s\d①-⑳一二三四五六七八九十〇]+[.)．、）]?\s*", "", t)
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"[^0-9A-Za-zぁ-んァ-ン一-龥ー・]", "", t)
    return t

def _ngrams_bi(s: str, n: int = 2):
    return {s[i:i+n] for i in range(len(s)-n+1)} if len(s) >= n else {s}

def _near_duplicate(a: str, b: str, thr_sim: float = 0.95, thr_jacc: float = 0.9) -> bool:
    if SequenceMatcher(None, a, b).ratio() >= thr_sim:
        return True
    na, nb = _ngrams_bi(a), _ngrams_bi(b)
    jacc = len(na & nb) / max(1, len(na | nb))
    return jacc >= thr_jacc

def dedupe_specialized_terms(terms: list[str],
                             sim_threshold: float = 0.95,
                             jacc_threshold: float = 0.9) -> list[str]:
    """
    specialized_utils.dedupe_specialized_terms と同じ挙動。:contentReference[oaicite:5]{index=5}
      - 正規化して完全重複を除外
      - 最長語優先（包含された短語を除外）
      - ほぼ同じ語を統合
    """
    if not terms:
        return []

    normalized = [(_normalize_term_internal(t), t) for t in terms if len(t.strip()) >= 2]
    normalized = [(n, o) for n, o in normalized if n]
    seen = {}
    for n, o in normalized:
        if n not in seen:
            seen[n] = o

    sorted_terms = sorted(seen.items(), key=lambda x: len(x[0]), reverse=True)
    kept = []

    for n, o in sorted_terms:
        drop = False
        for kn, _ in kept:
            if n in kn or _near_duplicate(n, kn, sim_threshold, jacc_threshold):
                drop = True
                break
        if not drop:
            kept.append((n, o))

    order = {t: i for i, t in enumerate(terms)}
    kept_sorted = sorted([o for _, o in kept], key=lambda x: order.get(x, 1e9))
    return kept_sorted


# ============================================================
# ▲▲▲ ここまで specialized_utils 由来 ▲▲▲
# ============================================================


# ------------------------------------------------------------
# PDF → テキスト
# ------------------------------------------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    """PDFファイルからページごとにテキストを抜き出して連結する。"""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return "\n".join(pages)


# ------------------------------------------------------------
# PDF向けの軽いクリーニング
# （NFKC＋改行/スペース正規化。語形は _normalize_term_internal に任せる）
# ------------------------------------------------------------
def clean_pdf_text(raw_text: str) -> str:
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 単語途中のハイフン改行をくっつける
    text = re.sub(r"-\s*\n\s*", "-", text)

    # 普通の改行はスペースに（空行は段落として維持したいなら調整可）
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # PDFにありがちなノイズ記号だけ少し削る
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"[■◆●▶▲◆◇★☆※]", " ", text)

    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


# ------------------------------------------------------------
# Term 正規化（辞書キー用）— specialized_utils の _normalize_term ベース
# ------------------------------------------------------------
def normalize_term_for_dict(term: str) -> str:
    """
    専門用語辞書で使うキー用の正規化。
    形態を specialized_utils._normalize_term と合わせるため、内部関数をそのまま利用。
    """
    return _normalize_term_internal(term)


# ------------------------------------------------------------
# メイン処理：フォルダ内PDF → Term,Frequency CSV
# ------------------------------------------------------------
def build_terms_from_pdfs(input_dir: str, output_csv: str) -> None:
    counter = Counter()

    for fname in os.listdir(input_dir):
        if not fname.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(input_dir, fname)
        print(f"処理中: {pdf_path}")

        raw_text = extract_text_from_pdf(pdf_path)
        cleaned_text = clean_pdf_text(raw_text)

        # NER（specialized_utilsと同じ挙動）
        terms = extract_named_entities(cleaned_text)

        for term in terms:
            norm = normalize_term_for_dict(term)
            if not norm:
                continue
            if len(norm) < 2:
                continue
            counter[norm] += 1

    print(f"抽出された語彙種類数: {len(counter)}")

    # Term,Frequency でCSV出力
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Term", "Frequency"])
        for term, freq in counter.most_common():
            writer.writerow([term, freq])

    print(f"出力完了: {output_csv}")


if __name__ == "__main__":
    # ★ ここだけ相手が自分の環境に合わせて変えればOK
    INPUT_DIR = "./pdf_input"              # PDFを入れてもらうフォルダ
    OUTPUT_CSV = "ner_frequency_new.csv"   # 出力CSV名

    os.makedirs(INPUT_DIR, exist_ok=True)
    build_terms_from_pdfs(INPUT_DIR, OUTPUT_CSV)
