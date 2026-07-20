#!/usr/bin/env python3
"""Extract corpus-specific Japanese and English technical-term candidates."""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import spacy
from spacy.lang.en.stop_words import STOP_WORDS as EN_STOP_WORDS


ROOT = Path(__file__).resolve().parents[1]
STOP = {
    "研究", "結果", "方法", "目的", "考察", "図", "表", "今回", "本研究", "著者",
    "study", "result", "results", "method", "methods", "figure", "table", "author",
    "こと", "もの", "ため", "これ", "それ", "which", "fig", "et", "cell", "cells",
    "太陽", "電池", "効率", "開発", "日本", "結晶", "特性", "必要", "国内", "応用", "本稿", "我々", "筆者ら", "カイト", "イト", "電 池", "われわれ", "同時",
    "study", "paper", "energy", "device", "material", "layer", "performance",
    "introduction", "conclusion", "conclusions", "reference", "references",
}


def normalize(term: str) -> str:
    term = unicodedata.normalize("NFKC", term)
    term = re.sub(r"\s+", " ", term).strip(" .,:;()[]{}\"'“”‘’")
    term = re.sub(r"^(?:the|a|an)\s+", "", term, flags=re.I)
    term = re.sub(r"(?<=[A-Za-z])\s+(?=\d)|(?<=\d)\s+(?=[A-Za-z])", "", term)
    term = re.sub(r"^\d+(?:\.\d+)*\s*", "", term)
    return term


def valid(term: str) -> bool:
    if not 2 <= len(term) <= 100:
        return False
    if term.casefold() in STOP or term.casefold() in EN_STOP_WORDS:
        return False
    if re.fullmatch(r"[A-Za-z]+", term) and term != term.upper() and term.casefold() not in {"perovskite", "stability", "degradation", "encapsulation", "photovoltaic", "hysteresis", "passivation"}:
        return False
    if re.fullmatch(r"[\d\W_]+", term):
        return False
    if term.count(" ") > 7:
        return False
    if re.search(r"journal|society|communications|symposium|conference|\bMater\b|\bEnviron\b|\bAppl\b|講演|シンポジウム|予稿集|教授|著者|論文|第 ?[0-9]+ ?回|%", term, re.I):
        return False
    if re.search(r"https?://|@|copyright|et al\.?$", term, re.I):
        return False
    return True


def terms_from_doc(doc, language: str) -> list[str]:
    candidates: list[str] = []
    candidates.extend(ent.text for ent in doc.ents)
    try:
        candidates.extend(chunk.text for chunk in doc.noun_chunks if len(chunk) <= 6)
    except Exception:
        pass
    candidates.extend(
        token.lemma_ or token.text for token in doc
        if token.pos_ in {"PROPN"} and len(token.text) >= 2
    )
    normalized = []
    seen = set()
    for item in candidates:
        term = normalize(item)
        key = term.casefold()
        if valid(term) and key not in seen:
            seen.add(key)
            normalized.append(term)
    return normalized


def extract(scope: str) -> None:
    base = ROOT / "work" / scope
    chunks = [json.loads(line) for line in (base / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks = [chunk for chunk in chunks if not chunk.get("is_reference")]
    ja_nlp = spacy.load("ja_ginza", disable=["textcat"])
    en_nlp = spacy.load("en_core_web_sm", disable=["textcat"])
    ja_nlp.max_length = 2_000_000
    en_nlp.max_length = 2_000_000
    counter: Counter[str] = Counter()
    display: dict[str, str] = {}
    language_by_term: dict[str, str] = {}
    per_pdf: dict[str, Counter[str]] = {}

    for language, nlp in (("ja", ja_nlp), ("en", en_nlp)):
        selected = [chunk for chunk in chunks if (chunk["language"] == "en") == (language == "en")]
        texts = (chunk["content"] for chunk in selected)
        for chunk, doc in zip(selected, nlp.pipe(texts, batch_size=16)):
            for term in terms_from_doc(doc, language):
                key = term.casefold()
                per_pdf.setdefault(chunk["pdf_name"], Counter())[key] += 1
                display.setdefault(key, term)
                language_by_term.setdefault(key, language)

    # Keep at most 20 representative terms per PDF, matching the existing policy.
    # Frequency is document frequency rather than raw token count.
    for pdf_counter in per_pdf.values():
        for key, _occurrences in pdf_counter.most_common(20):
            counter[key] += 1

    rows = []
    for key, frequency in counter.most_common():
        freq_level = 1 if frequency >= 3 else 2 if frequency == 2 else 3
        rows.append({
            "term": display[key],
            "frequency": frequency,
            "freq_level": freq_level,
            "language": language_by_term[key],
        })
    output = base / "technical_terms_candidates.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["term", "frequency", "freq_level", "language"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"scope": scope, "terms": len(rows)}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["all", "ja"], required=True)
    args = parser.parse_args()
    extract(args.scope)


if __name__ == "__main__":
    main()
