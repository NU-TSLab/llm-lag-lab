"""Aggregate Whisper timestamp units into Japanese morphological words."""

from __future__ import annotations

import re
from functools import lru_cache


def _normalize(text: str) -> str:
    return re.sub(r"[^0-9A-Za-zぁ-んァ-ン一-龥ー]", "", text).lower()


@lru_cache(maxsize=1)
def _get_nlp():
    import spacy

    return spacy.load("ja_ginza", disable=["ner", "parser"])


def aggregate_japanese_words(text: str, units: list[dict]) -> list[dict]:
    """Use GiNZA boundaries and interpolate unit times to character spans."""
    nlp = _get_nlp()
    characters: list[dict] = []
    for unit in units:
        normalized = _normalize(unit.get("word", ""))
        if not normalized:
            continue
        start, end = float(unit["start"]), float(unit["end"])
        duration = max(0.0, end - start)
        for index, character in enumerate(normalized):
            characters.append({
                "character": character,
                "start": start + duration * index / len(normalized),
                "end": start + duration * (index + 1) / len(normalized),
                "probability": float(unit.get("probability", 0.0)),
            })

    stream = "".join(item["character"] for item in characters)
    cursor, results = 0, []
    for token in nlp(text):
        normalized = _normalize(token.text)
        if not normalized:
            continue
        position = stream.find(normalized, cursor)
        if position < 0:
            continue
        span = characters[position:position + len(normalized)]
        results.append({
            "word": token.text,
            "lemma": token.lemma_,
            "pos": token.pos_,
            "start": round(span[0]["start"], 3),
            "end": round(span[-1]["end"], 3),
            "probability": round(sum(item["probability"] for item in span) / len(span), 6),
        })
        cursor = position + len(normalized)
    return results
