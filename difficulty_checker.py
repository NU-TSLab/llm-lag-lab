import csv
import os
import re
from functools import lru_cache


DICTIONARY_PATH = os.getenv("DIFFICULTY_DICTIONARY_PATH", "custom_dictionary.csv")


@lru_cache(maxsize=1)
def _load_dictionary():
    entries = {}
    if not os.path.exists(DICTIONARY_PATH):
        return entries

    with open(DICTIONARY_PATH, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = (row.get("表層形") or "").strip()
            score = row.get("難易度スコア")
            if not word or score is None:
                continue
            try:
                entries[word] = float(score)
            except ValueError:
                continue

    return entries


def _tokenize(text):
    try:
        import MeCab

        tagger = MeCab.Tagger()
        node = tagger.parseToNode(text)
        tokens = []
        while node:
            if node.surface:
                tokens.append(node.surface)
            node = node.next
        return tokens
    except Exception:
        return [
            token
            for token in re.split(r"[、。・,.\s/()［］\[\]{}<>「」『』【】…!:;?]+", text)
            if token
        ]


def estimate_difficulty_verbose(text):
    dictionary = _load_dictionary()
    tokens = _tokenize(text)
    scores = []

    for token in tokens:
        if token in dictionary:
            scores.append(dictionary[token])
            continue

        matched = [
            score
            for word, score in dictionary.items()
            if len(word) >= 2 and word in token
        ]
        if matched:
            scores.append(max(matched))

    if not scores:
        return 2.0

    return round(sum(scores) / len(scores), 2)
