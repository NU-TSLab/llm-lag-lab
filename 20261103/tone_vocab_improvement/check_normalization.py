# ▶️ check_normalization.py（2026-11-03）
# - 文体の書き換えで内容（名詞）が変わっていないかを確認する
# - 出力：evidence/normalization_check.csv

import csv
import json

import spacy

from lib import WD, CACHE, load_cases, load_reference_sentences
from sentence_difficulty_v2 import NORMALIZE_RULES, NORMALIZE_SYSTEM

nlp = spacy.load("ja_ginza")
IGNORE = {"何", "なに", "なん", "こと", "の", "よう", "どれ", "それ", "これ"}


def nouns(text):
    return {t.lemma_ for t in nlp(text) if t.pos_ in {"NOUN", "PROPN"} and t.lemma_ not in IGNORE}


def main():
    cache = json.loads((CACHE / "normalize.json").read_text("utf-8"))
    key = lambda t: NORMALIZE_SYSTEM + "\n<<>>\n" + NORMALIZE_RULES + t
    items = [("入力", f"{c['no']}{c['tone']}", c["text"]) for c in load_cases()]
    items += [("参照文", f"id{r['id']}(難易度{r['difficulty']})", r["text"]) for r in load_reference_sentences()]

    rows, changed = [], 0
    for kind, ident, text in items:
        out = cache.get(key(text))
        if out is None:
            continue
        out = out.strip().splitlines()[0].strip().strip("「」\"")
        a, b = nouns(text), nouns(out)
        lost, added = sorted(a - b), sorted(b - a)
        if lost or added:
            changed += 1
        rows.append([kind, ident, text, out, "/".join(lost), "/".join(added)])

    with open(WD / "evidence" / "normalization_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["種別", "ID", "元の文", "書き換え後", "消えた名詞", "増えた名詞"])
        w.writerows(rows)
    print(f"{len(rows)}文中 名詞が変化した文: {changed}")


if __name__ == "__main__":
    main()
