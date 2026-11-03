# ▶️ collect_evidence.py（2026-11-03）
# - 報告の根拠となるDBの統計を読み取り専用で集める
# - 出力：evidence/db_evidence.json, evidence/general_lookup_repeats.csv, evidence/reference_tone_counts.csv

import csv
import json
import re
from collections import Counter

from lib import WD, connect_ro, load_reference_sentences

EV = WD / "evidence"


def tone_of(t):
    t = t.strip()
    if re.search(r"(ください|下さい)[。？?]?$", t):
        return "依頼"
    if re.search(r"(です|ます|でした|ました)か[？?]?$|ですか|ますか", t):
        return "丁寧"
    if re.search(r"(は|とは|か)[？?]?$", t):
        return "体言止め"
    return "くだけた"


def main():
    conn = connect_ro()
    cur = conn.cursor()
    ev = {}

    cur.execute("SELECT count(*) FROM technical_terms")
    total = cur.fetchone()[0]
    cur.execute("SELECT count(*) FROM technical_terms WHERE term ~ '[[:space:]]'")
    broken = cur.fetchone()[0]
    ev["technical_terms_総数"] = total
    ev["technical_terms_空白改行を含む語"] = broken
    ev["technical_terms_空白改行を含む割合"] = round(broken / total, 4)

    cur.execute("SELECT freq_level, count(*), min(frequency), max(frequency) FROM technical_terms GROUP BY 1 ORDER BY 1")
    ev["freq_levelと出現回数"] = [
        {"freq_level": l, "語数": n, "出現回数_最小": a, "出現回数_最大": b} for l, n, a, b in cur.fetchall()
    ]

    words = ["予測", "変化", "画像", "照度", "早着", "線形性", "鉄道", "機械", "精度", "課題", "特徴抽出"]
    cur.execute("SELECT term, frequency, freq_level FROM technical_terms WHERE term = ANY(%s) ORDER BY freq_level, term", (words,))
    ev["語ごとのfreq_level"] = [{"語": t, "出現回数": f, "freq_level": l} for t, f, l in cur.fetchall()]

    cur.execute(
        "SELECT lemma, string_agg(DISTINCT source || ':' || difficulty, ',') FROM vocab_difficulty "
        "WHERE lemma = ANY(%s) GROUP BY lemma", (["列車", "予測", "精度", "変化", "電車", "画像"],))
    ev["一般語辞書の重複値"] = dict(cur.fetchall())
    cur.execute("SHOW synchronize_seqscans")
    ev["synchronize_seqscans"] = cur.fetchone()[0]
    cur.execute("SELECT pg_size_pretty(pg_total_relation_size('vocab_difficulty')), count(*) FROM vocab_difficulty")
    ev["vocab_difficultyのサイズと行数"] = list(cur.fetchone())

    # 既存の一般語判定（ORDER BY なしの LIMIT 1）を10回実行
    lemmas = ["列車", "予測", "精度", "変化"]
    with open(EV / "general_lookup_repeats.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["回"] + lemmas)
        for i in range(10):
            vals = []
            for l in lemmas:
                cur.execute("SELECT source, difficulty FROM vocab_difficulty WHERE lemma = %s LIMIT 1", (l,))
                s, d = cur.fetchone()
                vals.append(f"{s}:{d}({'一般語' if d <= 2 else '一般語でない'})")
            w.writerow([i + 1] + vals)
    conn.close()

    refs = load_reference_sentences()
    cnt = Counter((r["difficulty"], tone_of(r["text"])) for r in refs)
    with open(EV / "reference_tone_counts.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["文末の形", "難易度1", "難易度2", "難易度3"])
        for t in ["依頼", "丁寧", "体言止め", "くだけた"]:
            w.writerow([t] + [cnt[(d, t)] for d in (1, 2, 3)])

    (EV / "db_evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(ev, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
