# 07_verify.py
# 作業結果の検証。
#   1) 既存DBの全テーブル行数が作業前スナップショットと一致するか
#   2) minpo_db の件数・埋め込み付与状況・専門語彙の段階別件数
#   3) RAG 検索の動作確認（質問文を encode_query で埋め込み、pgvector のコサイン距離で上位3件）

import csv
import json
import os
import subprocess
import sys

import psycopg2
import torch
from transformers import AutoModel, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIFY = os.path.join(BASE_DIR, "data", "verify")
TARGET = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/minpo_db"
MODEL = "pfnet/plamo-embedding-1b"

QUERIES = [
    "代理人が権限の範囲外の行為をした場合でも、本人が責任を負うのはどんなときか",
    "未成年者が親の同意なしにした契約は取り消せるか",
    "時効の利益を受けるにはどうすればよいか",
    "配偶者が亡くなった後も自宅に住み続ける権利",
    "根抵当権の極度額とは何か",
]


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return {(r["database"], r["schema"], r["table"]): int(r["row_count"]) for r in csv.DictReader(f)}


def vec_literal(v):
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def main():
    out = {}
    # 1) 既存DBの比較
    after_path = os.path.join(VERIFY, "existing_dbs_after.csv")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "00_snapshot_existing_dbs.py"), after_path], check=True)
    before = read_csv(os.path.join(VERIFY, "existing_dbs_before.csv"))
    after = read_csv(after_path)
    diffs = [{"table": ".".join(k), "before": before.get(k), "after": after.get(k)}
             for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)]
    out["existing_db_tables_compared"] = len(before)
    out["existing_db_differences"] = diffs

    # 2) minpo_db の状態
    conn = psycopg2.connect(TARGET)
    conn.set_session(readonly=True)
    cur = conn.cursor()
    q = {
        "law_articles": "SELECT count(*) FROM law_articles",
        "law_articles_active": "SELECT count(*) FROM law_articles WHERE NOT is_deleted",
        "law_chunks": "SELECT count(*) FROM law_chunks",
        "law_chunks_with_embedding": "SELECT count(*) FROM law_chunks WHERE embedding IS NOT NULL",
        "term_frequency": "SELECT count(*) FROM term_frequency",
        "term_frequency_selected": "SELECT count(*) FROM term_frequency WHERE is_selected",
        "specialized_vocab": "SELECT count(*) FROM specialized_vocab",
        "specialized_vocab_with_embedding": "SELECT count(*) FROM specialized_vocab WHERE embedding IS NOT NULL",
    }
    for k, sql in q.items():
        cur.execute(sql)
        out[k] = cur.fetchone()[0]
    cur.execute("SELECT freq_level, count(*), min(frequency), max(frequency) FROM specialized_vocab GROUP BY 1 ORDER BY 1")
    out["vocab_levels"] = [{"level": l, "count": c, "freq_min": a, "freq_max": b} for l, c, a, b in cur.fetchall()]
    cur.execute("SELECT freq_level, array_agg(term ORDER BY frequency DESC) FROM specialized_vocab GROUP BY 1 ORDER BY 1")
    out["vocab_level_examples"] = {l: terms[:15] for l, terms in cur.fetchall()}

    # 3) RAG 検索の動作確認
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).eval()
    torch.set_num_threads(16)
    results = []
    for query in QUERIES:
        with torch.no_grad():
            v = model.encode_query(query, tok).squeeze().tolist()
        cur.execute("""
            SELECT article_title, caption, 1 - (embedding <=> %s::vector) AS sim, left(content, 80)
            FROM law_chunks ORDER BY embedding <=> %s::vector LIMIT 3;
        """, (vec_literal(v), vec_literal(v)))
        results.append({"query": query, "top3": [
            {"article": a, "caption": c, "similarity": round(float(s), 4), "head": h} for a, c, s, h in cur.fetchall()]})
    out["rag_search_samples"] = results
    conn.close()

    with open(os.path.join(VERIFY, "verify_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
