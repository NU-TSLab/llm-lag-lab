#テーブルの難易度列を、頻度が入力されると自動で計算して入れるようにしていて、そのうえでこれを実行すると、CSVファイル（単語と頻度のみ）を読み込むと難易度列とベクトル列を作ってくれる
import os
import csv
import psycopg
from embedding_utils import PlamoEmbedder  # あなたの既存のクラスを使う

PG_DSN = os.environ.get(
    "PGVECTOR_CONNECTION_STRING",
    "postgresql://postgres:uytrewq@localhost:5432/ragdb"
)

CSV_PATH = "/home/ts-lab/LLM/LLM_Main/ner_frequency_cleaned_metyakirei.csv"

def vec_literal(v):
    # pgvector 形式 "[0.123, 0.456, ...]" に変換
    return "[" + ", ".join(f"{x:.7f}" for x in v) + "]"

UPSERT_SQL = """
INSERT INTO public.technical_terms (term, frequency, embedding)
VALUES (%s, %s, %s)
ON CONFLICT ((LOWER(term))) DO UPDATE
SET frequency = EXCLUDED.frequency,
    embedding = EXCLUDED.embedding,
    updated_at = NOW();
"""

def main():
    embedder = PlamoEmbedder()

    with psycopg.connect(PG_DSN) as con, con.cursor() as cur, open(CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        total = len(rows)
        print("rows in CSV:", total)

        batch_size = 16
        offset = 0
        while offset < total:
            batch = rows[offset: offset + batch_size]
            terms = [r["Term"] for r in batch]
            freqs = [int(r["Frequency"]) for r in batch]

            # 埋め込み生成
            vecs = [embedder.encode(t) for t in terms]

            params = [(t, f, vec_literal(v)) for t, f, v in zip(terms, freqs, vecs)]
            cur.executemany(UPSERT_SQL, params)
            con.commit()

            offset += len(batch)
            print(f"upserted: {offset}/{total}")

    print("Done.")

if __name__ == "__main__":
    main()
