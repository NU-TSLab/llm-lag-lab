# 03_build_db.py
# work/chunks/*.jsonl（02_clean_chunk.py の出力）を埋め込み、新しい PostgreSQL（pgvector）DB に保存する。
#   DB 名      : traffic_test_db（--db で変更可）。接続先のサーバー・ユーザーは LLM_Main/.env の PGVECTOR_CONNECTION_STRING
#   テーブル   : ragdb と同じ構成（metadata / documents）。Test_system の model_server の search_similar・neighbor_chunks がそのまま使える
#                metadata(id, title, author, affiliation, publication_date, pdf_name UNIQUE)
#                documents(id, content, embedding vector(2048), metadata_id)   … 論文ごとに本文の順で id を振る
#   埋め込み   : LLM_Main/embedding_utils.py の PlamoEmbedder（pfnet/plamo-embedding-1b, encode_document）… ragdb と同じ
# 既存の DB（ragdb など）には触れない。同じ名前の DB がすでにあるときは止まる（作り直すときは --recreate）。
# 実行: nice -n 10 ../rakuten-env/bin/python scripts/03_build_db.py [--recreate] [--threads 8]   （traffic_test で）
import argparse
import csv
import json
import pathlib
import sys
import time

import psycopg2
from psycopg2 import sql

ROOT = pathlib.Path(__file__).resolve().parent.parent
LLM_MAIN = ROOT.parent
sys.path.insert(0, str(LLM_MAIN))
sys.path.insert(0, str(ROOT / "scripts"))
from dotenv import dotenv_values  # noqa: E402
from docs_config import DOCS  # noqa: E402

PROTECTED = {"ragdb", "rag_db", "ragdb_hier", "plamo_db", "postgres", "template0", "template1"}

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE metadata (
    id SERIAL PRIMARY KEY,
    title TEXT,
    author TEXT,
    affiliation TEXT,
    publication_date TEXT,
    pdf_name TEXT,
    CONSTRAINT unique_pdf_name UNIQUE (pdf_name)
);
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding vector(2048),
    metadata_id INTEGER
);
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="traffic_test_db")
    ap.add_argument("--recreate", action="store_true", help="同じ名前の DB を消して作り直す")
    ap.add_argument("--threads", type=int, default=8, help="埋め込みに使う CPU スレッド数（実験中のサーバーへの影響を抑える）")
    args = ap.parse_args()
    if args.db.lower() in PROTECTED or args.db.lower().startswith(("ragdb", "perovskite")):
        raise SystemExit(f"{args.db} は既存の DB 名なので使えない")

    conn_str = dotenv_values(LLM_MAIN / ".env")["PGVECTOR_CONNECTION_STRING"]
    base = conn_str.rsplit("/", 1)[0]

    # 1) DB を作る
    admin = psycopg2.connect(f"{base}/postgres")
    admin.autocommit = True
    cur = admin.cursor()
    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (args.db,))
    if cur.fetchone():
        if not args.recreate:
            raise SystemExit(f"DB {args.db} はすでにある。作り直すときは --recreate")
        cur.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(args.db)))
        print(f"DB {args.db} を削除した")
    cur.execute(sql.SQL("CREATE DATABASE {} ENCODING 'UTF8' TEMPLATE template0 LC_COLLATE 'ja_JP.UTF-8' LC_CTYPE 'ja_JP.UTF-8'")
                .format(sql.Identifier(args.db)))
    # ragdb と同じく ts-lab ユーザーにも接続を許可
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'ts-lab'")
    if cur.fetchone():
        cur.execute(sql.SQL('GRANT CONNECT ON DATABASE {} TO "ts-lab"').format(sql.Identifier(args.db)))
    cur.close()
    admin.close()
    print(f"DB {args.db} を作成した")

    conn = psycopg2.connect(f"{base}/{args.db}")
    cur = conn.cursor()
    cur.execute(SCHEMA)
    conn.commit()

    # 2) 埋め込みモデル
    import torch
    torch.set_num_threads(args.threads)
    from embedding_utils import PlamoEmbedder  # LLM_Main/embedding_utils.py（import のみ）
    t0 = time.time()
    embedder = PlamoEmbedder()
    print(f"埋め込みモデルを読み込んだ（{time.time() - t0:.1f} 秒）")

    # 3) 論文ごとに metadata → documents（本文の順）
    export_rows = []
    n_total = 0
    for cfg in DOCS:
        stem = pathlib.Path(cfg["pdf_name"]).stem
        chunks = [json.loads(l) for l in open(ROOT / "work" / "chunks" / f"{stem}.jsonl", encoding="utf-8")]
        cur.execute("""INSERT INTO metadata (title, author, affiliation, publication_date, pdf_name)
                       VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                    (cfg["title"], cfg["author"], cfg["affiliation"], cfg["publication_date"], cfg["pdf_name"]))
        mid = cur.fetchone()[0]
        t1 = time.time()
        for c in chunks:
            vec = embedder.encode(c["content"])
            assert len(vec) == 2048, len(vec)
            cur.execute("INSERT INTO documents (content, embedding, metadata_id) VALUES (%s, %s::vector, %s) RETURNING id",
                        (c["content"], str(vec), mid))
            did = cur.fetchone()[0]
            export_rows.append([did, mid, cfg["pdf_name"], c["chunk_index"], c["heading"], len(c["content"]), c["content"]])
        conn.commit()
        n_total += len(chunks)
        print(f"{cfg['pdf_name']:24s} metadata_id={mid:2d} chunks={len(chunks):4d} ({time.time() - t1:.0f} 秒)")

    cur.close()
    conn.close()

    out = ROOT / "work" / f"{args.db}_documents.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "metadata_id", "pdf_name", "chunk_index", "heading", "chars", "content"])
        w.writerows(export_rows)
    print(f"完了: 論文 {len(DOCS)} 本・チャンク {n_total} 件。一覧を {out} に書き出した")


if __name__ == "__main__":
    main()
