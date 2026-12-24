# 04_ingest_articles.py
# 条文（articles.jsonl）とRAG用チャンク（chunks.jsonl）を minpo_db に格納し、
# チャンクに PLaMo 埋め込み（2048次元）を付与する。
# 埋め込み方式は既存 embedding_utils.PlamoEmbedder.encode と同一（encode_document）。
# 既存モジュールを import すると既存フォルダに .pyc が生成され得るため、同等処理をここに複製している。

import json
import os
import time

import psycopg2
import torch
from transformers import AutoModel, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE_DIR, "data", "processed")
RAW = os.path.join(BASE_DIR, "data", "raw")
TARGET = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/minpo_db"
MODEL = "pfnet/plamo-embedding-1b"
LAW_ID = "129AC0000000089"


class PlamoEmbedder:
    def __init__(self, device="cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).to(device)
        self.model.eval()

    def encode(self, text):
        with torch.no_grad():
            return self.model.encode_document(text, self.tokenizer).squeeze().to("cpu").tolist()


def vec_literal(v):
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def main():
    articles = [json.loads(l) for l in open(os.path.join(PROC, "articles.jsonl"), encoding="utf-8")]
    chunks = [json.loads(l) for l in open(os.path.join(PROC, "chunks.jsonl"), encoding="utf-8")]
    meta = json.load(open(os.path.join(RAW, "fetch_meta.json"), encoding="utf-8"))

    conn = psycopg2.connect(TARGET)
    cur = conn.cursor()
    cur.execute("SELECT count(*) FROM law_articles;")
    if cur.fetchone()[0] > 0:
        print("law_articles に既にデータがあるため、条文の再登録はスキップします。")
    else:
        id_map = {}
        for a in articles:
            cur.execute("""
                INSERT INTO law_articles (law_id, law_name, article_order, article_num, article_title,
                    caption, caption_effective, part, chapter, section, subsection, division, is_deleted, text)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id;
            """, (LAW_ID, "民法", a["order"], a["article_num"], a["article_title"], a["caption"],
                  a["caption_effective"], a["part"], a["chapter"], a["section"], a["subsection"],
                  a["division"], a["is_deleted"], a["text"]))
            id_map[a["article_num"]] = cur.fetchone()[0]
        for c in chunks:
            cur.execute("""
                INSERT INTO law_chunks (article_id, law_name, article_num, article_title, caption,
                    paragraph_from, paragraph_to, chunk_index, chunk_count, content)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s);
            """, (id_map[c["article_num"]], "民法", c["article_num"], c["article_title"], c["caption"],
                  c["paragraph_from"], c["paragraph_to"], c["chunk_index"], c["chunk_count"], c["content"]))
        for k, v in [("law_id", LAW_ID), ("law_name", "民法"), ("scope", "本則のみ（附則除外）"),
                     ("source", meta["source"]), ("source_url", meta["url"]),
                     ("fetched_at", meta["fetched_at"]), ("embedding_model", MODEL + " (encode_document)")]:
            cur.execute("INSERT INTO meta (key, value) VALUES (%s,%s) ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value;", (k, v))
        conn.commit()
        print(f"条文 {len(articles)} 件・チャンク {len(chunks)} 件を登録しました。")

    # --- 埋め込み付与（未付与のものだけ。中断しても再開可能） ---
    cur.execute("SELECT id, content FROM law_chunks WHERE embedding IS NULL ORDER BY id;")
    rows = cur.fetchall()
    if not rows:
        print("全チャンクに埋め込み済みです。")
        return
    torch.set_num_threads(16)  # 同一マシン上の他プロセス（本番アプリ等）に余裕を残す
    emb = PlamoEmbedder()
    t0 = time.time()
    for i, (cid, content) in enumerate(rows, start=1):
        cur.execute("UPDATE law_chunks SET embedding = %s::vector WHERE id = %s;", (vec_literal(emb.encode(content)), cid))
        if i % 50 == 0 or i == len(rows):
            conn.commit()
            print(f"埋め込み {i}/{len(rows)}（経過 {time.time() - t0:.0f} 秒）", flush=True)
    conn.close()


if __name__ == "__main__":
    main()
