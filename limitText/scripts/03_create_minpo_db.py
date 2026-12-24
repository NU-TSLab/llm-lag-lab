# 03_create_minpo_db.py
# 新規データベース minpo_db を作成し、テーブルを定義する。
#   - 既存DB（ragdb 等）には一切接続・変更しない（作成コマンドは管理DB postgres 経由で発行）。
#   - minpo_db が既に存在する場合は何もせず終了する（上書き防止）。
#   - vector 拡張は minpo_db の中だけで有効化する。

import psycopg2

ADMIN = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/postgres"
TARGET = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/minpo_db"
DB_NAME = "minpo_db"

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;

-- 取得元・処理条件などの来歴情報
CREATE TABLE meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);

-- 条文テーブル（民法・本則、1行1条。削除条も記録のため保持）
CREATE TABLE law_articles (
    id                serial PRIMARY KEY,
    law_id            text NOT NULL,
    law_name          text NOT NULL,
    article_order     integer NOT NULL,
    article_num       text NOT NULL,          -- e-Gov の Num 属性（例: 398_2）
    article_title     text NOT NULL,          -- 例: 第三百九十八条の二
    caption           text,                   -- 条見出し（XML上の記載どおり）
    caption_effective text,                   -- 見出しが省略された条は直前の見出しを補完
    part              text,
    chapter           text,
    section           text,
    subsection        text,
    division          text,
    is_deleted        boolean NOT NULL,
    text              text NOT NULL,
    UNIQUE (law_id, article_num)
);

-- RAG用チャンク（原則1条1チャンク、長い条は項単位で分割）
CREATE TABLE law_chunks (
    id             serial PRIMARY KEY,
    article_id     integer NOT NULL REFERENCES law_articles(id),
    law_name       text NOT NULL,
    article_num    text NOT NULL,
    article_title  text NOT NULL,
    caption        text,
    paragraph_from integer NOT NULL,
    paragraph_to   integer NOT NULL,
    chunk_index    integer NOT NULL,
    chunk_count    integer NOT NULL,
    content        text NOT NULL,
    embedding      vector(2048),
    created_at     timestamptz NOT NULL DEFAULT now()
);

-- 用語頻度テーブル（全抽出候補。採否と理由も保持）
CREATE TABLE term_frequency (
    id              serial PRIMARY KEY,
    term            text NOT NULL UNIQUE,
    frequency       integer NOT NULL,         -- 本文中の出現回数（最長一致・重複なし）
    article_count   integer NOT NULL,         -- 出現した条の数
    methods         text[] NOT NULL,          -- 抽出方式（definition / caption / cvalue / ginza_ner / no_pattern）
    n_units         integer,                  -- 構成単位数（Sudachi Cモード）
    cvalue          real,
    bccwj_pmw       real,                     -- 一般コーパス（BCCWJ）での100万語あたり頻度
    minpo_pmw       real,                     -- 民法本則での100万語あたり頻度
    ginza_labels    text[],
    is_selected     boolean NOT NULL,         -- 専門語彙として採用したか
    exclude_reason  text
);

-- 専門語彙DB（採用語のみ。頻出度で3段階）
CREATE TABLE specialized_vocab (
    id               serial PRIMARY KEY,
    term             text NOT NULL,
    frequency        integer NOT NULL,
    article_count    integer NOT NULL,
    freq_level       smallint NOT NULL CHECK (freq_level IN (1, 2, 3)),        -- 1=高頻度 2=中頻度 3=低頻度（GMM境界）
    freq_level_fixed smallint NOT NULL CHECK (freq_level_fixed IN (1, 2, 3)),  -- 参考: 既存方式（>=10:1, >=3:2, 他:3）
    methods          text[] NOT NULL,
    embedding        vector(2048),
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX uq_specialized_vocab_term ON specialized_vocab (term);
CREATE INDEX ix_law_chunks_article ON law_chunks (article_num);
"""


def main():
    admin = psycopg2.connect(ADMIN)
    admin.autocommit = True
    cur = admin.cursor()
    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (DB_NAME,))
    if cur.fetchone():
        print(f"{DB_NAME} は既に存在するため、何もせず終了します。")
        admin.close()
        return
    cur.execute(f"CREATE DATABASE {DB_NAME} ENCODING 'UTF8' TEMPLATE template0;")
    admin.close()
    print(f"データベース {DB_NAME} を作成しました。")

    conn = psycopg2.connect(TARGET)
    with conn, conn.cursor() as c:
        c.execute(DDL)
    conn.close()
    print("テーブルを作成しました: meta, law_articles, law_chunks, term_frequency, specialized_vocab")


if __name__ == "__main__":
    main()
