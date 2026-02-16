import pandas as pd
import psycopg2
import os

# 接続情報（環境変数 or 直書き可）
PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"

# CSVファイルのパス
CEJC_PATH = "CEJC_____________.csv"
BCCWJ_PATH = "BCCWJ_______________.csv"
CSJ_PATH = "CSJ_____________.csv"

# 共通の読み込み関数（Shift-JIS or UTF-8 with BOM 両対応）
def load_csv(path: str, source_name: str):
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        with open(path, "r", encoding="shift_jis", errors="replace") as f:
            df = pd.read_csv(f)
    df = df[["lemma", "difficulty"]].copy()
    df["source"] = source_name
    return df


# 全辞書を読み込み統合
cejc = load_csv(CEJC_PATH, "CEJC")
bccwj = load_csv(BCCWJ_PATH, "BCCWJ")
csj = load_csv(CSJ_PATH, "CSJ")
merged = pd.concat([cejc, bccwj, csj], ignore_index=True)

# DBに接続してINSERT
def insert_into_db(df):
    conn = psycopg2.connect(PGVECTOR_CONNECTION_STRING)
    cur = conn.cursor()

    for _, row in df.iterrows():
        cur.execute("""
            INSERT INTO vocab_difficulty (lemma, source, difficulty)
            VALUES (%s, %s, %s)
        """, (row["lemma"], row["source"], row["difficulty"]))

    conn.commit()
    cur.close()
    conn.close()
    print(f"{len(df)} 件の語彙をDBに登録しました。")

if __name__ == "__main__":
    insert_into_db(merged)
