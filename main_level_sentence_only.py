# sentence_only_level.py
# 文章難易度（sentence_difficulty）だけで理解度（低/中/高）を出す最小実験版

from embedding_utils import PlamoEmbedder
from specialized_utils import vec_literal  # DB検索のvectorリテラル化で使用
import psycopg2
from dotenv import load_dotenv

load_dotenv()

PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"


def estimate_sentence_difficulty(text: str, embedder: PlamoEmbedder, top_k: int = 5) -> float:
    """
    sentence_difficulty テーブルから、入力文に近い文（top_k件）の difficulty 平均を返す。
    """
    vec = embedder.encode(text)

    conn = psycopg2.connect(PGVECTOR_CONNECTION_STRING)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT difficulty FROM sentence_difficulty
        WHERE vector IS NOT NULL
        ORDER BY vector <-> %s::vector
        LIMIT %s;
        """,
        (vec_literal(vec), top_k),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return 0.0

    return sum(r[0] for r in rows) / len(rows)


def classify_comprehension_sentence_only(score: float) -> str:
    """
    文章難易度スコア(1〜3想定)のみで理解度を決定。
    main_level_2.py のプロンプト条件（<=1.8 低, >=2.3 高）を踏襲。
    """
    if score <= 1.8:
        return "低"
    if score >= 2.3:
        return "高"
    return "中"


def main():
    embedder = PlamoEmbedder()
    print("文章難易度のみで理解度分類（qで終了）")

    while True:
        text = input("ユーザー > ").strip()
        if text.lower() == "q":
            break
        if not text:
            print("⚠️ 空入力です。")
            continue

        score = estimate_sentence_difficulty(text, embedder, top_k=5)
        level = classify_comprehension_sentence_only(score)

        print(f"文難易度スコア: {score:.2f}")
        print(f"理解度: {level}\n")


if __name__ == "__main__":
    main()
