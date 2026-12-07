# 04_check_search.py
# 作った DB で検索の確認をする。Test_system/model_server.py の search_similar と同じ SQL（コサイン類似度の降順）で、
# 言い方の違う質問（初学者らしい言い方・専門用語を使った言い方）ごとに上位のチャンクを表示し、work/search_check.md に書き出す。
# 実行: nice -n 10 ../rakuten-env/bin/python scripts/04_check_search.py [質問 ...]   （traffic_test で）
import argparse
import pathlib
import sys

import psycopg2

ROOT = pathlib.Path(__file__).resolve().parent.parent
LLM_MAIN = ROOT.parent
sys.path.insert(0, str(LLM_MAIN))
from dotenv import dotenv_values  # noqa: E402

DEFAULT_QUERIES = [
    "信号が一回りする時間って何？",
    "サイクル長はどうやって決めるのですか",
    "スプリットとは何ですか",
    "隣の信号と青になるタイミングをずらすのはなぜ？",
    "同時式オフセットと交互式オフセットの違い",
    "飽和交通流率とは何ですか",
    "需要率とは",
    "右折する車が対向車の切れ目を見て曲がるときの判断",
    "臨界ギャップと追従ギャップ",
    "右折レーンから車があふれるのを防ぐには",
    "サイクル長を短くすると何がよくなるの",
    "雪の日は交差点を通れる車の数が減るの？",
    "強化学習で信号を制御すると何が問題になる",
    "プローブ情報を使った信号制御",
    "遅れ時間とは何ですか",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="*")
    ap.add_argument("--db", default="traffic_test_db")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()
    queries = args.queries or DEFAULT_QUERIES

    import torch
    torch.set_num_threads(8)
    from embedding_utils import PlamoEmbedder
    embedder = PlamoEmbedder()

    base = dotenv_values(LLM_MAIN / ".env")["PGVECTOR_CONNECTION_STRING"].rsplit("/", 1)[0]
    conn = psycopg2.connect(f"{base}/{args.db}")
    cur = conn.cursor()
    lines = [f"# 検索の確認（{args.db}、上位 {args.top} 件、コサイン類似度）", ""]
    for q in queries:
        vec = str(list(embedder.encode(q)))
        cur.execute("""
            SELECT d.id, 1 - (d.embedding <=> %s::vector) AS sim, m.pdf_name, d.content
            FROM documents d LEFT JOIN metadata m ON d.metadata_id = m.id
            ORDER BY d.embedding <=> %s::vector LIMIT %s""", (vec, vec, args.top))
        lines += [f"## {q}", ""]
        print(f"\n### {q}")
        for did, sim, pdf, content in cur.fetchall():
            head = content.replace("\n", " ")[:110]
            print(f"  {sim:.3f}  #{did:<4d} {pdf:22s} {head}")
            lines.append(f"- {sim:.3f} #{did} {pdf} — {head}")
        lines.append("")
    cur.close()
    conn.close()
    (ROOT / "work" / "search_check.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
