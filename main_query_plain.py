# main_query_baseline.py
# - 理解度推定機能を削除した対照実験用実行ファイル

from embedding_utils import PlamoEmbedder
from db_utils import search_similar, get_metadata_by_id, get_chunks_by_metadata_id
from gpt_state_generator import GPTStateLLM
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
import os
from response_generator import GPTResponder
import psycopg2
import re

PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"
SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3
STATE_LOG_DIR = "./ldst_logs"
os.makedirs(STATE_LOG_DIR, exist_ok=True)

def main():
    embedder = PlamoEmbedder()
    responder = GPTResponder(model_name="gpt-4")
    llm = GPTStateLLM(model_name="gpt-4", max_tokens=256)
    state_tracker = LDSTStateTracker(llm)
    prompter = Prompter("ldst_custom")

    print("質問を入力してください（q で終了）")
    while True:
        query = input("ユーザー > ")
        if query.strip().lower() == "q":
            break
        if not query.strip():
            print("⚠️ 入力が空です。もう一度入力してください。")
            continue
        if query.strip().lower() == "reset":
            state_tracker.clear()
            print("対話履歴をリセットしました。\n")
            continue

        # LDSTによる対話状態推定
        state_prompt = state_tracker.get_prompt(query)
        state_prompt_formatted = prompter.generate_prompt(
            instruction="以下の対話履歴と現在の発話から、ユーザーの目的を自然言語で簡潔に要約してください。",
            input=state_prompt
        )
        state_summary = llm.generate_state(state_prompt_formatted)
        print(f"LDST状態予測:\n{state_summary}")

        # 曖昧な質問の明確化
        clarified_query_prompt = (
            f"直前までの対話内容:\n{state_summary}\n\n"
            f"現在のユーザーの質問:\n「{query}」\n\n"
            "この質問が曖昧な場合、内容が明確になるように具体的に書き換えてください。\n"
            "明確な質問を1文だけ出力してください。"
        )
        clarified_query = llm.generate_state(clarified_query_prompt).strip()
        if not clarified_query:
            clarified_query = query
            print("⚠️ 明確化に失敗 → 元の質問を使用します。")
        print(f"明確化された検索クエリ: {clarified_query}")

        # ベクトル検索
        query_embedding = embedder.encode(clarified_query)
        results = search_similar(query_embedding)
        results = [(c, s, m) for c, s, m in results if s >= SIMILARITY_THRESHOLD][:MAX_RESULTS]

        if results:
            print("✅ 閾値通過チャンク:")
            for i, (content, score, _) in enumerate(results, start=1):
                print(f"{i}. {content[:100]}...（類似度: {score:.2f}）\n")

            metadata = results[0][2]
            meta_info = "\n".join([f"{k}: {v}" for k, v in metadata.items()])
            print("メタデータ:")
            for k, v in metadata.items():
                print(f"  {k}: {v}")

            top_chunks = [content for content, _, _ in results]
            related_chunks = []
            used_metadata_ids = set()
            for _, _, metadata in results:
                meta_id = metadata["metadata_id"]
                if meta_id not in used_metadata_ids:
                    all_chunks = get_chunks_by_metadata_id(meta_id)
                    other_chunks = [c for c in all_chunks if c not in top_chunks]
                    related_chunks.extend(other_chunks)
                    used_metadata_ids.add(meta_id)
            context_chunks = top_chunks + related_chunks[:5]

            context = "\n".join(context_chunks)
            context += f"\n\n【ユーザー状態】\n{state_summary}"

            response = responder.generate(context, clarified_query, meta_info)

        else:
            print("❌ 関連情報が見つかりませんでした。")
            context = f"【ユーザー状態】\n{state_summary}"
            response = responder.generate(context, query)

        state_tracker.add_turn(query, response)
        print(f"アシスタント > {response}\n")

if __name__ == "__main__":
    main()
