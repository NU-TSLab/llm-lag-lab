from embedding_utils import PlamoEmbedder
from db_utils import search_similar, get_metadata_by_id, get_chunks_by_metadata_id
from response_generator import GPTResponder

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3

style_instructions = {
    "低": "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で話してください。丁寧で親しみやすい口調で、会話のようにゆっくり説明してください。例えやたとえ話を使って、自然な会話になるように意識してください。",
    "中": "専門用語を使う際は必ず軽い説明を加えたうえで、簡潔にわかりやすさを重視した説明を行ってください。論文の内容よりわかりやすく、難易度高と応答に違いが出るようにしてください",
    "高": "専門家を想定。論文の記述をもとに、専門的かつ論理的な表現で詳細に解説する。"
}

def generate_test_responses(user_input):
    embedder = PlamoEmbedder()
    responder = GPTResponder(model_name="gpt-4")

    query_embedding = embedder.encode(user_input)
    results = search_similar(query_embedding)
    results = [(c, s, m) for c, s, m in results if s >= SIMILARITY_THRESHOLD][:MAX_RESULTS]

    if not results:
        print("❌ 関連情報が見つかりませんでした。")
        return

    # メタ情報抽出（1件目から取得）
    metadata = results[0][2]
    meta_info = "\n".join([f"{k}: {v}" for k, v in metadata.items()])

    # 同じmetadata_idの補足チャンクを取得
    meta_id = metadata["metadata_id"]
    all_chunks = get_chunks_by_metadata_id(meta_id)
    top_chunks = [c for c, _, _ in results]
    supplement_chunks = [c for c in all_chunks if c not in top_chunks]
    context_chunks = top_chunks + supplement_chunks[:5]
    context = "\n".join(context_chunks)

    for level in ["低", "中", "高"]:
        print(f"\n====== 理解度: {level} の応答 ======\n")
        prompt_context = context + f"\n\n【応答スタイル指示】\n{style_instructions[level]}"
        response = responder.generate(prompt_context, user_input, meta_info)
        print(response)
        print("\n===============================\n")

if __name__ == "__main__":
    print("▶質問を入力してください（終了するには q を入力）")
    while True:
        query = input("ユーザー > ")
        if query.strip().lower() == "q":
            print("終了します。")
            break
        if not query.strip():
            print("空の入力です。もう一度入力してください。")
            continue
        generate_test_responses(query)
