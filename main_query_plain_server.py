from flask import Flask, request, jsonify
from embedding_utils import PlamoEmbedder
from db_utils import search_similar, get_chunks_by_metadata_id
from gpt_state_generator import GPTStateLLM
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
from response_generator import GPTResponder
import re

app = Flask(__name__)

# 初期化
embedder = PlamoEmbedder()
responder = GPTResponder(model_name="gpt-4")
llm = GPTStateLLM(model_name="gpt-4", max_tokens=256)
state_tracker = LDSTStateTracker(llm)
prompter = Prompter("ldst_custom")

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3

@app.route("/query_baseline", methods=["POST"])
def query_baseline():
    data = request.json
    if not isinstance(data, dict):
        return jsonify({"error": "リクエスト形式が不正です"}), 400

    history = data.get("history", [])
    if not isinstance(history, list) or not history:
        return jsonify({"error": "履歴が存在しません"}), 400

    # 最後の user 発話を取得
    user_input = ""
    for turn in reversed(history):
        if turn.get("role") == "user":
            user_input = turn.get("content", "").strip()
            break

    if not user_input:
        return jsonify({"error": "ユーザーの発話が見つかりません"}), 400

    # 状態要約（簡易）
    formatted_history = ""
    for turn in history[-10:]:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if role == "user":
            formatted_history += f"ユーザー: {content}\n"
        elif role == "assistant":
            formatted_history += f"アシスタント: {content}\n"

    prompt = prompter.generate_prompt(
        instruction="以下の対話履歴と現在の発話から、ユーザーの目的を自然言語で簡潔に要約してください。",
        input=formatted_history + f"\nユーザー: {user_input}"
    )
    state_summary = llm.generate_state(prompt)

    # 曖昧な質問の明確化
    clarified_prompt = (
        f"直前までの対話内容:\n{state_summary}\n\n"
        f"現在のユーザーの質問:\n「{user_input}」\n\n"
        "この質問が曖昧な場合、内容が明確になるように具体的に書き換えてください。\n"
        "明確な質問を1文だけ出力してください。"
    )
    clarified_query = llm.generate_state(clarified_prompt).strip()
    if not clarified_query:
        clarified_query = user_input

    # 検索
    query_embedding = embedder.encode(clarified_query)
    results = search_similar(query_embedding)
    results = [(c, s, m) for c, s, m in results if s >= SIMILARITY_THRESHOLD][:MAX_RESULTS]

    if results:
        top_chunks = [c for c, _, _ in results]
        meta_id = results[0][2]["metadata_id"]
        related_chunks = [c for c in get_chunks_by_metadata_id(meta_id) if c not in top_chunks]
        context_chunks = top_chunks + related_chunks[:5]
        context = "\n".join(context_chunks)
        context += f"\n\n【ユーザー状態】\n{state_summary}"
        meta_info = "\n".join([f"{k}: {v}" for k, v in results[0][2].items()])
        response = responder.generate(context, clarified_query, meta_info)
    else:
        context = f"【ユーザー状態】\n{state_summary}"
        response = responder.generate(context, clarified_query)

    return jsonify({
        "clarified_query": clarified_query,
        "state_summary": state_summary,
        "response": response
    })

if __name__ == "__main__":
    print("Baselineサーバ起動中（ポート: 3200）")
    app.run(host="0.0.0.0", port=3200)
