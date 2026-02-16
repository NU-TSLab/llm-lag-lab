from flask import Flask, request, jsonify
from embedding_utils import PlamoEmbedder
from db_utils import search_similar, get_metadata_by_id
from gpt_state_generator import GPTStateLLM
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
from response_generator import GPTResponder
import os


app = Flask(__name__)
embedder = PlamoEmbedder()
responder = GPTResponder(model_name="gpt-4")
llm = GPTStateLLM(model_name="gpt-4", max_tokens=256)
state_tracker = LDSTStateTracker(llm)
prompter = Prompter("ldst_custom")
SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3

@app.route("/query", methods=["POST"])
def query():
    data = request.json
    user_input = data.get("input", "").strip()
    print("受信発話:", user_input)


    if not user_input:
        return jsonify({"error": "入力が空です"}), 400

    if user_input.lower() == "reset":
        state_tracker.clear()
        return jsonify({"message": "状態リセット済み"}), 200

    # LDST
    state_prompt = state_tracker.get_prompt(user_input)
    formatted_prompt = prompter.generate_prompt(
        instruction="以下の対話履歴と現在の発話から、ユーザーの目的、関心、理解度などを自然言語で簡潔に要約してください。",
        input=state_prompt
    )
    state_summary = llm.generate_state(formatted_prompt)
    print("現在の履歴:")
    for i, turn in enumerate(state_tracker.dialogue_history):
        print(f" {i+1}. ユーザー: {turn['user']}")
        print(f"    アシスタント: {turn['assistant']}")

    print("LDST状態予測:\n", state_summary)

    # ベクトル検索
    embedding = embedder.encode(user_input)
    results = search_similar(embedding)
    results = [(c, s, m) for c, s, m in results if s >= SIMILARITY_THRESHOLD][:MAX_RESULTS]

    if results:
        context = "\n".join([c for c, _, _ in results])
        metadata = results[0][2]
        meta_info = "\n".join([f"{k}: {v}" for k, v in metadata.items()])
    else:
        context = ""
        meta_info = ""

    context += f"\n\n【ユーザー状態】\n{state_summary}"
    state_tracker.add_turn(user_input, None)  # 仮にoutput未定でも履歴に追加
    output = responder.generate(context, user_input, meta_info)
    state_tracker.update_last_output(output)  # 応答も保存したい場合は必要

    return jsonify({
        "input": user_input,
        "output": output,
        "state": state_summary
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3100)
