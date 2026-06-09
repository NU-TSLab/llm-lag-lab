from flask import Flask, request, jsonify
from embedding_utils import PlamoEmbedder
from db_utils import search_similar, get_metadata_by_pdf_name
from gpt_state_generator_oss import GPTStateLLM
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
from response_generator_oss import GPTResponder
from difficulty_checker import estimate_difficulty_verbose
from similarity_utils import cosine_similarity
import os
import re
import psycopg2

app = Flask(__name__)

# 初期化
embedder = PlamoEmbedder()
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "gpt-oss:20b")
responder = GPTResponder(model_name=LLM_MODEL)
llm = GPTStateLLM(model_name=LLM_MODEL, max_tokens=256)
state_tracker = LDSTStateTracker(llm)
prompter = Prompter("ldst_custom")

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3
PGVECTOR_CONNECTION_STRING = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb"

def estimate_sentence_difficulty(text: str, embedder, top_k: int = 5) -> float:
    vec = embedder.encode(text)
    conn = psycopg2.connect(PGVECTOR_CONNECTION_STRING)
    cur = conn.cursor()
    cur.execute("""
        SELECT difficulty FROM sentence_difficulty
        WHERE vector IS NOT NULL
        ORDER BY vector <-> %s::vector
        LIMIT %s;
    """, (vec, top_k))
    results = cur.fetchall()
    cur.close()
    conn.close()
    if not results:
        return 0.0
    return sum([row[0] for row in results]) / len(results)

@app.route("/query", methods=["POST"])
def query():
    data = request.json
    if not isinstance(data, dict):
        return jsonify({"error": "リクエスト形式が不正です（dict expected）"}), 400

    history = data.get("history", [])
    if not isinstance(history, list) or not history:
        return jsonify({"error": "履歴が存在しません"}), 400

    # 最後の user 発話を input として取得
    user_input = ""
    for turn in reversed(history):
        if turn.get("role") == "user":
            user_input = turn.get("content", "").strip()
            break

    if not user_input:
        return jsonify({"error": "ユーザーの発話が見つかりません"}), 400

    # LDST用：履歴をテキスト整形（最新順に10件程度で良い）
    formatted_history = ""
    for turn in history[-10:]:
        role = turn.get("role", "")
        content = turn.get("content", "")
        if role == "user":
            formatted_history += f"ユーザー: {content}\n"
        elif role == "assistant":
            formatted_history += f"アシスタント: {content}\n"

    # 状態要約プロンプト生成
    formatted_prompt = prompter.generate_prompt(
        instruction="以下の対話履歴と現在の発話から、ユーザーの目的、関心、理解度などを自然言語で簡潔に要約してください。",
        input=formatted_history + f"\nユーザー: {user_input}"
    )
    state_summary = llm.generate_state(formatted_prompt)

    # 曖昧なクエリ明確化
    clarified_prompt = (
        f"直前までの対話内容:\n{state_summary}\n\n"
        f"現在のユーザーの質問:\n「{user_input}」\n\n"
        "この質問が曖昧な場合、内容が明確になるように具体的に書き換えてください。\n"
        "明確な質問を1文だけ出力してください。"
    )
    clarified_query = llm.generate_state(clarified_prompt).strip()

    # 最後のassistant応答（履歴の後方から探す）
    last_response = ""
    for turn in reversed(history):
        if turn.get("role") == "assistant":
            last_response = turn.get("content", "")
            break

    # 理解度推定
    difficulty_score = estimate_difficulty_verbose(user_input)
    sentence_difficulty = estimate_sentence_difficulty(user_input, embedder)
    if last_response:
        sim_to_last = cosine_similarity(user_input, last_response)
        print(f"[前回応答との類似度] {sim_to_last:.3f}")
    else:
        sim_to_last = 0.0
        print("[前回応答との類似度] ---（初回）")

    # 理解度分類（ルールベース）
    if difficulty_score < 2.0 and sentence_difficulty < 2.0:
        comprehension_level = "低"
    elif difficulty_score >= 3.0 and sentence_difficulty >= 2.3:
        comprehension_level = "高"
    else:
        comprehension_level = "中"

    print(f"[難易度評価] 語彙スコア: {difficulty_score:.2f} / 文章スコア: {sentence_difficulty:.2f} → 理解度: {comprehension_level}")

    style_instruction = {
        "低": "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で話してください。丁寧で親しみやすい口調で、会話のようにゆっくり説明してください。例えやたとえ話を使って、自然な会話になるように意識してください。",
        "中": "専門用語を使う際は必ず軽い説明を加えたうえで、簡潔にわかりやすさを重視した説明を行ってください。論文の内容よりわかりやすく、難易度高と応答に違いが出るようにしてください",
        "高": "専門家を想定。論文の記述をもとに、専門的かつ論理的な表現で詳細に解説する。"
    }[comprehension_level]

    # 検索と応答生成（ここは既存通り）
    query_embedding = embedder.encode(clarified_query)
    results = search_similar(query_embedding)
    results = [(c, s, m) for c, s, m in results if s >= SIMILARITY_THRESHOLD][:MAX_RESULTS]

    if not results:
        context = f"【ユーザー状態】\n{state_summary}\n\n【応答スタイル指示】\n{style_instruction}"
        response = responder.generate(context, clarified_query)
    else:
        top_chunks = [c for c, _, _ in results]
        context = "\n".join(top_chunks)
        context += f"\n\n【ユーザー状態】\n{state_summary}"
        context += f"\n\n【応答スタイル指示】\n{style_instruction}"

        source = results[0][2]
        if isinstance(source, dict):
            meta_info = "\n".join([f"{k}: {v}" for k, v in source.items()])
        else:
            metadata = get_metadata_by_pdf_name(source)
            meta_info = "\n".join([f"{k}: {v}" for k, v in metadata.items()])

        response = responder.generate(context, clarified_query, meta_info)

    return jsonify({
        "clarified_query": clarified_query,
        "comprehension": comprehension_level,
        "state_summary": state_summary,
        "response": response,
        "state": state_summary,
        "output": response
    })
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("RAG_API_PORT", "3100")))
