from flask import Flask, request, jsonify
from embedding_utils import PlamoEmbedder
from db_utils import search_similar, get_chunks_by_metadata_id
from gpt_state_generator import GPTStateLLM
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
from response_generator import GPTResponder
from difficulty_checker import estimate_difficulty_verbose
from similarity_utils import cosine_similarity
from comprehension_utils import estimate_comprehension
import os
import re
import psycopg2

app = Flask(__name__)

# 初期化
embedder = PlamoEmbedder()
responder = GPTResponder(model_name="gpt-4")
llm = GPTStateLLM(model_name="gpt-4", max_tokens=256)
state_tracker = LDSTStateTracker(llm)
prompter = Prompter("ldst_custom")

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3
PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"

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
        if turn["role"] == "assistant":
            last_response = turn["content"]
            break

    # 理解度推定
    difficulty_score = estimate_difficulty_verbose(user_input)
    sentence_difficulty = estimate_sentence_difficulty(user_input, embedder)
    sim_to_last = cosine_similarity(user_input, last_response)

    # 理解度分類プロンプト
    difficulty_info = (
        f"語彙難易度スコア: {difficulty_score:.2f}\n"
        f"文章難易度スコア: {sentence_difficulty:.2f}\n"
    )
    
    difficulty_prompt = (
        f"{difficulty_info}\n"
            "語彙スコアは0〜5、文章スコアは1〜3評価されています。\n"
            "以下の基準を参考に、ユーザーの理解度を分類してください。\n"
            "\n"
            "・理解度: 低 → 語彙難易度: 0〜2未満、文章難易度スコア: 1〜2未満\n"
            "・理解度: 中 → 中間的なスコア（多くの場合）\n"
            "・理解度: 高 → 語彙難易度: 3以上、文章難易度スコア: 2.3以上\n"
            "\n"
            "文章難易度スコアと語彙難易度は、6：4くらいの重みで理解度を出してください"
            "該当するものが複数ある場合は、総合的に判断してください。\n"
            "出力は「理解度: 〇」とだけ答えてください。"
    )
    result = llm.generate_state(difficulty_prompt)
    match = re.search(r"理解度\s*[:：]?\s*(低|中|高)", result)
    comprehension_level = match.group(1) if match else "中"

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
        meta_id = results[0][2]["metadata_id"]
        related_chunks = [c for c in get_chunks_by_metadata_id(meta_id) if c not in top_chunks]
        context_chunks = top_chunks + related_chunks[:5]
        context = "\n".join(context_chunks)
        context += f"\n\n【ユーザー状態】\n{state_summary}"
        context += f"\n\n【応答スタイル指示】\n{style_instruction}"
        meta_info = "\n".join([f"{k}: {v}" for k, v in results[0][2].items()])
        response = responder.generate(context, clarified_query, meta_info)

    return jsonify({
        "clarified_query": clarified_query,
        "comprehension": comprehension_level,
        "state_summary": state_summary,
        "response": response
    })
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3100)
