# ▶️ main_query.py
# - ユーザー入力を受けて検索・RakutenAI応答を生成する実行ファイル

# ▶️ main_ingest.py
# - PDFを読み込んでチャンク分割・埋め込み生成・DB保存まで行う実行ファイル

# ▶️ pdf_utils.py
# - PDF読み取りとチャンク化（text化・セクション分割）

# ▶️ embedding_utils.py
# - PLaMo埋め込みモデルのロードとベクトル生成

# ▶️ db_utils.py
# - DB接続・INSERT・検索（pgvector使用）

# ▶️ response_generator.py
# - RakutenAIモデルのロードと応答生成

# ▶️ main_query.py
# - ユーザー入力を受けて検索・RakutenAI応答を生成する実行ファイル

from embedding_utils import PlamoEmbedder
from db_utils import search_similar, get_metadata_by_id, get_chunks_by_metadata_id
from gpt_state_generator import GPTStateLLM
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
import os
from response_generator import GPTResponder
from difficulty_checker import estimate_difficulty_verbose
from similarity_utils import cosine_similarity
from comprehension_utils import estimate_comprehension
import psycopg2
import re
from specialized_utils import extract_named_entities, get_specialized_difficulty_for_terms
from specialized_utils import extract_named_entities, get_specialized_difficulty_for_terms, vec_literal
import datetime
PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3
STATE_LOG_DIR = "./ldst_logs"
os.makedirs(STATE_LOG_DIR, exist_ok=True)
CHUNK_LOG_DIR = "./used_chunks"
os.makedirs(CHUNK_LOG_DIR, exist_ok=True)

import datetime

def save_used_chunks(query: str,
                     clarified_query: str,
                     results,                     # [(content, score, meta), ...] フィルタ後の上位
                     top_chunks: list[str],
                     context_chunks: list[str],
                     extra_meta_text: str = ""):
    """
    応答生成に用いたチャンクをテキストで保存する。
    - results        : 類似度フィルタ後に残った上位チャンク（content, score, metadata）
    - top_chunks     : 上位N件の本文（重複なし）
    - context_chunks : 上位N + 同metadata_idの追加チャンクを合成した最終コンテキスト
    - extra_meta_text: 画面にも出している meta_info（任意）
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # ファイル名用にクエリを軽くサニタイズ
    safe_q = re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff]+", "_", query).strip("_")
    safe_q = (safe_q[:30] or "query")  # 長すぎ対策
    fname = os.path.join(CHUNK_LOG_DIR, f"{ts}_{safe_q}.txt")

    try:
        with open(fname, "w", encoding="utf-8") as f:
            # ヘッダ
            f.write("# ==== RAG Used Chunks Log ====\n")
            f.write(f"# Timestamp : {ts}\n")
            f.write(f"# Query     : {query}\n")
            f.write(f"# Clarified : {clarified_query}\n\n")
            if extra_meta_text:
                f.write("## Meta Info\n")
                f.write(extra_meta_text.strip() + "\n\n")

            # 上位チャンク（スコア・metadata付き）
            f.write("## Top Chunks (after threshold)\n")
            for i, (content, score, meta) in enumerate(results, start=1):
                mid = meta.get("metadata_id", "")
                src = meta.get("source", "")
                f.write(f"\n--- Top {i} | score={score:.3f} | metadata_id={mid} | source={src}\n")
                f.write(content.rstrip() + "\n")

            # 最終的に応答へ渡した合成コンテキスト
            f.write("\n\n## Final Context (top + related)\n")
            for i, c in enumerate(context_chunks, start=1):
                f.write(f"\n[{i}]\n{c.rstrip()}\n")

        print(f"📝 チャンクを保存しました: {fname}")
    except Exception as e:
        print(f"⚠️ チャンク保存に失敗: {e}")


def estimate_sentence_difficulty(text: str, embedder, top_k: int = 5) -> float:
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
        (vec_literal(vec), top_k)  # ← ここを修正
    )
    results = cur.fetchall()
    cur.close()
    conn.close()

    if not results:
        print("⚠️ 類似文が見つかりませんでした。")
        return 0.0

    avg = sum([row[0] for row in results]) / len(results)
    print(f" 入力文難易度（類似文から推定）: {avg:.2f}")
    return avg


def main():
    embedder = PlamoEmbedder()
    last_response = ""  # 初期化：前回の応答を記憶しておく
    responder = GPTResponder(model_name="gpt-4")
 
    # AIを使ったLDST
    llm = GPTStateLLM(model_name="gpt-4", max_tokens=256)
    state_tracker = LDSTStateTracker(llm)
    prompter = Prompter("ldst_custom")  # ← カスタムテンプレート使用
    last_comprehension_level = None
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




        # 🔍 LDSTによる対話状態推定（テンプレート適用）
        state_prompt = state_tracker.get_prompt(query)
        state_prompt_formatted = prompter.generate_prompt(
            instruction="以下の対話履歴と現在の発話から、ユーザーの目的、興味、理解状況などを自然言語で簡潔に要約してください。",
            input=state_prompt
        )
        state_summary = llm.generate_state(state_prompt_formatted)
        print(f"LDST状態予測:\n{state_summary}")

                # 🔄 曖昧な質問を明確化（GPTで再構成）
        clarified_query_prompt = (
            f"直前までの対話内容:\n{state_summary}\n\n"
            f"現在のユーザーの質問:\n「{query}」\n\n"
            "この質問が曖昧な場合、内容が明確になるように具体的に書き換えてください。\n"
            "明確な質問を1文だけ出力してください。"
        )

        clarified_query = llm.generate_state(clarified_query_prompt).strip()
        print(f" 明確化された検索クエリ: {clarified_query}")



        # 🔍 ユーザー発話の理解度スコアを計算
        difficulty_score = estimate_difficulty_verbose(query)
        print(f"【現在の語彙難易度平均】: {difficulty_score:.2f}")

        # 🧠 入力文そのものの難易度をベクトルで推定
        sentence_difficulty_score = estimate_sentence_difficulty(query, embedder)
        print(f"【入力文の難易度（ベクトル類似）】: {sentence_difficulty_score:.2f}")

        ner_terms = extract_named_entities(query)
        specialized_vocab_difficulty = get_specialized_difficulty_for_terms(ner_terms, embedder)
        print(f"【専門語彙難易度】: {specialized_vocab_difficulty} 対象語: {ner_terms}")


        # 🧠 前回応答との類似度計算
        if last_response:
            sim_to_last = cosine_similarity(query, last_response)
            print(f"【前回応答との類似度】: {sim_to_last:.3f}")
        else:
            sim_to_last = 0.0
            print("【前回応答との類似度】: ---（初回）")

        # 🌟 理解度判定のためのプロンプトを構築
        difficulty_info = (
            f"語彙難易度スコア（0〜5で高いほど難しい）: {difficulty_score:.2f}\n"
            f"文章難易度スコア（1〜3）: {sentence_difficulty_score:.2f}\n"
            f"専門語彙難易度（該当なしは0 / 1〜3）: {specialized_vocab_difficulty}\n"
        )

        difficulty_prompt = (
            f"{difficulty_info}\n\n"
            "以下の基準で理解度を分類してください。\n"
            "・理解度: 低 → 語彙難易度: 0〜2未満、専門語彙難易度: 0、文章難易度スコア: 1〜2未満\n"
            "・理解度: 中 → 上記に当てはまらない中間的なケース\n"
            "・理解度: 高 → 語彙難易度: 3以上、専門語彙難易度: 2〜3、文章難易度スコア: 2.3以上\n"
            "文章難易度スコアを重め（おおよそ6）、語彙難易度を4の重みとして総合判断し、該当が複数ある場合は総合的に判断してください。\n"
            "出力は「理解度: 低/中/高」の1行のみ。"
        )


        # 理解度レベルをLLMに分類させる
        difficulty_classification = llm.generate_state(difficulty_prompt).strip()
        print(f"GPTによる理解度分類結果 → {difficulty_classification}")

        match = re.search(r"理解度\s*[:：]?\s*(低|中|高)", difficulty_classification)
        if match:
            comprehension_level = match.group(1)
        else:
            comprehension_level = "中"  # fallback

        level_map = {"低": 0, "中": 1, "高": 2}
        inv_level_map = {0: "低", 1: "中", 2: "高"}

        if last_comprehension_level is not None:
            last_level_num = level_map[last_comprehension_level]
            current_level_num = level_map[comprehension_level]

            #if abs(current_level_num - last_level_num) == 2:
                #comprehension_level = inv_level_map[1]
                #print(f" 急激な理解度変化を検出 → 補正後: {comprehension_level}")

        last_comprehension_level = comprehension_level


        style_instruction = {
            "低": "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で話してください。丁寧で親しみやすい口調で、会話のようにゆっくり説明してください。例えやたとえ話を使って、自然な会話になるように意識してください。",
            "中": "専門用語を使う際は必ず軽い説明を加えたうえで、簡潔にわかりやすさを重視した説明を行ってください。論文の内容よりわかりやすく、難易度高と応答に違いが出るようにしてください",
            "高": "専門家を想定。論文の記述をもとに、専門的かつ論理的な表現で詳細に解説する。"
        }[comprehension_level]




        # ✅ 状態ログとして保存
        with open(os.path.join(STATE_LOG_DIR, "state_log.txt"), "a", encoding="utf-8") as log_file:
            log_file.write(f"ユーザー: {query}\n状態: {state_summary}\nClarified: {clarified_query}\n理解度分類: {comprehension_level}\n\n")

        query_embedding = embedder.encode(clarified_query)
        results = search_similar(query_embedding)

        # ✅ 類似度フィルタ（0.6以上）＋上位3件に限定
        results = [(c, s, m) for c, s, m in results if s >= SIMILARITY_THRESHOLD][:MAX_RESULTS]

        if results:
            print("✅ 閾値通過チャンク:")
            for i, (content, score, _) in enumerate(results, start=1):
                print(f"{i}. {content[:100]}...（類似度: {score:.2f}）\n")


            metadata = results[0][2]
            meta_info = "\n".join([f"{k}: {v}" for k, v in metadata.items()])
            meta_info += f"\n難易度スコア: {difficulty_score:.2f}"
            meta_info += f"\n前回応答類似度: {sim_to_last:.3f}"
            meta_info += f"\n文難易度スコア: {sentence_difficulty_score:.2f}"
            meta_info += f"\n専門語彙難易度: {specialized_vocab_difficulty}"
            meta_info += f"\n理解度分類: {comprehension_level}"
            print("メタデータ:")
            for k, v in metadata.items():
                print(f"  {k}: {v}")
           
            # ✅ 上位3チャンクと同一metadata_idのチャンクを組み合わせる構成に修正
            top_chunks = [content for content, _, _ in results]

            related_chunks = []
            used_metadata_ids = set()

            for _, _, metadata in results:
                meta_id = metadata["metadata_id"]
                if meta_id not in used_metadata_ids:
                    all_chunks = get_chunks_by_metadata_id(meta_id)
                    # top_chunks に含まれるものは除外
                    other_chunks = [c for c in all_chunks if c not in top_chunks]
                    related_chunks.extend(other_chunks)
                    used_metadata_ids.add(meta_id)

            # 合成チャンク（最大10件: 上位3 + 補足）
            context_chunks = top_chunks + related_chunks[:5]

            context = "\n".join(context_chunks)
            context += f"\n\n【ユーザー状態】\n{state_summary}"
            context += f"\n\n【難易度スコア】\n{difficulty_score:.2f}"
            context += f"\n\n【前回応答類似度】\n{sim_to_last:.3f}"
            context += f"\n\n【文難易度スコア】\n{sentence_difficulty_score:.2f}"
            context += f"\n\n【専門語彙難易度】\n{specialized_vocab_difficulty}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"

            save_used_chunks(
                query=query,
                clarified_query=clarified_query,
                results=results,
                top_chunks=top_chunks,
                context_chunks=context_chunks,
                extra_meta_text=meta_info, 
            )
            response = responder.generate(context, clarified_query, meta_info)

            
        else:
            print("❌ 関連情報が見つかりませんでした。")
            context = f"【ユーザー状態】\n{state_summary}"
            context += f"\n\n【難易度スコア】\n{difficulty_score:.2f}"
            context += f"\n\n【前回応答類似度】\n{sim_to_last:.3f}"
            context += f"\n\n【文難易度スコア】\n{sentence_difficulty_score:.2f}"
            context += f"\n\n【専門語彙難易度】\n{specialized_vocab_difficulty}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"
            response = responder.generate(context, query)

        state_tracker.add_turn(query, response)
        last_response = response
        print(f"アシスタント > {response}\n")

if __name__ == "__main__":
    main()


