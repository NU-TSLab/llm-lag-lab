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
from similarity_utils import cosine_similarity
import re

# ✅ 使わないので削除したもの：
# - estimate_difficulty_verbose, estimate_sentence_difficulty
# - specialized_utils（NERや専門語彙難易度）
# - psycopg2 / vec_literal などDB直叩き

PGVECTOR_CONNECTION_STRING = "postgresql://postgres:uytrewq@localhost:5432/ragdb"

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3
STATE_LOG_DIR = "./ldst_logs"

os.makedirs(STATE_LOG_DIR, exist_ok=True)


def classify_comprehension_with_llm(llm: GPTStateLLM, query: str, state_summary: str, sim_to_last: float | None) -> str:
    """
    LLMのみで理解度（低/中/高）を推定する。
    入力はユーザー発話、LDSTの要約、前回応答との類似度（任意）を使うが、
    辞書ベースの数値指標は一切使わない。
    """
    sim_str = "なし" if sim_to_last is None else f"{sim_to_last:.3f}"
    prompt = (
        "あなたは対話相手の『理解度』を推定する役割です。\n"
        "以下の情報だけを使って、ユーザーの理解度を「低」「中」「高」のいずれかで1行で出力してください。\n"
        "・判断基準の例：\n"
        "  - 『低』: 用語の定義を求める、曖昧な表現が多い、基礎的な質問、短い断片的な文、誤解を含む兆候\n"
        "  - 『中』: 基本用語は把握、具体的な比較や使い分けを質問、要点を押さえた質問\n"
        "  - 『高』: 専門的な前提を共有、仮定/条件/反証などを用いた問い、具体的な指標や実装上の論点\n"
        "注: 迷う場合は『中』を選んでください。\n\n"
        f"【直前までの対話要約（LDST）】\n{state_summary}\n\n"
        f"【前回応答との類似度（0〜1相当・参考）】{sim_str}\n\n"
        f"【今回のユーザー発話】\n{query}\n\n"
        "出力形式：\n"
        "理解度: 低\n"
        "または\n"
        "理解度: 中\n"
        "または\n"
        "理解度: 高\n"
    )
    result = llm.generate_state(prompt).strip()
    # 正規化
    m = re.search(r"(低|中|高)", result)
    if not m:
        return "中"
    return m.group(1)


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

        # 🧠 前回応答との類似度（参考値）
        if last_response:
            sim_to_last = cosine_similarity(query, last_response)
            print(f"【前回応答との類似度】: {sim_to_last:.3f}")
        else:
            sim_to_last = None
            print("【前回応答との類似度】: ---（初回）")

        # 🧠 ここがポイント：LLMのみで理解度分類
        comprehension_level = classify_comprehension_with_llm(
            llm=llm, query=query, state_summary=state_summary, sim_to_last=sim_to_last
        )
        print(f"GPTによる理解度分類結果 → 理解度: {comprehension_level}")

        # 急激変動の補正ロジック（必要ならONに）
        level_map = {"低": 0, "中": 1, "高": 2}
        inv_level_map = {0: "低", 1: "中", 2: "高"}
        if last_comprehension_level is not None:
            last_level_num = level_map[last_comprehension_level]
            current_level_num = level_map[comprehension_level]
            # 急激な変化（±2）を中に寄せる場合は以下を解除
            # if abs(current_level_num - last_level_num) == 2:
            #     comprehension_level = inv_level_map[1]
            #     print(f" 急激な理解度変化を検出 → 補正後: {comprehension_level}")
        last_comprehension_level = comprehension_level

        # 応答スタイル（そのまま）
        style_instruction = {
            "低": "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で話してください。丁寧で親しみやすい口調で、会話のようにゆっくり説明してください。例えやたとえ話を使って、自然な会話になるように意識してください。",
            "中": "専門用語を使う際は必ず軽い説明を加えたうえで、簡潔にわかりやすさを重視した説明を行ってください。論文の内容よりわかりやすく、難易度高と応答に違いが出るようにしてください",
            "高": "専門家を想定。論文の記述をもとに、専門的かつ論理的な表現で詳細に解説する。"
        }[comprehension_level]

        # ✅ 状態ログとして保存
        with open(os.path.join(STATE_LOG_DIR, "state_log.txt"), "a", encoding="utf-8") as log_file:
            log_file.write(
                f"ユーザー: {query}\n状態: {state_summary}\nClarified: {clarified_query}\n理解度分類: {comprehension_level}\n\n"
            )

        # 検索→コンテキスト構成（基本そのまま）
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
            # ここから先の数値は辞書系を外したので、残すのは類似度のみ
            if sim_to_last is not None:
                meta_info += f"\n前回応答類似度: {sim_to_last:.3f}"
            meta_info += f"\n理解度分類: {comprehension_level}"
            print("メタデータ:")
            for k, v in metadata.items():
                print(f"  {k}: {v}")

            # ✅ 上位3チャンク＋同一metadata_idチャンク
            top_chunks = [content for content, _, _ in results]
            related_chunks = []
            used_metadata_ids = set()
            for _, _, md in results:
                meta_id = md["metadata_id"]
                if meta_id not in used_metadata_ids:
                    all_chunks = get_chunks_by_metadata_id(meta_id)
                    other_chunks = [c for c in all_chunks if c not in top_chunks]
                    related_chunks.extend(other_chunks)
                    used_metadata_ids.add(meta_id)

            context_chunks = top_chunks + related_chunks[:5]
            context = "\n".join(context_chunks)
            context += f"\n\n【ユーザー状態】\n{state_summary}"
            if sim_to_last is not None:
                context += f"\n\n【前回応答類似度】\n{sim_to_last:.3f}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"

            response = responder.generate(context, clarified_query, meta_info)

        else:
            print("関連情報が見つかりませんでした。")
            context = f"【ユーザー状態】\n{state_summary}"
            if sim_to_last is not None:
                context += f"\n\n【前回応答類似度】\n{sim_to_last:.3f}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"
            response = responder.generate(context, query)

        state_tracker.add_turn(query, response)
        last_response = response
        print(f"アシスタント > {response}\n")


if __name__ == "__main__":
    main()
