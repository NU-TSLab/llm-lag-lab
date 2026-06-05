# ▶️ main_level.py 最新2/24
# - ragdb_hier を使った階層型RAG版（domain / level 付き）
# - 理解度推定ロジックは main_query2.py とほぼ同じ

from embedding_utils import PlamoEmbedder
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
from gpt_state_generator_oss import GPTStateLLM
from response_generator_oss import GPTResponder
from specialized_utils import (
    extract_named_entities,
    get_specialized_difficulty_for_terms,
    vec_literal,
)

import os
import re
import json
import psycopg2
import datetime
from collections import Counter

import torch
import torch.nn.functional as F
import time

from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent / ".env")


# 難易度系はこれまで通り ragdb を使用
PGVECTOR_CONNECTION_STRING = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb"
# 階層RAGは ragdb_hier を使用
HIER_RAG_CONNECTION_STRING = "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb_hier"

SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3          # 上位何件を「RAG上位チャンク」として扱うか
STATE_LOG_DIR = "./ldst_logs"
os.makedirs(STATE_LOG_DIR, exist_ok=True)
CHUNK_LOG_DIR = "./used_chunks"
os.makedirs(CHUNK_LOG_DIR, exist_ok=True)

def estimate_comprehension_single_turn_llm(
    llm,
    query: str,
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: int,
) -> str:
    """
    入力文単体（履歴なし）で理解度を LLM のみに推定させる。
    出力は必ず「理解度: 低/中/高」の1行に揃える。
    """
    prompt = (
        "あなたはユーザーの入力文『単体』から、ユーザー理解度を推定する分類器です。\n"
        "対話履歴や前後関係は一切使わず、この入力文だけで判断してください。\n\n"
        f"【入力文】\n{query}\n\n"
        "- 理解度: 低 → 平易な語彙・短文・説明要求が中心、専門語がほぼない\n"
        "- 理解度: 高 → 専門語がある/多い、条件整理や検証・比較など論理的な問い\n"
        "- 理解度: 中 → 上記の中間\n\n"
        "重要: 出力は必ず次の形式の1行だけ。\n"
        "理解度: 低\n"
        "理解度: 中\n"
        "理解度: 高\n"
    )

    out = llm.generate_state(prompt).strip()
    m = re.search(r"理解度\s*[:：]\s*(低|中|高)", out)
    return m.group(1) if m else "中"


def save_used_chunks(
    query: str,
    clarified_query: str,
    results,          # [(content, score, meta), ...] フィルタ後の上位
    top_chunks: list[str],
    context_chunks: list[str],
    extra_meta_text: str = "",
):
    """
    応答生成に用いたチャンクをテキストで保存する。
    - results        : 類似度フィルタ後に残った上位チャンク（content, score, metadata）
    - top_chunks     : 上位N件の本文（重複なし）
    - context_chunks : 上位N + 同metadata_idの追加チャンクを合成した最終コンテキスト
    - extra_meta_text: 画面にも出している meta_info（任意）
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_q = re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff]+", "_", query).strip("_")
    safe_q = (safe_q[:30] or "query")
    fname = os.path.join(CHUNK_LOG_DIR, f"{ts}_{safe_q}.txt")

    try:
        with open(fname, "w", encoding="utf-8") as f:
            f.write("# ==== RAG Used Chunks Log ====\n")
            f.write(f"# Timestamp : {ts}\n")
            f.write(f"# Query     : {query}\n")
            f.write(f"# Clarified : {clarified_query}\n\n")
            if extra_meta_text:
                f.write("## Meta Info\n")
                f.write(extra_meta_text.strip() + "\n\n")

            f.write("## Top Chunks (after threshold)\n")
            for i, (content, score, meta) in enumerate(results, start=1):
                mid = meta.get("metadata_id", "")
                src = meta.get("source", "")
                dom = meta.get("domain", "")
                lvl = meta.get("level", "")
                f.write(
                    f"\n--- Top {i} | score={score:.3f} "
                    f"| metadata_id={mid} | source={src} "
                    f"| domain={dom} | level={lvl}\n"
                )
                f.write(content.rstrip() + "\n")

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
        (vec_literal(vec), top_k),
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


# --- ragdb_hier を直接叩く階層RAG用検索 -----------------


def search_similar_hier(embedding, top_k: int = 10):
    """
    ragdb_hier.documents + metadata を使った類似チャンク検索。
    返り値: [(content, similarity, meta_dict), ...]
    meta_dict には domain / level も含める。
    """
    try:
        conn = psycopg2.connect(HIER_RAG_CONNECTION_STRING)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT
                d.content,
                d.embedding,
                d.domain,
                d.level,
                m.id,
                m.title,
                m.author,
                m.affiliation,
                m.publication_date
            FROM documents d
            JOIN metadata m ON d.metadata_id = m.id;
            """
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"❌ DB検索エラー(search_similar_hier): {e}")
        return []

    results = []
    query_tensor = torch.tensor(embedding, device="cpu").unsqueeze(0)

    for content, emb, domain, level, mid, title, author, affiliation, pub_date in rows:
        # pgvector(vector) 型は Python 側では "[0.1, 0.2, ...]" の文字列で返ってくる想定
        if isinstance(emb, str):
            emb_tensor = torch.tensor(eval(emb), device="cpu").unsqueeze(0)
        else:
            # すでに list / tuple ならそのまま
            emb_tensor = torch.tensor(emb, device="cpu").unsqueeze(0)

        sim = F.cosine_similarity(query_tensor, emb_tensor).item()
        meta = {
            "metadata_id": mid,
            "title": title,
            "author": author,
            "affiliation": affiliation,
            "publication_date": pub_date,
            "domain": domain,
            "level": level,
        }
        results.append((content, sim, meta))

    # 類似度の高い順にソートして上位 top_k を返す
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def get_chunks_by_metadata_id_hier(metadata_id: int):
    """
    ragdb_hier.documents から、指定 metadata_id の全チャンク本文を返す。
    """
    try:
        conn = psycopg2.connect(HIER_RAG_CONNECTION_STRING)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT content
            FROM documents
            WHERE metadata_id = %s
            ORDER BY id;
            """,
            (metadata_id,),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [r[0] for r in rows]
    except Exception as e:
        print(f"❌ DB検索エラー(get_chunks_by_metadata_id_hier): {e}")
        return []


def classify_comprehension_rule(
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: int,
) -> str:
    """
    LLMを呼ばず、算出済みスコアから理解度を推定する。
    """
    if sentence_difficulty_score <= 1.5 and specialized_vocab_difficulty <= 1:
        return "低"
    if sentence_difficulty_score > 2.4 or specialized_vocab_difficulty >= 2:
        return "高"
    return "中"


def parse_state_and_clarified_query(raw_output: str, fallback_query: str) -> tuple[str, str]:
    """
    状態要約 + 質問明確化を1回のLLM呼び出しで行い、JSONとして読む。
    モデルが余計な文を混ぜても、最初のJSONオブジェクトをできるだけ拾う。
    """
    text = raw_output.strip()
    data = None

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, dict):
        return text, fallback_query

    state_summary = str(data.get("state_summary") or "").strip()
    clarified_query = str(data.get("clarified_query") or "").strip()

    return state_summary or text, clarified_query or fallback_query


def print_timing(timings: dict[str, float]):
    print("\n[TIME] breakdown")
    for name, elapsed in timings.items():
        print(f"  {name}: {elapsed:.3f} sec")


def main():
    print("BASE_URL =", os.getenv("LOCAL_LLM_BASE_URL"))
    embedder = PlamoEmbedder()

    responder = GPTResponder(
        model_name="openai/gpt-oss-120b",
        max_tokens=300,
    )

    llm = GPTStateLLM(
        model_name="openai/gpt-oss-120b",
        max_tokens=256,
    )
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

        timings = {}
        t_all_start = time.perf_counter()

        # 状態要約と質問明確化を1回のLLM呼び出しに統合する。
        t_step = time.perf_counter()
        state_prompt = state_tracker.get_prompt(query)
        combined_prompt = prompter.generate_prompt(
            instruction=(
                "以下の対話履歴と現在の発話から、ユーザー状態の要約と検索用の明確な質問を作ってください。\n"
                "出力は必ずJSONのみで、次の形式にしてください。\n"
                "{\"state_summary\": \"ユーザーの目的、興味、理解状況の簡潔な要約\", "
                "\"clarified_query\": \"曖昧さを補った検索用の質問1文\"}\n"
                "説明文やMarkdownは出力しないでください。"
            ),
            input=(
                f"{state_prompt}\n\n"
                f"現在のユーザーの質問:\n{query}"
            ),
        )
        combined_output = llm.generate_state(combined_prompt)
        state_summary, clarified_query = parse_state_and_clarified_query(
            combined_output,
            fallback_query=query,
        )
        timings["状態要約+質問明確化"] = time.perf_counter() - t_step

        print(f"LDST状態予測:\n{state_summary}")
        print(f" 明確化された検索クエリ: {clarified_query}")

        # 入力文そのものの難易度
        t_step = time.perf_counter()
        sentence_difficulty_score = estimate_sentence_difficulty(query, embedder)
        timings["文章難易度"] = time.perf_counter() - t_step
        print(f"【入力文の難易度（ベクトル類似）】: {sentence_difficulty_score:.2f}")

        # 専門用語難易度
        t_step = time.perf_counter()
        ner_terms = extract_named_entities(query)
        specialized_vocab_difficulty = get_specialized_difficulty_for_terms(
            ner_terms, embedder
        )
        timings["専門語彙難易度"] = time.perf_counter() - t_step
        print(f"【専門語彙難易度】: {specialized_vocab_difficulty} 対象語: {ner_terms}")

        # 理解度はLLMを呼ばずにルールベースで推定する。
        t_step = time.perf_counter()
        comprehension_level = classify_comprehension_rule(
            sentence_difficulty_score=sentence_difficulty_score,
            specialized_vocab_difficulty=specialized_vocab_difficulty,
        )
        timings["理解度推定（ルール）"] = time.perf_counter() - t_step
        print(f"理解度推定（ルール） → 理解度: {comprehension_level}")

        style_instruction = {
            "低": (
                "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で話してください。"
                "丁寧で親しみやすい口調で、会話のようにゆっくり説明してください。"
                "例えやたとえ話を使って、自然な会話になるように意識してください。"
                "回答は2文以内、最大120文字程度にしてください。"
            ),
            "中": (
                "専門用語を使う際は必ず軽い説明を加えたうえで、"
                "簡潔にわかりやすさを重視した説明を行ってください。"
                "論文の内容よりわかりやすく、難易度高と応答に違いが出るようにしてください。"
                "回答は2文以内、最大150文字程度にしてください。"
            ),
            "高": (
                "専門家を想定。論文の記述をもとに、専門的かつ論理的に説明してください。"
                "回答は3文以内、最大220文字程度にしてください。"
            ),
        }[comprehension_level]

        t_step = time.perf_counter()
        with open(
            os.path.join(STATE_LOG_DIR, "state_log.txt"),
            "a",
            encoding="utf-8",
        ) as log_file:
            log_file.write(
                f"ユーザー: {query}\n"
                f"状態: {state_summary}\n"
                f"Clarified: {clarified_query}\n"
                f"理解度分類: {comprehension_level}\n"
            )
        timings["状態ログ保存"] = time.perf_counter() - t_step

        # 階層RAG検索
        t_step = time.perf_counter()
        query_embedding = embedder.encode(clarified_query)
        timings["RAGクエリ埋め込み"] = time.perf_counter() - t_step

        t_step = time.perf_counter()
        raw_results = search_similar_hier(query_embedding, top_k=10)
        results = [
            (c, s, m) for (c, s, m) in raw_results if s >= SIMILARITY_THRESHOLD
        ][:MAX_RESULTS]
        timings["RAG検索"] = time.perf_counter() - t_step

        fixed_domain = None
        hier_info_text = ""
        related_chunks_time = 0.0
        chunk_log_time = 0.0

        if results:
            print("✅ 閾値通過チャンク:")
            for i, (content, score, meta) in enumerate(results, start=1):
                print(f"{i}. {content[:100]}...（類似度: {score:.2f}）\n")

            t_step = time.perf_counter()
            top_meta = [m for _, _, m in results[:3]]
            domains = [m.get("domain") for m in top_meta]
            levels = [m.get("level") for m in top_meta]

            valid_domains = [d for d in domains if d]
            if valid_domains:
                freq = Counter(valid_domains)
                best_count = max(freq.values())
                candidates = [d for d, c in freq.items() if c == best_count]
                top1_domain = domains[0]
                if len(candidates) == 1:
                    fixed_domain = candidates[0]
                else:
                    fixed_domain = (
                        top1_domain if top1_domain in candidates else candidates[0]
                    )

            hier_lines = ["階層情報（上位チャンク）:"]
            for i, (dom, lvl) in enumerate(zip(domains, levels), start=1):
                hier_lines.append(f"  Top{i}: domain={dom}, level={lvl}")
            if fixed_domain:
                hier_lines.append(f"  → 選択されたdomain: {fixed_domain}")
            else:
                hier_lines.append("  → 選択されたdomain: (決定不可)")

            hier_info_text = "\n".join(hier_lines)
            timings["階層情報集計"] = time.perf_counter() - t_step
            print(hier_info_text)

            t_step = time.perf_counter()
            with open(
                os.path.join(STATE_LOG_DIR, "state_log.txt"),
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write(hier_info_text + "\n\n")
            timings["階層ログ保存"] = time.perf_counter() - t_step

            metadata = results[0][2]
            meta_info = "\n".join(f"{k}: {v}" for k, v in metadata.items())
            meta_info += f"\n文難易度スコア: {sentence_difficulty_score:.2f}"
            meta_info += f"\n専門語彙難易度: {specialized_vocab_difficulty}"
            meta_info += f"\n理解度分類: {comprehension_level}"
            if fixed_domain:
                meta_info += f"\nRAG推定分野(domain): {fixed_domain}"
            meta_info += f"\n\n{hier_info_text}"

            print("メタデータ:")
            for k, v in metadata.items():
                print(f"  {k}: {v}")

            top_chunks = [content for content, _, _ in results]

            t_step = time.perf_counter()
            related_chunks = []
            used_metadata_ids = set()
            for _, _, meta in results:
                mid = meta["metadata_id"]
                if mid not in used_metadata_ids:
                    all_chunks = get_chunks_by_metadata_id_hier(mid)
                    other_chunks = [c for c in all_chunks if c not in top_chunks]
                    related_chunks.extend(other_chunks)
                    used_metadata_ids.add(mid)
            related_chunks_time = time.perf_counter() - t_step
            timings["関連チャンク取得"] = related_chunks_time

            # 応答生成を速くするため、補足チャンクは2件までに絞る。
            context_chunks = top_chunks + related_chunks[:2]

            context = "\n".join(context_chunks)
            context += f"\n\n【ユーザー状態】\n{state_summary}"
            context += f"\n\n【文難易度スコア】\n{sentence_difficulty_score:.2f}"
            context += f"\n\n【専門語彙難易度】\n{specialized_vocab_difficulty}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"

            t_step = time.perf_counter()
            save_used_chunks(
                query=query,
                clarified_query=clarified_query,
                results=results,
                top_chunks=top_chunks,
                context_chunks=context_chunks,
                extra_meta_text=meta_info,
            )
            chunk_log_time = time.perf_counter() - t_step
            timings["使用チャンクログ保存"] = chunk_log_time

            t_step = time.perf_counter()
            response = responder.generate(context, clarified_query, meta_info)
            timings["応答生成"] = time.perf_counter() - t_step

        else:
            print("❌ 関連情報が見つかりませんでした。")
            context = f"【ユーザー状態】\n{state_summary}"
            context += f"\n\n【文難易度スコア】\n{sentence_difficulty_score:.2f}"
            context += f"\n\n【専門語彙難易度】\n{specialized_vocab_difficulty}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"

            t_step = time.perf_counter()
            response = responder.generate(context, query)
            timings["応答生成"] = time.perf_counter() - t_step

            t_step = time.perf_counter()
            with open(
                os.path.join(STATE_LOG_DIR, "state_log.txt"),
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write("階層情報（上位チャンクなし）\n\n")
            timings["階層ログ保存"] = time.perf_counter() - t_step
            timings["関連チャンク取得"] = related_chunks_time
            timings["使用チャンクログ保存"] = chunk_log_time

        t_step = time.perf_counter()
        state_tracker.add_turn(query, response)
        timings["対話履歴更新"] = time.perf_counter() - t_step

        elapsed_all = time.perf_counter() - t_all_start
        timings["総処理時間"] = elapsed_all

        print(f"アシスタント > {response}\n")
        print_timing(timings)
        print()


if __name__ == "__main__":
    main()
