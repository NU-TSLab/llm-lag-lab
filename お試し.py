# ▶️ main_level.py 最新2/24
# - ragdb_hier を使った階層型RAG版（domain / level 付き）
# - 理解度推定ロジックは main_query2.py とほぼ同じ

from embedding_utils import PlamoEmbedder
from ldst_state_tracker import LDSTStateTracker
from prompter import Prompter
from gpt_state_generator_oss import GPTStateLLM
from openwebui_client import OpenWebUIClient
from specialized_utils import (
    extract_named_entities,
    get_specialized_difficulty_for_terms,
    vec_literal,
)

import os
import re
import psycopg2
import datetime
import json
import uuid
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


MASTERY_LOG = Path(__file__).resolve().with_name("understand_log.txt")


def parse_assessment(response):
    """毎ターンの評価を回答本文から分離し、表示されたマップでも補完する。"""
    response, marker, payload = response.partition("<assessment>")
    response = response.rstrip()
    assessment = {}
    if marker:
        try:
            data = json.loads(payload.partition("</assessment>")[0])
            if isinstance(data, dict):
                assessment = data
        except ValueError:
            pass
    topic = None
    levels = {}
    for line in response.splitlines():
        line = line.replace("**", "").strip(" \t`").strip()
        header = re.match(r"^(?:#+\s*)?(?:Topic|テーマ|トピック)\s*[:：]\s*(.+)", line, re.I)
        if header:
            topic = re.split(r"\s+(?:overall|全体|総合)\s*[:：]", header[1], flags=re.I)[0].strip()
            levels = {}
            continue
        row = re.match(
            r"^(?:[-*•]\s+)?(.+?)\s*\[[█░#. ]+\]\s*([0-5])\s*/\s*5(?![\d.])", line
        )
        if row:
            levels[row[1].strip()] = int(row[2])
    name = assessment.get("topic")
    if not topic and isinstance(name, str):
        topic = name.strip() or None
    scores = assessment.get("levels")
    if isinstance(scores, dict) and not levels:
        levels = {
            key.strip(): value for key, value in scores.items()
            if key.strip() and type(value) is int and 0 <= value <= 5
        }
    understanding = assessment.get("understanding")
    if understanding not in ("低", "中", "高"):
        understanding = None
    return response, topic, levels, understanding


def log_turn(session_id, turn, query, response, topic, levels, understanding,
             classification, previous):
    same_topic = bool(topic and topic == previous.get("topic"))
    old = previous.get("levels", {}) if same_topic else {}
    scale = {"低": 1, "中": 2, "高": 3}
    before = previous.get("understanding") if same_topic else None
    record = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "session_id": session_id,
        "turn": turn,
        "topic": topic,
        "user": query,
        "assistant": response,
        "levels": levels,
        "level_changes": {k: v - old[k] if k in old else None for k, v in levels.items()},
        "understanding": understanding,
        "understanding_change": scale[understanding] - scale[before]
                                if before and understanding else None,
        "input_difficulty_classification": classification,

    }
    try:
        with MASTERY_LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"⚠️ 習熟度ログの保存に失敗しました: {exc}")
    else:
        print(f"習熟度を記録しました: {MASTERY_LOG}")
    return {"topic": topic, "levels": levels, "understanding": understanding}


def load_skill_prompt() -> str:
    path = Path(__file__).resolve().with_name("SKILL.md")
    skill = path.read_text(encoding="utf-8").strip()
    if not skill:
        raise ValueError(f"事前プロンプトが空です: {path}")
    return (
        skill + "\n\nあなたは高橋研究室のアシスタント「もちたむ（仮）」です。日本語で応答してください。"
        "スキルマップは初回診断完了時、習熟度変更時、show progress の要求時に表示してください。"
        "マップは先頭行を「Topic: テーマ名  overall: 進捗率」、各項目を「項目名 [████░░░░░░] 2/5」"
        "の形式で1行ずつ、評価済みの全項目について出力してください。未評価の項目に点数を付けないでください。"
        "学習中は上記の進行手順を応答スタイル指示より優先してください。"
        "毎回、回答本文の後に記録用の次の形式を必ず1行追加してください。\n"
        '<assessment>{"topic":null,"levels":{},"understanding":null}</assessment>\n'
        "topicは学習テーマ名、levelsは項目名をキー、習熟度0～5の整数を値とする辞書です。"
        "同一テーマでは項目名を統一し、変化のない評価済み項目も含め、表示マップと一致させてください。"
        "understandingは学習者が自分で示した理解を、誤解がある場合は低、部分的なら中、"
        "自力で正しく説明・応用できる場合は高と評価してください。入力文の難易度とは区別してください。"
        "証拠が不足する場合はnull、未評価の項目は省略し、雑談では上の空の形式を使ってください。"
        "研究室の研究に関する事実は提供された資料に基づき、資料にない内容は推測しないでください。"
    )


def main():
    system_prompt = load_skill_prompt()
    session_id = uuid.uuid4().hex
    print("BASE_URL =", os.getenv("LOCAL_LLM_BASE_URL"))
    embedder = PlamoEmbedder()

    client = OpenWebUIClient()

    llm = GPTStateLLM(
        model_name="openai/gpt-oss-120b",
        max_tokens=256,
    )
    state_tracker = LDSTStateTracker(llm)
    prompter = Prompter("ldst_custom")
    previous = {}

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
            previous = {}
            session_id = uuid.uuid4().hex
            print("対話履歴をリセットしました。\n")
            continue
        
        
        # ▼ 全体処理の開始時間
        t_all_start = time.perf_counter()

        # 🔍 LDSTによる対話状態要約
        state_prompt = state_tracker.get_prompt(query)
        state_prompt_formatted = prompter.generate_prompt(
            instruction=(
                "以下の対話履歴と現在の発話から、ユーザーの目的、興味、理解状況などを"
                "自然言語で簡潔に要約してください。"
            ),
            input=state_prompt,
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


        # 🧠 入力文そのものの難易度
        sentence_difficulty_score = estimate_sentence_difficulty(query, embedder)
        print(f"【入力文の難易度（ベクトル類似）】: {sentence_difficulty_score:.2f}")

        # 専門用語難易度
        ner_terms = extract_named_entities(query)
        specialized_vocab_difficulty = get_specialized_difficulty_for_terms(
            ner_terms, embedder
        )
        print(f"【専門語彙難易度】: {specialized_vocab_difficulty} 対象語: {ner_terms}")



        # 🔎 理解度分類用プロンプト
                # 🔎 理解度分類用プロンプト（文章難易度＋専門用語難易度のみ使用）
        difficulty_info = (
            f"文章難易度スコア（1〜3で高いほど難しい）: {sentence_difficulty_score:.2f}\n"
            f"専門語彙難易度（該当なしは0 / 1〜3で高いほど難しい）: {specialized_vocab_difficulty}\n"
        )
        difficulty_prompt = (
            f"{difficulty_info}\n\n"
            "以下のスコアは「ユーザーが入力した文章や用語の難しさ」を表しています。\n"
            "文章難易度スコアと専門語彙難易度だけを用いて、ユーザーの理解度を推定してください。\n"
            "\n"
            "・理解度: 低 → 文章難易度スコアが 1.5 以下 かつ 専門語彙難易度 = 0以上1以下\n"
            "            易しい表現のみを用いていると考えられる場合。\n"
            "・理解度: 高 → 文章難易度スコアが 2.4 より大きい、 または専門かつ語彙難易度が 2 以上\n"
            "            難しい文や専門用語を多く用いていると考えられる場合。\n"
            "・理解度: 中 → 上記「低」「高」に当てはまらない中間的なケース。\n"
            "\n"
            "文章難易度と専門語彙難易度は6:4で加重平均し、0~1なら低、1~2なら中、2~3なら高"
            "文章難易度スコアを専門語彙難易度よりやや重めに考慮しつつ、総合的に判断してください。\n"
            "出力は「理解度: 低/中/高」の1行のみ。"
        )


        difficulty_classification = llm.generate_state(difficulty_prompt).strip()
        print(f"理解度推定による理解度分類結果 → {difficulty_classification}")


        # ★単体理解度推定（LDSTは使わない）
        comprehension_level = estimate_comprehension_single_turn_llm(
            llm=llm,
            query=query,
            sentence_difficulty_score=sentence_difficulty_score,
            specialized_vocab_difficulty=specialized_vocab_difficulty,
        )
        print(f"GPTのみ: {comprehension_level}")

        match = re.search(r"理解度\s*[:]?\s*(低|中|高)", difficulty_classification)
        if match:
            comprehension_level = match.group(1)
        else:
            comprehension_level = "中"


        style_instruction = {
            "低": (
                "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で話してください。"
                "丁寧で親しみやすい口調で、会話のようにゆっくり説明してください。"
                "例えやたとえ話を使って、自然な会話になるように意識してください。"
            ),
            "中": (
                "専門用語を使う際は必ず軽い説明を加えたうえで、"
                "簡潔にわかりやすさを重視した説明を行ってください。"
                "論文の内容よりわかりやすく、難易度高と応答に違いが出るようにしてください"
            ),
            "高": (
                "専門家を想定。論文の記述をもとに、専門的かつ論理的な表現で詳細に解説する。"
            ),
        }[comprehension_level]

        # 🔐 LDST状態 + 理解度をログ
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

        # --- 階層RAG 検索 -------------------------
        query_embedding = embedder.encode(clarified_query)
        # 生RAG候補を少なめに取得
        raw_results = search_similar_hier(query_embedding, top_k=10)

        # 閾値フィルタ + 上位MAX_RESULTS
        results = [
            (c, s, m) for (c, s, m) in raw_results if s >= SIMILARITY_THRESHOLD
        ][:MAX_RESULTS]

        fixed_domain = None
        hier_info_text = ""

        if results:
            print("✅ 閾値通過チャンク:")
            for i, (content, score, meta) in enumerate(results, start=1):
                print(f"{i}. {content[:100]}...（類似度: {score:.2f}）\n")

            # --- 上位3チャンクの domain / level を集計 ---
            top_meta = [m for _, _, m in results[:3]]
            domains = [m.get("domain") for m in top_meta]
            levels = [m.get("level") for m in top_meta]

            # domain 集計（Noneは除く）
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

            # 表示用テキスト
            hier_lines = ["階層情報（上位チャンク）:"]
            for i, (dom, lvl) in enumerate(zip(domains, levels), start=1):
                hier_lines.append(f"  Top{i}: domain={dom}, level={lvl}")
            if fixed_domain:
                hier_lines.append(f"  → 選択されたdomain: {fixed_domain}")
            else:
                hier_lines.append("  → 選択されたdomain: (決定不可)")

            hier_info_text = "\n".join(hier_lines)
            print(hier_info_text)

            # state_log にも書いておく
            with open(
                os.path.join(STATE_LOG_DIR, "state_log.txt"),
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write(hier_info_text + "\n\n")

            # メタ情報（従来 + 階層情報）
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

            # 上位チャンク + 同一metadata_idのチャンクを取得
            top_chunks = [content for content, _, _ in results]

            related_chunks = []
            used_metadata_ids = set()
            for _, _, meta in results:
                mid = meta["metadata_id"]
                if mid not in used_metadata_ids:
                    all_chunks = get_chunks_by_metadata_id_hier(mid)
                    other_chunks = [c for c in all_chunks if c not in top_chunks]
                    related_chunks.extend(other_chunks)
                    used_metadata_ids.add(mid)

            # 合成チャンク（上位3 + 補足3件まで）
            context_chunks = top_chunks + related_chunks[:3]

            context = "\n".join(context_chunks)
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


        else:
            print("❌ 関連情報が見つかりませんでした。")
            context = f"【ユーザー状態】\n{state_summary}"
            context += f"\n\n【文難易度スコア】\n{sentence_difficulty_score:.2f}"
            context += f"\n\n【専門語彙難易度】\n{specialized_vocab_difficulty}"
            context += f"\n\n【応答スタイル指示】\n{style_instruction}"
            meta_info = None

            with open(
                os.path.join(STATE_LOG_DIR, "state_log.txt"),
                "a",
                encoding="utf-8",
            ) as log_file:
                log_file.write("階層情報（上位チャンクなし）\n\n")

        
        history = [
            {"role": role, "content": turn[role]}
            for turn in state_tracker.dialogue_history[-20:]
            for role in ("user", "assistant")
        ]
        user_content = (
            f"[前回の学習評価（参考データ）]\n{json.dumps(previous, ensure_ascii=False)}\n\n"
            f"[コンテキスト]\n{context}\n\n"
            f"[メタ情報]\n{meta_info or '(メタ情報なし)'}\n\n"
            f"[ユーザーの質問]\n{query}"
        )
        response = client.chat_completion(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": system_prompt},
                *history,
                {"role": "user", "content": user_content},
            ],
            max_tokens=2048,
            temperature=0.4,
            reasoning_effort="low",
        )
        response, topic, levels, understanding = parse_assessment(response)
        state_tracker.add_turn(query, response)
        previous = log_turn(
            session_id, len(state_tracker.dialogue_history), query, response,
            topic, levels, understanding, comprehension_level, previous,
        )
        print(f"アシスタント > {response}\n")


        t_all_end = time.perf_counter()
        elapsed_all = t_all_end - t_all_start
        print(f"[TIME] total turn: {elapsed_all:.3f} sec")


if __name__ == "__main__":
    main()
