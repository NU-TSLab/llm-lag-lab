from __future__ import annotations

import ast
import datetime
import json
import os
import re
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import psycopg2
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from embedding_utils import PlamoEmbedder
from response_generator_oss import GPTResponder
from specialized_utils import (
    extract_named_entities,
    get_specialized_difficulty_for_terms,
    vec_literal,
)


load_dotenv(Path(__file__).parent / ".env", override=True)

RAGDB_CONNECTION_STRING = os.getenv(
    "RAGDB_CONNECTION_STRING",
    "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb",
)
HIER_RAG_CONNECTION_STRING = os.getenv(
    "HIER_RAG_CONNECTION_STRING",
    "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb_hier",
)

HOST = os.getenv("RAG_APP_HOST", "0.0.0.0")
PORT = int(os.getenv("RAG_APP_PORT", "60047"))
SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.6"))
TOP_K = int(os.getenv("RAG_TOP_K", "10"))
MAX_RESULTS = int(os.getenv("RAG_MAX_RESULTS", "3"))
RELATED_LIMIT = int(os.getenv("RAG_RELATED_LIMIT", "2"))
RESPONSE_MODEL = os.getenv("RAG_RESPONSE_MODEL", "openai/gpt-oss-120b")
RESPONSE_MAX_TOKENS = int(os.getenv("RAG_RESPONSE_MAX_TOKENS", "600"))
HISTORY_MAX_TURNS = int(os.getenv("RAG_HISTORY_MAX_TURNS", "10"))
# history がある時、最新発話を文脈込みの単独質問へ書き換えてから検索する。
# 1リクエストにつきLLM呼び出しが1回増えるため、レイテンシ重視なら "0" で無効化。
QUERY_REWRITE_ENABLED = os.getenv("RAG_QUERY_REWRITE", "1").lower() not in ("0", "false", "no")

# --- 雑談モード -------------------------------------------------------------
# DBに該当資料が無い発話（あいさつ・世間話・研究外の話題）でも、資料を無理やり
# 根拠にせず普通の会話として返す。"0" で従来どおり常にRAG回答になる。
CHAT_FALLBACK_ENABLED = os.getenv("RAG_CHAT_FALLBACK", "1").lower() not in ("0", "false", "no")
# 上位1件の類似度がこの値未満なら「資料に該当なし＝雑談」とみなす。
# SIMILARITY_THRESHOLD(0.6) は雑談でも超えてしまうため、別の基準が要る。
# 現DBでの実測: 雑談・研究外の話題 0.55-0.61 / 研究質問 0.65-0.77。
# 既定値はその谷（0.63）。上げると雑談寄り、下げるとRAG寄りになる。
CHAT_SCORE_THRESHOLD = float(os.getenv("RAG_CHAT_SCORE_THRESHOLD", "0.63"))
# 明らかなあいさつ・相づちは、埋め込みも検索もせず即答する際の文字数上限。
SMALLTALK_MAX_CHARS = int(os.getenv("RAG_SMALLTALK_MAX_CHARS", "25"))

# 検索前に雑談と断定してよい表現。誤爆すると答えられる質問まで雑談扱いになるため、
# 「短い」かつ「研究語を含まない」発話にしか適用しない（下の is_smalltalk 参照）。
SMALLTALK_PATTERN = re.compile(
    r"(こんにちは|こんにちわ|こんばんは|こんばんわ|おはよう|やあ|やっほ|はじめまして|"
    r"ありがと|どうも|よろしく|さようなら|さよなら|バイバイ|ばいばい|またね|じゃあね|"
    r"なるほど|すごい|すご[ーい]|おつかれ|お疲れ|元気|げんき|調子|"
    r"名前|自己紹介|誰|だれ|何者|天気|暑い|寒い|眠い|お腹|趣味)"
)
# これらを含む発話は短くても検索に回す（雑談パターンと共起しても資料側を優先）。
RAG_TOPIC_PATTERN = re.compile(
    r"(研究|論文|実験|手法|検証|データ|鉄道|電車|線路|交通|運転|渋滞|脳波|EEG|NIRS|ブレイン|"
    r"画像|映像|安全|事故|ヒヤリ|センサ|解析|学習|モデル|精度|被験者)"
)


embedder = PlamoEmbedder()
responder = GPTResponder(
    model_name=RESPONSE_MODEL,
    max_tokens=RESPONSE_MAX_TOKENS,
    history_max_turns=HISTORY_MAX_TURNS,
)


def json_safe(value: Any) -> Any:
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


def parse_embedding(value: Any) -> list[float]:
    if isinstance(value, (list, tuple)):
        return [float(x) for x in value]
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (list, tuple)):
            return [float(x) for x in parsed]
    raise ValueError(f"unsupported embedding type: {type(value).__name__}")


def estimate_sentence_difficulty(text: str, top_k: int = 5) -> float:
    vec = embedder.encode(text)

    conn = psycopg2.connect(RAGDB_CONNECTION_STRING)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT difficulty
            FROM sentence_difficulty
            WHERE vector IS NOT NULL
            ORDER BY vector <-> %s::vector
            LIMIT %s;
            """,
            (vec_literal(vec), top_k),
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return 0.0
    return sum(row[0] for row in rows) / len(rows)


def search_similar_hier(embedding: list[float], top_k: int = TOP_K):
    conn = psycopg2.connect(HIER_RAG_CONNECTION_STRING)
    try:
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
    finally:
        conn.close()

    results = []
    query_tensor = torch.tensor(embedding, device="cpu").unsqueeze(0)

    for content, emb, domain, level, mid, title, author, affiliation, pub_date in rows:
        emb_tensor = torch.tensor(parse_embedding(emb), device="cpu").unsqueeze(0)
        score = F.cosine_similarity(query_tensor, emb_tensor).item()
        meta = {
            "metadata_id": mid,
            "title": title,
            "author": author,
            "affiliation": affiliation,
            "publication_date": json_safe(pub_date),
            "domain": domain,
            "level": level,
        }
        results.append((content, score, meta))

    results.sort(key=lambda item: item[1], reverse=True)
    return results[:top_k]


def get_chunks_by_metadata_id_hier(metadata_id: int) -> list[str]:
    conn = psycopg2.connect(HIER_RAG_CONNECTION_STRING)
    try:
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
        return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


def build_hierarchy_summary(results) -> tuple[str | None, str]:
    top_meta = [meta for _, _, meta in results[:3]]
    domains = [meta.get("domain") for meta in top_meta]
    levels = [meta.get("level") for meta in top_meta]

    selected_domain = None
    valid_domains = [domain for domain in domains if domain]
    if valid_domains:
        freq = Counter(valid_domains)
        best_count = max(freq.values())
        candidates = [domain for domain, count in freq.items() if count == best_count]
        top1_domain = domains[0]
        selected_domain = (
            candidates[0]
            if len(candidates) == 1
            else top1_domain if top1_domain in candidates else candidates[0]
        )

    lines = ["階層情報（上位チャンク）:"]
    for i, (domain, level) in enumerate(zip(domains, levels), start=1):
        lines.append(f"  Top{i}: domain={domain}, level={level}")
    lines.append(f"  -> selected_domain: {selected_domain or '(unknown)'}")
    return selected_domain, "\n".join(lines)


def normalize_level_value(level: Any) -> float:
    if level is None:
        return 0.0
    if isinstance(level, (int, float)):
        return float(level)

    text = str(level).strip().lower()
    mapping = {
        "low": 1.0,
        "basic": 1.0,
        "beginner": 1.0,
        "初級": 1.0,
        "低": 1.0,
        "middle": 2.0,
        "medium": 2.0,
        "intermediate": 2.0,
        "中級": 2.0,
        "中": 2.0,
        "high": 3.0,
        "advanced": 3.0,
        "expert": 3.0,
        "上級": 3.0,
        "高": 3.0,
    }
    if text in mapping:
        return mapping[text]

    try:
        return float(text)
    except ValueError:
        return 0.0


def classify_comprehension(
    sentence_difficulty_score: float,
    specialized_vocab_difficulty: float,
    rag_results,
) -> tuple[str, dict[str, Any]]:
    rag_levels = [
        normalize_level_value(meta.get("level"))
        for _, _, meta in rag_results
        if meta.get("level") is not None
    ]
    rag_level_score = sum(rag_levels) / len(rag_levels) if rag_levels else 0.0
    top_score = rag_results[0][1] if rag_results else 0.0

    if (
        sentence_difficulty_score > 2.4
        or specialized_vocab_difficulty >= 2
        or (top_score >= 0.75 and rag_level_score >= 2.5)
    ):
        level = "高"
    elif (
        sentence_difficulty_score <= 1.5
        and specialized_vocab_difficulty <= 1
        and rag_level_score < 2.5
    ):
        level = "低"
    else:
        level = "中"

    features = {
        "sentence_difficulty_score": sentence_difficulty_score,
        "specialized_vocab_difficulty": specialized_vocab_difficulty,
        "rag_level_score": rag_level_score,
        "top_similarity": top_score,
    }
    return level, features


def style_instruction_for(level: str) -> str:
    return {
        "低": (
            "専門用語を使わず、小学生にもわかるように、とてもやさしい言葉で説明してください。"
            "回答は2文以内、最大120文字程度にしてください。"
        ),
        "中": (
            "専門用語を使う際は短い説明を添えて、簡潔にわかりやすく説明してください。"
            "回答は2文以内、最大150文字程度にしてください。"
        ),
        "高": (
            "専門家を想定し、論文の記述をもとに専門的かつ論理的に説明してください。"
            "回答は3文以内、最大220文字程度にしてください。"
        ),
    }.get(level, "簡潔にわかりやすく説明してください。")


def is_smalltalk(query: str) -> bool:
    """検索するまでもない雑談かどうかを、埋め込みを使わずに判定する。
    ここで True になると RAG 検索（埋め込み＋全チャンク走査、実測3秒前後）と
    理解度推定（同5秒前後）を丸ごと省けるため、あいさつの応答が体感で速くなる。
    判定を外した場合も、検索後の類似度チェック側で雑談モードに落ちる。"""
    text = query.strip()
    if not text or len(text) > SMALLTALK_MAX_CHARS:
        return False
    if RAG_TOPIC_PATTERN.search(text):
        return False
    return bool(SMALLTALK_PATTERN.search(text))


def run_rag_search(
    query: str,
    top_k: int = TOP_K,
    max_results: int = MAX_RESULTS,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    related_limit: int = RELATED_LIMIT,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    t_step = time.perf_counter()
    query_embedding = embedder.encode(query)
    timings["embedding"] = time.perf_counter() - t_step

    t_step = time.perf_counter()
    raw_results = search_similar_hier(query_embedding, top_k=top_k)
    # 閾値で落とす前の最高スコア。雑談判定（CHAT_SCORE_THRESHOLD）に使う。
    top_similarity = raw_results[0][1] if raw_results else 0.0
    filtered_results = [
        (content, score, meta)
        for content, score, meta in raw_results
        if score >= similarity_threshold
    ][:max_results]
    timings["vector_search"] = time.perf_counter() - t_step

    if filtered_results:
        selected_domain, hierarchy = build_hierarchy_summary(filtered_results)
    else:
        selected_domain, hierarchy = None, "階層情報（上位チャンクなし）"

    t_step = time.perf_counter()
    top_chunks = [content for content, _, _ in filtered_results]
    related_chunks: list[str] = []
    used_metadata_ids = set()
    for _, _, meta in filtered_results:
        metadata_id = meta["metadata_id"]
        if metadata_id in used_metadata_ids:
            continue
        all_chunks = get_chunks_by_metadata_id_hier(metadata_id)
        related_chunks.extend([chunk for chunk in all_chunks if chunk not in top_chunks])
        used_metadata_ids.add(metadata_id)

    context_chunks = top_chunks + related_chunks[:related_limit]
    timings["related_chunks"] = time.perf_counter() - t_step
    timings["total"] = time.perf_counter() - t_all

    return {
        "query": query,
        "selected_domain": selected_domain,
        "hierarchy": hierarchy,
        "top_similarity": top_similarity,
        "results": [
            {
                "rank": i,
                "score": score,
                "content": content,
                "metadata": meta,
            }
            for i, (content, score, meta) in enumerate(filtered_results, start=1)
        ],
        "top_chunks": top_chunks,
        "related_chunks": related_chunks[:related_limit],
        "context_chunks": context_chunks,
        "context": "\n".join(context_chunks),
        "timings": timings,
        "_internal_results": filtered_results,
    }


def estimate_comprehension(query: str, rag_payload: dict[str, Any] | None = None):
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    if rag_payload is None:
        rag_payload = run_rag_search(query)

    internal_results = rag_payload.get("_internal_results")
    if internal_results is None:
        internal_results = [
            (item["content"], item["score"], item["metadata"])
            for item in rag_payload.get("results", [])
        ]

    t_step = time.perf_counter()
    sentence_score = estimate_sentence_difficulty(query)
    timings["sentence_difficulty"] = time.perf_counter() - t_step

    t_step = time.perf_counter()
    terms = extract_named_entities(query)
    vocab_score = get_specialized_difficulty_for_terms(terms, embedder)
    timings["specialized_vocab_difficulty"] = time.perf_counter() - t_step

    t_step = time.perf_counter()
    level, features = classify_comprehension(
        sentence_difficulty_score=sentence_score,
        specialized_vocab_difficulty=vocab_score,
        rag_results=internal_results,
    )
    timings["classification"] = time.perf_counter() - t_step
    timings["total"] = time.perf_counter() - t_all

    return {
        "query": query,
        "comprehension": level,
        "terms": terms,
        "features": features,
        "timings": timings,
    }


def empty_rag_payload(query: str) -> dict[str, Any]:
    """検索を実行しなかった場合でも /query のレスポンス構造を変えないための空payload。"""
    return {
        "query": query,
        "selected_domain": None,
        "hierarchy": "階層情報（雑談モードのため検索なし）",
        "top_similarity": 0.0,
        "results": [],
        "top_chunks": [],
        "related_chunks": [],
        "context_chunks": [],
        "context": "",
        "timings": {},
    }


def skipped_comprehension(query: str) -> dict[str, Any]:
    """雑談モードでは理解度推定を省く。難易度もRAG階層も回答に効かないうえ、
    DB照会と固有表現抽出で数秒かかるため。キーは従来どおり残す。"""
    return {
        "query": query,
        "comprehension": "中",
        "terms": [],
        "features": {},
        "skipped": True,
        "timings": {},
    }


def build_chat_response(
    query: str,
    history: list | None,
    reason: str,
    t_all: float,
    timings: dict[str, float],
    rag_payload: dict[str, Any] | None = None,
    search_query: str | None = None,
    rewritten_query: str | None = None,
) -> dict[str, Any]:
    """資料に頼らない通常会話としての応答を組み立てる。
    reason は "smalltalk"（検索前に判定）か "low_similarity"（検索したが該当なし）。"""
    if rag_payload is None:
        rag_payload = empty_rag_payload(query)
    rag_payload.pop("_internal_results", None)

    top_similarity = rag_payload.get("top_similarity", 0.0)
    meta_info = (
        f"mode: chat\nreason: {reason}\ntop_similarity: {top_similarity:.3f}"
    )
    print(f"[CHAT] reason={reason} top_similarity={top_similarity:.3f} query='{query}'")

    t_step = time.perf_counter()
    output = responder.generate_chat(query, history=history, meta_info=meta_info)
    timings["response_generation"] = time.perf_counter() - t_step
    timings["total"] = time.perf_counter() - t_all

    return {
        "query": query,
        "search_query": search_query or query,
        "rewritten_query": rewritten_query,
        "output": output,
        "mode": "chat",
        "chat_reason": reason,
        "state": {
            "selected_domain": None,
            "comprehension": "中",
            "mode": "chat",
        },
        "rag": rag_payload,
        "comprehension": skipped_comprehension(query),
        "timings": timings,
    }


def build_response(query: str, history: list | None = None):
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    # あいさつ・相づちなど、検索するまでもない発話は先に雑談モードへ流す。
    if CHAT_FALLBACK_ENABLED and is_smalltalk(query):
        return build_chat_response(
            query, history, reason="smalltalk", t_all=t_all, timings=timings
        )

    # ★ドメイン判定・検索には、会話履歴そのものを連結したテキストは使わない。
    #   （あいさつや過去発話が混ざるとドメイン分類が乱れ、本来ある資料を
    #    「ない」と誤答するため）。代わりに history がある場合のみ、最新発話を
    #   文脈込みの「単独で意味が通る検索質問文」へ書き換えて検索に使う。
    #   書き換えに失敗・無効化時は元の query をそのまま使う（後方互換）。
    search_query = query
    rewritten_query = None
    if QUERY_REWRITE_ENABLED and history:
        t_step = time.perf_counter()
        rewritten_query = responder.rewrite_query(query, history)
        timings["query_rewrite"] = time.perf_counter() - t_step
        if rewritten_query:
            search_query = rewritten_query
            print(f"[REWRITE] '{query}' -> '{rewritten_query}'")

    t_step = time.perf_counter()
    rag_payload = run_rag_search(search_query)
    timings["rag_search"] = time.perf_counter() - t_step

    # 検索はしたが十分に近い資料が無い＝DBの守備範囲外の話題。
    # 無関係なチャンクを根拠に答えると「表からは判断できません」のような
    # 不自然な返答になるため、コンテキスト無しの通常会話に切り替える。
    if CHAT_FALLBACK_ENABLED and (
        not rag_payload["context_chunks"]
        or rag_payload["top_similarity"] < CHAT_SCORE_THRESHOLD
    ):
        return build_chat_response(
            query,
            history,
            reason="low_similarity",
            t_all=t_all,
            timings=timings,
            rag_payload=rag_payload,
            search_query=search_query,
            rewritten_query=rewritten_query,
        )

    # 理解度（難易度・用語抽出）はユーザーの実際の発話に基づける方が自然なため、
    # 元の query を使う。検索結果由来の指標は書き換え後の検索結果を反映する。
    t_step = time.perf_counter()
    comprehension_payload = estimate_comprehension(query, rag_payload)
    timings["comprehension"] = time.perf_counter() - t_step

    level = comprehension_payload["comprehension"]
    context = rag_payload["context"]
    context += f"\n\n【RAG階層情報】\n{rag_payload['hierarchy']}"
    context += f"\n\n【理解度】\n{level}"
    context += f"\n\n【応答スタイル指示】\n{style_instruction_for(level)}"

    meta_info = (
        f"selected_domain: {rag_payload['selected_domain']}\n"
        f"comprehension: {level}\n"
        f"features: {json.dumps(comprehension_payload['features'], ensure_ascii=False)}"
    )

    # 回答生成にのみ history を渡す（文脈・言い回しの維持用）。
    t_step = time.perf_counter()
    output = responder.generate(context, query, meta_info, history=history)
    timings["response_generation"] = time.perf_counter() - t_step
    timings["total"] = time.perf_counter() - t_all

    rag_payload.pop("_internal_results", None)
    return {
        "query": query,
        "search_query": search_query,       # 実際に検索に使ったクエリ
        "rewritten_query": rewritten_query, # 書き換えが行われた場合のみ非None
        "output": output,
        "mode": "rag",
        "chat_reason": None,
        "state": {
            "selected_domain": rag_payload["selected_domain"],
            "comprehension": level,
            "mode": "rag",
        },
        "rag": rag_payload,
        "comprehension": comprehension_payload,
        "timings": timings,
    }


class Handler(BaseHTTPRequestHandler):
    def _headers(self, status_code: int, content_length: int):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(content_length))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def send_json(self, status_code: int, payload: dict[str, Any]):
        payload.pop("_internal_results", None)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._headers(status_code, len(body))
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._headers(204, 0)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
            return
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(raw_body) if raw_body else {}
        except Exception as exc:
            self.send_json(400, {"error": f"invalid json: {exc}"})
            return

        query = str(data.get("query") or data.get("input") or "").strip()
        if not query:
            self.send_json(400, {"error": "query is empty"})
            return

        try:
            if self.path == "/rag/search":
                payload = run_rag_search(
                    query=query,
                    top_k=int(data.get("top_k", TOP_K)),
                    max_results=int(data.get("max_results", MAX_RESULTS)),
                    similarity_threshold=float(
                        data.get("similarity_threshold", SIMILARITY_THRESHOLD)
                    ),
                    related_limit=int(data.get("related_limit", RELATED_LIMIT)),
                )
                self.send_json(200, payload)
                return

            if self.path == "/comprehension/estimate":
                self.send_json(200, estimate_comprehension(query))
                return

            if self.path in {"/rag/respond", "/query"}:
                # history は任意。配列以外（None含む）はそのまま渡し、
                # build_response 側 / GPTResponder 側で正規化・無視する。
                history = data.get("history")
                self.send_json(200, build_response(query, history=history))
                return

            self.send_json(404, {"error": "not found"})
        except Exception as exc:
            self.send_json(500, {"error": str(exc)})

    def log_message(self, fmt, *args):
        print(f"[RAG-APP] {self.address_string()} - {fmt % args}")


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"RAG app endpoint is running on http://localhost:{PORT}")
    print("  GET  /health")
    print("  POST /rag/search")
    print("  POST /comprehension/estimate")
    print("  POST /rag/respond")
    print("  POST /query  (oc-mujinka compatible)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping RAG app endpoint...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
