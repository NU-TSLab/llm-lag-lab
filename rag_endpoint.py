from __future__ import annotations

import ast
import datetime
import json
import os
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


load_dotenv(Path(__file__).parent / ".env")

HIER_RAG_CONNECTION_STRING = os.getenv(
    "HIER_RAG_CONNECTION_STRING",
    "postgresql://postgres:<DB_PASSWORD>@localhost:5432/ragdb_hier",
)

DEFAULT_HOST = os.getenv("RAG_ENDPOINT_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.getenv("RAG_ENDPOINT_PORT", "60046"))
DEFAULT_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.6"))
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "10"))
DEFAULT_MAX_RESULTS = int(os.getenv("RAG_MAX_RESULTS", "3"))
DEFAULT_RELATED_LIMIT = int(os.getenv("RAG_RELATED_LIMIT", "3"))


embedder = PlamoEmbedder()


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


def search_similar_hier(embedding: list[float], top_k: int = DEFAULT_TOP_K):
    """
    ragdb_hier.documents + metadata を対象にした階層メタデータ付きベクトル検索。
    返り値: [(content, similarity, meta_dict), ...]
    """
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
        similarity = F.cosine_similarity(query_tensor, emb_tensor).item()
        meta = {
            "metadata_id": mid,
            "title": title,
            "author": author,
            "affiliation": affiliation,
            "publication_date": json_safe(pub_date),
            "domain": domain,
            "level": level,
        }
        results.append((content, similarity, meta))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def get_chunks_by_metadata_id_hier(metadata_id: int) -> list[str]:
    """
    ragdb_hier.documents から、指定 metadata_id の全チャンク本文を返す。
    """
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

    fixed_domain = None
    valid_domains = [domain for domain in domains if domain]
    if valid_domains:
        freq = Counter(valid_domains)
        best_count = max(freq.values())
        candidates = [domain for domain, count in freq.items() if count == best_count]
        top1_domain = domains[0]
        fixed_domain = (
            candidates[0]
            if len(candidates) == 1
            else top1_domain if top1_domain in candidates else candidates[0]
        )

    lines = ["階層情報（上位チャンク）:"]
    for i, (domain, level) in enumerate(zip(domains, levels), start=1):
        lines.append(f"  Top{i}: domain={domain}, level={level}")
    if fixed_domain:
        lines.append(f"  -> selected_domain: {fixed_domain}")
    else:
        lines.append("  -> selected_domain: (unknown)")

    return fixed_domain, "\n".join(lines)


def run_rag_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    max_results: int = DEFAULT_MAX_RESULTS,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    related_limit: int = DEFAULT_RELATED_LIMIT,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    t_step = time.perf_counter()
    query_embedding = embedder.encode(query)
    timings["embedding"] = time.perf_counter() - t_step

    t_step = time.perf_counter()
    raw_results = search_similar_hier(query_embedding, top_k=top_k)
    filtered_results = [
        (content, score, meta)
        for content, score, meta in raw_results
        if score >= similarity_threshold
    ][:max_results]
    timings["vector_search"] = time.perf_counter() - t_step

    if filtered_results:
        fixed_domain, hierarchy_text = build_hierarchy_summary(filtered_results)
    else:
        fixed_domain, hierarchy_text = None, "階層情報（上位チャンクなし）"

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
        "parameters": {
            "top_k": top_k,
            "max_results": max_results,
            "similarity_threshold": similarity_threshold,
            "related_limit": related_limit,
        },
        "selected_domain": fixed_domain,
        "hierarchy": hierarchy_text,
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
    }


class RagHandler(BaseHTTPRequestHandler):
    def send_json(self, status_code: int, payload: dict[str, Any]):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
            return
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/rag":
            self.send_json(404, {"error": "not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body) if body else {}
        except Exception as exc:
            self.send_json(400, {"error": f"invalid json: {exc}"})
            return

        query = str(data.get("query") or data.get("input") or "").strip()
        if not query:
            self.send_json(400, {"error": "query is empty"})
            return

        try:
            response = run_rag_search(
                query=query,
                top_k=int(data.get("top_k", DEFAULT_TOP_K)),
                max_results=int(data.get("max_results", DEFAULT_MAX_RESULTS)),
                similarity_threshold=float(
                    data.get("similarity_threshold", DEFAULT_SIMILARITY_THRESHOLD)
                ),
                related_limit=int(data.get("related_limit", DEFAULT_RELATED_LIMIT)),
            )
        except Exception as exc:
            self.send_json(500, {"error": str(exc)})
            return

        self.send_json(200, response)

    def log_message(self, fmt, *args):
        print(f"[RAG] {self.address_string()} - {fmt % args}")


def main():
    server = ThreadingHTTPServer((DEFAULT_HOST, DEFAULT_PORT), RagHandler)
    print(f"RAG endpoint is running on http://localhost:{DEFAULT_PORT}/rag")
    print(f"Health check: http://localhost:{DEFAULT_PORT}/health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping RAG endpoint...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
