#!/usr/bin/env python3
"""Run the complete two-database Perovskite RAG evaluation with one command.

The default mode is dry-run and never calls an LLM. External calls require the
explicit ``--execute`` flag. All PostgreSQL connections are read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import psycopg2
import requests
import torch
from ragchecker import RAGChecker, RAGResults
from ragchecker.metrics import all_metrics
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
SOURCE_QUESTIONS = ROOT / "evaluation/common_v2/all_64.json"
OUTPUT_DIR = ROOT / "evaluation/full_run"
DATABASES = ("Perovskite_db", "Perovskite_db_ja")
EXPECTED_COUNTS = {
    "Perovskite_db": {"metadata": 39, "documents": 3689},
    "Perovskite_db_ja": {"metadata": 16, "documents": 305},
}
MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "pfnet/plamo-embedding-1b"
EXPECTED_HOST = "spark.nu-tf-lab.jp"

# main_level_2.py と同じ検索条件
RAW_TOP_K = 10
SIMILARITY_THRESHOLD = 0.6
MAX_RESULTS = 3
MAX_RELATED_CHUNKS = 3
QUESTION_COUNT = 32


class RuntimeLimitReached(RuntimeError):
    pass


@dataclass
class Deadline:
    started: float
    max_seconds: int

    def check(self) -> None:
        if time.monotonic() - self.started >= self.max_seconds:
            raise RuntimeLimitReached("Maximum runtime reached; rerun the same command to resume")

    @property
    def remaining_seconds(self) -> int:
        return max(0, int(self.max_seconds - (time.monotonic() - self.started)))


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def db_connection(database: str):
    if database not in DATABASES:
        raise ValueError(f"Database is not allow-listed: {database}")
    conn = psycopg2.connect(
        host=os.getenv("PEROVSKITE_PG_HOST", "localhost"),
        port=int(os.getenv("PEROVSKITE_PG_PORT", "5432")),
        user=os.getenv("PEROVSKITE_PG_USER", "postgres"),
        password=os.environ["PEROVSKITE_PG_PASSWORD"],
        dbname=database,
    )
    conn.set_session(readonly=True, autocommit=True)
    return conn


def validate_databases() -> dict:
    report = {}
    for database in DATABASES:
        conn = db_connection(database)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT current_database()")
                if cur.fetchone()[0] != database:
                    raise RuntimeError("Connected to unexpected database")
                cur.execute("SELECT count(*) FROM metadata")
                metadata = cur.fetchone()[0]
                cur.execute("SELECT count(*) FROM documents")
                documents = cur.fetchone()[0]
                cur.execute(
                    "SELECT count(*) FROM (SELECT metadata_id,content FROM documents "
                    "GROUP BY metadata_id,content HAVING count(*)>1) duplicated"
                )
                duplicates = cur.fetchone()[0]
                cur.execute(
                    "SELECT min(vector_dims(embedding)),max(vector_dims(embedding)),"
                    "count(*) FILTER (WHERE embedding IS NULL) FROM documents"
                )
                min_dim, max_dim, null_vectors = cur.fetchone()
        finally:
            conn.close()
        expected = EXPECTED_COUNTS[database]
        valid = (
            metadata == expected["metadata"]
            and documents == expected["documents"]
            and duplicates == 0
            and min_dim == max_dim == 2048
            and null_vectors == 0
        )
        report[database] = {
            "metadata": metadata,
            "documents": documents,
            "duplicate_contents": duplicates,
            "embedding_dimensions": [min_dim, max_dim],
            "null_embeddings": null_vectors,
            "valid": valid,
        }
        if not valid:
            raise RuntimeError(f"Database preflight failed: {database}: {report[database]}")
    return report


def select_questions() -> list[dict]:
    source = json.loads(SOURCE_QUESTIONS.read_text(encoding="utf-8"))["results"]
    grouped: dict[str, list[dict]] = {}
    for item in source:
        grouped.setdefault(item["source_pdf"], []).append(item)
    if len(grouped) != 16 or any(len(items) != 4 for items in grouped.values()):
        raise RuntimeError("Expected four verified questions for each of 16 PDFs")
    selected = []
    for pdf_name in sorted(grouped, key=lambda name: int(Path(name).stem)):
        # 1問目は数値・構成系、2問目は説明系を優先した検証済みセット。
        for item in grouped[pdf_name][:2]:
            row = dict(item)
            row["evaluation_id"] = f"eval-{len(selected) + 1:03d}"
            selected.append(row)
    if len(selected) != QUESTION_COUNT:
        raise RuntimeError(f"Expected {QUESTION_COUNT} selected questions")
    return selected


class QueryEmbedder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(EMBEDDING_MODEL, trust_remote_code=True).to("cpu")
        self.model.eval()

    def encode(self, text: str) -> str:
        with torch.no_grad():
            values = self.model.encode_query([text], self.tokenizer).squeeze().to("cpu").tolist()
        if len(values) != 2048 or not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Query embedding must contain 2048 finite values")
        return "[" + ",".join(f"{float(value):.7f}" for value in values) + "]"


def retrieve(conn, vector: str) -> tuple[list[dict], list[dict]]:
    """Apply top10 -> similarity>=0.6 -> top3 -> related top3."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT d.id,d.content,d.metadata_id,m.pdf_name,m.title,
                   1-(d.embedding <=> %s::vector) AS similarity
              FROM documents d JOIN metadata m ON m.id=d.metadata_id
             WHERE d.embedding IS NOT NULL
             ORDER BY d.embedding <=> %s::vector LIMIT %s
            """,
            (vector, vector, RAW_TOP_K),
        )
        raw = [
            {"doc_id": str(r[0]), "text": r[1], "metadata_id": r[2], "pdf_name": r[3],
             "title": r[4], "similarity": float(r[5]), "context_type": "top"}
            for r in cur.fetchall()
        ]
    top = [row for row in raw if row["similarity"] >= SIMILARITY_THRESHOLD][:MAX_RESULTS]
    top_ids = {int(row["doc_id"]) for row in top}
    related = []
    seen_metadata = set()
    with conn.cursor() as cur:
        for row in top:
            metadata_id = row["metadata_id"]
            if metadata_id in seen_metadata:
                continue
            seen_metadata.add(metadata_id)
            cur.execute(
                """SELECT d.id,d.content,m.pdf_name,m.title
                     FROM documents d JOIN metadata m ON m.id=d.metadata_id
                    WHERE d.metadata_id=%s ORDER BY d.id""",
                (metadata_id,),
            )
            for doc_id, content, pdf_name, title in cur.fetchall():
                if doc_id in top_ids:
                    continue
                related.append({"doc_id": str(doc_id), "text": content,
                                "metadata_id": metadata_id, "pdf_name": pdf_name,
                                "title": title, "similarity": None,
                                "context_type": "related"})
                if len(related) >= MAX_RELATED_CHUNKS:
                    break
            if len(related) >= MAX_RELATED_CHUNKS:
                break
    return raw, top + related[:MAX_RELATED_CHUNKS]


def llm_call(base_url: str, api_key: str, messages: list[dict], max_tokens: int,
             deadline: Deadline) -> str:
    deadline.check()
    timeout = max(10, min(240, deadline.remaining_seconds))
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": MODEL, "messages": messages, "temperature": 0,
              "max_tokens": max_tokens, "reasoning_effort": "low", "stream": False},
        timeout=timeout,
    )
    response.raise_for_status()
    deadline.check()
    content = response.json()["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LLM returned an empty response")
    return content.strip()


def generate_answer(base_url: str, api_key: str, question: str, contexts: list[dict],
                    deadline: Deadline) -> str:
    evidence = "\n\n".join(
        f"[{index}] PDF={row['pdf_name']} type={row['context_type']}\n{row['text']}"
        for index, row in enumerate(contexts, 1)
    )
    return llm_call(
        base_url, api_key,
        [
            {"role": "system", "content": (
                "提示された検索資料だけを根拠に日本語で簡潔かつ正確に答えてください。"
                "資料だけでは答えられない場合は、根拠不足と明記してください。"
            )},
            {"role": "user", "content": f"質問:\n{question}\n\n検索資料:\n{evidence}"},
        ],
        512, deadline,
    )


def run_database(database: str, questions: list[dict], vectors: dict[str, str],
                 base_url: str, api_key: str, deadline: Deadline) -> Path:
    scope = "all" if database == "Perovskite_db" else "ja"
    path = OUTPUT_DIR / scope / "rag_results.json"
    completed = {}
    if path.exists():
        completed = {row["query_id"]: row for row in json.loads(path.read_text(encoding="utf-8"))["results"]}
    conn = db_connection(database)
    try:
        for item in questions:
            deadline.check()
            query_id = item["evaluation_id"]
            if query_id in completed and completed[query_id].get("response"):
                continue
            raw, contexts = retrieve(conn, vectors[query_id])
            started = time.perf_counter()
            response = generate_answer(base_url, api_key, item["query"], contexts, deadline)
            completed[query_id] = {
                "query_id": query_id,
                "original_query_id": item["query_id"],
                "query": item["query"],
                "gt_answer": item["gt_answer"],
                "source_pdf": item["source_pdf"],
                "response": response,
                "raw_top_10": raw,
                "retrieved_context": contexts,
                "generation_seconds": round(time.perf_counter() - started, 3),
            }
            ordered = [completed[q["evaluation_id"]] for q in questions if q["evaluation_id"] in completed]
            atomic_json(path, {"database": database, "results": ordered})
    finally:
        conn.close()
    return path


def ragchecker_input(path: Path) -> RAGResults:
    source = json.loads(path.read_text(encoding="utf-8"))
    rows = [{
        "query_id": row["query_id"], "query": row["query"],
        "gt_answer": row["gt_answer"], "response": row["response"],
        "retrieved_context": [
            {"doc_id": context["doc_id"], "text": context["text"]}
            for context in row["retrieved_context"]
        ],
    } for row in source["results"]]
    return RAGResults.from_json(json.dumps({"results": rows}, ensure_ascii=False))


def run_ragchecker(rag_path: Path, output: Path, base_url: str, api_key: str,
                   deadline: Deadline, workers: int) -> None:
    if output.exists():
        results = RAGResults.from_json(output.read_text(encoding="utf-8"))
    else:
        results = ragchecker_input(rag_path)

    def one(prompt) -> str:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        return llm_call(base_url, api_key, messages, 1400, deadline)

    def approved_api(prompts):
        deadline.check()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, prompts))

    evaluator = RAGChecker(
        extractor_name=MODEL, checker_name=MODEL,
        batch_size_extractor=8, batch_size_checker=8,
        joint_check=True, joint_check_num=5,
        custom_llm_api_func=approved_api,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    evaluator.evaluate(results, all_metrics, save_path=str(output))
    output.write_text(results.to_json(indent=2, ensure_ascii=False), encoding="utf-8")


def retrieval_metrics(rag_path: Path) -> dict:
    rows = json.loads(rag_path.read_text(encoding="utf-8"))["results"]
    reciprocal = []
    context_counts = []
    for row in rows:
        ranked = row["raw_top_10"]
        rank = next((i for i, context in enumerate(ranked, 1)
                     if context["pdf_name"] == row["source_pdf"]), None)
        reciprocal.append(0 if rank is None else 1 / rank)
        context_counts.append(len(row["retrieved_context"]))
    return {
        "questions": len(rows),
        "document_hit_at_1": sum(value == 1 for value in reciprocal) / len(rows),
        "document_hit_at_3": sum(value >= 1 / 3 for value in reciprocal) / len(rows),
        "document_hit_at_10": sum(value > 0 for value in reciprocal) / len(rows),
        "mrr": sum(reciprocal) / len(rows),
        "mean_context_count": sum(context_counts) / len(context_counts),
    }


def write_comparison(paths: dict[str, Path]) -> None:
    report = {database: {"retrieval": retrieval_metrics(path)} for database, path in paths.items()}
    for database in DATABASES:
        scope = "all" if database == "Perovskite_db" else "ja"
        checker_path = OUTPUT_DIR / scope / "ragchecker_results.json"
        if checker_path.exists():
            report[database]["ragchecker"] = json.loads(checker_path.read_text(encoding="utf-8")).get("metrics", {})
    atomic_json(OUTPUT_DIR / "comparison.json", report)

    with (OUTPUT_DIR / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["database", "metric", "value"])
        for database, sections in report.items():
            for section, values in sections.items():
                for metric, value in values.items():
                    if not isinstance(value, dict):
                        writer.writerow([database, f"{section}.{metric}", value])
    lines = ["# Perovskite RAG evaluation", "",
             f"- Questions: {QUESTION_COUNT}",
             f"- Retrieval: raw top {RAW_TOP_K}, similarity >= {SIMILARITY_THRESHOLD}, "
             f"top {MAX_RESULTS} + related {MAX_RELATED_CHUNKS}", ""]
    for database, sections in report.items():
        lines.extend([f"## {database}", "", "```json",
                      json.dumps(sections, ensure_ascii=False, indent=2), "```", ""])
    (OUTPUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Allow approved external LLM calls")
    mode.add_argument("--dry-run", action="store_true", help="Validate and print the plan only")
    parser.add_argument("--max-runtime-hours", type=float, default=5.5)
    parser.add_argument("--ragchecker-workers", type=int, default=4)
    parser.add_argument("--base-url", default=os.getenv("LOCAL_LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("LOCAL_LLM_API_KEY", ""))
    args = parser.parse_args()
    execute = bool(args.execute)
    deadline = Deadline(time.monotonic(), int(args.max_runtime_hours * 3600))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    preflight = validate_databases()
    questions = select_questions()
    atomic_json(OUTPUT_DIR / "selected_questions_32.json", {"results": questions})
    plan = {
        "execute": execute, "questions": len(questions), "databases": list(DATABASES),
        "total_answers": len(questions) * len(DATABASES),
        "retrieval": {"raw_top_k": RAW_TOP_K, "similarity_threshold": SIMILARITY_THRESHOLD,
                      "max_results": MAX_RESULTS, "max_related_chunks": MAX_RELATED_CHUNKS},
        "max_runtime_hours": args.max_runtime_hours,
        "model": MODEL if execute else "not called in dry-run",
        "database_preflight": preflight,
    }
    atomic_json(OUTPUT_DIR / "run_plan.json", plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not execute:
        print("DRY RUN: no embedding model, answer LLM, or RAGChecker was executed.")
        return
    if EXPECTED_HOST not in args.base_url:
        raise SystemExit(f"Only the approved host {EXPECTED_HOST} is allowed")
    if not args.api_key:
        raise SystemExit("LOCAL_LLM_API_KEY is required")

    try:
        embedder = QueryEmbedder()
        vectors = {}
        for item in questions:
            deadline.check()
            vectors[item["evaluation_id"]] = embedder.encode(item["query"])
        rag_paths = {}
        for database in DATABASES:
            rag_paths[database] = run_database(
                database, questions, vectors, args.base_url, args.api_key, deadline
            )
        for database in DATABASES:
            scope = "all" if database == "Perovskite_db" else "ja"
            run_ragchecker(
                rag_paths[database], OUTPUT_DIR / scope / "ragchecker_results.json",
                args.base_url, args.api_key, deadline, args.ragchecker_workers,
            )
        write_comparison(rag_paths)
    except RuntimeLimitReached as exc:
        print(str(exc))
        print("Progress was checkpointed. Rerun the same command to resume.")
        raise SystemExit(75)


if __name__ == "__main__":
    main()
