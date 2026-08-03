#!/usr/bin/env python3
"""Build hierarchy metadata in the independently cloned Perovskite_hier_DB.

The source databases are never opened by this program.  All SQL writes are
restricted to TARGET_DATABASE.  Existing chunk metadata is reconstructed from
the read-only JSONL corpus, and 29.pdf is added as the fortieth paper.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from collections import defaultdict, deque
from pathlib import Path

import psycopg2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent
CORPUS_JSONL = PROJECT_ROOT / "perovskite/work/all/chunks.jsonl"
PDF_29 = PROJECT_ROOT / "perovskite/ronbun/29.pdf"
TARGET_DATABASE = "Perovskite_hier_DB"
TARGET_DSN = f"postgresql://postgres:<DB_PASSWORD>@localhost:5432/{TARGET_DATABASE}"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hierarchy_level(section: str, content: str, page: int) -> int:
    """Reproduce ragdb_hier's rhetorical three-level granularity."""
    heading = re.sub(r"\s+", " ", section).strip().lower()
    overview = re.compile(
        r"abstract|summary|introduction|background|conclusions?|acknowledg|"
        r"概要|要旨|はじめに|まえがき|背景|結論|まとめ|むすび|あとがき|謝辞|参考文献|references?",
        re.I,
    )
    outcomes = re.compile(
        r"results?|discussion|evaluation|performance|comparison|characteri[sz]ation|"
        r"stability|degradation|outdoor|measurement|結果|考察|評価|比較|特性|性能|劣化|耐久|測定",
        re.I,
    )
    methods = re.compile(
        r"methods?|materials?|experimental|fabrication|device|architecture|mechanism|"
        r"theory|model|procedure|analysis|材料|実験|作製|製造|構造|原理|機構|手法|方法|解析",
        re.I,
    )
    if overview.search(heading):
        return 1
    if outcomes.search(heading):
        return 2
    if methods.search(heading):
        return 3
    if page == 1 and not heading:
        return 1
    # Main-body detail is level 3 in ragdb_hier; unknown headings follow it.
    return 3


def read_existing_chunk_metadata():
    by_content: dict[str, deque[dict]] = defaultdict(deque)
    with CORPUS_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["pdf_name"] == "29.pdf" or row["is_reference"]:
                continue
            by_content[row["content"]].append(row)
    return by_content


def extract_pdf_29():
    corpus = load_module("perovskite_build_corpus", PROJECT_ROOT / "perovskite/scripts/build_corpus.py")
    pages_raw = corpus.extract_pages(PDF_29)
    pages = corpus.clean_pages(pages_raw)
    chunks = [row for row in corpus.make_chunks("29.pdf", pages, "ja") if not row["is_reference"]]
    if not chunks:
        raise RuntimeError("29.pdf produced no non-reference chunks")
    return chunks


def vector_literal(values) -> str:
    if len(values) != 2048:
        raise ValueError(f"Expected 2048 dimensions, got {len(values)}")
    return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"


def main() -> None:
    chunk_metadata = read_existing_chunk_metadata()
    chunks_29 = extract_pdf_29()
    conn = psycopg2.connect(TARGET_DSN)
    conn.autocommit = False
    report: dict[str, object] = {"target_database": TARGET_DATABASE}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            if cur.fetchone()[0] != TARGET_DATABASE:
                raise RuntimeError("Connected to an unexpected database")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS domain text")
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS level smallint")
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS path text")
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS page integer")
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS section text")
            cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash text")
            cur.execute("ALTER TABLE metadata ADD CONSTRAINT unique_pdf_name UNIQUE (pdf_name)")
            cur.execute(
                "ALTER TABLE documents ADD CONSTRAINT documents_metadata_id_fkey "
                "FOREIGN KEY (metadata_id) REFERENCES metadata(id) ON DELETE CASCADE"
            )
            cur.execute(
                "ALTER TABLE documents ADD CONSTRAINT documents_level_check "
                "CHECK (level BETWEEN 1 AND 3) NOT VALID"
            )
            cur.execute("SELECT id,content FROM documents ORDER BY id")
            existing = cur.fetchall()

        updates = []
        unmatched = []
        for document_id, content in existing:
            candidates = chunk_metadata.get(content)
            if not candidates:
                unmatched.append(document_id)
                continue
            row = candidates.popleft()
            section = row.get("section", "")
            page = int(row["page"])
            level = hierarchy_level(section, content, page)
            path = f"{row['pdf_name']}/page-{page}/{section or 'unheaded'}"
            updates.append(("perovskite", level, path, page, section,
                            hashlib.sha256(content.encode("utf-8")).hexdigest(), document_id))
        if unmatched:
            raise RuntimeError(f"Could not map {len(unmatched)} existing chunks; first IDs={unmatched[:10]}")

        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE documents SET domain=%s,level=%s,path=%s,page=%s,section=%s,content_hash=%s WHERE id=%s",
                updates,
            )
            cur.execute(
                "INSERT INTO metadata(title,author,affiliation,publication_date,pdf_name) "
                "VALUES (%s,%s,%s,%s,%s) RETURNING id",
                (
                    "ペロブスカイト太陽電池の屋外発電特性測定法の比較",
                    "大川颯斗・石川亮佑・柳田真利・白井康裕・小長井誠",
                    "東京都市大学総合研究所・物質・材料研究機構（NIMS）",
                    "2024",
                    "29.pdf",
                ),
            )
            metadata_id_29 = cur.fetchone()[0]
        conn.commit()

        sys.path.insert(0, str(PROJECT_ROOT))
        from embedding_utils import PlamoEmbedder
        embedder = PlamoEmbedder(device="cpu")
        inserted_29 = 0
        with conn.cursor() as cur:
            for row in chunks_29:
                content = row["content"]
                section = row.get("section", "")
                page = int(row["page"])
                level = hierarchy_level(section, content, page)
                path = f"29.pdf/page-{page}/{section or 'unheaded'}"
                embedding = vector_literal(embedder.encode(content))
                cur.execute(
                    "INSERT INTO documents(content,embedding,metadata_id,domain,level,path,page,section,content_hash) "
                    "VALUES (%s,%s::vector,%s,'perovskite',%s,%s,%s,%s,%s)",
                    (content, embedding, metadata_id_29, level, path, page, section,
                     hashlib.sha256(content.encode("utf-8")).hexdigest()),
                )
                inserted_29 += 1
            cur.execute("ALTER TABLE documents VALIDATE CONSTRAINT documents_level_check")
            cur.execute("CREATE INDEX IF NOT EXISTS documents_metadata_id_idx ON documents(metadata_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS documents_domain_level_idx ON documents(domain,level)")
            cur.execute("CREATE INDEX IF NOT EXISTS documents_content_hash_idx ON documents(content_hash)")
        conn.commit()

        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM metadata")
            metadata_count = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM documents")
            document_count = cur.fetchone()[0]
            cur.execute("SELECT level,count(*) FROM documents GROUP BY level ORDER BY level")
            level_counts = {str(level): count for level, count in cur.fetchall()}
            cur.execute("SELECT count(*) FROM documents d LEFT JOIN metadata m ON m.id=d.metadata_id WHERE m.id IS NULL")
            orphan_count = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM documents WHERE embedding IS NULL")
            null_embeddings = cur.fetchone()[0]
        report.update({
            "metadata_count": metadata_count,
            "document_count": document_count,
            "existing_chunks_updated": len(updates),
            "pdf_29_chunks_inserted": inserted_29,
            "level_counts": level_counts,
            "orphan_documents": orphan_count,
            "null_embeddings": null_embeddings,
        })
        if metadata_count != 40 or orphan_count or null_embeddings:
            raise RuntimeError(f"Post-build validation failed: {report}")
        (OUTPUT_DIR / "step3_build_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
