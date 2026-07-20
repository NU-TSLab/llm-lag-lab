#!/usr/bin/env python3
"""Audit, extract, classify, and chunk the PDFs without external services."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "ronbun"
COMMON_DIR = ROOT / "work" / "common"
ALL_DIR = ROOT / "work" / "all"
JA_DIR = ROOT / "work" / "ja"

MIN_CHARS = 120
TARGET_CHARS = 800
MAX_CHARS = 1200
OVERLAP_CHARS = 100


def run(args: list[str]) -> str:
    return subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE).stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pdf_info(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        for line in run(["pdfinfo", str(path)]).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                info[key.strip()] = value.strip()
    except Exception as exc:
        info["Error"] = str(exc)
    return info


def extract_pages(path: Path) -> list[str]:
    text = run(["pdftotext", "-q", "-layout", str(path), "-"])
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def clean_pages(pages: list[str]) -> list[str]:
    line_counts: Counter[str] = Counter()
    page_lines: list[list[str]] = []
    for page in pages:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in page.splitlines()]
        page_lines.append(lines)
        line_counts.update(set(line for line in lines if 2 <= len(line) <= 120))

    repeated = {
        line for line, count in line_counts.items()
        if len(pages) >= 4 and count >= max(3, int(len(pages) * 0.55))
    }
    cleaned: list[str] = []
    for lines in page_lines:
        kept = []
        for line in lines:
            if line in repeated:
                continue
            if re.fullmatch(r"[-–—]?\s*\d+\s*[-–—]?", line):
                continue
            kept.append(line)
        text = "\n".join(kept)
        text = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        cleaned.append(text)
    return cleaned


def language_of(text: str) -> tuple[str, str, str]:
    japanese = len(re.findall(r"[ぁ-んァ-ン一-龥]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    total = japanese + latin
    if total == 0:
        return "mixed", "unknown", "no Japanese or Latin letters extracted"
    ja_ratio = japanese / total
    if ja_ratio >= 0.55:
        return "ja", "ja", f"Japanese character ratio={ja_ratio:.3f}"
    if ja_ratio <= 0.12:
        return "en", "en", f"Japanese character ratio={ja_ratio:.3f}"
    main = "ja" if ja_ratio >= 0.35 else "en"
    return "mixed", main, f"Japanese character ratio={ja_ratio:.3f}"


def looks_like_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 180:
        return False
    patterns = (
        r"^#{1,4}\s+",
        r"^(?:\d+\.)+\d*\s+",
        r"^\d+\s+[A-Zぁ-んァ-ン一-龥]",
        r"^(?:Abstract|Introduction|Background|Methods?|Results?|Discussion|Conclusion|Conclusions|References)\b",
        r"^(?:概要|要旨|はじめに|背景|方法|実験|結果|考察|結論|まとめ|参考文献)\b",
    )
    return any(re.search(pattern, line, re.IGNORECASE) for pattern in patterns)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def split_long(text: str) -> list[str]:
    sentences = split_sentences(text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > MAX_CHARS:
            if current:
                chunks.append(current)
                current = ""
            step = MAX_CHARS - OVERLAP_CHARS
            for start in range(0, len(sentence), step):
                part = sentence[start:start + MAX_CHARS].strip()
                if part:
                    chunks.append(part)
            continue
        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > MAX_CHARS:
            chunks.append(current)
            prefix = current[-OVERLAP_CHARS:].lstrip()
            if len(prefix) + 1 + len(sentence) > MAX_CHARS:
                prefix = ""
            current = f"{prefix} {sentence}".strip()
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def page_sections(page_text: str) -> list[tuple[str, str]]:
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    sections: list[tuple[str, str]] = []
    heading = ""
    body: list[str] = []
    for line in lines:
        if looks_like_heading(line):
            if body:
                sections.append((heading, " ".join(body).strip()))
            heading, body = line, []
        else:
            body.append(line)
    if body or heading:
        sections.append((heading, " ".join(body).strip()))
    return sections


def is_reference(section: str, content: str) -> bool:
    heading = section.lower()
    if re.search(r"参考文献|references|bibliography", heading):
        return True
    citations = len(re.findall(r"(?:\[\d+\]|\bdoi\b|https?://)", content, re.I))
    return citations >= 5 and citations * 80 > max(1, len(content))


def make_chunks(pdf_name: str, pages: list[str], language: str) -> list[dict]:
    raw: list[dict] = []
    for page_no, page in enumerate(pages, 1):
        for section, content in page_sections(page):
            if not content and section:
                content, section = section, ""
            for part in split_long(content):
                raw.append({"page": page_no, "section": section, "content": part})

    merged: list[dict] = []
    for item in raw:
        text = item["content"].strip()
        if not text:
            continue
        if len(text) < MIN_CHARS and merged and not is_reference(item["section"], text):
            previous = merged[-1]
            candidate = f"{previous['content']} {text}".strip()
            if len(candidate) <= MAX_CHARS:
                previous["content"] = candidate
                continue
        merged.append(item)

    if len(merged) > 1 and len(merged[0]["content"]) < MIN_CHARS:
        candidate = "{} {}".format(merged[0]["content"], merged[1]["content"]).strip()
        if len(candidate) <= MAX_CHARS:
            merged[1]["content"] = candidate
            merged.pop(0)

    results: list[dict] = []
    for index, item in enumerate(merged, 1):
        content = item["content"].strip()
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        results.append({
            "chunk_id": f"{Path(pdf_name).stem}-{index:04d}",
            "pdf_name": pdf_name,
            "metadata_id": None,
            "page": item["page"],
            "section": item["section"],
            "language": language,
            "content": content,
            "character_count": len(content),
            "content_hash": content_hash,
            "is_reference": is_reference(item["section"], content),
        })
    return results


def guess_title(info: dict[str, str], first_page: str, pdf_name: str) -> str:
    title = info.get("Title", "").strip()
    if title and title.lower() not in {"untitled", "microsoft word"}:
        return title
    candidates = []
    for line in first_page.splitlines()[:30]:
        line = re.sub(r"\s+", " ", line).strip()
        if 12 <= len(line) <= 220 and not re.search(
            r"copyright|doi:|https?://|received|accepted|published|journal|vol\.|university|department",
            line, re.I,
        ):
            candidates.append(line)
    return max(candidates, key=len, default=pdf_name)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude", nargs="*", default=["29.pdf"])
    args = parser.parse_args()

    for directory in (COMMON_DIR, ALL_DIR / "extracted_text", JA_DIR / "extracted_text"):
        directory.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(PDF_DIR.glob("*.pdf"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    hashes = {pdf: sha256(pdf) for pdf in pdfs}
    hash_counts = Counter(hashes.values())
    inventory: list[dict] = []
    all_metadata: list[dict] = []
    ja_metadata: list[dict] = []
    all_chunks: list[dict] = []
    ja_chunks: list[dict] = []

    for pdf in pdfs:
        info = pdf_info(pdf)
        try:
            pages_raw = extract_pages(pdf)
            pages = clean_pages(pages_raw)
            full_text = "\n\n".join(page for page in pages if page)
            extraction_status = "ok" if full_text else "empty"
            error = ""
        except Exception as exc:
            pages, full_text = [], ""
            extraction_status, error = "error", str(exc)

        language, main_language, reason = language_of(full_text)
        duplicate = hash_counts[hashes[pdf]] > 1
        excluded_by_instruction = pdf.name in set(args.exclude)
        include_all = extraction_status == "ok" and not duplicate and not excluded_by_instruction
        include_ja = include_all and main_language == "ja"
        ocr_required = len(full_text) < max(200, len(pages) * 50)

        row = {
            "pdf_name": pdf.name,
            "sha256": hashes[pdf],
            "file_size": pdf.stat().st_size,
            "page_count": len(pages) or info.get("Pages", ""),
            "text_length": len(full_text),
            "extraction_status": extraction_status,
            "language": language,
            "main_language": main_language,
            "include_in_all_db": str(include_all).lower(),
            "include_in_ja_db": str(include_ja).lower(),
            "language_reason": reason,
            "duplicate_status": "exact_duplicate" if duplicate else "unique",
            "ocr_required": str(ocr_required).lower(),
            "exclusion_reason": (
                "excluded by explicit instruction" if excluded_by_instruction else
                "exact duplicate" if duplicate else error
            ),
        }
        inventory.append(row)
        if not include_all:
            continue

        text_with_pages = "\n\n".join(
            f"[[PAGE {number}]]\n{text}" for number, text in enumerate(pages, 1) if text
        )
        (ALL_DIR / "extracted_text" / f"{pdf.stem}.txt").write_text(text_with_pages, encoding="utf-8")
        if include_ja:
            (JA_DIR / "extracted_text" / f"{pdf.stem}.txt").write_text(text_with_pages, encoding="utf-8")

        metadata = {
            "pdf_name": pdf.name,
            "title": guess_title(info, pages_raw[0] if pages_raw else "", pdf.name),
            "author": info.get("Author", ""),
            "affiliation": "",
            "publication_date": info.get("CreationDate", ""),
            "doi": "",
            "language": language,
            "main_language": main_language,
            "page_count": len(pages),
            "extraction_confidence": "medium" if info.get("Title") else "low",
        }
        all_metadata.append(metadata)
        chunks = make_chunks(pdf.name, pages, language)
        all_chunks.extend(chunks)
        if include_ja:
            ja_metadata.append(metadata.copy())
            ja_chunks.extend(dict(chunk) for chunk in chunks)

    inventory_fields = [
        "pdf_name", "sha256", "file_size", "page_count", "text_length",
        "extraction_status", "language", "main_language", "include_in_all_db",
        "include_in_ja_db", "language_reason", "duplicate_status", "ocr_required",
        "exclusion_reason",
    ]
    metadata_fields = [
        "pdf_name", "title", "author", "affiliation", "publication_date", "doi",
        "language", "main_language", "page_count", "extraction_confidence",
    ]
    write_csv(COMMON_DIR / "pdf_inventory.csv", inventory, inventory_fields)
    write_csv(ALL_DIR / "metadata.csv", all_metadata, metadata_fields)
    write_csv(JA_DIR / "metadata.csv", ja_metadata, metadata_fields)
    write_csv(COMMON_DIR / "metadata_review.csv", all_metadata, metadata_fields)

    for path, chunks in ((ALL_DIR / "chunks.jsonl", all_chunks), (JA_DIR / "chunks.jsonl", ja_chunks)):
        with path.open("w", encoding="utf-8") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    summary = {
        "pdf_count": len(pdfs),
        "all_included": sum(row["include_in_all_db"] == "true" for row in inventory),
        "ja_included": sum(row["include_in_ja_db"] == "true" for row in inventory),
        "languages": dict(Counter(row["language"] for row in inventory)),
        "ocr_required": sum(row["ocr_required"] == "true" for row in inventory),
        "all_chunks": len(all_chunks),
        "ja_chunks": len(ja_chunks),
        "chunk_config": {
            "min_chars": MIN_CHARS,
            "target_chars": TARGET_CHARS,
            "max_chars": MAX_CHARS,
            "overlap_chars": OVERLAP_CHARS,
            "references_excluded_from_db": True,
        },
    }
    (COMMON_DIR / "corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
