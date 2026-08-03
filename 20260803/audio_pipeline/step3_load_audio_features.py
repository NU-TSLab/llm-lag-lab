#!/usr/bin/env python3
"""Validate or explicitly apply the step-3 sidecar schema and import CSV."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_values, Json


ROOT = Path(__file__).resolve().parents[2] / "20260803" / "audio_pipeline"
EXPECTED_DATABASE = "Perovskite_hier_DB"


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 120:
        raise ValueError(f"Expected 120 rows, got {len(rows)}")
    keys = {(r["participant_id"], int(r["question_no"])) for r in rows}
    if len(keys) != 120:
        raise ValueError("participant/question keys are not unique")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "step3_audio_feature_import.csv")
    parser.add_argument("--ddl", type=Path, default=ROOT / "step3_audio_schema.sql")
    parser.add_argument("--apply", action="store_true", help="Actually write to the explicitly allowed target DB")
    args = parser.parse_args()
    rows = load_rows(args.csv)
    ddl = args.ddl.read_text(encoding="utf-8")
    if not args.apply:
        print(json.dumps({"mode": "dry-run", "rows": len(rows), "ddl_bytes": len(ddl.encode()),
                          "participants": len({r['participant_id'] for r in rows}),
                          "questions": sorted({int(r['question_no']) for r in rows})}, ensure_ascii=False))
        return
    dsn = os.environ.get("PEROVSKITE_DATABASE_URL")
    if not dsn:
        raise RuntimeError("PEROVSKITE_DATABASE_URL is required with --apply")
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            if cur.fetchone()[0] != EXPECTED_DATABASE:
                raise RuntimeError("Refusing to write to an unexpected database")
            cur.execute(ddl)
            response_values = [(r["response_id"], r["participant_id"], int(r["question_no"]),
                                r["question_topic"], r["audio_file"], r["transcript_sha256"] or None)
                               for r in rows]
            execute_values(cur, """INSERT INTO audio_integration.audio_responses
                (response_id,participant_id,question_no,question_topic,audio_file,transcript_sha256)
                VALUES %s ON CONFLICT (response_id) DO UPDATE SET
                participant_id=EXCLUDED.participant_id,question_no=EXCLUDED.question_no,
                question_topic=EXCLUDED.question_topic,audio_file=EXCLUDED.audio_file,
                transcript_sha256=EXCLUDED.transcript_sha256""", response_values)
            numeric = ["audio_duration_seconds", "response_start_latency_seconds", "response_duration_seconds",
                       "word_count", "filler_count", "filler_per_word", "filler_per_second",
                       "silence_count_025s", "silence_count_1s", "pause_total_seconds_025s",
                       "pause_mean_seconds_025s", "silence_total_seconds", "silence_rate", "speech_seconds",
                       "speech_rate_words_per_second", "articulation_rate_words_per_second",
                       "repetition_count", "repair_cue_count", "self_repair_count"]
            columns = ["response_id", "extractor_version", "asr_backend", "asr_model", "asr_cer",
                       "timestamps_monotonic", *numeric, "quality_flags"]
            values = []
            integer_fields = {"word_count", "filler_count", "silence_count_025s", "silence_count_1s",
                              "repetition_count", "repair_cue_count", "self_repair_count"}
            for r in rows:
                values.append((r["response_id"], r["extractor_version"], r["asr_backend"], r["asr_model"],
                               float(r["asr_cer"]) if r["asr_cer"] else None,
                               r["timestamps_monotonic"].lower() == "true",
                               *[(int(float(r[x])) if x in integer_fields else float(r[x])) for x in numeric],
                               Json(json.loads(r["quality_flags"]))))
            update = ",".join(f"{name}=EXCLUDED.{name}" for name in columns[2:])
            execute_values(cur, f"INSERT INTO audio_integration.audio_feature_sets ({','.join(columns)}) VALUES %s "
                                f"ON CONFLICT (response_id,extractor_version) DO UPDATE SET {update}", values)
        conn.commit()
        print(json.dumps({"mode": "applied", "rows": len(rows), "database": EXPECTED_DATABASE}))
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
