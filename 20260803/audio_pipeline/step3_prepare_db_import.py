#!/usr/bin/env python3
"""Build a deterministic, DB-ready audio feature import CSV under 20260803."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_ROOT = PROJECT_ROOT / "20260803"
NAMESPACE = uuid.UUID("7fbcc4b2-aa7d-5d63-a608-6c126edb19b7")
TOPICS = {
    1: "advantages_and_manufacturing",
    2: "power_generation_principle",
    3: "electron_and_hole_transport_layers",
    4: "water_and_stability",
    5: "hysteresis",
    6: "lead_free_tin_limitations",
}


def parse_key(audio_file: str) -> tuple[str, int]:
    stem = Path(audio_file).stem
    participant, question = stem.rsplit("_q", 1)
    number = int(question)
    if not participant or number not in TOPICS:
        raise ValueError(f"Unexpected filename: {audio_file}")
    return participant, number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path,
                        default=ALLOWED_ROOT / "audio_pipeline/step2_outputs/audio_features.csv")
    parser.add_argument("--timestamps-dir", type=Path,
                        default=ALLOWED_ROOT / "audio_pipeline/step1_outputs_large_v3")
    parser.add_argument("--transcript-dir", type=Path, default=PROJECT_ROOT / "audio_inputs")
    parser.add_argument("--validation-issues", type=Path,
                        default=ALLOWED_ROOT / "audio_pipeline/step2_outputs/validation_issues.csv")
    parser.add_argument("--output", type=Path,
                        default=ALLOWED_ROOT / "audio_pipeline/step3_audio_feature_import.csv")
    args = parser.parse_args()
    resolved = args.output.resolve()
    if ALLOWED_ROOT.resolve() not in resolved.parents:
        raise ValueError("Output must be under 20260803")
    with args.features_csv.open(encoding="utf-8-sig") as handle:
        features = list(csv.DictReader(handle))
    flags: dict[str, list[str]] = {}
    with args.validation_issues.open(encoding="utf-8-sig") as handle:
        for issue in csv.DictReader(handle):
            flags.setdefault(issue["audio_file"], []).append(
                f"{issue['issue_type']}:{issue['feature']}:{issue['detail']}"
            )
    output = []
    for row in features:
        audio_file = row["audio_file"]
        participant, question_no = parse_key(audio_file)
        asr_path = args.timestamps_dir / f"{Path(audio_file).stem}.word_timestamps.json"
        asr = json.loads(asr_path.read_text(encoding="utf-8"))
        transcript_path = args.transcript_dir / f"{Path(audio_file).stem}.txt"
        transcript_hash = hashlib.sha256(transcript_path.read_bytes()).hexdigest() if transcript_path.exists() else ""
        record = {
            "response_id": str(uuid.uuid5(NAMESPACE, audio_file)),
            "participant_id": participant,
            "question_no": question_no,
            "question_topic": TOPICS[question_no],
            "audio_file": audio_file,
            "transcript_sha256": transcript_hash,
            "extractor_version": "interpretable-v1.0-otsu-asr-boundary",
            "asr_backend": asr["backend"],
            "asr_model": asr["model"],
            "asr_cer": asr["character_error_rate"],
            "timestamps_monotonic": bool(asr["timestamps_monotonic"] and asr["morphological_timestamps_monotonic"]),
        }
        record.update({key: value for key, value in row.items()
                       if key not in {"audio_file", "timestamp_json"}})
        record["quality_flags"] = json.dumps(flags.get(audio_file, []), ensure_ascii=False)
        output.append(record)
    if len(output) != 120 or len({x["response_id"] for x in output}) != 120:
        raise RuntimeError("Expected 120 unique responses")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"wrote={args.output} rows={len(output)} flagged={sum(bool(x['quality_flags'] != '[]') for x in output)}")


if __name__ == "__main__":
    main()
