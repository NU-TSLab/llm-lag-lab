#!/usr/bin/env python3
"""Japanese ASR with timestamped word units.

Outputs are intentionally restricted to the 20260803 workspace. Human
transcripts next to WAV files are used only as references for CER; they are
never passed to ASR as prompts.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

from japanese_word_aggregation import aggregate_japanese_words


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_OUTPUT_ROOT = PROJECT_ROOT / "20260803"


def assert_output_path(path: Path) -> Path:
    resolved = path.resolve()
    if resolved != ALLOWED_OUTPUT_ROOT.resolve() and ALLOWED_OUTPUT_ROOT.resolve() not in resolved.parents:
        raise ValueError(f"Output must be under {ALLOWED_OUTPUT_ROOT}: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def normalize_ja(text: str) -> str:
    return re.sub(r"[^0-9A-Za-zぁ-んァ-ン一-龥ー]", "", text).lower()


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float | None:
    ref = normalize_ja(reference)
    hyp = normalize_ja(hypothesis)
    return edit_distance(ref, hyp) / len(ref) if ref else None


def monotonic(words: list[dict]) -> bool:
    previous = 0.0
    for word in words:
        start, end = float(word["start"]), float(word["end"])
        if start < 0 or end < start or start + 1e-6 < previous:
            return False
        previous = end
    return True


def load_audio_16khz_mono(audio_path: Path) -> np.ndarray:
    """Load WAV without ffmpeg and return Whisper-compatible float32 audio."""
    import librosa
    import soundfile as sf

    audio, sample_rate = sf.read(audio_path, always_2d=True, dtype="float32")
    mono = audio.mean(axis=1)
    if sample_rate != 16000:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=16000)
    return np.asarray(mono, dtype=np.float32)


class OpenAIWhisperBackend:
    def __init__(self, model_name: str, device: str):
        import torch
        import whisper

        self.torch = torch
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        self.model = whisper.load_model(model_name, device=self.device)

    def transcribe(self, audio_path: Path) -> dict:
        audio = load_audio_16khz_mono(audio_path)
        result = self.model.transcribe(
            audio, language="ja", task="transcribe", word_timestamps=True,
            fp16=self.device == "cuda", verbose=None, condition_on_previous_text=True,
        )
        words = []
        for segment_index, segment in enumerate(result.get("segments", [])):
            for item in segment.get("words", []):
                words.append({
                    "word": item.get("word", "").strip(),
                    "start": round(float(item["start"]), 3),
                    "end": round(float(item["end"]), 3),
                    "probability": round(float(item.get("probability", 0.0)), 6),
                    "segment_index": segment_index,
                })
        return {"text": result.get("text", "").strip(), "language": result.get("language", "ja"), "words": words}


class FasterWhisperBackend:
    def __init__(self, model_name: str, device: str, compute_type: str):
        from faster_whisper import WhisperModel

        actual_device = "cuda" if device == "auto" else device
        self.model = WhisperModel(model_name, device=actual_device, compute_type=compute_type)

    def transcribe(self, audio_path: Path) -> dict:
        segments, info = self.model.transcribe(
            str(audio_path), language="ja", task="transcribe", beam_size=5,
            word_timestamps=True, vad_filter=True,
        )
        text_parts, words = [], []
        for segment_index, segment in enumerate(segments):
            text_parts.append(segment.text)
            for item in segment.words or []:
                words.append({
                    "word": item.word.strip(), "start": round(float(item.start), 3),
                    "end": round(float(item.end), 3),
                    "probability": round(float(item.probability), 6),
                    "segment_index": segment_index,
                })
        return {"text": "".join(text_parts).strip(), "language": info.language, "words": words}


def read_reference(wav_path: Path) -> str | None:
    txt = wav_path.with_suffix(".txt")
    return txt.read_text(encoding="utf-8").strip() if txt.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "audio_inputs")
    parser.add_argument("--output-dir", type=Path, default=ALLOWED_OUTPUT_ROOT / "audio_pipeline/step1_outputs")
    parser.add_argument("--backend", choices=("openai-whisper", "faster-whisper"), default="openai-whisper")
    parser.add_argument("--model", default="medium")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--pattern", default="*.wav")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Reuse existing per-audio JSON and rebuild the manifest")
    args = parser.parse_args()

    output_dir = assert_output_path(args.output_dir)
    paths = sorted(args.input_dir.glob(args.pattern))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError("No input WAV files found")

    backend = (OpenAIWhisperBackend(args.model, args.device) if args.backend == "openai-whisper"
               else FasterWhisperBackend(args.model, args.device, args.compute_type))
    manifest = []
    for number, wav_path in enumerate(paths, 1):
        target = output_dir / f"{wav_path.stem}.word_timestamps.json"
        if args.skip_existing and target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
            manifest.append({key: value for key, value in record.items()
                             if key not in {"word_units", "morphological_words", "human_reference"}})
            manifest[-1]["output_json"] = str(target)
            print(f"[{number}/{len(paths)}] {wav_path.name}: reused")
            continue
        started = time.time()
        result = backend.transcribe(wav_path)
        morphological_words = aggregate_japanese_words(result["text"], result["words"])
        reference = read_reference(wav_path)
        record = {
            "audio_file": wav_path.name,
            "backend": args.backend,
            "model": args.model,
            "language": result["language"],
            "asr_text": result["text"],
            "human_reference": reference,
            "character_error_rate": character_error_rate(reference, result["text"]) if reference is not None else None,
            "word_unit_count": len(result["words"]),
            "timestamps_monotonic": monotonic(result["words"]),
            "morphological_word_count": len(morphological_words),
            "morphological_timestamps_monotonic": monotonic(morphological_words),
            "elapsed_seconds": round(time.time() - started, 3),
            "word_units": result["words"],
            "morphological_words": morphological_words,
        }
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append({key: value for key, value in record.items()
                         if key not in {"word_units", "morphological_words", "human_reference"}})
        manifest[-1]["output_json"] = str(target)
        print(f"[{number}/{len(paths)}] {wav_path.name}: words={record['word_unit_count']} CER={record['character_error_rate']}")

    with (output_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)


if __name__ == "__main__":
    main()
