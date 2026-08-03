#!/usr/bin/env python3
"""Extract interpretable Japanese disfluency features from WAV + step-1 JSON."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_OUTPUT_ROOT = PROJECT_ROOT / "20260803"
FILLER_PATTERN = re.compile(
    r"^(?:えー+|えっ?と+|あの+|まあ+|まー+|うー+ん|んー+|ええと|ああ)$"
)
CORRECTION_CUES = {"いや", "違う", "というか", "ていうか", "むしろ", "訂正"}
IGNORED_REPETITION_POS = {"ADP", "AUX", "PUNCT", "SYM"}


def assert_output_path(path: Path) -> Path:
    resolved = path.resolve()
    allowed = ALLOWED_OUTPUT_ROOT.resolve()
    if resolved != allowed and allowed not in resolved.parents:
        raise ValueError(f"Output must be under {allowed}: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _merge_mask(mask: np.ndarray, max_gap_frames: int = 10) -> np.ndarray:
    """Close short false gaps without scipy."""
    result = mask.copy()
    false_indices = np.flatnonzero(~result)
    if not len(false_indices):
        return result
    run_start = false_indices[0]
    previous = run_start
    for index in np.append(false_indices[1:], len(result) + 1):
        if index != previous + 1:
            if run_start > 0 and previous < len(result) - 1 and previous - run_start + 1 <= max_gap_frames:
                result[run_start:previous + 1] = True
            run_start = index
        previous = index
    return result


def _otsu_log_rms_threshold(rms: np.ndarray) -> float:
    values = np.log10(rms + 1e-8)
    histogram, edges = np.histogram(values, bins=128)
    probability = histogram / max(1, histogram.sum())
    omega = np.cumsum(probability)
    mean = np.cumsum(probability * np.arange(len(probability)))
    total_mean = mean[-1]
    score = (total_mean * omega - mean) ** 2 / (omega * (1.0 - omega) + 1e-12)
    index = int(np.argmax(score[:-1]))
    return float(10 ** ((edges[index] + edges[index + 1]) / 2.0))


def detect_speech_and_silence(wav_path: Path, pause_threshold: float = 0.25,
                              analysis_start: float | None = None,
                              analysis_end: float | None = None) -> dict:
    audio, sample_rate = sf.read(wav_path, always_2d=True, dtype="float32")
    mono = audio.mean(axis=1)
    if sample_rate != 16000:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=16000)
        sample_rate = 16000
    duration = len(mono) / sample_rate
    frame_length, hop_length = int(0.03 * sample_rate), int(0.01 * sample_rate)
    rms = librosa.feature.rms(y=mono, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    threshold = max(_otsu_log_rms_threshold(rms), 1e-5)
    voiced = _merge_mask(rms >= threshold, max_gap_frames=10)
    times = librosa.frames_to_time(np.arange(len(voiced)), sr=sample_rate, hop_length=hop_length)
    voiced_indices = np.flatnonzero(voiced)
    if not len(voiced_indices):
        return {"audio_duration_seconds": duration, "response_start_seconds": duration,
                "response_end_seconds": duration, "speech_seconds": 0.0,
                "silence_intervals": [], "energy_threshold": threshold}
    if analysis_start is not None and analysis_end is not None and analysis_end > analysis_start:
        response_start = max(0.0, float(analysis_start))
        response_end = min(duration, float(analysis_end))
        first = int(np.searchsorted(times, response_start, side="left"))
        last = int(np.searchsorted(times, response_end, side="right") - 1)
        first, last = max(0, first), min(len(voiced) - 1, last)
    else:
        first, last = int(voiced_indices[0]), int(voiced_indices[-1])
        response_start = float(times[first])
        response_end = min(duration, float(times[last] + frame_length / sample_rate))
    speech_seconds = float(voiced[first:last + 1].sum() * hop_length / sample_rate)
    intervals, start = [], None
    for index in range(first, last + 2):
        is_silent = index > last or not voiced[index]
        if is_silent and start is None:
            start = index
        elif not is_silent and start is not None:
            begin = float(times[start])
            end = min(duration, float(times[index]))
            if end - begin >= pause_threshold:
                intervals.append({"start": round(begin, 3), "end": round(end, 3),
                                  "duration": round(end - begin, 3)})
            start = None
    return {"audio_duration_seconds": duration, "response_start_seconds": response_start,
            "response_end_seconds": response_end, "speech_seconds": speech_seconds,
            "silence_intervals": intervals, "energy_threshold": threshold}


def detect_text_disfluencies(words: list[dict]) -> dict:
    fillers, repairs, repetitions = [], [], []
    normalized = []
    for index, item in enumerate(words):
        surface = re.sub(r"[\s、。,.!?！？]", "", item.get("word", "")).lower()
        lemma = re.sub(r"[\s、。,.!?！？]", "", item.get("lemma", surface)).lower()
        normalized.append((surface, lemma, item.get("pos", "")))
        if surface and FILLER_PATTERN.fullmatch(surface):
            fillers.append({"index": index, "word": item["word"], "start": item["start"], "end": item["end"]})
        if surface in CORRECTION_CUES:
            repairs.append({"index": index, "cue": item["word"], "start": item["start"]})
    for index in range(1, len(normalized)):
        surface, lemma, pos = normalized[index]
        previous_surface, previous_lemma, _ = normalized[index - 1]
        if lemma and pos not in IGNORED_REPETITION_POS and lemma == previous_lemma:
            repetitions.append({"start_index": index - 1, "end_index": index,
                                "text": f"{previous_surface} {surface}"})
    # Repeated two-word sequences such as 「太陽電池、太陽電池」.
    for index in range(2, len(normalized) - 1):
        previous = [normalized[index - 2][1], normalized[index - 1][1]]
        current = [normalized[index][1], normalized[index + 1][1]]
        if all(previous) and previous == current:
            repetitions.append({"start_index": index - 2, "end_index": index + 1,
                                "text": " ".join(x[0] for x in normalized[index - 2:index + 2])})
    unique = {(x["start_index"], x["end_index"]): x for x in repetitions}
    return {"fillers": fillers, "repair_cues": repairs, "repetitions": list(unique.values())}


def extract_features(wav_path: Path, timestamp_json: Path, pause_threshold: float = 0.25) -> dict:
    asr = json.loads(timestamp_json.read_text(encoding="utf-8"))
    words = asr.get("morphological_words", asr.get("word_units", []))
    aligned = [word for word in words if word.get("start") is not None and word.get("end") is not None]
    analysis_start = min(float(word["start"]) for word in aligned) if aligned else None
    analysis_end = max(float(word["end"]) for word in aligned) if aligned else None
    acoustic = detect_speech_and_silence(wav_path, pause_threshold, analysis_start, analysis_end)
    textual = detect_text_disfluencies(words)
    duration = acoustic["audio_duration_seconds"]
    response_duration = max(0.0, acoustic["response_end_seconds"] - acoustic["response_start_seconds"])
    speech_seconds = acoustic["speech_seconds"]
    pause_total = sum(x["duration"] for x in acoustic["silence_intervals"])
    silence_total = max(0.0, response_duration - speech_seconds)
    word_count = len(words)
    filler_count = len(textual["fillers"])
    repetition_count = len(textual["repetitions"])
    repair_count = len(textual["repair_cues"]) + repetition_count
    pauses_1s = sum(x["duration"] >= 1.0 for x in acoustic["silence_intervals"])
    features = {
        "audio_file": wav_path.name,
        "timestamp_json": str(timestamp_json.resolve()),
        "audio_duration_seconds": round(duration, 6),
        "response_start_latency_seconds": round(acoustic["response_start_seconds"], 6),
        "response_duration_seconds": round(response_duration, 6),
        "word_count": word_count,
        "filler_count": filler_count,
        "filler_per_word": round(filler_count / word_count, 6) if word_count else 0.0,
        "filler_per_second": round(filler_count / response_duration, 6) if response_duration else 0.0,
        "silence_count_025s": len(acoustic["silence_intervals"]),
        "silence_count_1s": pauses_1s,
        "pause_total_seconds_025s": round(pause_total, 6),
        "pause_mean_seconds_025s": round(pause_total / len(acoustic["silence_intervals"]), 6)
                                if acoustic["silence_intervals"] else 0.0,
        "silence_total_seconds": round(silence_total, 6),
        "silence_rate": round(silence_total / response_duration, 6) if response_duration else 0.0,
        "speech_seconds": round(speech_seconds, 6),
        "speech_rate_words_per_second": round(word_count / response_duration, 6) if response_duration else 0.0,
        "articulation_rate_words_per_second": round(word_count / speech_seconds, 6) if speech_seconds else 0.0,
        "repetition_count": repetition_count,
        "repair_cue_count": len(textual["repair_cues"]),
        "self_repair_count": repair_count,
        "details": {**textual, "silence_intervals": acoustic["silence_intervals"],
                    "energy_threshold": acoustic["energy_threshold"]},
    }
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-dir", type=Path, default=PROJECT_ROOT / "audio_inputs")
    parser.add_argument("--timestamps-dir", type=Path,
                        default=ALLOWED_OUTPUT_ROOT / "audio_pipeline/step1_outputs")
    parser.add_argument("--output-dir", type=Path,
                        default=ALLOWED_OUTPUT_ROOT / "audio_pipeline/step2_outputs")
    parser.add_argument("--pause-threshold", type=float, default=0.25)
    args = parser.parse_args()
    output_dir = assert_output_path(args.output_dir)
    timestamp_paths = sorted(args.timestamps_dir.glob("*.word_timestamps.json"))
    if not timestamp_paths:
        raise ValueError("No step-1 timestamp JSON files found")
    records = []
    for timestamp_path in timestamp_paths:
        wav_name = json.loads(timestamp_path.read_text(encoding="utf-8"))["audio_file"]
        wav_path = args.wav_dir / wav_name
        if not wav_path.exists():
            raise FileNotFoundError(wav_path)
        record = extract_features(wav_path, timestamp_path, args.pause_threshold)
        target = output_dir / f"{wav_path.stem}.features.json"
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        records.append({key: value for key, value in record.items() if key != "details"})
        print(f"{wav_name}: fillers={record['filler_count']} pauses={record['silence_count_025s']} "
              f"repairs={record['self_repair_count']}")
    with (output_dir / "audio_features.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
