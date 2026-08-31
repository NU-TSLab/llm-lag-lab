#!/usr/bin/env python3
"""ASCOE手順1（候補選定）・手順2（音声統一と品質検査）。"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
TARGET_SR = 16_000
MIN_DURATION_SECONDS = 1.0


def safe_id(path: Path) -> str:
    value = re.sub(r"[^0-9A-Za-z_-]+", "_", path.stem).strip("_")
    return value or "audio"


def discover(source: Path) -> list[Path]:
    return sorted(
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def inspect_and_convert(path: Path, source: Path, output: Path) -> dict[str, object]:
    row: dict[str, object] = {
        "response_id": safe_id(path),
        "source_file": str(path.relative_to(source)),
        "selected": "",
        "selection_reason": "メタデータ確認待ち",
        "converted_file": "",
        "status": "error",
        "error": "",
    }
    try:
        original, original_sr = sf.read(path, always_2d=True)
        original_channels = int(original.shape[1])
    except Exception:
        original_sr = ""
        original_channels = ""

    try:
        audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / TARGET_SR
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
        clipping_ratio = float(np.mean(np.abs(audio) >= 0.999)) if len(audio) else 0.0

        warnings: list[str] = []
        if duration < MIN_DURATION_SECONDS:
            warnings.append("too_short")
        if rms < 1e-4:
            warnings.append("near_silent")
        if clipping_ratio > 0.001:
            warnings.append("possible_clipping")

        relative = path.relative_to(source).with_suffix(".wav")
        destination = output / "normalized_audio" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        # 音量は変えない。発話／沈黙比やMFCCへの不要な影響を避ける。
        sf.write(destination, audio, TARGET_SR, subtype="PCM_16")

        row.update(
            {
                "original_sample_rate": original_sr,
                "original_channels": original_channels,
                "target_sample_rate": TARGET_SR,
                "target_channels": 1,
                "duration_seconds": round(duration, 4),
                "peak_amplitude": round(peak, 8),
                "rms": round(rms, 8),
                "clipping_ratio": round(clipping_ratio, 8),
                "quality_flags": "|".join(warnings),
                "converted_file": str(destination.relative_to(output)),
                "status": "converted_with_warning" if warnings else "converted",
            }
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="展開済みASCOEデータのルート")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise SystemExit(f"ASCOEデータフォルダがありません: {source}")

    files = discover(source)
    if not files:
        raise SystemExit(f"音声ファイルが見つかりません: {source}")
    rows = [inspect_and_convert(path, source, output) for path in files]
    write_csv(output / "ascoe_selection_and_quality.csv", rows)
    print(f"音声検出: {len(files)}件")
    print(f"変換成功: {sum(str(r['status']).startswith('converted') for r in rows)}件")
    print(f"結果: {output / 'ascoe_selection_and_quality.csv'}")


if __name__ == "__main__":
    main()
