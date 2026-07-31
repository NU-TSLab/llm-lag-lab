"""Extract the seven acoustic features used by the classifier.

This is a reconstructed extractor. The original program that produced
0618_features.csv was not present in the workspace.
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

RAW_FEATURE_COLUMNS = [
    "MFCC7_標準偏差",
    "0.5秒超ポーズ数",
    "MFCC11_最小",
    "MFCC6_標準偏差",
    "沈黙時間割合",
    "最初の発話開始位置割合",
    "発話時間割合",
]
FEATURE_COLUMNS = [f"mean__{name}" for name in RAW_FEATURE_COLUMNS]

TARGET_SAMPLE_RATE = 16_000
FRAME_LENGTH = 2_048
HOP_LENGTH = 512


def _segments(mask: np.ndarray, times: np.ndarray, duration: float) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    start: float | None = None
    for active, time_value in zip(mask, times):
        if active and start is None:
            start = float(time_value)
        elif not active and start is not None:
            result.append((start, float(time_value)))
            start = None
    if start is not None:
        result.append((start, duration))
    return [(max(0.0, start), min(duration, end)) for start, end in result if end > start]


def extract_selected_features(wav_path: str | Path) -> dict[str, float]:
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"WAVファイルが見つかりません: {path}")
    if path.suffix.lower() != ".wav":
        raise ValueError("このAPIの入力はWAV形式に限定しています")

    info = sf.info(str(path))
    if info.frames <= 0:
        raise ValueError("空の音声ファイルです")
    y, sample_rate = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("音声サンプルが空、または非有限値を含みます")

    duration = len(y) / float(sample_rate)
    rms = librosa.feature.rms(
        y=y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH
    )[0]
    if rms.size == 0:
        raise ValueError("RMSフレームを生成できません")
    threshold = max(
        float(np.percentile(rms, 65)) * 0.35,
        float(np.max(rms)) * 0.03,
        1e-5,
    )
    speech_mask = rms > threshold
    times = librosa.frames_to_time(
        np.arange(len(rms)), sr=sample_rate, hop_length=HOP_LENGTH
    )
    speech_segments = _segments(speech_mask, times, duration)
    silence_segments = _segments(~speech_mask, times, duration)
    if not speech_segments:
        raise ValueError("発話区間を検出できません")

    speech_duration = sum(end - start for start, end in speech_segments)
    silence_duration = max(duration - speech_duration, 0.0)
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13)

    values = [
        float(np.std(mfcc[6])),
        float(sum((end - start) > 0.5 for start, end in silence_segments)),
        float(np.min(mfcc[10])),
        float(np.std(mfcc[5])),
        float(silence_duration / duration),
        float(speech_segments[0][0] / duration),
        float(speech_duration / duration),
    ]
    if not np.isfinite(values).all():
        raise ValueError("抽出特徴量に非有限値があります")
    return dict(zip(FEATURE_COLUMNS, values))
