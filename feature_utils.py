"""Audio feature extraction utilities for Japanese answer recordings."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks


def safe_div(numerator: float, denominator: float) -> float:
    """Return numerator / denominator or NaN when denominator is unavailable."""
    if denominator is None or denominator == 0 or math.isnan(float(denominator)):
        return np.nan
    return float(numerator) / float(denominator)


def _stats(prefix: str, values: np.ndarray) -> dict[str, float]:
    """Return common statistics for a one-dimensional array."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_range": np.nan,
        }
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_range": float(np.max(values) - np.min(values)),
    }


def load_audio(path: Path, target_sr: int | None = 16000) -> tuple[np.ndarray, int, int]:
    """Load audio as mono floating point samples and return original channel count."""
    info = sf.info(str(path))
    channels = int(info.channels)
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return y.astype(np.float32), int(sr), channels


def _segments_from_mask(mask: np.ndarray, frame_times: np.ndarray, duration_sec: float) -> list[tuple[float, float]]:
    """Convert a boolean frame mask into contiguous time segments."""
    segments: list[tuple[float, float]] = []
    start: float | None = None
    for is_active, time_value in zip(mask, frame_times):
        if is_active and start is None:
            start = float(time_value)
        elif not is_active and start is not None:
            segments.append((start, float(time_value)))
            start = None
    if start is not None:
        segments.append((start, duration_sec))
    return [(max(0.0, s), min(duration_sec, e)) for s, e in segments if e > s]


def detect_speech_and_silence(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Estimate speech and silence segments with an RMS energy threshold."""
    duration = safe_div(len(y), sr)
    hop_length = 512
    frame_length = 2048
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    if rms.size == 0:
        threshold = np.nan
        speech_mask = np.array([], dtype=bool)
    else:
        threshold = max(float(np.percentile(rms, 65)) * 0.35, float(np.max(rms)) * 0.03, 1e-5)
        speech_mask = rms > threshold
    speech_segments = _segments_from_mask(speech_mask, times, duration)
    silence_segments = _segments_from_mask(~speech_mask, times, duration)
    speech_durations = np.array([e - s for s, e in speech_segments], dtype=float)
    silence_durations = np.array([e - s for s, e in silence_segments], dtype=float)
    voiced_duration = float(np.sum(speech_durations)) if speech_durations.size else 0.0
    silence_duration = float(np.sum(silence_durations)) if silence_durations.size else max(duration, 0.0)

    long_pause_positions = [((s + e) / 2.0) / duration for s, e in silence_segments if (e - s) >= 1.0 and duration > 0]
    longest_silence = max(silence_segments, key=lambda item: item[1] - item[0], default=None)
    initial_silence = speech_segments[0][0] if speech_segments else duration
    final_silence = duration - speech_segments[-1][1] if speech_segments else duration

    return {
        "rms_values": rms,
        "speech_segments": speech_segments,
        "silence_segments": silence_segments,
        "voiced_duration_sec": voiced_duration,
        "unvoiced_duration_sec": max(duration - voiced_duration, 0.0),
        "speech_ratio": safe_div(voiced_duration, duration),
        "silence_ratio": safe_div(max(duration - voiced_duration, 0.0), duration),
        "silence_duration_sec": silence_duration,
        "num_speech_segments": len(speech_segments),
        "mean_speech_segment_duration": float(np.nanmean(speech_durations)) if speech_durations.size else np.nan,
        "median_speech_segment_duration": float(np.nanmedian(speech_durations)) if speech_durations.size else np.nan,
        "std_speech_segment_duration": float(np.nanstd(speech_durations)) if speech_durations.size else np.nan,
        "max_speech_segment_duration": float(np.nanmax(speech_durations)) if speech_durations.size else np.nan,
        "min_speech_segment_duration": float(np.nanmin(speech_durations)) if speech_durations.size else np.nan,
        "num_short_segments_under_1s": int(np.sum(speech_durations < 1.0)) if speech_durations.size else 0,
        "num_long_segments_over_5s": int(np.sum(speech_durations > 5.0)) if speech_durations.size else 0,
        "segment_duration_cv": safe_div(float(np.nanstd(speech_durations)), float(np.nanmean(speech_durations))) if speech_durations.size else np.nan,
        "num_silent_pauses": len(silence_segments),
        "mean_silent_pause_duration": float(np.nanmean(silence_durations)) if silence_durations.size else np.nan,
        "median_silent_pause_duration": float(np.nanmedian(silence_durations)) if silence_durations.size else np.nan,
        "std_silent_pause_duration": float(np.nanstd(silence_durations)) if silence_durations.size else np.nan,
        "max_silent_pause_duration": float(np.nanmax(silence_durations)) if silence_durations.size else np.nan,
        "min_silent_pause_duration": float(np.nanmin(silence_durations)) if silence_durations.size else np.nan,
        "pause_rate_per_sec": safe_div(len(silence_segments), duration),
        "pause_rate_per_min": safe_div(len(silence_segments), duration / 60.0),
        "longest_silence_position_ratio": ((longest_silence[0] + longest_silence[1]) / 2.0 / duration) if longest_silence and duration > 0 else np.nan,
        "initial_silence_duration": initial_silence,
        "final_silence_duration": final_silence,
        "initial_response_delay_sec": initial_silence,
        "final_trailing_silence_sec": final_silence,
        "pause_duration_ratio": safe_div(silence_duration, duration),
        "num_long_pauses_over_0_5s": int(np.sum(silence_durations > 0.5)) if silence_durations.size else 0,
        "num_long_pauses_over_1_0s": int(np.sum(silence_durations > 1.0)) if silence_durations.size else 0,
        "num_long_pauses_over_2_0s": int(np.sum(silence_durations > 2.0)) if silence_durations.size else 0,
        "long_pause_ratio": safe_div(float(np.sum(silence_durations > 1.0)), len(silence_durations)) if silence_durations.size else np.nan,
        "first_speech_start_ratio": safe_div(speech_segments[0][0], duration) if speech_segments else np.nan,
        "last_speech_end_ratio": safe_div(speech_segments[-1][1], duration) if speech_segments else np.nan,
        "first_long_pause_position_ratio": long_pause_positions[0] if long_pause_positions else np.nan,
        "last_long_pause_position_ratio": long_pause_positions[-1] if long_pause_positions else np.nan,
    }


def extract_audio_features(path: Path) -> dict[str, Any]:
    """Extract core acoustic features from one audio file."""
    y, sr, channels = load_audio(path)
    duration = safe_div(len(y), sr)
    features: dict[str, Any] = {
        "duration_sec": duration,
        "sample_rate": sr,
        "num_samples": len(y),
        "channels_before_mono_conversion": channels,
        "total_duration_sec": duration,
        "audio_peak_amplitude": float(np.max(np.abs(y))) if y.size else np.nan,
        "audio_mean_amplitude": float(np.mean(y)) if y.size else np.nan,
        "audio_std_amplitude": float(np.std(y)) if y.size else np.nan,
    }

    speech = detect_speech_and_silence(y, sr)
    rms = speech.pop("rms_values")
    features.update(speech)
    features.update(_stats("rms", rms))

    energy = rms**2
    features.update(_stats("energy", energy))
    features.update(_intensity_features(rms))
    features.update(_spectral_features(y, sr))
    features.update(_syllable_features(rms, duration, features["voiced_duration_sec"]))
    features.update(_pitch_and_voice_quality_features(y, sr))
    features.update(_opensmile_features(path))
    features["fluency_score_proxy"] = safe_div(features.get("speech_rate_syllables_per_sec", np.nan), 1.0 + features.get("pause_duration_ratio", 0.0))
    features["silence_heaviness_proxy"] = features.get("pause_duration_ratio", np.nan)
    features["answer_length_proxy"] = duration
    return features


def _intensity_features(rms: np.ndarray) -> dict[str, float]:
    """Extract intensity-like features from RMS energy."""
    intensity = 20.0 * np.log10(np.maximum(rms, 1e-10))
    out = {
        "intensity_q25": float(np.nanpercentile(intensity, 25)) if intensity.size else np.nan,
        "intensity_q75": float(np.nanpercentile(intensity, 75)) if intensity.size else np.nan,
    }
    out.update(_stats("intensity", intensity))
    out["intensity_iqr"] = out["intensity_q75"] - out["intensity_q25"] if np.isfinite(out["intensity_q75"]) else np.nan
    x = np.arange(len(intensity), dtype=float)
    out["intensity_slope"] = float(np.polyfit(x, intensity, 1)[0]) if len(intensity) > 1 else np.nan
    out["intensity_final_slope"] = float(np.polyfit(x[-10:], intensity[-10:], 1)[0]) if len(intensity) > 10 else np.nan
    out["rms_slope"] = float(np.polyfit(x, rms, 1)[0]) if len(rms) > 1 else np.nan
    out["loudness_variability"] = out["intensity_std"]
    out["intensity_cv"] = safe_div(out["intensity_std"], abs(out["intensity_mean"]))
    return out


def _spectral_features(y: np.ndarray, sr: int) -> dict[str, float]:
    """Extract MFCC and spectral descriptors with librosa."""
    out: dict[str, float] = {}
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    for idx in range(13):
        values = mfcc[idx]
        out[f"mfcc_{idx + 1}_mean"] = float(np.mean(values))
        out[f"mfcc_{idx + 1}_std"] = float(np.std(values))
        out[f"mfcc_{idx + 1}_min"] = float(np.min(values))
        out[f"mfcc_{idx + 1}_max"] = float(np.max(values))
    spectral_items = {
        "spectral_centroid": librosa.feature.spectral_centroid(y=y, sr=sr)[0],
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr)[0],
        "spectral_rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr)[0],
        "spectral_flatness": librosa.feature.spectral_flatness(y=y)[0],
        "spectral_contrast": librosa.feature.spectral_contrast(y=y, sr=sr),
        "zero_crossing_rate": librosa.feature.zero_crossing_rate(y=y)[0],
    }
    for name, values in spectral_items.items():
        out[f"{name}_mean"] = float(np.mean(values))
        out[f"{name}_std"] = float(np.std(values))
    return out


def _syllable_features(rms: np.ndarray, duration: float, voiced_duration: float) -> dict[str, float]:
    """Approximate syllable nuclei from RMS peaks."""
    if rms.size == 0:
        peaks = np.array([], dtype=int)
    else:
        prominence = max(float(np.std(rms)) * 0.4, 1e-6)
        peaks, _ = find_peaks(rms, distance=3, prominence=prominence)
    peak_count = int(len(peaks))
    peak_intervals = np.diff(peaks).astype(float) if peak_count > 1 else np.array([])
    return {
        "estimated_syllable_count": peak_count,
        "speech_rate_syllables_per_sec": safe_div(peak_count, duration),
        "articulation_rate_syllables_per_sec_voiced": safe_div(peak_count, voiced_duration),
        "syllable_peak_count": peak_count,
        "syllable_peak_rate": safe_div(peak_count, duration),
        "articulation_tempo_variability": float(np.std(peak_intervals)) if peak_intervals.size else np.nan,
    }


def _pitch_and_voice_quality_features(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Extract Praat/Parselmouth pitch and voice-quality features when available."""
    keys = [
        "f0_mean",
        "f0_median",
        "f0_std",
        "f0_min",
        "f0_max",
        "f0_range",
        "f0_q25",
        "f0_q75",
        "f0_iqr",
        "f0_slope",
        "f0_abs_slope_mean",
        "f0_final_slope",
        "f0_first_value",
        "f0_last_value",
        "f0_voiced_ratio",
        "f0_num_voiced_frames",
        "f0_num_unvoiced_frames",
        "f0_min_position_ratio",
        "f0_max_position_ratio",
        "f0_variability",
        "f0_cv",
        "jitter_local",
        "jitter_local_absolute",
        "jitter_rap",
        "jitter_ppq5",
        "shimmer_local",
        "shimmer_local_db",
        "shimmer_apq3",
        "shimmer_apq5",
        "hnr_mean",
        "hnr_std",
        "hnr_min",
        "hnr_max",
        "voice_quality_error_message",
    ]
    out: dict[str, Any] = {key: np.nan for key in keys}
    out["voice_quality_error_message"] = ""
    try:
        import parselmouth  # type: ignore
        from parselmouth.praat import call  # type: ignore

        snd = parselmouth.Sound(y, sampling_frequency=sr)
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
        f0 = pitch.selected_array["frequency"]
        voiced = f0[f0 > 0]
        if voiced.size:
            positions = np.where(f0 > 0)[0]
            x = np.arange(len(voiced), dtype=float)
            out.update(
                {
                    "f0_mean": float(np.mean(voiced)),
                    "f0_median": float(np.median(voiced)),
                    "f0_std": float(np.std(voiced)),
                    "f0_min": float(np.min(voiced)),
                    "f0_max": float(np.max(voiced)),
                    "f0_range": float(np.max(voiced) - np.min(voiced)),
                    "f0_q25": float(np.percentile(voiced, 25)),
                    "f0_q75": float(np.percentile(voiced, 75)),
                    "f0_slope": float(np.polyfit(x, voiced, 1)[0]) if voiced.size > 1 else np.nan,
                    "f0_abs_slope_mean": float(np.mean(np.abs(np.diff(voiced)))) if voiced.size > 1 else np.nan,
                    "f0_final_slope": float(np.polyfit(x[-10:], voiced[-10:], 1)[0]) if voiced.size > 10 else np.nan,
                    "f0_first_value": float(voiced[0]),
                    "f0_last_value": float(voiced[-1]),
                    "f0_voiced_ratio": safe_div(len(voiced), len(f0)),
                    "f0_num_voiced_frames": int(len(voiced)),
                    "f0_num_unvoiced_frames": int(len(f0) - len(voiced)),
                    "f0_min_position_ratio": safe_div(positions[int(np.argmin(voiced))], len(f0)),
                    "f0_max_position_ratio": safe_div(positions[int(np.argmax(voiced))], len(f0)),
                    "f0_variability": float(np.std(voiced)),
                }
            )
            out["f0_iqr"] = out["f0_q75"] - out["f0_q25"]
            out["f0_cv"] = safe_div(out["f0_std"], out["f0_mean"])

        point_process = call(snd, "To PointProcess (periodic, cc)", 75, 600)
        out["jitter_local"] = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["jitter_local_absolute"] = call(point_process, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3)
        out["jitter_rap"] = call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
        out["jitter_ppq5"] = call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer_local"] = call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["shimmer_local_db"] = call([snd, point_process], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["shimmer_apq3"] = call([snd, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        out["shimmer_apq5"] = call([snd, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        hnr = snd.to_harmonicity_cc()
        hnr_values = hnr.values[hnr.values != -200]
        if hnr_values.size:
            out["hnr_mean"] = float(np.mean(hnr_values))
            out["hnr_std"] = float(np.std(hnr_values))
            out["hnr_min"] = float(np.min(hnr_values))
            out["hnr_max"] = float(np.max(hnr_values))
    except Exception as exc:  # pragma: no cover - depends on optional Praat extraction
        out["voice_quality_error_message"] = str(exc)
    return out


def _opensmile_features(path: Path) -> dict[str, Any]:
    """Extract eGeMAPSv02 features when opensmile is installed."""
    out: dict[str, Any] = {"egemaps_error_message": ""}
    try:
        import opensmile  # type: ignore

        smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        frame = smile.process_file(str(path))
        for column, value in frame.iloc[0].items():
            out[f"egemaps_{column}"] = float(value) if np.isscalar(value) else value
    except Exception as exc:  # pragma: no cover - optional dependency
        out["egemaps_error_message"] = str(exc)
    return out
