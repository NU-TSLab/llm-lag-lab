#!/usr/bin/env python3
"""調査資料とのギャップを補うASCOE追加特徴抽出。元データは変更しない。"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "20260831/ascoe_stage12/source"
OUT = Path(__file__).resolve().parent / "ascoe_feature_analysis"
BASE = OUT / "ascoe_audio_features_per_response.csv"
SR, NFFT, HOP = 16000, 2048, 512


def stats(row, name, values, extended=False):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    names = ["mean", "std", "median", "min", "max"]
    for key in names:
        row[f"{name}_{key}"] = np.nan
    if extended:
        row[f"{name}_skew"] = row[f"{name}_kurtosis"] = np.nan
    if not len(x):
        return
    vals = [np.mean(x), np.std(x), np.median(x), np.min(x), np.max(x)]
    for key, value in zip(names, vals):
        row[f"{name}_{key}"] = float(value)
    if extended:
        row[f"{name}_skew"] = float(skew(x, bias=False)) if len(x) > 2 else 0.0
        row[f"{name}_kurtosis"] = float(kurtosis(x, bias=False)) if len(x) > 3 else 0.0


def formants(y, rms):
    """有声らしい高エネルギーフレームをLPC解析しF1--F3を返す。"""
    frames = librosa.util.frame(y, frame_length=NFFT, hop_length=HOP).T
    n = min(len(frames), len(rms))
    frames, rms = frames[:n], rms[:n]
    threshold = np.percentile(rms, 60)
    candidates = np.flatnonzero(rms >= threshold)
    if len(candidates) > 250:
        candidates = candidates[np.linspace(0, len(candidates) - 1, 250).astype(int)]
    values = [[], [], []]
    window = np.hamming(NFFT)
    for idx in candidates:
        frame = frames[idx].astype(float)
        frame = np.append(frame[0], frame[1:] - 0.97 * frame[:-1]) * window
        try:
            coeff = librosa.lpc(frame, order=12)
            roots = np.roots(coeff)
            roots = roots[np.imag(roots) >= 0]
            hz = np.sort(np.angle(roots) * SR / (2 * np.pi))
            hz = hz[(hz > 90) & (hz < 5000)]
            if len(hz) >= 3:
                for j in range(3):
                    values[j].append(hz[j])
        except (FloatingPointError, np.linalg.LinAlgError):
            continue
    return values


def extract(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = np.asarray(y, dtype=np.float32)
    row = {"response_id": path.stem}
    stft = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP))
    power = stft**2
    rms = librosa.feature.rms(S=stft, frame_length=NFFT)[0]

    # 時間領域・包絡・動的変化
    stats(row, "short_time_energy", rms**2, True)
    envelope = np.max(librosa.util.frame(np.abs(y), frame_length=NFFT, hop_length=HOP), axis=0)
    stats(row, "temporal_envelope", envelope, True)
    onset = librosa.onset.onset_strength(S=librosa.power_to_db(power + 1e-12), sr=SR, hop_length=HOP)
    stats(row, "onset_strength", onset, True)
    row["onset_count"] = int(len(librosa.onset.onset_detect(onset_envelope=onset, sr=SR, hop_length=HOP)))
    row["onset_per_minute"] = row["onset_count"] / max(len(y) / SR / 60, 1e-9)

    # スペクトルの未使用項目
    norm = stft / (np.sum(stft, axis=0, keepdims=True) + 1e-12)
    entropy = -np.sum(norm * np.log2(norm + 1e-12), axis=0) / np.log2(stft.shape[0])
    stats(row, "spectral_entropy", entropy, True)
    flux = np.sqrt(np.sum(np.diff(norm, axis=1) ** 2, axis=0))
    stats(row, "spectral_flux", flux, True)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    x = (freqs - freqs.mean()) / freqs.std()
    log_power = librosa.power_to_db(power + 1e-12)
    slopes = np.mean(x[:, None] * (log_power - log_power.mean(axis=0)), axis=0) / freqs.std()
    stats(row, "spectral_slope_db_per_hz", slopes, True)
    contrast = librosa.feature.spectral_contrast(S=stft, sr=SR, n_fft=NFFT, hop_length=HOP)
    for i, values in enumerate(contrast, 1):
        stats(row, f"spectral_contrast_band{i}", values)

    # Log-Mel：固定長化のため40帯域の平均と標準偏差
    mel = librosa.feature.melspectrogram(S=power, sr=SR, n_mels=40, fmin=50, fmax=7600)
    logmel = librosa.power_to_db(mel + 1e-12)
    for i, values in enumerate(logmel, 1):
        row[f"logmel{i}_mean"] = float(np.mean(values))
        row[f"logmel{i}_std"] = float(np.std(values))

    # MFCCの二次差分（加速度）
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel + 1e-12), n_mfcc=13)
    delta2 = librosa.feature.delta(mfcc, order=2)
    for i, values in enumerate(delta2, 1):
        stats(row, f"mfcc_delta2_{i}", values)

    # 韻律・声質（フレーム単位の近似値を含む）
    f0, voiced, prob = librosa.pyin(y, fmin=60, fmax=500, sr=SR, frame_length=NFFT, hop_length=HOP)
    valid = np.isfinite(f0)
    vf0 = f0[valid]
    if len(vf0):
        row["f0_percentile20_hz"] = float(np.percentile(vf0, 20))
        row["f0_percentile80_hz"] = float(np.percentile(vf0, 80))
        row["f0_percentile_range_hz"] = row["f0_percentile80_hz"] - row["f0_percentile20_hz"]
        t = np.flatnonzero(valid) * HOP / SR
        row["f0_slope_hz_per_second"] = float(np.polyfit(t, vf0, 1)[0]) if len(vf0) > 1 else 0.0
        periods = 1 / vf0
        row["jitter_local"] = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods)) if len(periods) > 1 else 0.0
        vrms = rms[:len(valid)][valid[:len(rms)]]
        row["shimmer_frame_proxy"] = float(np.mean(np.abs(np.diff(vrms))) / np.mean(vrms)) if len(vrms) > 1 and np.mean(vrms) else 0.0
    else:
        for c in ["f0_percentile20_hz", "f0_percentile80_hz", "f0_percentile_range_hz",
                  "f0_slope_hz_per_second", "jitter_local", "shimmer_frame_proxy"]:
            row[c] = np.nan

    # 自己相関調波性（HNR近似）
    hnr = []
    frames = librosa.util.frame(y, frame_length=NFFT, hop_length=HOP).T
    for idx in np.flatnonzero(valid):
        if idx >= len(frames):
            continue
        lag = int(round(SR / f0[idx]))
        frame = frames[idx] - frames[idx].mean()
        den = np.dot(frame, frame)
        if lag > 0 and lag < len(frame) and den > 0:
            r = np.dot(frame[:-lag], frame[lag:]) / den
            r = np.clip(r, 1e-6, 1 - 1e-6)
            hnr.append(10 * np.log10(r / (1 - r)))
    stats(row, "hnr_autocorrelation_db", hnr, True)

    # LPCフォルマント。短い窓による推定なので近似値として明記する。
    for i, values in enumerate(formants(y, rms), 1):
        stats(row, f"formant_f{i}_hz", values, True)
    return row


def eta_squared(frame, feature, group):
    q = frame[[feature, group]].dropna()
    grand = q[feature].mean()
    total = float(((q[feature] - grand) ** 2).sum())
    if total <= 0:
        return 0.0
    between = sum(len(g) * (g[feature].mean() - grand) ** 2 for _, g in q.groupby(group))
    return float(between / total)


def main():
    base = pd.read_csv(BASE)
    rows, errors = [], []
    files = sorted(SRC.glob("*.mp3"))
    for i, path in enumerate(files, 1):
        try:
            rows.append(extract(path))
        except Exception as exc:
            errors.append({"audio_file": path.name, "error": f"{type(exc).__name__}: {exc}"})
        print(f"追加抽出 {i}/{len(files)}", flush=True)
    added = pd.DataFrame(rows)
    merged = base.merge(added, on="response_id", how="left", validate="one_to_one")
    added.to_csv(OUT / "ascoe_supplemental_features_per_response.csv", index=False, encoding="utf-8-sig")
    merged.to_csv(OUT / "ascoe_audio_features_expanded_per_response.csv", index=False, encoding="utf-8-sig")
    numeric = [c for c in added.select_dtypes(include=np.number).columns]
    effects = pd.DataFrame([
        {"feature": c,
         "participant_eta_squared": eta_squared(merged, c, "participant_id"),
         "question_type_eta_squared": eta_squared(merged, c, "question_type"),
         "question_id_eta_squared": eta_squared(merged, c, "question_id")}
        for c in numeric
    ])
    effects.to_csv(OUT / "ascoe_supplemental_group_effect_sizes.csv", index=False, encoding="utf-8-sig")
    for group, name in [("participant_id", "participant"), ("question_type", "question_type"), ("question_id", "question_id")]:
        agg = merged.groupby(group)[numeric].agg(["mean", "std", "median", "min", "max"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg.insert(0, "response_count", merged.groupby(group).size())
        agg.reset_index().to_csv(OUT / f"ascoe_supplemental_features_by_{name}.csv", index=False, encoding="utf-8-sig")
    summary = {
        "audio_files": len(files), "successful": len(added), "errors": errors,
        "supplemental_numeric_features": len(numeric), "expanded_columns_total": len(merged.columns),
        "missing_cells_supplemental": int(added.isna().sum().sum()),
        "top_participant_effects": effects.nlargest(15, "participant_eta_squared").to_dict("records"),
        "top_question_type_effects": effects.nlargest(15, "question_type_eta_squared").to_dict("records"),
    }
    (OUT / "ascoe_supplemental_feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
