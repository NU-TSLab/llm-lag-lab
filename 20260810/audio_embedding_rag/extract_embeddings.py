#!/usr/bin/env python3
"""Extract frozen WavLM/HuBERT utterance embeddings without changing source data."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import AutoFeatureExtractor, AutoModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = {
    "wavlm_base_plus": "microsoft/wavlm-base-plus",
    "hubert_base_ls960": "facebook/hubert-base-ls960",
}
LAYERS = (12,)
WINDOW_SECONDS = 15


def read_csv(path: Path, encoding: str = "utf-8-sig") -> list[dict[str, str]]:
    with path.open(encoding=encoding, newline="") as f:
        return list(csv.DictReader(f))


def participant_id(name: str) -> str:
    return re.sub(r"_q\d+.*$", "", Path(name).stem, flags=re.I)


def question_no(name: str) -> int:
    match = re.search(r"_q(\d+)", Path(name).stem, flags=re.I)
    if not match:
        raise ValueError(f"question number missing: {name}")
    return int(match.group(1))


def load_audio(path: Path) -> tuple[np.ndarray, float]:
    sr, signal = wavfile.read(path)
    if signal.ndim == 2:
        signal = signal.astype(np.float32).mean(axis=1)
    else:
        signal = signal.astype(np.float32)
    scale = max(float(np.iinfo(np.int16).max), float(np.abs(signal).max()), 1.0)
    signal = signal / scale
    if sr != 16000:
        divisor = int(np.gcd(sr, 16000))
        signal = resample_poly(signal, 16000 // divisor, sr // divisor).astype(np.float32)
    return signal, len(signal) / 16000.0


def l2(vector: np.ndarray) -> tuple[np.ndarray, float]:
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-12), norm


def main() -> None:
    scores = read_csv(ROOT / "score.csv", "cp932")
    score_key = {r[list(r)[0]].strip(): r for r in scores}
    labels = {p: r[list(r)[2]].strip() for p, r in score_key.items()}
    numeric_scores = {}
    for p, row in score_key.items():
        for key in list(row)[1:2]:
            try:
                numeric_scores[p] = float(row[key])
            except (TypeError, ValueError):
                numeric_scores[p] = None
    corrected = {r["audio_file"]: r["corrected_transcription"] for r in read_csv(ROOT / "20260810/transcription_correction_audit.csv")}
    records = []
    for path in sorted((ROOT / "audio_inputs").glob("*.wav")):
        name = path.name
        pid = participant_id(name)
        if not path.exists() or pid not in labels:
            raise RuntimeError(f"unmatched input: {name}, participant={pid}")
        records.append({
            "audio_file": name,
            "audio_path": str(path),
            "participant_id": pid,
            "question_no": question_no(name),
            "true_label": labels[pid],
            "test_score": numeric_scores.get(pid),
            "transcript": corrected[name],
        })
    if len(records) != 120 or len({r["participant_id"] for r in records}) != 20:
        raise RuntimeError("expected 120 responses from 20 participants")

    output = {"records": records, "models": {}, "layers": LAYERS,
              "pooling": "15s_window_frame_weighted_mean_then_l2", "window_seconds": WINDOW_SECONDS}
    for short_name, model_name in MODELS.items():
        started = time.time()
        extractor = AutoFeatureExtractor.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True).eval()
        revision = hashlib.sha256(
            json.dumps(model.config.to_dict(), sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        matrices = {layer: [] for layer in LAYERS}
        norms = {layer: [] for layer in LAYERS}
        durations = []
        for index, record in enumerate(records, 1):
            signal, duration = load_audio(Path(record["audio_path"]))
            sums = {layer: np.zeros(768, dtype=np.float64) for layer in LAYERS}
            frame_counts = {layer: 0 for layer in LAYERS}
            window_samples = WINDOW_SECONDS * 16000
            for start in range(0, len(signal), window_samples):
                window = signal[start:start + window_samples]
                inputs = extractor(window, sampling_rate=16000, return_tensors="pt")
                with torch.inference_mode():
                    result = model(**inputs)
                hidden = result.last_hidden_state[0]
                sums[12] += hidden.sum(dim=0).cpu().numpy()
                frame_counts[12] += hidden.shape[0]
                del result
            for layer in LAYERS:
                pooled = (sums[layer] / frame_counts[layer]).astype(np.float32)
                normalized, norm = l2(pooled)
                matrices[layer].append(normalized)
                norms[layer].append(norm)
            durations.append(duration)
            if index % 10 == 0:
                print(f"{short_name}: {index}/120", flush=True)
        model_output = HERE / f"{short_name}_embeddings.npz"
        np.savez_compressed(
            model_output,
            **{f"layer_{layer}": np.asarray(matrices[layer], dtype=np.float32) for layer in LAYERS},
            **{f"norm_{layer}": np.asarray(norms[layer], dtype=np.float32) for layer in LAYERS},
            durations=np.asarray(durations, dtype=np.float32),
        )
        output["models"][short_name] = {
            "model_name": model_name,
            "revision": revision,
            "file": model_output.name,
            "seconds": time.time() - started,
        }
        del model
    (HERE / "embedding_manifest.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output["models"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
