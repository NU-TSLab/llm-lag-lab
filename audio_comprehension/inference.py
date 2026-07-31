"""Public inference API for the supplied acoustic classifier."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .feature_extraction import FEATURE_COLUMNS, extract_selected_features

LABELS = ("低", "中", "高")
LABEL_TO_SCORE = {"低": 1.0, "中": 2.0, "高": 3.0}
PACKAGE_DIR = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AudioComprehensionPredictor:
    """Load the trusted bundled artifacts and score one or more WAV files."""

    def __init__(
        self,
        model_path: str | Path = PACKAGE_DIR / "audio_model.pkl",
        scaler_path: str | Path = PACKAGE_DIR / "audio_scaler.pkl",
        metadata_path: str | Path = PACKAGE_DIR / "model_metadata.json",
        *,
        verify_hashes: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        if metadata["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError("モデルメタデータの特徴量名または順序が一致しません")
        if verify_hashes:
            for path, key in (
                (self.model_path, "model_sha256"),
                (self.scaler_path, "scaler_sha256"),
            ):
                if _sha256(path) != metadata[key]:
                    raise ValueError(f"モデル資産のSHA-256が一致しません: {path}")

        # pickleは任意コードを実行し得るため、信頼済み・ハッシュ検証済み資産に限定。
        with self.model_path.open("rb") as file:
            self.model = pickle.load(file)
        with self.scaler_path.open("rb") as file:
            self.scaler = pickle.load(file)

    def _predict_features(
        self, features: dict[str, float], warnings: list[str]
    ) -> dict[str, Any]:
        matrix = np.asarray([[features[name] for name in FEATURE_COLUMNS]], dtype=float)
        probability_values = self.model.predict_proba(self.scaler.transform(matrix))[0]
        by_label = {
            str(label): float(probability)
            for label, probability in zip(self.model.classes_, probability_values)
        }
        probabilities = {label: by_label[label] for label in LABELS}
        label = max(LABELS, key=probabilities.__getitem__)
        score = sum(LABEL_TO_SCORE[name] * probabilities[name] for name in LABELS)
        return {
            "label": label,
            "score": round(float(score), 6),
            "probabilities": {
                name: round(probabilities[name], 6) for name in LABELS
            },
            "features": {
                name: round(float(features[name]), 10) for name in FEATURE_COLUMNS
            },
            "warnings": warnings,
        }

    def predict_one(
        self, wav_path: str | Path, transcript: str | None = None
    ) -> dict[str, Any]:
        """Score one WAV. Transcript is accepted for API compatibility, but unused."""
        del transcript
        features = extract_selected_features(wav_path)
        return self._predict_features(
            features,
            [
                "single_utterance_out_of_training_unit",
                "reconstructed_extractor_not_original_0618_pipeline",
            ],
        )

    def predict_many(
        self, wav_paths: Iterable[str | Path], transcript: str | None = None
    ) -> dict[str, Any]:
        """Average features across utterances, matching the participant-level design."""
        del transcript
        rows = [extract_selected_features(path) for path in wav_paths]
        if not rows:
            raise ValueError("1件以上のWAVを指定してください")
        averaged = {
            name: float(np.mean([row[name] for row in rows]))
            for name in FEATURE_COLUMNS
        }
        warnings = ["reconstructed_extractor_not_original_0618_pipeline"]
        if len(rows) != 6:
            warnings.append(f"training_used_6_utterances_received_{len(rows)}")
        return self._predict_features(averaged, warnings)
