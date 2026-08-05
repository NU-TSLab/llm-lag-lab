"""DBに依存しない階層検索特徴量と理解度統合。"""
from __future__ import annotations

import math
from collections import Counter
from statistics import fmean, pstdev

LABELS = ("低", "中", "高")


def retrieval_features(hits: list[dict]) -> dict:
    """類似度降順の検索結果から、依頼書指定の特徴量を計算する。"""
    total = len(hits)
    levels = Counter(int(h["level"]) for h in hits)
    types = Counter(str(h["type"]) for h in hits)
    similarities = [float(h["similarity"]) for h in hits]
    features: dict[str, object] = {"retrieved_count": total}
    for level in range(3):
        features[f"L{level}_count"] = levels[level]
        features[f"L{level}_ratio"] = levels[level] / total if total else 0.0
    features["mean_level"] = (
        sum(level * count for level, count in levels.items()) / total if total else 0.0
    )
    features["level_entropy"] = -sum(
        (count / total) * math.log2(count / total) for count in levels.values() if count
    ) if total else 0.0
    features["type_counts"] = dict(sorted(types.items()))
    features["type_ratios"] = {
        key: value / total for key, value in sorted(types.items())
    } if total else {}
    features["max_similarity"] = max(similarities) if similarities else 0.0
    features["mean_similarity"] = fmean(similarities) if similarities else 0.0
    features["similarity_std"] = pstdev(similarities) if len(similarities) > 1 else 0.0
    features["first_last_similarity_gap"] = (
        similarities[0] - similarities[-1] if len(similarities) > 1 else 0.0
    )
    return features


def hierarchy_score(features: dict) -> float:
    """平均階層を理解度と同じ1～3尺度へ写像する。"""
    return 1.0 + float(features.get("mean_level", 0.0))


def classify_score(score: float, thresholds: dict) -> str:
    if score <= float(thresholds["low_max"]):
        return "低"
    if score <= float(thresholds["medium_max"]):
        return "中"
    return "高"


def estimate_comprehension(
    sentence_score: float,
    vocabulary_score: float,
    features: dict,
    config: dict,
    method: str = "integrated",
    audio_score: float | None = None,
) -> dict:
    weights = config["weights"]
    components = {
        "sentence": float(sentence_score),
        "technical_vocabulary": float(vocabulary_score),
        "hierarchy": hierarchy_score(features),
        "audio": float(audio_score) if audio_score is not None else 2.0,
    }
    enabled = {
        "existing": ("sentence", "technical_vocabulary"),
        "hierarchy_only": ("hierarchy",),
        "integrated": ("sentence", "technical_vocabulary", "hierarchy"),
        "future_audio": ("sentence", "technical_vocabulary", "hierarchy", "audio"),
    }
    if method not in enabled:
        raise ValueError(f"Unknown method: {method}")
    keys = enabled[method]
    active = {key: float(weights.get(key, 0.0)) for key in keys}
    if method == "hierarchy_only":
        active["hierarchy"] = 1.0
    denominator = sum(active.values())
    if denominator <= 0:
        raise ValueError("Active weights must have a positive sum")
    score = sum(components[key] * active[key] for key in keys) / denominator
    return {
        "method": method,
        "score": score,
        "comprehension": classify_score(score, config["thresholds"]),
        "components": components,
    }
