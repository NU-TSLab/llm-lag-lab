#!/usr/bin/env python3
"""検索結果JSONと既存2指標を統合して理解度を出力する。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tree_core import estimate_comprehension, retrieval_features

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentence-score", type=float, required=True)
    parser.add_argument("--vocabulary-score", type=float, required=True)
    parser.add_argument("--search-result", type=Path, required=True)
    parser.add_argument("--method", choices=("existing", "hierarchy_only", "integrated", "future_audio"),
                        default="integrated")
    parser.add_argument("--audio-score", type=float)
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["comprehension"]
    payload = json.loads(args.search_result.read_text(encoding="utf-8"))
    features = payload.get("features") or retrieval_features(payload["hits"])
    result = estimate_comprehension(args.sentence_score, args.vocabulary_score, features,
                                    config, args.method, args.audio_score)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
