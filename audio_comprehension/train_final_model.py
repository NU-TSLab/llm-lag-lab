"""Train and save a participant-level final acoustic model."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from feature_extraction import FEATURE_COLUMNS, RAW_FEATURE_COLUMNS

LABELS = {"低", "中", "高"}


def participant_id(filename: object) -> str:
    return re.sub(r"_q\d+(?:-\d+)?$", "", Path(str(filename)).stem, flags=re.I)


def read_scores(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            frame = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    else:
        raise ValueError("score.csvの文字コードを判定できません") from last_error
    frame = frame.iloc[:, :3].copy()
    frame.columns = ["participant_id", "test_score", "label"]
    frame["participant_id"] = frame["participant_id"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip()
    unknown = set(frame["label"]) - LABELS
    if unknown:
        raise ValueError(f"未対応ラベル: {sorted(unknown)}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    raw = pd.read_csv(args.features, encoding="utf-8-sig")
    missing = [name for name in ("ファイル名", *RAW_FEATURE_COLUMNS) if name not in raw]
    if missing:
        raise ValueError(f"不足列: {missing}")
    numeric = raw[RAW_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    numeric.insert(0, "participant_id", raw["ファイル名"].map(participant_id))
    data = numeric.groupby("participant_id", as_index=False).mean()
    data = data.rename(columns=dict(zip(RAW_FEATURE_COLUMNS, FEATURE_COLUMNS)))
    data = data.merge(read_scores(args.scores), on="participant_id", validate="one_to_one")

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    penalty="l2",
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(data[FEATURE_COLUMNS], data["label"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.output_dir / "audio_pipeline.joblib")
    (args.output_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "feature_columns": FEATURE_COLUMNS,
                "classes": pipeline.named_steps["classifier"].classes_.tolist(),
                "training_unit": "participant_mean",
                "utterances_per_participant": 6,
                "C": 1.0,
                "random_state": 42,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
