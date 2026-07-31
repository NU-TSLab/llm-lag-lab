"""Train a three-class comprehension classifier from acoustic features.

The source CSV contains one row per utterance.  The seven selected columns in the
analysis are participant-level means, so this script first averages the six
utterances for each participant and then joins the labels in ``score.csv``.
"""

from __future__ import annotations

import argparse
import logging
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


BASE_DIR = Path(__file__).resolve().parent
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
LABELS = ["低", "中", "高"]

# analysis_summary_detail.md に記録された20名での RobustScaler パラメータ。
# 最終保存モデルでは再現性のためこれを使う。交差検証ではfoldごとにfitする。
ANALYSIS_SCALER_CENTER = np.array(
    [10.5755861607, 3.5, -24.1886679342, 10.6533877851,
     0.283672461, 0.0283160715833, 0.716327539],
    dtype=float,
)
ANALYSIS_SCALER_SCALE = np.array(
    [3.55489261888, 4.125, 6.40024828792, 3.79360965975,
     0.251171474083, 0.0436494314583, 0.251171474083],
    dtype=float,
)


def configure_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("audio_classifier_training")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def read_score_csv(path: Path) -> pd.DataFrame:
    """Read score.csv while accepting its current CP932 encoding."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            scores = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    else:
        raise ValueError(f"score CSVの文字コードを判定できません: {path}") from last_error

    if scores.shape[1] < 3:
        raise ValueError("score CSVには参加者ID、点数、3段階ラベルの3列が必要です")
    scores = scores.iloc[:, :3].copy()
    scores.columns = ["participant_id", "test_score", "score_cluster"]
    scores["participant_id"] = scores["participant_id"].astype(str).str.strip()
    scores["score_cluster"] = scores["score_cluster"].astype(str).str.strip()
    unknown = sorted(set(scores["score_cluster"]) - set(LABELS))
    if unknown:
        raise ValueError(f"未対応のラベルがあります: {unknown}")
    return scores


def participant_id_from_filename(filename: object) -> str:
    stem = Path(str(filename)).stem
    return re.sub(r"_q\d+$", "", stem, flags=re.IGNORECASE)


def load_training_data(features_path: Path, scores_path: Path) -> pd.DataFrame:
    """Aggregate utterance rows into the participant-level training table."""
    raw = pd.read_csv(features_path, encoding="utf-8-sig")
    missing = [name for name in RAW_FEATURE_COLUMNS if name not in raw.columns]
    if missing:
        raise ValueError(f"音声特徴量CSVに必要な列がありません: {missing}")
    if "ファイル名" not in raw.columns:
        raise ValueError("音声特徴量CSVに参加者を識別する「ファイル名」列がありません")

    numeric = raw[RAW_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    numeric.insert(0, "participant_id", raw["ファイル名"].map(participant_id_from_filename))
    aggregated = numeric.groupby("participant_id", as_index=False)[RAW_FEATURE_COLUMNS].mean()
    aggregated = aggregated.rename(columns=dict(zip(RAW_FEATURE_COLUMNS, FEATURE_COLUMNS)))

    merged = aggregated.merge(read_score_csv(scores_path), on="participant_id", how="inner", validate="one_to_one")
    missing_scores = sorted(set(aggregated["participant_id"]) - set(merged["participant_id"]))
    if missing_scores:
        raise ValueError(f"score.csvにラベルがない参加者がいます: {missing_scores}")
    return merged


def make_classifier() -> LogisticRegression:
    return LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )


def evaluate_grouped(data: pd.DataFrame, logger: logging.Logger) -> None:
    """Evaluate on participants never used to fit each fold."""
    x = data[FEATURE_COLUMNS]
    y = data["score_cluster"].to_numpy()
    groups = data["participant_id"].to_numpy()
    predictions = np.empty(len(data), dtype=object)
    logo = LeaveOneGroupOut()

    for train_index, test_index in logo.split(x, y, groups):
        # Preprocessing is inside the fold to prevent held-out participant leakage.
        fold_model = make_pipeline(
            SimpleImputer(strategy="median"),
            RobustScaler(),
            make_classifier(),
        )
        fold_model.fit(x.iloc[train_index], y[train_index])
        predictions[test_index] = fold_model.predict(x.iloc[test_index])

    accuracy = accuracy_score(y, predictions)
    matrix = confusion_matrix(y, predictions, labels=LABELS)
    logger.info("Leave-One-Participant-Out accuracy: %.4f (%d/%d)", accuracy, int((y == predictions).sum()), len(y))
    logger.info("Confusion matrix (rows=true, columns=pred; labels=%s):\n%s", LABELS, matrix)
    logger.info("Classification report:\n%s", classification_report(y, predictions, labels=LABELS, zero_division=0))


def build_analysis_scaler(x: pd.DataFrame, logger: logging.Logger) -> RobustScaler:
    """Fit RobustScaler and verify/reuse the parameters recorded in the analysis."""
    scaler = RobustScaler()
    scaler.fit(x.to_numpy())
    if np.allclose(scaler.center_, ANALYSIS_SCALER_CENTER, rtol=1e-8, atol=1e-9) and np.allclose(
        scaler.scale_, ANALYSIS_SCALER_SCALE, rtol=1e-8, atol=1e-9
    ):
        logger.info("analysis_summary_detail.mdのRobustScalerパラメータと再fit結果が一致しました。")
    else:
        logger.warning("再fit結果が分析サマリーと異なるため、指定された分析済みパラメータを使用します。")
    scaler.center_ = ANALYSIS_SCALER_CENTER.copy()
    scaler.scale_ = ANALYSIS_SCALER_SCALE.copy()
    scaler.n_features_in_ = len(FEATURE_COLUMNS)
    return scaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=BASE_DIR / "0618_features.csv")
    parser.add_argument("--scores", type=Path, default=BASE_DIR / "score.csv")
    parser.add_argument("--model-output", type=Path, default=BASE_DIR / "audio_model.pkl")
    parser.add_argument("--scaler-output", type=Path, default=BASE_DIR / "audio_scaler.pkl")
    parser.add_argument("--log-output", type=Path, default=BASE_DIR / "audio_classifier_training.log")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logging(args.log_output)
    data = load_training_data(args.features, args.scores)
    logger.info("Loaded %d utterances -> %d participants; class counts=%s", pd.read_csv(args.features).shape[0], len(data), data["score_cluster"].value_counts().to_dict())

    evaluate_grouped(data, logger)

    x = data[FEATURE_COLUMNS]
    if x.isna().any().any():
        raise ValueError("最終学習用の7特徴量に欠損があります。元データを確認してください。")
    scaler = build_analysis_scaler(x, logger)
    model = make_classifier()
    model.fit(scaler.transform(x.to_numpy()), data["score_cluster"])

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.scaler_output.parent.mkdir(parents=True, exist_ok=True)
    with args.model_output.open("wb") as file:
        pickle.dump(model, file)
    with args.scaler_output.open("wb") as file:
        pickle.dump(scaler, file)
    logger.info("Saved model: %s", args.model_output)
    logger.info("Saved scaler: %s", args.scaler_output)


if __name__ == "__main__":
    main()
