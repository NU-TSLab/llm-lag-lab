"""LLMなしで両Perovskite DBと音声特徴量の理解度をLOPO評価する。"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import psycopg2
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from embedding_utils import PlamoEmbedder
from train_audio_classifier import FEATURE_COLUMNS, RAW_FEATURE_COLUMNS

BASE_DIR = Path(__file__).resolve().parent
DATABASE_URLS = {
    "Perovskite_db": os.getenv(
        "PEROVSKITE_DATABASE_URL",
        "postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_db",
    ),
    "Perovskite_db_ja": os.getenv(
        "PEROVSKITE_JA_DATABASE_URL",
        "postgresql://postgres:<DB_PASSWORD>@localhost:5432/Perovskite_db_ja",
    ),
}
LABELS = ["低", "中", "高"]
LABEL_TO_SCORE = {"低": 1.0, "中": 2.0, "高": 3.0}
SENTENCE_WEIGHT = 0.70
VOCABULARY_WEIGHT = 0.30
TEXT_WEIGHT = 0.50
AUDIO_WEIGHT = 0.50
METHOD_THRESHOLDS = {
    "sentence_only": (1.40, 1.70),
    "vocabulary_only": (1.30, 1.70),
    "language": (1.60, 1.70),
    "language_audio": (1.30, 2.20),
}
METHODS = {
    "sentence_only": "文章難易度のみ",
    "vocabulary_only": "専門語彙難易度のみ",
    "audio_only": "音声情報のみ",
    "language": "文章難易度+専門語彙難易度",
    "language_audio": "文章難易度+専門語彙難易度+音声情報",
}


def read_csv(path: Path) -> pd.DataFrame:
    error = None
    for encoding in ("utf-8-sig", "cp932", "shift_jis"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            error = exc
    raise ValueError(f"CSVの文字コードを判定できません: {path}") from error


def read_scores(path: Path) -> pd.DataFrame:
    frame = read_csv(path)
    if frame.shape[1] < 3:
        raise ValueError("score.csvには参加者ID、点数、正解ラベルが必要です")
    frame = frame.iloc[:, :3].copy()
    frame.columns = ["participant_id", "test_score", "true_label"]
    frame["participant_id"] = frame["participant_id"].astype(str).str.strip()
    frame["true_label"] = frame["true_label"].astype(str).str.strip()
    unknown = set(frame["true_label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"未対応ラベル: {sorted(unknown)}")
    return frame


def participant_id(filename: object) -> str:
    return re.sub(r"_q\d+(?:-\d+)?$", "", Path(str(filename)).stem, flags=re.I)


def vector_literal(values: Iterable[float]) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"


def score_to_label(score: float, low_threshold: float, high_threshold: float) -> str:
    if score <= low_threshold:
        return "低"
    if score <= high_threshold:
        return "中"
    return "高"


def term_candidates(text: str) -> list[str]:
    """GiNZA（あれば使用）または単純分割。生成LLMは使用しない。"""
    candidates = []
    try:
        import spacy
        doc = spacy.load("ja_ginza")(text)
        candidates += [entity.text for entity in doc.ents]
        candidates += [token.text for token in doc if token.pos_ in {"NOUN", "PROPN"}]
    except (ImportError, OSError):
        candidates = re.split(r"[、。・,.\s/()［］\[\]{}「」『』【】…!:;?]+", text)
    result, seen = [], set()
    for candidate in candidates:
        term = re.sub(r"[^\wぁ-んァ-ン一-龥ー・]", "", candidate).strip()
        if len(term) >= 2 and term not in seen:
            seen.add(term)
            result.append(term)
    return result[:20]


class PerovskiteRepository:
    """接続先をPerovskite_dbだけに限定した難易度検索。"""
    def __init__(self, url: str):
        self.connection = psycopg2.connect(url)
        self.embedder = PlamoEmbedder()

    def close(self) -> None:
        self.connection.close()

    def sentence_score(self, text: str, excluded_participant_id: str) -> float:
        vector = vector_literal(self.embedder.encode(text))
        with self.connection.cursor() as cursor:
            cursor.execute(
                "SELECT difficulty, vector <=> %s::vector AS distance "
                "FROM sentence_difficulty WHERE vector IS NOT NULL "
                "AND (participant_id IS NULL OR participant_id <> %s) "
                "ORDER BY vector <=> %s::vector LIMIT 9",
                (vector, excluded_participant_id, vector),
            )
            neighbors = [(float(difficulty), float(distance))
                         for difficulty, distance in cursor.fetchall()]
        if not neighbors:
            return 1.0
        scores = [difficulty for difficulty, _ in neighbors]
        weights = [1.0 / (distance + 1e-6) for _, distance in neighbors]
        return float(np.average(scores, weights=weights))

    def vocabulary_score(self, text: str) -> float:
        adopted, exact_hits = [], 0
        with self.connection.cursor() as cursor:
            for term in term_candidates(text):
                cursor.execute(
                    "SELECT COALESCE(freq_level,difficulty) FROM technical_terms "
                    "WHERE lower(term)=lower(%s) LIMIT 1", (term,),
                )
                exact = cursor.fetchone()
                if exact:
                    adopted.append(float(exact[0])); exact_hits += 1
                    continue
                vector = vector_literal(self.embedder.encode(term))
                cursor.execute(
                    "SELECT term,COALESCE(freq_level,difficulty),1-(embedding <=> %s::vector) "
                    "FROM technical_terms WHERE embedding IS NOT NULL "
                    "ORDER BY embedding <=> %s::vector LIMIT 1", (vector, vector),
                )
                nearest = cursor.fetchone()
                if not nearest or float(nearest[2]) < 0.50:
                    adopted.append(0.0); continue
                near_term, base, similarity = nearest
                cursor.execute(
                    "SELECT difficulty FROM vocab_difficulty "
                    "WHERE lower(lemma)=lower(%s) LIMIT 1", (near_term,),
                )
                general = cursor.fetchone()
                adopted.append(
                    0.0 if general and int(general[0]) <= 2
                    else 1.0 + (float(base) - 1.0) * float(similarity)
                )
        nonzero = [value for value in adopted if value > 0]
        if not adopted or (exact_hits == 0 and len(nonzero) <= 1):
            return 0.0
        weights = [(value + 1.0) ** 0.35 for value in adopted]
        return round(float(np.average(adopted, weights=weights)), 2)


def load_cache(path: Path) -> dict[tuple[str, str], tuple[float, float]]:
    if not path.exists():
        return {}
    frame = read_csv(path)
    if not {"participant_id", "text", "sentence_score", "vocabulary_score"} <= set(frame.columns):
        return {}
    return {(str(row.participant_id), row.text): (row.sentence_score, row.vocabulary_score)
            for row in frame.itertuples()}


def prepare_data(features_path: Path, scores_path: Path,
                 repository: PerovskiteRepository, cache_path: Path) -> pd.DataFrame:
    raw = read_csv(features_path)
    required = ["ファイル名", "文字起こしテキスト", *RAW_FEATURE_COLUMNS]
    missing = [column for column in required if column not in raw]
    if missing:
        raise ValueError(f"特徴量CSVに必要な列がありません: {missing}")
    raw["participant_id"] = raw["ファイル名"].map(participant_id)
    raw["文字起こしテキスト"] = raw["文字起こしテキスト"].fillna("").astype(str)
    cache, text_scores = load_cache(cache_path), []
    for number, row in enumerate(raw.itertuples(), 1):
        text, pid = row.文字起こしテキスト, row.participant_id
        key = (pid, text)
        if key not in cache:
            cache[key] = (repository.sentence_score(text, pid), repository.vocabulary_score(text))
        text_scores.append(cache[key])
        print(f"\rPerovskite_dbで難易度を計算: {number}/{len(raw)}", end="", flush=True)
    print()
    raw[["sentence_score", "vocabulary_score"]] = pd.DataFrame(text_scores, index=raw.index)
    with cache_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["participant_id", "text", "sentence_score", "vocabulary_score"])
        for (pid, text), values in cache.items(): writer.writerow([pid, text, *values])

    audio = raw[RAW_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    audio.columns = FEATURE_COLUMNS
    work = pd.concat([raw[["participant_id", "sentence_score", "vocabulary_score"]], audio], axis=1)
    data = work.groupby("participant_id", as_index=False).mean(numeric_only=True)
    data["language_score"] = (data["sentence_score"] * SENTENCE_WEIGHT
                              + data["vocabulary_score"] * VOCABULARY_WEIGHT)
    return data.merge(read_scores(scores_path), on="participant_id", how="inner", validate="one_to_one")


def nested_audio_prediction(data: pd.DataFrame) -> np.ndarray:
    """外側LOPOの各訓練集合内だけで音声特徴とCを選ぶ。"""
    y, groups = data["true_label"].to_numpy(), data["participant_id"].to_numpy()
    prediction = np.empty(len(data), dtype=object)
    feature_sets = [cols for size in (1, 2)
                    for cols in itertools.combinations(FEATURE_COLUMNS, size)]
    for outer_train, outer_test in LeaveOneGroupOut().split(data, y, groups):
        inner_data = data.iloc[outer_train]
        inner_y, inner_groups = y[outer_train], groups[outer_train]
        best = None
        for columns in feature_sets:
            for c_value in (0.01, 0.1, 1.0):
                inner_prediction = np.empty(len(inner_data), dtype=object)
                for inner_train, inner_test in LeaveOneGroupOut().split(
                    inner_data, inner_y, inner_groups
                ):
                    model = make_pipeline(
                        SimpleImputer(strategy="median"), RobustScaler(),
                        LogisticRegression(C=c_value, class_weight="balanced",
                                           max_iter=2000, random_state=42),
                    )
                    model.fit(inner_data.iloc[inner_train][list(columns)], inner_y[inner_train])
                    inner_prediction[inner_test] = model.predict(
                        inner_data.iloc[inner_test][list(columns)])
                accuracy = accuracy_score(inner_y, inner_prediction)
                candidate = (accuracy, -len(columns),
                             -abs(np.log10(c_value) + 1), columns, c_value)
                if best is None or candidate[:3] > best[:3]:
                    best = candidate
        columns, c_value = best[3], best[4]
        model = make_pipeline(
            SimpleImputer(strategy="median"), RobustScaler(),
            LogisticRegression(C=c_value, class_weight="balanced",
                               max_iter=2000, random_state=42),
        )
        model.fit(data.iloc[outer_train][list(columns)], y[outer_train])
        prediction[outer_test] = model.predict(data.iloc[outer_test][list(columns)])
    return prediction


def evaluate_lopo(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    audio_prediction = nested_audio_prediction(data)

    result = data[["participant_id", "test_score", "true_label"]].copy()
    result["sentence_score"] = data["sentence_score"].clip(1, 3)
    result["vocabulary_score"] = data["vocabulary_score"].clip(0, 3)
    result["audio_score"] = [LABEL_TO_SCORE[label] for label in audio_prediction]
    result["language_score"] = data["language_score"].clip(0, 3)
    result["language_audio_score"] = (
        result["language_score"] * TEXT_WEIGHT
        + result["audio_score"] * AUDIO_WEIGHT
    )
    for method, score_column in (("sentence_only", "sentence_score"),
                                 ("vocabulary_only", "vocabulary_score"),
                                 ("language", "language_score"),
                                 ("language_audio", "language_audio_score")):
        low, high = METHOD_THRESHOLDS[method]
        result[method] = result[score_column].map(
            lambda score, lo=low, hi=high: score_to_label(score, lo, hi))
    result["audio_only"] = audio_prediction

    summary = []
    for column, name in METHODS.items():
        correct = int((result[column] == result["true_label"]).sum())
        summary.append({
            "method": name, "correct": correct, "total": len(result),
            "accuracy": accuracy_score(result["true_label"], result[column]),
            "low_threshold": METHOD_THRESHOLDS.get(column, ("", ""))[0],
            "high_threshold": METHOD_THRESHOLDS.get(column, ("", ""))[1],
            "weight_setting": (
                f"sentence={SENTENCE_WEIGHT:.1f},vocabulary={VOCABULARY_WEIGHT:.1f}"
                if column == "language" else
                f"text={TEXT_WEIGHT:.1f},audio={AUDIO_WEIGHT:.1f}"
                if column == "language_audio" else ""
            ),
            "confusion_matrix_labels_low_mid_high": confusion_matrix(
                result["true_label"], result[column], labels=LABELS
            ).tolist(),
        })
    return result, pd.DataFrame(summary)


def path_for_database(path: Path, database_name: str) -> Path:
    """foo.csvをfoo_Perovskite_db.csvのようなDB別パスにする。"""
    return path.with_name(f"{path.stem}_{database_name}{path.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=BASE_DIR / "0618_features.csv")
    parser.add_argument("--scores", type=Path, default=BASE_DIR / "score.csv")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "20260728/results/comprehension_lopo_results.csv")
    parser.add_argument("--summary", type=Path, default=BASE_DIR / "20260728/results/comprehension_lopo_summary.csv")
    parser.add_argument("--cache", type=Path, default=BASE_DIR / "20260728/cache/comprehension_text_score_cache_v3_authored.csv")
    parser.add_argument(
        "--databases", nargs="+", choices=tuple(DATABASE_URLS),
        default=list(DATABASE_URLS),
        help="評価するDB。省略時は両方を順に評価する。",
    )
    args = parser.parse_args()
    combined_summaries = []
    for database_name in args.databases:
        output_path = path_for_database(args.output, database_name)
        summary_path = path_for_database(args.summary, database_name)
        cache_path = path_for_database(args.cache, database_name)
        print(f"\n=== {database_name} ===")
        repository = PerovskiteRepository(DATABASE_URLS[database_name])
        try:
            data = prepare_data(args.features, args.scores, repository, cache_path)
        finally:
            repository.close()
        result, summary = evaluate_lopo(data)
        result.insert(0, "database", database_name)
        summary.insert(0, "database", database_name)
        result.to_csv(output_path, index=False, encoding="utf-8-sig")
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        combined_summaries.append(summary)
        print("Leave-One-Participant-Out評価")
        print(summary[["method", "correct", "total", "accuracy"]].to_string(index=False))
        print(f"参加者別結果: {output_path}\n評価サマリ: {summary_path}")

    if len(combined_summaries) > 1:
        comparison_path = args.summary.with_name(
            f"{args.summary.stem}_database_comparison{args.summary.suffix}"
        )
        pd.concat(combined_summaries, ignore_index=True).to_csv(
            comparison_path, index=False, encoding="utf-8-sig"
        )
        print(f"\nDB比較サマリ: {comparison_path}")


if __name__ == "__main__":
    main()
