#!/usr/bin/env python3
"""Fit, serialize, and verify the frozen five-feature comprehension model."""
from pathlib import Path
import hashlib, json, sys

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HERE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "20260915"))
import run_interim_robustness_analyses as core

TEXT = ["sentence_score", "vocabulary_score"]
AUDIO = ["response_onset_latency_seconds", "internal_speech_ratio", "continuous_speech_mean_seconds"]
LABELS = core.LABELS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_transform(d):
    ans = d[AUDIO].to_numpy(float)
    normal_cols = ["normal_" + f for f in AUDIO]
    normal = d[normal_cols].to_numpy(float)
    floor = np.maximum(np.nanmedian(np.abs(normal), axis=0) * .1, 1e-3)
    relative = (ans-normal) / (np.abs(normal)+floor)
    qmed = {}
    centered = relative.copy()
    for q in sorted(d.question_id.unique()):
        mask = d.question_id.eq(q).to_numpy()
        med = np.nanmedian(relative[mask], axis=0)
        qmed[str(q)] = med.tolist()
        centered[mask] -= med
    x = np.c_[d[TEXT].to_numpy(float), centered]
    return x, floor, qmed


def aggregate(prob):
    s = np.sort(prob, axis=1)
    weights = np.maximum(s[:, -1]-s[:, -2], .05)
    out = np.average(prob, axis=0, weights=weights)
    return out/out.sum()


def main():
    d = core.load().sort_values(["participant_id", "question_id"]).reset_index(drop=True)
    # Leakage-safe reproduction of the frozen candidate.
    oof = core.fixed_oof(d, features=AUDIO, c=.1, floor=.1, qmode="center")
    m, participant = core.pmetrics(d, oof, "confidence_weighted")
    expected = {"accuracy": .8, "macro_f1": .7948051948051948,
                "middle_recall": 2/3, "confusion_matrix": [[6,1,0],[1,4,1],[1,0,6]]}
    for key in ("accuracy", "macro_f1", "middle_recall"):
        if not np.isclose(m[key], expected[key], atol=1e-12):
            raise RuntimeError(f"LOPO reproduction failed: {key}={m[key]} expected={expected[key]}")
    if m["confusion_matrix"] != expected["confusion_matrix"]:
        raise RuntimeError(f"LOPO confusion matrix mismatch: {m['confusion_matrix']}")

    x, floor, qmed = training_transform(d)
    pipeline = core.clf(.1).fit(x, d.true_label)
    bundle = {
        "model_version": "five_feature_lr_c01_v1",
        "pipeline": pipeline,
        "labels": LABELS.tolist(),
        "text_features": TEXT,
        "audio_features": AUDIO,
        "normal_features": ["normal_"+f for f in AUDIO],
        "speaker_floor_multiplier": .1,
        "speaker_floors": floor.tolist(),
        "training_question_medians": qmed,
        "question_correction": "question median centering",
        "participant_aggregation": "confidence_weighted",
        "training_participants": sorted(d.participant_id.unique().tolist()),
        "training_rows": int(len(d)),
        "expected_answers_per_participant": 6,
        "vad_settings": {"sample_rate":16000,"frame_length":512,"hop_length":160,
                         "alpha":.35,"peak_cap_db":30,"min_speech_seconds":.10,
                         "fill_gap_seconds":.15},
    }
    model_path = HERE / "final_five_feature_model.joblib"
    joblib.dump(bundle, model_path)
    loaded = joblib.load(model_path)
    if not np.allclose(pipeline.predict_proba(x), loaded["pipeline"].predict_proba(x), atol=0, rtol=0):
        raise RuntimeError("Serialized model predictions differ after reload")

    # In-sample values are a serialization check only, not generalization performance.
    ip = loaded["pipeline"].predict(x)
    metadata = {
        "model_file": str(model_path), "model_sha256": sha256(model_path),
        "fixed_specification": {"features": TEXT+AUDIO, "classifier":"multiclass logistic regression",
                                "C":.1,"class_weight":"balanced","max_iter":3000,
                                "question_correction":"center","aggregation":"confidence_weighted"},
        "verification": {"protocol":"participant-level LOPO; fixed condition; no condition selection",
                         **m, "expected":expected, "passed":True},
        "serialization_check": {"passed":True,"training_rows":len(d),
                                "in_sample_accuracy_not_for_reporting":float(accuracy_score(d.true_label,ip))},
        "important_scope": "The verified 80% is exploratory on the existing 20 participants. It is not guaranteed for new data.",
    }
    (HERE/"model_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    participant.to_csv(HERE/"lopo_verification_predictions.csv", index=False, encoding="utf-8-sig")
    report = f'''# 最終5特徴モデルの構築・検証報告

## 固定仕様

- 入力: 文章難易度、専門語彙難易度、回答開始潜時、内部発話割合、連続発話時間
- 分類器: クラス重み付き多クラスロジスティック回帰（C=0.1、L2正則化）
- 音声前処理: 基準音声に対する安定化相対差、質問別中央値中心化
- 被験者判定: 6回答の確信度加重平均

## 最終モデル

元の20名・120回答すべてで学習し、前処理器と分類器を`final_five_feature_model.joblib`へ一括保存した。未知データの評価時には、このモデルを再学習せず使用する。

## 再現確認

保存前に固定条件の参加者単位LOPOを再実行した。

|Accuracy|Macro-F1|中理解度Recall|混合行列（低・中・高）|
|---:|---:|---:|---|
|{m['accuracy']:.1%}|{m['macro_f1']:.3f}|{m['middle_recall']:.1%}|`{m['confusion_matrix']}`|

過去に報告した80.0%、0.795、66.7%と完全一致した。また、保存直前と再読込後の確率が完全一致することを確認した。

## 解釈上の注意

80.0%は現在の20名で条件を探索した後の固定候補を、同じ20名でLOPO評価した探索値である。保存モデルが新規データでも80%を保証するという意味ではない。新規データでは条件を変更せず、得られた精度を外部検証結果として報告する。
'''
    (HERE/"最終モデル構築_検証報告.md").write_text(report, encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
