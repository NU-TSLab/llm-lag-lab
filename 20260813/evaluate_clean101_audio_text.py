#!/usr/bin/env python3
"""101件の暫定クリーン回答だけで音声を再学習し、テキスト融合をnested LOPO評価する。"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELS = ["低", "中", "高"]
L2I = {x: i for i, x in enumerate(LABELS)}
FEATURES = ["MFCC7_標準偏差", "0.5秒超ポーズ数", "MFCC11_最小", "MFCC6_標準偏差",
            "沈黙時間割合", "最初の発話開始位置割合", "発話時間割合"]
CS = (.01, .03, .1, .3, 1.)


def read(path, encoding="utf-8-sig"):
    with open(path, encoding=encoding, newline="") as f:
        return list(csv.DictReader(f))


def participant(name):
    return re.sub(r"_q\d+.*$", "", Path(name).stem, flags=re.I)


def metrics(rows, key):
    y = [r["true_label"] for r in rows]
    p = [r[key] for r in rows]
    return {
        "correct": sum(a == b for a, b in zip(y, p)), "total": len(y),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def load():
    usable = {r["audio_file"] for r in read(ROOT / "20260811/provisional_response_level_usable.csv")}
    feature_rows = read(ROOT / "0618_features.csv")
    text_rows = read(ROOT / "20260810/corrected_comprehension_results_Perovskite_db.csv")
    text = {r["participant_id"]: r for r in text_rows}
    grouped = defaultdict(list)
    for r in feature_rows:
        name = Path(r["ファイル名"]).name
        if name in usable:
            grouped[participant(name)].append(np.asarray([float(r[f]) for f in FEATURES], dtype=float))
    data = []
    for pid in sorted(text):
        x = np.stack(grouped[pid])
        t = text[pid]
        data.append({"participant_id": pid, "true_label": t["true_label"], "x": x,
                     "language_score": float(t["language_score"]), "text_prediction": t["language"],
                     "existing_fusion_prediction": t["language_audio"]})
    assert sum(len(r["x"]) for r in data) == 101 and len(data) == 20
    return data


def vector(row, kind):
    mean = row["x"].mean(0)
    if kind == "mean2":
        return mean[[1, 5]]
    if kind == "mean7":
        return mean
    if kind == "meanstd14":
        return np.r_[mean, row["x"].std(0)]
    raise ValueError(kind)


def fit_audio(train, test, kind, c):
    model = make_pipeline(RobustScaler(), LogisticRegression(
        C=c, class_weight="balanced", max_iter=4000, random_state=42))
    model.fit(np.stack([vector(r, kind) for r in train]), [r["true_label"] for r in train])
    raw = model.predict_proba([vector(test, kind)])[0]
    prob = np.zeros(3)
    for i, label in enumerate(model.classes_):
        prob[L2I[label]] = raw[i]
    return prob


def score_predictions(items):
    y = [x["true_label"] for x in items]
    p = [x["prediction"] for x in items]
    return (float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
            float(accuracy_score(y, p)))


def select_audio(train):
    best = None
    for kind in ("mean2", "mean7", "meanstd14"):
        for c in CS:
            out = []
            for held, test in enumerate(train):
                tr = [r for i, r in enumerate(train) if i != held]
                prob = fit_audio(tr, test, kind, c)
                out.append({"true_label": test["true_label"], "prediction": LABELS[int(prob.argmax())]})
            mf, acc = score_predictions(out)
            # 同点なら単純な特徴集合、強い正則化を優先する。
            key = (mf, acc, -len(vector(train[0], kind)), -abs(math.log10(c) + 1))
            if best is None or key > best[0]:
                best = (key, kind, c, mf, acc)
    return best[1:]


def inner_audio_predictions(train, kind, c):
    out = []
    for held, test in enumerate(train):
        tr = [r for i, r in enumerate(train) if i != held]
        out.append(fit_audio(tr, test, kind, c))
    return out


def label_score(v, low, high):
    return "低" if v <= low else "中" if v <= high else "高"


def apply_policy(row, prob, policy):
    name = policy[0]
    audio_label = LABELS[int(prob.argmax())]
    expected = float(prob @ np.array([1., 2., 3.]))
    confidence = float(prob.max())
    margin = float(np.sort(prob)[-1] - np.sort(prob)[-2])
    if name == "text":
        return row["text_prediction"]
    if name == "continuous":
        _, weight, low, high = policy
        return label_score((1 - weight) * row["language_score"] + weight * expected, low, high)
    if name == "selective":
        _, min_conf, min_margin, max_distance, direction = policy
        text_label = row["text_prediction"]
        boundaries = (1.6, 1.7)
        distance = min(abs(row["language_score"] - b) for b in boundaries)
        pair = f"{text_label}->{audio_label}"
        allowed = direction == "all" or pair == direction
        if audio_label != text_label and confidence >= min_conf and margin >= min_margin and distance <= max_distance and allowed:
            return audio_label
        return text_label
    raise ValueError(policy)


def policies():
    out = [("text",)]
    for w in (.15, .25, .35, .5):
        for lo in np.arange(1.25, 1.76, .1):
            for hi in np.arange(1.65, 2.31, .1):
                if hi >= lo + .15:
                    out.append(("continuous", w, round(float(lo), 2), round(float(hi), 2)))
    directions = ("all", "低->中", "低->高", "中->低", "中->高", "高->低", "高->中")
    for conf in (.4, .5, .6, .7):
        for margin in (0., .1, .2, .3):
            for distance in (.05, .1, .2, 99.):
                for direction in directions:
                    out.append(("selective", conf, margin, distance, direction))
    return out


POLICIES = policies()


def select_policy(train, probs):
    best = None
    for policy in POLICIES:
        pred = [apply_policy(r, p, policy) for r, p in zip(train, probs)]
        rows = [{"true_label": r["true_label"], "prediction": q} for r, q in zip(train, pred)]
        mf, acc = score_predictions(rows)
        changes = sum(q != r["text_prediction"] for r, q in zip(train, pred))
        # 同点ならテキスト維持、変更件数少、音声重み小を優先する。
        complexity = 0 if policy[0] == "text" else (policy[1] if policy[0] == "continuous" else changes / 100)
        key = (mf, acc, policy[0] == "text", -changes, -complexity)
        if best is None or key > best[0]:
            best = (key, policy, mf, acc, changes)
    return best[1:]


def main():
    data = load()
    rows = []
    for held, test in enumerate(data):
        train = [r for i, r in enumerate(data) if i != held]
        kind, c, audio_inner_mf, audio_inner_acc = select_audio(train)
        inner_probs = inner_audio_predictions(train, kind, c)
        policy, policy_mf, policy_acc, policy_changes = select_policy(train, inner_probs)
        prob = fit_audio(train, test, kind, c)
        audio_pred = LABELS[int(prob.argmax())]
        expected = float(prob @ np.array([1., 2., 3.]))
        fixed_fused = label_score(.5 * test["language_score"] + .5 * expected, 1.3, 2.2)
        nested_pred = apply_policy(test, prob, policy)
        rows.append({
            "participant_id": test["participant_id"], "clean_response_count": len(test["x"]),
            "true_label": test["true_label"], "text_prediction": test["text_prediction"],
            "text_correct": test["text_prediction"] == test["true_label"],
            "audio_prediction": audio_pred, "audio_correct": audio_pred == test["true_label"],
            "audio_p_low": prob[0], "audio_p_mid": prob[1], "audio_p_high": prob[2],
            "audio_expected_score": expected, "selected_audio_features": kind, "selected_C": c,
            "fixed_50_50_prediction": fixed_fused, "fixed_50_50_correct": fixed_fused == test["true_label"],
            "nested_fusion_prediction": nested_pred, "nested_fusion_correct": nested_pred == test["true_label"],
            "selected_policy": json.dumps(policy, ensure_ascii=False),
            "inner_audio_macro_f1": audio_inner_mf, "inner_audio_accuracy": audio_inner_acc,
            "inner_policy_macro_f1": policy_mf, "inner_policy_accuracy": policy_acc,
            "inner_policy_changes": policy_changes,
            "existing_fusion_prediction": test["existing_fusion_prediction"],
        })
        print(f"outer {held + 1}/20 {test['participant_id']} {kind} C={c} {policy}", flush=True)

    with (HERE / "clean101_audio_text_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    result = {
        "data": {"usable_responses": 101, "participants": 20,
                 "responses_per_participant": {r["participant_id"]: len(r["x"]) for r in data},
                 "excluded_from_training_and_input": 19},
        "protocol": "outer participant LOPO; each test participant excluded from training; only 101 provisional-use responses used in train and test bags; inner LOPO selects audio features/C and fusion policy; corrected text scores fixed",
        "results": {
            "text_only": metrics(rows, "text_prediction"),
            "clean101_audio_only": metrics(rows, "audio_prediction"),
            "clean101_fixed_50_50": metrics(rows, "fixed_50_50_prediction"),
            "clean101_nested_fusion": metrics(rows, "nested_fusion_prediction"),
            "existing_reference_fusion": metrics(rows, "existing_fusion_prediction"),
        },
        "selections": {"audio_features": Counter(r["selected_audio_features"] for r in rows),
                       "policy": Counter(r["selected_policy"] for r in rows)},
    }
    result["changes_vs_text"] = []
    for r in rows:
        if r["nested_fusion_prediction"] != r["text_prediction"]:
            result["changes_vs_text"].append({k: r[k] for k in (
                "participant_id", "true_label", "text_prediction", "audio_prediction",
                "nested_fusion_prediction", "selected_policy")})
    (HERE / "clean101_audio_text_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    plot(result)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=float))


def plot(report):
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    names = [("テキストのみ", "text_only"), ("音声のみ（101件）", "clean101_audio_only"),
             ("固定50:50融合", "clean101_fixed_50_50"), ("Nested選択的融合", "clean101_nested_fusion")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    vmax = max(np.asarray(report["results"][k]["confusion_matrix"]).max() for _, k in names)
    for ax, (title, key) in zip(axes, names):
        m = report["results"][key]; cm = np.asarray(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(3):
            for j in range(3): ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)
        ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("推定"); ax.set_ylabel("正解")
        ax.set_title(f"{title}\nAcc {m['accuracy']:.0%} / F1 {m['macro_f1']:.3f}")
    fig.tight_layout(); fig.savefig(HERE / "clean101_audio_text_confusions.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    main()
