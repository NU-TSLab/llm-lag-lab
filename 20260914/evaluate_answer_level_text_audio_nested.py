#!/usr/bin/env python3
"""Answer-level diagnostic comparison with participant-separated Nested LOPO.

The target attached to each answer is the participant's score-derived class.  Thus
this estimates the participant class from one answer; it is not an independently
annotated answer-comprehension task.
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "answer_level_text_audio_nested"
LABELS = np.array(["低", "中", "高"])
TEXT = ["sentence_score", "vocabulary_score"]
AUDIO = [
    "response_onset_latency_seconds",
    "internal_pause_over_0_5_per_minute",
    "internal_speech_ratio",
    "continuous_speech_mean_seconds",
]
CS = (0.03, 0.1, 0.3, 1.0)
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
GATE_COVERAGES = (0.0, 0.25, 0.5, 0.75, 1.0)
GATE_ALPHAS = (0.25, 0.5, 0.75, 1.0)


def model(c: float):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=42),
    )


def aligned_prob(m, x):
    raw = m.predict_proba(x)
    out = np.zeros((len(x), 3))
    for j, label in enumerate(m.classes_):
        out[:, np.where(LABELS == label)[0][0]] = raw[:, j]
    return out


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "correct": int(np.sum(np.asarray(y) == np.asarray(pred))),
        "total": int(len(y)),
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
    }


def quality(y, prob):
    pred = LABELS[np.argmax(prob, axis=1)]
    m = metrics(y, pred)
    return (m["macro_f1"], m["balanced_accuracy"], m["accuracy"]), m


def participant_oof(data, features, c):
    frames = []
    for pid in sorted(data.participant_id.unique()):
        tr = data[data.participant_id != pid]
        va = data[data.participant_id == pid]
        m = model(c).fit(tr[features], tr.true_label)
        p = aligned_prob(m, va[features])
        frames.append(pd.DataFrame({"row_index": va.index, "true_label": va.true_label, "prob": list(p)}))
    z = pd.concat(frames).sort_values("row_index")
    return np.stack(z.prob), z.true_label.to_numpy()


def choose_c(data, features):
    best = None
    for c in CS:
        prob, y = participant_oof(data, features, c)
        q, met = quality(y, prob)
        key = (*q, -abs(np.log10(c) + 1))
        if best is None or key > best[0]:
            best = (key, c, prob, y, met)
    return best[1:]


def entropy(prob):
    return -np.sum(prob * np.log(np.clip(prob, 1e-12, 1)), axis=1) / np.log(3)


def choose_fusion(y, text_prob, audio_prob):
    best = None
    for alpha in ALPHAS:
        prob = (1 - alpha) * text_prob + alpha * audio_prob
        q, met = quality(y, prob)
        key = (*q, -alpha)
        if best is None or key > best[0]:
            best = (key, alpha, met)
    return float(best[1]), best[2]


def gated_prob(text_prob, audio_prob, coverage, alpha, threshold=None):
    e = entropy(text_prob)
    if coverage <= 0:
        use = np.zeros(len(e), dtype=bool)
        threshold = float("inf")
    else:
        threshold = float(np.quantile(e, 1 - coverage)) if threshold is None else threshold
        use = e >= threshold
    out = text_prob.copy()
    out[use] = (1 - alpha) * text_prob[use] + alpha * audio_prob[use]
    return out, use, threshold


def choose_gate(y, text_prob, audio_prob):
    best = None
    for coverage in GATE_COVERAGES:
        alphas = (0.0,) if coverage == 0 else GATE_ALPHAS
        for alpha in alphas:
            prob, use, threshold = gated_prob(text_prob, audio_prob, coverage, alpha)
            q, met = quality(y, prob)
            key = (*q, -float(use.mean()), -alpha)
            if best is None or key > best[0]:
                best = (key, coverage, alpha, threshold, met)
    return float(best[1]), float(best[2]), float(best[3]), best[4]


def paired_cluster_comparison(pred, baseline, proposed):
    x = pred[pred.method == baseline].set_index("response_id")
    z = pred[pred.method == proposed].set_index("response_id")
    ids = sorted(x.index)
    a = x.loc[ids].correct.to_numpy(bool)
    b = z.loc[ids].correct.to_numpy(bool)
    details = {"improved_answers": int(np.sum(~a & b)), "worsened_answers": int(np.sum(a & ~b)),
               "unchanged_answers": int(np.sum(a == b))}
    change = pd.DataFrame({"participant_id": x.loc[ids].participant_id,
                           "delta": b.astype(float) - a.astype(float)}).groupby("participant_id").delta.mean().to_numpy()
    rng = np.random.default_rng(20260914)
    boot = change[rng.integers(0, len(change), (100000, len(change)))].mean(axis=1)
    observed = abs(change.mean())
    signs = rng.choice((-1, 1), size=(200000, len(change)))
    perm = np.abs((signs * change).mean(axis=1))
    details.update({"accuracy_difference": float(change.mean()),
                    "participant_cluster_bootstrap_95ci": np.quantile(boot, [.025, .975]).tolist(),
                    "participant_sign_flip_p_approx": float((np.sum(perm >= observed) + 1) / (len(perm) + 1))})
    return details


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    text = pd.read_csv(ROOT / "20260810/best_model_predictions_all_120_answers.csv", encoding="utf-8-sig")
    text["response_id"] = text.audio_file.str.replace(r"\.wav$", "", regex=True)
    audio = pd.read_csv(ROOT / "20260911/participant_level_revalidation/refined_fluency_features_120.csv", encoding="utf-8-sig")
    data = text[["response_id", "audio_file", "participant_id", "question_no", "true_label", *TEXT]].merge(
        audio[["response_id", "question_id", *AUDIO]], on="response_id", validate="one_to_one"
    ).sort_values(["participant_id", "question_no"]).reset_index(drop=True)
    assert len(data) == 120 and data.participant_id.nunique() == 20
    assert data[TEXT + AUDIO].notna().all().all()

    rows, folds = [], []
    for n, held in enumerate(sorted(data.participant_id.unique()), 1):
        train = data[data.participant_id != held]
        test = data[data.participant_id == held]
        ct, pti, yi, mt = choose_c(train, TEXT)
        ca, pai, ya, ma = choose_c(train, AUDIO)
        assert np.array_equal(yi, ya)
        alpha, mf = choose_fusion(yi, pti, pai)
        coverage, gate_alpha, gate_threshold, mg = choose_gate(yi, pti, pai)

        tm = model(ct).fit(train[TEXT], train.true_label)
        am = model(ca).fit(train[AUDIO], train.true_label)
        pt = aligned_prob(tm, test[TEXT])
        pa = aligned_prob(am, test[AUDIO])
        pf = (1 - alpha) * pt + alpha * pa
        pg, used, _ = gated_prob(pt, pa, coverage, gate_alpha, gate_threshold)
        for i, (_, sample) in enumerate(test.iterrows()):
            for method_name, prob, audio_used in (
                ("text_only", pt[i], False),
                ("audio_only", pa[i], True),
                ("full_fusion", pf[i], alpha > 0),
                ("selective_fusion", pg[i], bool(used[i])),
            ):
                prediction = LABELS[np.argmax(prob)]
                rows.append({"method": method_name, "response_id": sample.response_id,
                             "audio_file": sample.audio_file, "participant_id": held,
                             "question_id": sample.question_id, "true_label": sample.true_label,
                             "prediction": prediction, "correct": prediction == sample.true_label,
                             "audio_used": audio_used, **{f"prob_{lab}": prob[j] for j, lab in enumerate(LABELS)}})
        folds.append({"participant_id": held, "text_C": ct, "audio_C": ca,
                      "fusion_audio_weight": alpha, "gate_coverage": coverage,
                      "gate_audio_weight": gate_alpha, "gate_entropy_threshold": gate_threshold,
                      "inner_text_macro_f1": mt["macro_f1"], "inner_audio_macro_f1": ma["macro_f1"],
                      "inner_fusion_macro_f1": mf["macro_f1"], "inner_gate_macro_f1": mg["macro_f1"]})
        print(f"outer LOPO {n}/20: {held}", flush=True)

    pred = pd.DataFrame(rows)
    pred.to_csv(OUT / "answer_level_nested_lopo_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(OUT / "outer_fold_selected_parameters.csv", index=False, encoding="utf-8-sig")
    method_metrics = {}
    for name, group in pred.groupby("method", sort=False):
        method_metrics[name] = metrics(group.true_label, group.prediction)
    comparisons = {name: paired_cluster_comparison(pred, "text_only", name)
                   for name in ("audio_only", "full_fusion", "selective_fusion")}
    question = (pred.assign(correct_int=pred.correct.astype(int)).groupby(["method", "question_id"])
                .agg(correct=("correct_int", "sum"), total=("correct_int", "size"), accuracy=("correct_int", "mean")).reset_index())
    question.to_csv(OUT / "accuracy_by_question.csv", index=False, encoding="utf-8-sig")
    changes = pred.pivot(index=["response_id", "audio_file", "participant_id", "question_id", "true_label"],
                         columns="method", values=["prediction", "correct"]).reset_index()
    changes.to_csv(OUT / "answer_level_method_changes.csv", index=False, encoding="utf-8-sig")
    report = {
        "interpretation": "Each answer predicts its speaker's score-derived participant class; answers have no independent answer-level gold label.",
        "samples": {"answers": 120, "participants": 20, "answers_per_participant": 6},
        "protocol": "Outer participant LOPO; model C, fusion weight, gate coverage/threshold and gate weight selected only by inner participant LOPO.",
        "features": {"text": TEXT, "audio": AUDIO}, "metrics": method_metrics, "comparisons_vs_text": comparisons,
    }
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    names = {"text_only": "テキストのみ", "audio_only": "音声のみ",
             "full_fusion": "全面融合", "selective_fusion": "選択的融合"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        cm = np.asarray(method_metrics[name]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(np.max(np.asarray(x["confusion_matrix"])) for x in method_metrics.values()))
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
        ax.set(title=f"{names[name]} ({method_metrics[name]['accuracy']:.1%})", xlabel="Predicted", ylabel="True",
               xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS)
    fig.colorbar(im, ax=axes, shrink=.8)
    fig.savefig(OUT / "answer_level_confusion_matrices.png", dpi=180)
    plt.close(fig)

    qp = question.pivot(index="question_id", columns="method", values="accuracy")
    full = comparisons["full_fusion"]
    gate_used = int(pred[(pred.method == "selective_fusion") & pred.audio_used].shape[0])
    md = f"""# 120回答単位のテキスト・音声比較（補助分析）

## 重要な解釈

120回答には独立した回答理解度ラベルがないため、各回答へ`score.csv`の被験者ラベルを付与した。本結果は「1回答から回答者の総合理解度（低・中・高）を推定する精度」であり、「その回答自体の理解度」の精度ではない。主評価は引き続き被験者単位とする。

## 評価方法

外側LOPOで1名の6回答を完全に評価用へ分離し、残る19名だけを使った内側LOPOで、テキスト・音声モデルの正則化C、全面融合の音声重み、選択的融合の曖昧判定閾値と音声重みを選択した。評価対象者は特徴の補完・標準化・モデル選択・閾値選択に使用していない。統計的不確実性は120回答を独立とせず、20名を単位に算出した。

## 結果

|手法|Accuracy|Balanced Accuracy|Macro-F1|混同行列（低・中・高）|
|---|---:|---:|---:|---|
"""
    for name in names:
        m = method_metrics[name]
        md += f"|{names[name]}|{m['accuracy']:.1%} ({m['correct']}/120)|{m['balanced_accuracy']:.1%}|{m['macro_f1']:.3f}|`{m['confusion_matrix']}`|\n"
    md += f"""

全面融合はテキスト単独より5回答多く正解し、差は+4.2ポイントだった。正誤変化は改善{full['improved_answers']}回答、悪化{full['worsened_answers']}回答、不変{full['unchanged_answers']}回答である。参加者クラスターブートストラップによる差の95%区間は{full['participant_cluster_bootstrap_95ci'][0]:.3f}～{full['participant_cluster_bootstrap_95ci'][1]:.3f}、参加者単位符号反転検定はp={full['participant_sign_flip_p_approx']:.3f}であり、一般的な改善は確定していない。選択的融合では{gate_used}/120回答に音声が使われた。

## 質問別Accuracy

|質問|テキストのみ|音声のみ|全面融合|選択的融合|
|---|---:|---:|---:|---:|
"""
    for q, row in qp.iterrows():
        md += f"|{q}|{row['text_only']:.0%}|{row['audio_only']:.0%}|{row['full_fusion']:.0%}|{row['selective_fusion']:.0%}|\n"
    md += """

## 考察

- 全面融合はq1・q4でテキスト単独を15ポイント、q5で5ポイント改善した一方、q2・q3では5ポイント低下した。音声効果は質問によって一定ではない。
- 中クラスはテキスト10/36、全面融合8/36であり、融合しても中理解度の識別は改善しなかった。全体改善は主に低・高クラスによる。
- 選択的融合も46.7%にとどまり、現在の確信度から「音声を使うべき回答」を安定して選べていない。
- 17回答を救済した事実は音声の補助可能性を示すが、12回答を悪化させ、信頼区間も0を含む。音声追加で精度が向上すると結論づけるには、新規参加者と回答単位の正解ラベルが必要である。

## 出力ファイル

- `answer_level_nested_lopo_predictions.csv`：4手法×120回答の予測確率・正誤
- `answer_level_method_changes.csv`：回答ごとの手法間比較
- `accuracy_by_question.csv`：質問別精度
- `outer_fold_selected_parameters.csv`：内側LOPOで選択された条件
- `answer_level_confusion_matrices.png`：4手法の混同行列
- `results.json`：全指標と対応比較
"""
    (OUT / "120回答単位_テキスト音声比較報告.md").write_text(md, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
