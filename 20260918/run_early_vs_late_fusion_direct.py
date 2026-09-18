#!/usr/bin/env python3
"""Participant-level LOPO comparison of early and late text/audio fusion."""
from pathlib import Path
import sys, json

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "early_vs_late_fusion_direct"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "20260915"))
import run_interim_robustness_analyses as core

FEATURES = ["response_onset_latency_seconds", "internal_speech_ratio", "continuous_speech_mean_seconds"]
LABELS = core.LABELS
ALPHAS = np.linspace(0, 1, 11)  # weight assigned to audio probability


def model():
    return make_pipeline(
        SimpleImputer(strategy="median"), RobustScaler(),
        LogisticRegression(C=.1, class_weight="balanced", max_iter=3000, random_state=42),
    )


def align(m, x):
    raw = m.predict_proba(x)
    p = np.zeros((len(x), 3))
    for j, c in enumerate(m.classes_):
        p[:, np.where(LABELS == c)[0][0]] = raw[:, j]
    return p


def transformed(tr, te):
    # Exactly the same stabilized speaker correction and question median centering.
    full_tr, full_te = core.xform(tr, te, FEATURES, .1, "center")
    return full_tr[:, :2], full_te[:, :2], full_tr[:, 2:], full_te[:, 2:], full_tr, full_te


def base_fit_predict(tr, te):
    tt, tz, at, az, et, ez = transformed(tr, te)
    y = tr.true_label.to_numpy()
    mt, ma, me = model().fit(tt, y), model().fit(at, y), model().fit(et, y)
    return align(mt, tz), align(ma, az), align(me, ez)


def participant_rows(d, probs, method):
    rows = []
    for pid, g in d.groupby("participant_id", sort=True):
        q = core.aggregate(probs[g.index], "confidence_weighted")
        true = g.true_label.iloc[0]
        pred = LABELS[q.argmax()]
        rows.append({"method": method, "participant_id": pid, "true_label": true,
                     "predicted_label": pred, "correct": pred == true,
                     **{f"prob_{z}": q[i] for i, z in enumerate(LABELS)}})
    return rows


def inner_oof(d):
    pt = np.zeros((len(d), 3)); pa = np.zeros((len(d), 3))
    for pid in d.participant_id.unique():
        mask = d.participant_id.ne(pid)
        a, b, _ = base_fit_predict(d[mask], d[~mask])
        pt[np.flatnonzero(~mask)] = a
        pa[np.flatnonzero(~mask)] = b
    return pt, pa


def choose_alpha(tr):
    pt, pa = inner_oof(tr)
    ranked = []
    for alpha in ALPHAS:
        p = (1-alpha)*pt + alpha*pa
        m, _ = core.pmetrics(tr.reset_index(drop=True), p, "confidence_weighted")
        # Prefer macro-F1, middle recall, accuracy, then closeness to equal weighting.
        ranked.append((m["macro_f1"], m["middle_recall"], m["accuracy"], -abs(alpha-.5), alpha))
    return max(ranked)[-1]


def stacking_outer(tr, te):
    # Out-of-fold base predictions ensure the meta learner never sees in-sample probabilities.
    pt_oof, pa_oof = inner_oof(tr)
    meta_x = np.c_[pt_oof, pa_oof]
    meta = model().fit(meta_x, tr.true_label.to_numpy())
    pt, pa, _ = base_fit_predict(tr, te)
    return align(meta, np.c_[pt, pa])


def metrics(frame):
    y = frame.true_label.to_numpy(); pred = frame.predicted_label.to_numpy()
    cm = confusion_matrix(y, pred, labels=LABELS)
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
            "middle_recall": cm[1,1] / max(cm[1].sum(), 1),
            "confusion_matrix": cm.tolist()}


def paired_stats(a, b, rng):
    # b - a, clustered naturally at the participant level.
    ca = a.correct.to_numpy(int); cb = b.correct.to_numpy(int); diff = cb-ca
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(20000)])
    improved = int(np.sum(diff == 1)); worsened = int(np.sum(diff == -1))
    discordant = improved + worsened
    p = binomtest(improved, discordant, .5).pvalue if discordant else 1.0
    return {"accuracy_difference": float(diff.mean()), "improved": improved, "worsened": worsened,
            "unchanged": int(np.sum(diff == 0)), "bootstrap_95ci": [float(x) for x in np.quantile(boot,[.025,.975])],
            "exact_p": float(p)}


def main():
    d = core.load().sort_values(["participant_id", "question_id"]).reset_index(drop=True)
    methods = ["テキストのみ", "音声のみ", "特徴量統合", "確率融合50:50", "確率融合_内側選択", "スタッキング"]
    probs = {m: np.zeros((len(d), 3)) for m in methods}
    choices = []
    for no, held in enumerate(d.participant_id.unique(), 1):
        train_mask = d.participant_id.ne(held); test_mask = ~train_mask
        tr = d[train_mask].reset_index(drop=True); te = d[test_mask]
        pt, pa, pe = base_fit_predict(tr, te)
        alpha = choose_alpha(tr)
        ps = stacking_outer(tr, te)
        idx = np.flatnonzero(test_mask)
        probs["テキストのみ"][idx] = pt
        probs["音声のみ"][idx] = pa
        probs["特徴量統合"][idx] = pe
        probs["確率融合50:50"][idx] = .5*pt + .5*pa
        probs["確率融合_内側選択"][idx] = (1-alpha)*pt + alpha*pa
        probs["スタッキング"][idx] = ps
        choices.append({"held_participant": held, "selected_audio_weight": alpha})
        print(f"[{no}/20] {held}: late audio weight={alpha:.1f}", flush=True)

    rows = []
    for m in methods: rows.extend(participant_rows(d, probs[m], m))
    pred = pd.DataFrame(rows)
    pred.to_csv(OUT/"participant_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(choices).to_csv(OUT/"selected_late_fusion_weights.csv", index=False, encoding="utf-8-sig")
    summary = []
    for m in methods:
        z = pred[pred.method.eq(m)].sort_values("participant_id")
        summary.append({"method": m, **metrics(z)})
    pd.DataFrame([{**r, "confusion_matrix": json.dumps(r["confusion_matrix"], ensure_ascii=False)} for r in summary]).to_csv(
        OUT/"method_summary.csv", index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(42)
    early = pred[pred.method.eq("特徴量統合")].sort_values("participant_id")
    comparisons = {}
    for m in ["確率融合50:50", "確率融合_内側選択", "スタッキング"]:
        late = pred[pred.method.eq(m)].sort_values("participant_id")
        comparisons[m] = paired_stats(late, early, rng)  # early minus late
    result = {"protocol": "participant LOPO; fixed C=0.1; stabilized speaker correction; question centering; confidence-weighted six-answer aggregation",
              "methods": summary, "early_minus_late": comparisons,
              "caution": "Exploratory reuse of the current 20 participants; external validation is required."}
    (OUT/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    for r in summary:
        lines.append(f'|{r["method"]}|{r["accuracy"]:.1%}|{r["macro_f1"]:.3f}|{r["middle_recall"]:.1%}|`{r["confusion_matrix"]}`|')
    comp = comparisons["確率融合_内側選択"]
    md = f'''# 特徴量統合と確率融合の直接比較

## 方法

被験者単位LOPOを用い、すべての方式で同じ3音声特徴、安定化話者補正、質問別中央値補正、多クラスロジスティック回帰（C=0.1）、確信度加重平均を使用した。特徴量統合はテキスト2特徴と音声3特徴を同じ分類器へ入力した。確率融合はテキスト分類器と音声分類器を別々に学習し、出力確率を50:50または学習側だけで選択した重みで混合した。スタッキングのメタ分類器には学習側のout-of-fold確率だけを入力した。

## 結果

|方式|Accuracy|Macro-F1|中Recall|混同行列（低・中・高）|
|---|---:|---:|---:|---|
{chr(10).join(lines)}

特徴量統合と内側選択確率融合の比較では、特徴量統合への変更により改善{comp['improved']}名、悪化{comp['worsened']}名、不変{comp['unchanged']}名だった。Accuracy差（特徴量統合－確率融合）は{comp['accuracy_difference']:+.1%}、参加者ブートストラップ95%区間は{comp['bootstrap_95ci'][0]:+.1%}～{comp['bootstrap_95ci'][1]:+.1%}、対応のある正確検定はp={comp['exact_p']:.3f}だった。

## 解釈

この比較は統合方式以外の主要条件をそろえている。特徴量統合が確率融合を上回れば、現在のデータでは1つの分類器でテキストと音声の係数を同時に学習する方が有力といえる。ただし、現在の20名は過去の探索にも使用しているため、普遍的な優位性の証明ではない。最終確認には方式を固定した新規被験者評価が必要である。
'''
    (OUT/"特徴量統合と確率融合_直接比較報告.md").write_text(md, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
