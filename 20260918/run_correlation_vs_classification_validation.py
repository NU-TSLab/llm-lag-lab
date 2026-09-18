#!/usr/bin/env python3
"""Validate why high score correlation does not imply classification gain.

All classification comparisons use participant-wise LOPO.  The analysis is
descriptive for the current 20 participants and does not claim universal proof.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, binomtest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "correlation_vs_classification_validation"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "20260916"))
import run_defensible_feature_optimization as opt


LABELS = opt.LABELS
FEATURES = opt.FEATURES
JP = opt.JP
BASE = [
    "internal_speech_ratio",
    "response_onset_latency_seconds",
    "continuous_speech_mean_seconds",
]
RNG = np.random.default_rng(20260918)
BOOT_N = 10_000
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False


def participant_table(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby("participant_id")[[*FEATURES, "score"]].mean().reset_index()


def safe_spearman(x, y):
    z = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(z) < 4 or z.x.nunique() < 2 or z.y.nunique() < 2:
        return np.nan
    return float(spearmanr(z.x, z.y).statistic)


def correlation_stability(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(p)
    for f in FEATURES:
        full = safe_spearman(p[f], p.score)
        loo = []
        for i in range(n):
            q = p.drop(index=p.index[i])
            loo.append(safe_spearman(q[f], q.score))
        boots = []
        for _ in range(BOOT_N):
            idx = RNG.integers(0, n, n)
            boots.append(safe_spearman(p[f].to_numpy()[idx], p.score.to_numpy()[idx]))
        boots = np.asarray(boots, float)
        rows.append({
            "feature": f,
            "japanese": JP[f],
            "full_spearman": full,
            "abs_full_spearman": abs(full),
            "loo_min": np.nanmin(loo),
            "loo_max": np.nanmax(loo),
            "loo_std": np.nanstd(loo, ddof=1),
            "bootstrap_ci_low": np.nanpercentile(boots, 2.5),
            "bootstrap_ci_high": np.nanpercentile(boots, 97.5),
            "bootstrap_sign_agreement": np.nanmean(np.sign(boots) == np.sign(full)),
        })
    return pd.DataFrame(rows).sort_values("abs_full_spearman", ascending=False)


def redundancy_and_vif(p: pd.DataFrame):
    x = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(p[FEATURES]), columns=FEATURES)
    corr = x.corr(method="spearman")
    corr.rename(index=JP, columns=JP).to_csv(OUT / "特徴間Spearman相関.csv", encoding="utf-8-sig")
    pairs = []
    for a, b in combinations(FEATURES, 2):
        pairs.append({
            "feature_1": a, "feature_1_japanese": JP[a],
            "feature_2": b, "feature_2_japanese": JP[b],
            "spearman": corr.loc[a, b], "abs_spearman": abs(corr.loc[a, b]),
        })
    pairs = pd.DataFrame(pairs).sort_values("abs_spearman", ascending=False)
    pairs.to_csv(OUT / "特徴間相関ペア.csv", index=False, encoding="utf-8-sig")

    vifs = []
    arr = x.to_numpy(float)
    for j, f in enumerate(FEATURES):
        y = arr[:, j]
        z = np.delete(arr, j, axis=1)
        r2 = LinearRegression().fit(z, y).score(z, y)
        vif = np.inf if r2 >= 1 else 1 / max(1 - r2, 1e-12)
        vifs.append({"feature": f, "japanese": JP[f], "r_squared_from_other_features": r2, "VIF": vif})
    vifs = pd.DataFrame(vifs).sort_values("VIF", ascending=False)
    vifs.to_csv(OUT / "VIF.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.0, 7.5))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(FEATURES)), [JP[f] for f in FEATURES], rotation=55, ha="right")
    ax.set_yticks(range(len(FEATURES)), [JP[f] for f in FEATURES])
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iloc[i,j]) > .62 else "black")
    fig.colorbar(im, ax=ax, shrink=.78, label="Spearman相関係数")
    fig.tight_layout()
    fig.savefig(OUT / "特徴間相関ヒートマップ.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return pairs, vifs


def predict_subset(d: pd.DataFrame, fs: list[str]):
    probs = np.zeros((len(d), 3))
    for pid in d.participant_id.unique():
        train = d[d.participant_id.ne(pid)].reset_index(drop=True)
        test = d[d.participant_id.eq(pid)]
        probs[test.index] = opt.fold_prob(train, test, fs)
    ys, preds, rows = [], [], []
    for pid, g in d.groupby("participant_id", sort=True):
        q = opt.core.aggregate(probs[g.index], "confidence_weighted")
        pred = LABELS[q.argmax()]
        true = g.true_label.iloc[0]
        ys.append(true); preds.append(pred)
        rows.append({"participant_id": pid, "true_label": true, "predicted_label": pred,
                     "correct": pred == true, **{f"prob_{z}": q[i] for i, z in enumerate(LABELS)}})
    cm = confusion_matrix(ys, preds, labels=LABELS)
    metrics = {
        "accuracy": accuracy_score(ys, preds),
        "macro_f1": f1_score(ys, preds, labels=LABELS, average="macro", zero_division=0),
        "middle_recall": cm[1, 1] / max(cm[1].sum(), 1),
        "confusion_matrix": cm.tolist(),
    }
    return metrics, pd.DataFrame(rows)


def add_remove_tests(d: pd.DataFrame, corr: pd.DataFrame):
    base_m, base_p = predict_subset(d, BASE)
    result_rows = [{
        "test_type": "baseline", "changed_feature": "", "changed_feature_japanese": "3特徴基準",
        "features": ";".join(BASE), **base_m,
        "delta_accuracy": 0.0, "delta_macro_f1": 0.0, "delta_middle_recall": 0.0,
        "improved_participants": 0, "worsened_participants": 0, "paired_exact_p": 1.0,
    }]
    pred_tables = [base_p.assign(condition="baseline")]
    variants = []
    for f in FEATURES:
        if f not in BASE:
            variants.append(("add", f, BASE + [f]))
    for f in BASE:
        variants.append(("remove", f, [z for z in BASE if z != f]))
    base_correct = base_p.set_index("participant_id").correct
    for typ, f, fs in variants:
        m, pp = predict_subset(d, fs)
        pc = pp.set_index("participant_id").correct
        improved = int((~base_correct & pc).sum())
        worsened = int((base_correct & ~pc).sum())
        discordant = improved + worsened
        pval = float(binomtest(improved, discordant, .5).pvalue) if discordant else 1.0
        result_rows.append({
            "test_type": typ, "changed_feature": f, "changed_feature_japanese": JP[f],
            "features": ";".join(fs), **m,
            "delta_accuracy": m["accuracy"] - base_m["accuracy"],
            "delta_macro_f1": m["macro_f1"] - base_m["macro_f1"],
            "delta_middle_recall": m["middle_recall"] - base_m["middle_recall"],
            "improved_participants": improved, "worsened_participants": worsened,
            "paired_exact_p": pval,
        })
        pred_tables.append(pp.assign(condition=f"{typ}:{f}"))
    results = pd.DataFrame(result_rows)
    results = results.merge(corr[["feature", "full_spearman", "abs_full_spearman"]],
                            how="left", left_on="changed_feature", right_on="feature").drop(columns="feature")
    results.to_csv(OUT / "特徴追加除外_LOPO比較.csv", index=False, encoding="utf-8-sig")
    pd.concat(pred_tables).to_csv(OUT / "特徴追加除外_参加者別予測.csv", index=False, encoding="utf-8-sig")

    add = results[results.test_type.eq("add")].copy().sort_values("abs_full_spearman", ascending=False)
    rho_acc = safe_spearman(add.abs_full_spearman, add.delta_accuracy)
    rho_f1 = safe_spearman(add.abs_full_spearman, add.delta_macro_f1)
    association = {
        "spearman_abs_score_correlation_vs_delta_accuracy": rho_acc,
        "spearman_abs_score_correlation_vs_delta_macro_f1": rho_f1,
        "n_added_features": len(add),
    }
    (OUT / "相関と追加効果の関連.json").write_text(json.dumps(association, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8.2, 5.3))
    ax.axhline(0, color="#666", lw=1)
    ax.scatter(add.abs_full_spearman, add.delta_macro_f1, s=65, color="#158988")
    for r in add.itertuples():
        ax.annotate(r.changed_feature_japanese, (r.abs_full_spearman, r.delta_macro_f1),
                    xytext=(4, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("テスト得点との絶対Spearman相関")
    ax.set_ylabel("3特徴へ追加したときのMacro-F1変化")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "相関係数と分類追加効果.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    plot = results[results.test_type.ne("baseline")].copy()
    plot["label"] = np.where(plot.test_type.eq("add"), "+ ", "− ") + plot.changed_feature_japanese
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    colors = np.where(plot.delta_macro_f1 >= 0, "#158988", "#e98b2a")
    ax.barh(plot.label, plot.delta_macro_f1, color=colors)
    ax.axvline(0, color="#555", lw=1)
    ax.set_xlabel("3特徴基準からのMacro-F1変化")
    ax.invert_yaxis(); ax.grid(axis="x", alpha=.2); fig.tight_layout()
    fig.savefig(OUT / "特徴追加除外による性能変化.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return results, association, base_m


def fmt(v):
    return "—" if pd.isna(v) else f"{v:.3f}"


def main():
    d = opt.load().sort_values(["participant_id", "question_id"]).reset_index(drop=True)
    p = participant_table(d)
    stability = correlation_stability(p)
    stability.to_csv(OUT / "相関係数_LOPOブートストラップ安定性.csv", index=False, encoding="utf-8-sig")
    pairs, vifs = redundancy_and_vif(p)
    tests, assoc, base_m = add_remove_tests(d, stability)

    add = tests[tests.test_type.eq("add")].sort_values("abs_full_spearman", ascending=False)
    remove = tests[tests.test_type.eq("remove")]
    top_pairs = pairs.head(10)
    add_rows = "\n".join(
        f"|{r.changed_feature_japanese}|{r.full_spearman:.3f}|{r.accuracy:.1%}|{r.delta_accuracy:+.1%}|"
        f"{r.macro_f1:.3f}|{r.delta_macro_f1:+.3f}|{r.improved_participants}|{r.worsened_participants}|"
        for r in add.itertuples()
    )
    rem_rows = "\n".join(
        f"|{r.changed_feature_japanese}|{r.accuracy:.1%}|{r.delta_accuracy:+.1%}|{r.macro_f1:.3f}|{r.delta_macro_f1:+.3f}|"
        for r in remove.itertuples()
    )
    stable_rows = "\n".join(
        f"|{r.japanese}|{r.full_spearman:.3f}|{r.loo_min:.3f}～{r.loo_max:.3f}|"
        f"{r.bootstrap_ci_low:.3f}～{r.bootstrap_ci_high:.3f}|{r.bootstrap_sign_agreement:.1%}|"
        for r in stability.itertuples()
    )
    pair_rows = "\n".join(
        f"|{r.feature_1_japanese}|{r.feature_2_japanese}|{r.spearman:.3f}|"
        for r in top_pairs.itertuples()
    )
    vif_rows = "\n".join(f"|{r.japanese}|{r.VIF:.2f}|" for r in vifs.itertuples())
    spectral = add[add.changed_feature.eq("spectral_flux_mean")].iloc[0]

    report = f"""# 相関係数と分類精度の関係に関する検証報告

## 結論

現在の20名・120回答では、**テスト得点との相関係数が高いことは、既存3特徴へ追加した際の分類精度向上を意味しなかった**。これは普遍的な数学的証明ではなく、今回のデータと固定した前処理・分類器における実証結果である。

基準3特徴（内部発話割合、回答開始潜時、連続発話時間）のLOPOはAccuracy {base_m['accuracy']:.1%}、Macro-F1 {base_m['macro_f1']:.3f}だった。スペクトル変化量は得点との相関が |r|={abs(spectral.full_spearman):.3f} と高かったが、追加後はAccuracy {spectral.accuracy:.1%}、Macro-F1 {spectral.macro_f1:.3f}となり、改善しなかった。

追加候補全体でも、得点との絶対相関とAccuracy増分のSpearman相関は {fmt(assoc['spearman_abs_score_correlation_vs_delta_accuracy'])}、Macro-F1増分との相関は {fmt(assoc['spearman_abs_score_correlation_vs_delta_macro_f1'])} だった。したがって、少なくとも今回の候補内では、単独相関の順位から分類への追加効果を予測できない。

## 1．特徴間相関とVIF

### 特徴間相関の上位

|特徴1|特徴2|Spearman相関|
|---|---|---:|
{pair_rows}

### VIF

|特徴|VIF|
|---|---:|
{vif_rows}

VIFは他の10特徴から当該特徴をどの程度説明できるかを示す。値が高い特徴は、他特徴との情報重複が大きい可能性がある。ただし被験者20名に対して11特徴を同時投入した記述値であり、閾値だけで採否を決定しない。

## 2．3特徴への1特徴追加

|追加特徴|得点相関 r|Accuracy|Accuracy差|Macro-F1|F1差|改善人数|悪化人数|
|---|---:|---:|---:|---:|---:|---:|---:|
{add_rows}

各条件は同じ固定処理（ロジスティック回帰C=0.1、質問中央値補正、確信度加重平均）と参加者単位LOPOで比較した。20名全体を既に探索に使用しているため、差は探索的な記述結果として扱う。

## 3．3特徴からの1特徴除外

|除外特徴|Accuracy|Accuracy差|Macro-F1|F1差|
|---|---:|---:|---:|---:|
{rem_rows}

除外により性能が下がる特徴は、3特徴の組合せ内で独自の情報を提供している可能性がある。性能が変わらない場合は、現在の20名では他特徴が情報を代替できる可能性がある。

## 4．相関係数のLOPO・ブートストラップ安定性

|特徴|全20名r|1名除外時の範囲|参加者bootstrap 95%区間|符号一致率|
|---|---:|---:|---:|---:|
{stable_rows}

1名を除外しただけで値が大きく変わる特徴、またはbootstrap区間が広い特徴は、20名で得た単一の相関係数だけでは安定性を主張できない。

## 研究上の解釈

相関係数は、1特徴と連続的なテスト得点の単独関係を表す。一方、分類性能は、文章難易度・専門語彙難易度・複数音声特徴を同時に使って低・中・高の境界を分ける能力を表す。そのため、次の理由で両者は一致しない。

1. 既存特徴と情報が重複し、新しい情報を追加しない。
2. 得点とは単調に関係しても、低・中・高の境界が重なる。
3. 20名では相関推定の不確実性が大きい。
4. 特徴追加によりモデルの推定が不安定になる。

したがって、特徴採用は「理論的根拠」「学習側だけで計算した相関」「重複確認」「LOPOによる追加効果」を組み合わせて判断する必要がある。
"""
    (OUT / "相関係数が高いことと分類精度向上は同義でない_検証報告.md").write_text(report, encoding="utf-8")
    summary = {
        "n_participants": int(d.participant_id.nunique()),
        "n_answers": len(d),
        "baseline": base_m,
        "association": assoc,
        "spectral_flux_addition": spectral.to_dict(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
