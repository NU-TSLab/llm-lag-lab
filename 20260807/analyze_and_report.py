#!/usr/bin/env python3
"""評価結果から図、参加者別誤分類分析、再現可能な総合報告を生成する。"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"
LABELS = ["低", "中", "高"]
METHODS = ["文章難易度のみ", "専門語彙難易度のみ", "音声情報のみ", "文章難易度＋専門語彙難易度", "文章難易度＋専門語彙難易度＋音声情報"]


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metric(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def nested_threshold(data, score_fn, grid):
    """各外側参加者を使わずに閾値を選ぶ、漏洩のないLOPO閾値推定。"""
    pred, chosen = [], []
    for held in range(len(data)):
        train = [i for i in range(len(data)) if i != held]
        best = None
        for lo, hi in grid:
            p = [LABELS[0] if score_fn(data[i]) <= lo else LABELS[1] if score_fn(data[i]) <= hi else LABELS[2] for i in train]
            y = [data[i]["true_label"] for i in train]
            key = (f1_score(y, p, labels=LABELS, average="macro", zero_division=0), accuracy_score(y, p), -abs(hi-lo))
            if best is None or key > best[0]:
                best = (key, lo, hi)
        _, lo, hi = best
        s = score_fn(data[held])
        pred.append(LABELS[0] if s <= lo else LABELS[1] if s <= hi else LABELS[2])
        chosen.append((lo, hi))
    return pred, chosen


def plot_matrices(results, filename, title):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8)); axes = axes.ravel()
    for ax, (name, result) in zip(axes, results.items()):
        cm = np.asarray(result["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
        for i in range(3):
            for j in range(3): ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        ax.set_title(f"{name}\naccuracy={result['accuracy']:.0%}")
        ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for ax in axes[len(results):]: ax.axis("off")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(HERE / filename, dpi=180); plt.close(fig)


def main():
    report = json.loads((HERE / "full_evaluation_report.json").read_text(encoding="utf-8"))
    base = rows("baseline_5methods_predictions.csv")
    feat = rows("participant_features_v2.csv")
    by_pid = {r["participant_id"]: r for r in feat}
    data = [{k: (float(v) if k not in ("participant_id", "true_label") else v) for k, v in r.items()} for r in feat]

    # 複雑な学習器に対する対照実験：単一順序尺度の閾値だけを訓練参加者内で選ぶ。
    values = np.arange(0.80, 2.61, 0.05)
    grid = [(float(a), float(b)) for a in values for b in values if b >= a + .10]
    simple_defs = {
        "Nested閾値_文章": lambda r: r["sentence"],
        "Nested閾値_語彙": lambda r: r["vocabulary"],
        "Nested閾値_文章語彙": lambda r: .7*r["sentence"] + .3*r["vocabulary"],
        "Nested閾値_文章語彙音声": lambda r: .5*(.7*r["sentence"]+.3*r["vocabulary"]) + .5*r["audio_score"],
    }
    conservative, threshold_rows = {}, []
    truth = [r["true_label"] for r in data]
    for name, fn in simple_defs.items():
        pred, selected = nested_threshold(data, fn, grid)
        conservative[name] = metric(truth, pred)
        for r, p, th in zip(data, pred, selected):
            threshold_rows.append({"method": name, "participant_id": r["participant_id"], "true_label": r["true_label"], "prediction": p, "correct": p == r["true_label"], "selected_low_threshold": th[0], "selected_high_threshold": th[1]})
    with (HERE / "nested_threshold_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(threshold_rows[0])); w.writeheader(); w.writerows(threshold_rows)

    # 固定5方式の誤りの共通性と、真の群平均から外れた特徴を参加者ごとに記述。
    numeric = ["sentence", "vocabulary", "audio_score", "audio__0.5秒超ポーズ数", "audio__沈黙時間割合", "audio__発話時間割合", "type_結果_ratio", "L2_ratio", "mean_similarity"]
    stats = {}
    for lab in LABELS:
        subset = [r for r in data if r["true_label"] == lab]
        stats[lab] = {k: (np.mean([r[k] for r in subset]), max(np.std([r[k] for r in subset], ddof=1), 1e-9)) for k in numeric}
    failures = []
    for b in base:
        r = by_pid[b["participant_id"]]; true = b["true_label"]
        wrong = [m for m in METHODS if b[m] != true]
        deviations = []
        for k in numeric:
            z = (float(r[k]) - stats[true][k][0]) / stats[true][k][1]
            if abs(z) >= 1: deviations.append((abs(z), k, z))
        deviations.sort(reverse=True)
        reason = "真の群平均との差が小さく、主に群間の特徴重なり" if not deviations else "；".join(f"{k}が真の{true}群平均より{'高い' if z>0 else '低い'}(z={z:.2f})" for _, k, z in deviations[:3])
        failures.append({"participant_id": b["participant_id"], "true_label": true, "misclassified_method_count": len(wrong), "failed_methods": " / ".join(wrong), "all_five_failed": len(wrong)==5, "pred_sentence": b[METHODS[0]], "pred_vocabulary": b[METHODS[1]], "pred_audio": b[METHODS[2]], "pred_text": b[METHODS[3]], "pred_proposed": b[METHODS[4]], "likely_reason": reason})
    failures.sort(key=lambda x: (-x["misclassified_method_count"], x["participant_id"]))
    with (HERE / "failure_analysis_participants.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(failures[0])); w.writeheader(); w.writerows(failures)

    plot_matrices(report["baseline_5methods"], "confusion_matrices_5methods.png", "Five requested methods")
    plot_matrices(conservative, "confusion_matrices_nested_thresholds.png", "Leakage-free nested threshold trials")

    labels = list(report["baseline_5methods"]) + list(conservative)
    acc = [report["baseline_5methods"][x]["accuracy"] for x in report["baseline_5methods"]] + [conservative[x]["accuracy"] for x in conservative]
    fig, ax = plt.subplots(figsize=(13, 6)); ax.barh(range(len(labels)), acc); ax.set_yticks(range(len(labels)), labels); ax.set_xlim(0,1); ax.set_xlabel("Accuracy")
    for i, v in enumerate(acc): ax.text(v+.01, i, f"{v:.0%}", va="center")
    fig.tight_layout(); fig.savefig(HERE / "accuracy_comparison.png", dpi=180); plt.close(fig)

    all_failed = [x["participant_id"] for x in failures if x["all_five_failed"]]
    middle_prop = report["baseline_5methods"][METHODS[-1]]["per_class"]["中"]
    build = json.loads((HERE / "improved_db_build_report.json").read_text(encoding="utf-8"))
    output = {"conservative_nested_threshold_trials": conservative, "persistent_failures_all_5": all_failed, "failure_count_distribution": dict(Counter(x["misclassified_method_count"] for x in failures))}
    (HERE / "additional_analysis_report.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    base_lines = "\n".join(f"|{m}|{report['baseline_5methods'][m]['accuracy']:.0%}|{report['baseline_5methods'][m]['macro_f1']:.3f}|`{report['baseline_5methods'][m]['confusion_matrix']}`|" for m in METHODS)
    cons_lines = "\n".join(f"|{m}|{v['accuracy']:.0%}|{v['macro_f1']:.3f}|`{v['confusion_matrix']}`|" for m,v in conservative.items())
    fail_lines = "\n".join(f"|{x['participant_id']}|{x['true_label']}|{x['misclassified_method_count']}|{x['pred_proposed']}|{x['likely_reason']}|" for x in failures if x["misclassified_method_count"])
    md = f"""# 階層型DB改善・5手法比較・誤分類分析 総合報告

## 結論

新しいDB `Perovskite_tree_db_20260807` を、既存DBを変更せず別DBとして構築した。依頼された固定5方式では、文章＋語彙が70%、文章＋語彙＋音声が75%で、音声追加により1人分（5ポイント）改善した。ただし対象は20人のみであり、この75%は既定の重み・閾値によるデータ内評価である。未知参加者への一般化を模した二重LOPOでは、候補を増やした機械学習は最高55%、全候補自動選択45%で、改善を再現できなかった。したがって、現時点で確実に言えるのは「この20人では固定融合が最高」であり、「一般化精度が75%」とはまだ言えない。

## 1. 改良DB

- DB名: `Perovskite_tree_db_20260807`
- 論文数: {build.get('papers', 40)}、ノード数: {build.get('nodes', 3691)}
- 階層: L0論文ルート40、L1節ルート2126、L2詳細1525
- 型: 15種類（概要、目的、背景、原理、材料、作製、手法、実験条件、評価、結果、考察、課題、制約、参考文献、専門詳細）
- 改善点: 各論文を単一ルートにし、親子関係を検証可能にした。見出しだけでなく本文規則も使い、旧DBの汎用型「本文」3261件を廃止した。埋め込み3691件は再利用し、欠損0件、親子不整合0件である。
- 注意: 型分類はルールベースであり、人手正解との一致率は未測定。DB構造の完全性と意味分類の正解率は別問題である。

## 2. 依頼された5方式

行が真値、列が予測値で、順序は低・中・高。

|方式|Accuracy|Macro-F1|混合行列|
|---|---:|---:|---|
{base_lines}

![5方式の混合行列](confusion_matrices_5methods.png)

提案手法では低7/7、中3/6、高5/7。中群再現率は{middle_prop['recall']:.0%}で、最大の弱点である。音声のみは中を0件予測し、Macro-F1が0.468に低下するため、accuracy 60%だけでは性能を適切に表せない。

## 3. 追加改善の試行

### 複雑な学習器

参加者を完全に分離した外側LOPOと、特徴・モデルを選ぶ内側LOPOを用いた。ロジスティック回帰、線形/RBF SVM、k近傍、7音声特徴、階層特徴を組み合わせた。最高は音声7特徴のみ55%、全候補自動選択45%。中群はいずれも0/6であった。候補増加は改善ではなく過学習になった。

### 単純な順序閾値

閾値を外側テスト参加者を使わず訓練側だけで選択した結果:

|方式|Accuracy|Macro-F1|混合行列|
|---|---:|---:|---|
{cons_lines}

![ネスト閾値の混合行列](confusion_matrices_nested_thresholds.png)

これは固定75%との公平な一般化比較であるが、サンプルが少なく閾値が一人ごとに不安定になる。固定ルールを採用するなら、別参加者データでの外部検証が必要である。

## 4. 失敗例の確認

|参加者|真値|失敗方式数/5|提案手法予測|観測された主因候補|
|---|---|---:|---|---|
{fail_lines}

詳細は `failure_analysis_participants.csv`。理由欄は因果証明ではなく、真の群平均から1標準偏差以上外れた特徴に基づく診断候補である。全5方式で失敗した参加者: {', '.join(all_failed) if all_failed else 'なし'}。

## 5. 精度向上の優先順位

1. **参加者を増やす**: 最優先。各群最低30人程度を目標にし、特に中群を追加する。現在の6人ではモデル選択が不安定。
2. **音声の中群ラベルを作り直す**: 現在の音声単独ルールは中を一度も出せない。連続スコア校正、録音環境正規化、話者内標準化を行う。
3. **人手でDB型を検証する**: 15型から層化抽出し、2名以上でラベル付けして一致率を測る。誤りが多い型の規則を修正する。
4. **質問別に扱う**: 6回答の単純平均ではなく、質問難度、回答間の分散、最悪回答、質問×特徴の交互作用を、参加者分離CVで評価する。
5. **閾値・重みを事前固定して外部検証する**: 同じ20人で探索と評価を繰り返さない。次データ収集前に方式を凍結する。
6. **クラス不均衡指標を主評価にする**: accuracyだけでなくMacro-F1、中群recall、混合行列を必ず併記する。

## 6. 再現方法と成果物

1. `build_improved_tree_db.py`で別DBを構築。
2. `run_full_evaluation.py`で検索特徴抽出、固定5方式、二重LOPOを実行。
3. `analyze_and_report.py`で保守的閾値試験、誤分類分析、図と本報告を生成。

主要CSV/JSON: `participant_features_v2.csv`, `baseline_5methods_predictions.csv`, `nested_improvement_predictions.csv`, `nested_threshold_predictions.csv`, `failure_analysis_participants.csv`, `full_evaluation_report.json`, `additional_analysis_report.json`。

## 7. 研究進捗報告での表現

「階層DBの構造健全性は確認でき、固定融合では20人中15人を正しく分類した。一方、参加者分離の厳密評価では改善が再現せず、中群識別が課題だった。よって提案手法の有効性は予備的結果に留まり、次段階は中群データ追加、音声校正、DB意味ラベルの人手検証、独立テストである」と報告するのが妥当である。
"""
    (HERE / "20260807_階層型DB改善・5手法比較・誤分類分析_総合報告.md").write_text(md, encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
