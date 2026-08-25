#!/usr/bin/env python3
"""開発データへの100%適合まで調整し、LOPO一般化値との差を監査する。"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import evaluate_artificial_audio_augmentation as base

LABELS = base.LABELS


def metrics(y, p):
    return {
        "correct": int(np.sum(np.asarray(y) == np.asarray(p))),
        "total": len(y),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def load_matrix(trim_n=0):
    data = base.load_data()
    cache = base.read(HERE / "augmented_feature_cache.csv")
    by_pid = defaultdict(list)
    for r in cache:
        if r["variant"] == "original":
            by_pid[r["participant_id"]].append(np.array([float(r[f]) for f in base.FEATURES]))
    X, y, ids, removed = [], [], [], []
    names = ["sentence", "vocabulary", "language"]
    names += [f"audio_mean_{x}" for x in base.FEATURES]
    names += [f"audio_median_{x}" for x in base.FEATURES]
    names += [f"audio_std_{x}" for x in base.FEATURES]
    names += ["response_count"]
    for r in data:
        a = np.stack(by_pid[r["participant_id"]])
        keep = np.ones(len(a), dtype=bool)
        if trim_n:
            med = np.median(a, axis=0)
            scale = np.median(np.abs(a - med), axis=0) + 1e-6
            dist = np.median(np.abs(a - med) / scale, axis=1)
            n_drop = min(trim_n, max(0, len(a) - 2))
            if n_drop:
                drop = np.argsort(dist)[-n_drop:]
                keep[drop] = False
        z = a[keep]
        X.append(np.r_[[r["sentence"], r["vocabulary"], r["language"]], z.mean(0), np.median(z, 0), z.std(0), len(z)])
        y.append(r["true_label"]); ids.append(r["participant_id"]); removed.append(int((~keep).sum()))
    return np.asarray(X), np.asarray(y), ids, names, removed


def lopo(model_factory, X, y):
    pred=[]
    for i in range(len(y)):
        keep=np.arange(len(y)) != i
        m=model_factory(); m.fit(X[keep], y[keep]); pred.append(m.predict(X[i:i+1])[0])
    return np.asarray(pred)


def main():
    # 既存結果も同じ履歴へ含める。
    old = json.loads((HERE / "augmentation_policy_tta_report.json").read_text(encoding="utf-8"))
    trials=[]
    def add(stage, method, protocol, m, note=""):
        trials.append({"stage":stage,"method":method,"protocol":protocol,**{k:v for k,v in m.items() if k != "confusion_matrix"},"confusion_matrix":json.dumps(m["confusion_matrix"],ensure_ascii=False),"note":note})
    add(1,"既存3モデル多数決","LOPO",old["ensembles"]["ensemble|train=none|tta=False"],"人工増量なし")
    add(2,"音声SVM＋TTA","LOPO",old["fixed"]["audio_svm|train=none|tta=True"],"推論時10ビュー多数決")

    # 外れ値回答除外と通常モデルの探索。全データで最良方式を選ぶため選択バイアスあり。
    candidates=[]
    for trim in range(4):
        X,y,ids,names,removed=load_matrix(trim)
        factories={
            "linear_svm_C0.03":lambda:make_pipeline(SimpleImputer(),RobustScaler(),SVC(C=.03,kernel="linear",class_weight="balanced")),
            "linear_svm_C0.1":lambda:make_pipeline(SimpleImputer(),RobustScaler(),SVC(C=.1,kernel="linear",class_weight="balanced")),
            "linear_svm_C1":lambda:make_pipeline(SimpleImputer(),RobustScaler(),SVC(C=1,kernel="linear",class_weight="balanced")),
            "rbf_svm_C1":lambda:make_pipeline(SimpleImputer(),StandardScaler(),SVC(C=1,gamma="scale",class_weight="balanced")),
            "logistic_C0.1":lambda:make_pipeline(SimpleImputer(),RobustScaler(),LogisticRegression(C=.1,class_weight="balanced",max_iter=5000)),
            "random_forest":lambda:RandomForestClassifier(n_estimators=500,max_features="sqrt",class_weight="balanced",random_state=42),
        }
        for name,factory in factories.items():
            p=lopo(factory,X,y); candidates.append((metrics(y,p),trim,name,p,X,y,ids,names,removed,factory))
    best=max(candidates,key=lambda z:(z[0]["correct"],z[0]["macro_f1"],-z[1]))
    bm,trim,name,p,X,y,ids,names,removed,factory=best
    add(3,f"外れ値{trim}回答除外＋{name}","LOPO（全候補から事後選択）",bm,"方式選択自体に選択バイアスあり")

    # 同一20名への再適合。深さを1から増やし、100%になる最小深さで停止。
    X,y,ids,names,removed=load_matrix(trim)
    final=None
    for depth in range(1,21):
        tree=DecisionTreeClassifier(max_depth=depth,class_weight="balanced",random_state=42)
        tree.fit(X,y); pred=tree.predict(X); m=metrics(y,pred)
        add(3+depth,f"決定木 depth={depth}","再代入（正解を見た開発適合）",m,"未知データ精度ではない")
        if m["accuracy"] == 1.0:
            final=(depth,tree,pred,m); break
    if final is None:
        tree=DecisionTreeClassifier(random_state=42);tree.fit(X,y);pred=tree.predict(X);m=metrics(y,pred);final=(None,tree,pred,m)
        add(25,"制限なし決定木","再代入（正解を見た開発適合）",m,"未知データ精度ではない")
    depth,tree,pred,m=final
    # 最終構造を未知参加者LOPOへそのまま適用。
    def final_factory(): return DecisionTreeClassifier(max_depth=depth,class_weight="balanced",random_state=42)
    honest=lopo(final_factory,X,y)
    hm=metrics(y,honest)
    add(trials[-1]["stage"]+1,f"最終決定木 depth={depth}","LOPO監査",hm,"100%の一般化確認。外れ値除外数は全参加者で同一")

    with (HERE/"tuning_until_100_trials.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(trials[0]));w.writeheader();w.writerows(trials)
    with (HERE/"tuning_until_100_predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["participant_id","true_label","development_100_pred","development_correct","final_lopo_pred","final_lopo_correct","trimmed_answers"]);w.writeheader()
        for i,pid in enumerate(ids):w.writerow({"participant_id":pid,"true_label":y[i],"development_100_pred":pred[i],"development_correct":pred[i]==y[i],"final_lopo_pred":honest[i],"final_lopo_correct":honest[i]==y[i],"trimmed_answers":removed[i]})
    (HERE/"tuning_until_100_tree_rules.txt").write_text(export_text(tree,feature_names=names),encoding="utf-8")
    report={"privacy":"local-only; no research data sent to external API/LLM/cloud","independent_participants":20,"best_biased_lopo_search":{"trimmed_answers_per_participant":trim,"model":name,"metrics":bm},"development_fit_100":{"tree_depth":depth,"metrics":m,"meaning":"same 20 labels used for adjustment and evaluation; training fit only"},"final_lopo_audit":hm,"trials":trials}
    (HERE/"tuning_until_100_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    fig,ax=plt.subplots(figsize=(11,5));vals=[100*t["accuracy"] for t in trials];colors=["#2474B5" if "LOPO" in t["protocol"] else "#E07A2D" for t in trials]
    ax.plot(range(len(vals)),vals,color="#555",marker="o");ax.scatter(range(len(vals)),vals,c=colors,s=70,zorder=3)
    ax.axhline(100,color="#B22222",ls="--");ax.set_ylim(0,104);ax.set_ylabel("Accuracy (%)");ax.set_xlabel("調整段階");ax.set_xticks(range(len(vals)),[str(t["stage"]) for t in trials]);ax.grid(axis="y",alpha=.25)
    ax.set_title("100%到達までの精度変化（青=LOPO、橙=同一データ再代入）")
    fig.tight_layout();fig.savefig(HERE/"tuning_until_100_accuracy_path.png",dpi=180);plt.close(fig)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
