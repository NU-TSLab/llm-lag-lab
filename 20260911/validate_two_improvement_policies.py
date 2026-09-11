#!/usr/bin/env python3
"""被験者単位の改善方針を、外側評価参加者を一切使わないNested LOPOで検証する。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "two_policy_validation"
LABELS = np.array(["低", "中", "高"])
LABEL_TO_INT = {x: i for i, x in enumerate(LABELS)}
CS = (0.03, 0.1, 0.3, 1.0)
F3 = ["internal_pause_over_0_5_per_minute", "internal_speech_ratio", "continuous_speech_mean_seconds"]
F4 = ["response_onset_latency_seconds", *F3]
MATRIX_CACHE = {}


def model(c):
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=5000,
                                            random_state=42))


def metrics(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
        "correct": int(np.sum(np.asarray(y) == np.asarray(p))),
        "total": len(y),
        "confusion_matrix": confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def aggregate(v, how):
    v = np.asarray(v, float)
    if how == "mean": return np.nanmean(v, axis=0)
    if how == "median": return np.nanmedian(v, axis=0)
    if how == "trimmed_mean":
        s = np.sort(v, axis=0)
        return np.nanmean(s[1:-1], axis=0) if len(s) >= 4 else np.nanmean(s, axis=0)
    if how == "median_iqr":
        return np.r_[np.nanmedian(v, axis=0), np.nanpercentile(v, 75, axis=0)-np.nanpercentile(v, 25, axis=0)]
    raise ValueError(how)


def audio_matrix(df, fit_ids, target_ids, features, agg, question_norm):
    """補正量はfit_idsのみで計算し、情報漏洩を防ぐ。"""
    d = df.copy()
    if question_norm:
        for q in sorted(d.question_id.unique()):
            fit = d[(d.participant_id.isin(fit_ids)) & (d.question_id == q)]
            med = fit[features].median()
            scale = fit[features].quantile(.75) - fit[features].quantile(.25)
            scale = scale.mask(scale.abs() < 1e-9, 1.0).fillna(1.0)
            ix = d.question_id == q
            d.loc[ix, features] = (d.loc[ix, features] - med) / scale
    rows = []
    for pid in target_ids:
        g = d[d.participant_id == pid].sort_values("question_id")
        rows.append(aggregate(g[features].to_numpy(float), agg))
    return np.stack(rows)


def ordinal_prob(xtr, ytr, xte, c):
    """P(Y>低), P(Y>中)の2つのロジスティック回帰による順序分類。"""
    yi = np.array([LABEL_TO_INT[x] for x in ytr])
    qs = []
    for cut in (0, 1):
        m = model(c); m.fit(xtr, yi > cut); qs.append(m.predict_proba(xte)[:, 1])
    q0, q1 = qs
    # 有限標本で交差した累積確率を単調化する。
    hi = np.minimum(q0, q1); lo = np.maximum(q0, q1)
    return np.c_[1-lo, lo-hi, hi]


def predict_prob(kind, xtr, ytr, xte, c):
    if kind == "multinomial":
        m = model(c); m.fit(xtr, ytr)
        raw = m.predict_proba(xte); out = np.zeros((len(xte), 3))
        for j, lab in enumerate(m.classes_): out[:, LABEL_TO_INT[lab]] = raw[:, j]
        return out
    return ordinal_prob(xtr, ytr, xte, c)


def make_xy(audio, text, labels, train_ids, target_ids, spec):
    key = (tuple(train_ids), tuple(target_ids), spec["input"], spec["nf"], spec["agg"], spec["qnorm"])
    if key in MATRIX_CACHE:
        return MATRIX_CACHE[key]
    if spec["input"] == "text":
        out = text.loc[target_ids, ["sentence_score", "vocabulary_score"]].to_numpy(float)
        MATRIX_CACHE[key] = out
        return out
    f = F3 if spec["nf"] == 3 else F4
    a = audio_matrix(audio, train_ids, target_ids, f, spec["agg"], spec["qnorm"])
    if spec["input"] == "audio":
        MATRIX_CACHE[key] = a
        return a
    t = text.loc[target_ids, ["sentence_score", "vocabulary_score"]].to_numpy(float)
    out = np.c_[t, a]
    MATRIX_CACHE[key] = out
    return out


def inner_select(audio, text, labels, train_ids, spec):
    best = None
    for c in CS:
        yy, pp = [], []
        for held in train_ids:
            tr = [x for x in train_ids if x != held]
            xtr = make_xy(audio, text, labels, tr, tr, spec)
            xte = make_xy(audio, text, labels, tr, [held], spec)
            prob = predict_prob(spec["kind"], xtr, labels.loc[tr].to_numpy(), xte, c)
            yy.append(labels.loc[held]); pp.append(LABELS[prob.argmax(1)[0]])
        m = metrics(yy, pp); key = (m["macro_f1"], m["accuracy"], -abs(np.log10(c)+1))
        if best is None or key > best[0]: best = (key, c)
    return best[1]


def nested(audio, text, labels, spec):
    ids = list(labels.index); rows = []
    for held in ids:
        tr = [x for x in ids if x != held]
        c = inner_select(audio, text, labels, tr, spec)
        xtr = make_xy(audio, text, labels, tr, tr, spec)
        xte = make_xy(audio, text, labels, tr, [held], spec)
        pr = predict_prob(spec["kind"], xtr, labels.loc[tr].to_numpy(), xte, c)[0]
        rows.append({"participant_id": held, "true_label": labels.loc[held], "prediction": LABELS[pr.argmax()],
                     "confidence": float(pr.max()), "entropy": float(-(pr*np.log(pr+1e-12)).sum()/np.log(3)),
                     "selected_C": c, **{f"p_{LABELS[i]}": float(pr[i]) for i in range(3)}})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audio = pd.read_csv(ROOT/"20260911/participant_level_revalidation/refined_fluency_features_120.csv", encoding="utf-8-sig")
    text = pd.read_csv(ROOT/"20260810/corrected_comprehension_results_Perovskite_db.csv", encoding="utf-8-sig").set_index("participant_id")
    score = pd.read_csv(ROOT/"score.csv", encoding="cp932").set_index("参加者ID")
    labels = score["クラスタ"].rename("label"); ids = sorted(set(labels.index)&set(text.index)&set(audio.participant_id))
    labels = labels.loc[ids]; text = text.loc[ids]

    specs = []
    # テキスト基準。
    specs.append(dict(name="text_multinomial", input="text", nf=3, agg="mean", qnorm=False, kind="multinomial"))
    specs.append(dict(name="text_ordinal", input="text", nf=3, agg="mean", qnorm=False, kind="ordinal"))
    for nf in (3, 4):
        for agg in ("mean", "median", "trimmed_mean", "median_iqr"):
            for qnorm in (False, True):
                for kind in ("multinomial", "ordinal"):
                    tag = f"a{nf}_{agg}_{'qrobust' if qnorm else 'raw'}_{kind}"
                    specs.append(dict(name=tag, input="audio", nf=nf, agg=agg, qnorm=qnorm, kind=kind))
                    specs.append(dict(name="fusion_"+tag, input="fusion", nf=nf, agg=agg, qnorm=qnorm, kind=kind))
    all_rows=[]; summary=[]
    for i,spec in enumerate(specs,1):
        print(f"[{i}/{len(specs)}] {spec['name']}", flush=True)
        pred=nested(audio,text,labels,spec); pred["method"]=spec["name"]
        all_rows.append(pred); m=metrics(pred.true_label,pred.prediction); summary.append({"method":spec["name"],**m,**spec})
    preds=pd.concat(all_rows,ignore_index=True); sums=pd.DataFrame(summary).sort_values(["accuracy","macro_f1"],ascending=False)
    preds.to_csv(OUT/"all_nested_lopo_predictions.csv",index=False,encoding="utf-8-sig")
    sums.to_csv(OUT/"all_method_results.csv",index=False,encoding="utf-8-sig")

    # 境界感度: ラベル構成の変化を明示し、最良仕様を各境界で最初からNested LOPO再評価。
    best_name=sums.iloc[0].method; best_spec=next(s for s in specs if s["name"]==best_name)
    sens=[]
    for low_max, high_min in [(28,56),(32,56),(36,56),(32,60),(32,64)]:
        y=pd.Series(np.where(score.loc[ids,"テスト点数"]<=low_max,"低",np.where(score.loc[ids,"テスト点数"]>=high_min,"高","中")),index=ids)
        if y.nunique()<3: continue
        p=nested(audio,text,y,best_spec); m=metrics(p.true_label,p.prediction)
        sens.append({"low_max":low_max,"high_min":high_min,"class_counts":y.value_counts().to_dict(),**m})
    (OUT/"label_boundary_sensitivity.json").write_text(json.dumps(sens,ensure_ascii=False,indent=2),encoding="utf-8")

    # Coverage–Accuracy: 各方式の低確信例を保留。閾値は分位点で表し、事後的な精度最大化には使わない。
    cov=[]
    for name in ["text_multinomial",best_name]:
        p=preds[preds.method==name]
        for q in (0,.1,.2,.3,.4,.5):
            threshold=float(p.confidence.quantile(q)); kept=p[p.confidence>=threshold]
            cov.append({"method":name,"abstain_quantile":q,"threshold":threshold,"coverage":len(kept)/len(p),
                        "accuracy_on_decided":float((kept.true_label==kept.prediction).mean()),"decided":len(kept)})
    pd.DataFrame(cov).to_csv(OUT/"coverage_accuracy.csv",index=False,encoding="utf-8-sig")

    result={"participants":len(ids),"responses":len(audio),"best_exploratory_method":best_name,
            "best_metrics":metrics(preds[preds.method==best_name].true_label,preds[preds.method==best_name].prediction),
            "text_metrics":metrics(preds[preds.method=="text_multinomial"].true_label,preds[preds.method=="text_multinomial"].prediction),
            "note":"bestは同じ20名上の探索結果であり、最終性能ではない"}
    (OUT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
