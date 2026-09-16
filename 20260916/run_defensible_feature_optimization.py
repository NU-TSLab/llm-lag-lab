#!/usr/bin/env python3
"""Leakage-safe, theory-grounded acoustic feature optimization.

The outer participant is never used for correlation screening, redundancy removal,
subset selection, imputation, scaling, or model fitting.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "defensible_feature_optimization"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "20260915"))
import run_interim_robustness_analyses as core

LABELS = core.LABELS
TEXT = core.TEXT
REFINED = {
    "response_onset_latency_seconds": "回答開始潜時",
    "internal_pause_over_0_5_per_minute": "内部ポーズ率",
    "internal_speech_ratio": "内部発話割合",
    "continuous_speech_mean_seconds": "連続発話時間",
}
RAW = {
    "voiced_frame_ratio": "有声区間割合",
    "f0_robust_cv": "F0変動幅",
    "f0_relative_change": "F0時間変化",
    "rms_cv": "音量変動",
    "spectral_flux_mean": "スペクトル変化量",
    "onset_per_minute": "音響イベント頻度",
}
PLAIN = {"filler_per_minute": "フィラー頻度"}
FEATURES = list(REFINED) + list(RAW) + list(PLAIN)
JP = {**REFINED, **RAW, **PLAIN}
MAX_SCREEN = 8
MAX_SUBSET = 5
REDUNDANCY_THRESHOLD = .90

RATIONALE = {
    "response_onset_latency_seconds": "想起開始までの遅れ",
    "internal_pause_over_0_5_per_minute": "回答中の探索・迷い",
    "internal_speech_ratio": "回答区間内で実際に話した割合",
    "continuous_speech_mean_seconds": "説明を連続して組み立てる流暢性",
    "filler_per_minute": "発話計画の停滞",
    "voiced_frame_ratio": "発声の連続性",
    "f0_robust_cv": "認知負荷に伴いうる韻律変動",
    "f0_relative_change": "発話中の韻律変化",
    "rms_cv": "発話強度の安定性",
    "spectral_flux_mean": "音響的な時間変動",
    "onset_per_minute": "発話イベントの密度",
}

def derive(d):
    d = d.copy(); eps = 1e-8
    d["f0_robust_cv"] = d.f0_percentile_range_hz / (d.f0_hz_median.abs() + eps)
    d["f0_relative_change"] = d.f0_mean_absolute_change_hz / (d.f0_hz_median.abs() + eps)
    d["rms_cv"] = d.rms_std / (d.rms_mean.abs() + eps)
    return d.replace([np.inf, -np.inf], np.nan)

def load():
    d = core.load()
    allx = derive(pd.read_csv(ROOT / "20260911/audio_inputs_feature_analysis/all_audio_features.csv", encoding="utf-8-sig"))
    allx["response_id"] = allx["response_id"].astype(str).str.replace(r"\.wav$", "", regex=True)
    ans = allx[allx.recording_kind.eq("answer")][["response_id", *RAW]].copy()
    nor = allx[allx.recording_kind.eq("normal")][["participant_id", *RAW]].copy()
    nor = nor.rename(columns={f: "normal_" + f for f in RAW})
    refined = pd.read_csv(ROOT / "20260911/participant_level_revalidation/refined_fluency_features_120.csv", encoding="utf-8-sig")
    d = d.merge(ans, on="response_id", validate="one_to_one").merge(nor, on="participant_id", validate="many_to_one")
    d = d.merge(refined[["response_id", *PLAIN]], on="response_id", validate="one_to_one")
    score = pd.read_csv(ROOT / "score.csv", encoding="cp932").rename(columns={"参加者ID":"participant_id", "テスト点数":"score"})
    return d.merge(score[["participant_id", "score"]], on="participant_id", validate="many_to_one")

def screen(train):
    g = train.groupby("participant_id")[[*FEATURES, "score"]].mean()
    corr = {}
    for f in FEATURES:
        z = g[[f, "score"]].dropna()
        corr[f] = abs(spearmanr(z[f], z.score).statistic) if z[f].nunique() > 1 else 0.0
        if not np.isfinite(corr[f]): corr[f] = 0.0
    selected = []
    for f in sorted(FEATURES, key=lambda x: (-corr[x], FEATURES.index(x))):
        # Avoid near-duplicates using participant-level rank correlation.
        if all(abs(g[[f, s]].corr(method="spearman").iloc[0, 1]) < REDUNDANCY_THRESHOLD for s in selected):
            selected.append(f)
        if len(selected) == MAX_SCREEN: break
    return selected, corr

def transform(tr, te, fs):
    atr=[]; ate=[]
    for f in fs:
        if f in PLAIN:
            x=tr[f].to_numpy(float); z=te[f].to_numpy(float)
        else:
            n="normal_"+f
            floor=max(np.nanmedian(np.abs(tr[n]))*.1, 1e-3)
            x=(tr[f].to_numpy(float)-tr[n].to_numpy(float))/(np.abs(tr[n].to_numpy(float))+floor)
            z=(te[f].to_numpy(float)-te[n].to_numpy(float))/(np.abs(te[n].to_numpy(float))+floor)
        # Question-centre using training participants only.
        xx=x.copy(); zz=z.copy()
        for q in tr.question_id.unique():
            med=np.nanmedian(x[tr.question_id.eq(q).to_numpy()])
            xx[tr.question_id.eq(q).to_numpy()] -= med
            zz[te.question_id.eq(q).to_numpy()] -= med
        atr.append(xx); ate.append(zz)
    return np.c_[tr[TEXT].to_numpy(float), np.array(atr).T], np.c_[te[TEXT].to_numpy(float), np.array(ate).T]

def fold_prob(tr, te, fs):
    x,z=transform(tr,te,fs)
    return core.align(core.clf(.1).fit(x,tr.true_label),z)

def cv_metric(d, fs):
    p=np.zeros((len(d),3))
    for pid in d.participant_id.unique():
        it=d.participant_id.ne(pid); p[np.flatnonzero(~it)] = fold_prob(d[it],d[~it],fs)
    return core.pmetrics(d.reset_index(drop=True),p,"confidence_weighted")[0]

def participant_prediction(te, probs):
    q=core.aggregate(probs,"confidence_weighted")
    return LABELS[q.argmax()], q

def metrics(y,p):
    cm=confusion_matrix(y,p,labels=LABELS)
    return {"accuracy":accuracy_score(y,p), "macro_f1":f1_score(y,p,labels=LABELS,average="macro",zero_division=0),
            "middle_recall":cm[1,1]/max(cm[1].sum(),1), "confusion_matrix":cm.tolist()}

def main():
    d=load().sort_values(["participant_id","question_id"]).reset_index(drop=True)
    outer=[]; freq=Counter(); screened=Counter()
    for no,pid in enumerate(sorted(d.participant_id.unique()),1):
        tr=d[d.participant_id.ne(pid)].reset_index(drop=True); te=d[d.participant_id.eq(pid)].copy()
        pool,corr=screen(tr); screened.update(pool)
        subsets=[s for k in range(1,min(MAX_SUBSET,len(pool))+1) for s in combinations(pool,k)]
        ranking=[]
        for fs in subsets:
            m=cv_metric(tr,list(fs))
            ranking.append((m["macro_f1"],m["middle_recall"],m["accuracy"],-len(fs),fs))
        best=max(ranking); fs=list(best[-1]); freq.update(fs)
        pred,prob=participant_prediction(te,fold_prob(tr,te,fs))
        outer.append({"participant_id":pid,"true_label":te.true_label.iloc[0],"predicted_label":pred,"correct":pred==te.true_label.iloc[0],
                      "selected_features":";".join(fs),"screened_features":";".join(pool),"inner_macro_f1":best[0],"inner_middle_recall":best[1],"inner_accuracy":best[2],
                      **{f"prob_{z}":prob[i] for i,z in enumerate(LABELS)}})
        print(f"[{no}/20] {pid}: {','.join(JP[x] for x in fs)}",flush=True)
    op=pd.DataFrame(outer); op.to_csv(OUT/"nested_outer_predictions.csv",index=False,encoding="utf-8-sig")
    nm=metrics(op.true_label,op.predicted_label)
    evidence=[]
    # Full-data correlations are descriptive only, not used for held-out predictions.
    _, fullcorr=screen(d)
    for f in FEATURES:
        evidence.append({"feature":f,"japanese":JP[f],"rationale":RATIONALE[f],"abs_full_spearman_exploratory":fullcorr[f],
                         "screened_outer_folds":screened[f],"selected_outer_folds":freq[f]})
    ev=pd.DataFrame(evidence).sort_values(["selected_outer_folds","screened_outer_folds"],ascending=False)
    ev.to_csv(OUT/"feature_evidence.csv",index=False,encoding="utf-8-sig")
    # Final candidate for future data: repeat the same screen and exhaustive inner LOPO on all current participants.
    pool,corr=screen(d); candidates=[]
    for k in range(1,min(MAX_SUBSET,len(pool))+1):
        for fs in combinations(pool,k):
            m=cv_metric(d,list(fs)); candidates.append({"features":";".join(fs),"feature_count":k,**{x:m[x] for x in ["accuracy","macro_f1","middle_recall"]}})
    cand=pd.DataFrame(candidates).sort_values(["macro_f1","middle_recall","accuracy","feature_count"],ascending=[False,False,False,True])
    cand.to_csv(OUT/"full_data_exhaustive_candidates.csv",index=False,encoding="utf-8-sig")
    best=cand.iloc[0]
    summary={"candidate_features":FEATURES,"screen_max":MAX_SCREEN,"subset_max":MAX_SUBSET,"nested_unknown_participant":nm,
             "future_fixed_candidate":best.to_dict(),"future_candidate_japanese":[JP[x] for x in best.features.split(';')],
             "redundancy_threshold":REDUNDANCY_THRESHOLD,
             "claim":"Optimal only within the preregistered candidate set, preprocessing, classifier, and data; external validation remains required."}
    (OUT/"results.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=float),encoding="utf-8")
    rows="\n".join(f"|{r.japanese}|{r.rationale}|{r.abs_full_spearman_exploratory:.3f}|{r.screened_outer_folds}/20|{r.selected_outer_folds}/20|" for r in ev.itertuples())
    chosen="、".join(summary["future_candidate_japanese"])
    md=f'''# 根拠を明示した音声特徴量の最適化検証

## 目的と「最適」の定義

理解度との関係を説明できる11特徴を事前候補とし、現在の20名・120回答、テキスト2指標、話者・質問補正、ロジスティック回帰という固定条件の中で、未知被験者に対するMacro-F1を最大化する組合せを求めた。普遍的な最適性ではなく、この候補集合と評価条件内の経験的最適性を対象とする。

## 情報漏洩を防いだ手順

1名を評価用に完全に除外した。残る19名だけで点数とのSpearman相関を求め、特徴間相関が0.90以上の重複を除いて上位8特徴を候補化した。その1～5特徴の全組合せを19名内のLOPOで比較し、Macro-F1、中Recall、Accuracy、少ない特徴数の順に選択した。選択後に初めて除外した1名を推定し、これを20回繰り返した。評価者本人の点数・音声・ラベルは特徴選択に使用していない。

## 未知被験者想定結果

- Accuracy: **{nm['accuracy']:.1%}**（{round(nm['accuracy']*20)}/20名）
- Macro-F1: **{nm['macro_f1']:.3f}**
- 中理解度Recall: **{nm['middle_recall']:.1%}**
- 混同行列（低・中・高）: `{nm['confusion_matrix']}`

## 特徴ごとの根拠と安定性

|特徴|理論上の意味|全20名での絶対相関※|候補化回数|最終選択回数|
|---|---|---:|---:|---:|
{rows}

※全20名での相関は説明用の探索値であり、外側評価の特徴選択には使用していない。

## 将来データへ固定する候補

全20名を学習側として同じ手順を適用した固定候補は **{chosen}** である。現在データ内のLOPOではAccuracy {best.accuracy:.1%}、Macro-F1 {best.macro_f1:.3f}、中Recall {best.middle_recall:.1%}だった。ただし、この値を見て候補を確定したため、新規被験者に対する最終精度ではない。

## 結論

本検証は、理論だけ、単純相関だけ、または全員を見た最高精度だけで選ぶ方法より厳格である。ただし20名を過去の検討でも繰り返し使用しているため、「誰から見ても普遍的に最適」とまでは証明できない。主張できるのは、上記の候補・補正・分類器の範囲で、評価対象者を隠した手順により選ばれた最有力候補である。最終確定には、この候補と処理を変更せず、新規被験者で一度だけ評価する必要がある。
'''
    (OUT/"特徴量最適化_検証報告.md").write_text(md,encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2,default=float))

if __name__ == "__main__": main()
