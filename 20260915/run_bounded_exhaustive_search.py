#!/usr/bin/env python3
"""Theory-bounded exhaustive search with nested participant LOPO.

The held participant is never used to select the feature subset, speaker
normalisation, question correction, aggregation, or candidate ensemble.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "bounded_exhaustive_search"
LABELS = np.array(["低", "中", "高"])
TEXT = ["sentence_score", "vocabulary_score"]
AUDIO = [
    "response_onset_latency_seconds",
    "internal_pause_over_0_5_per_minute",
    "internal_speech_ratio",
    "continuous_speech_mean_seconds",
]
REPRESENTATIONS = ["difference", "stabilized", "symmetric", "train_iqr", "raw"]
QUESTION = ["none", "center", "robust", "robust_shrink"]
AGGREGATORS = ["mean", "median", "trimmed", "confidence_weighted"]
C = 0.1  # fixed from the preceding nested experiments; avoids another search axis


def load_data():
    t = pd.read_csv(ROOT / "20260810/best_model_predictions_all_120_answers.csv", encoding="utf-8-sig")
    t["response_id"] = t.audio_file.str.replace(r"\.wav$", "", regex=True)
    t["question_id"] = "q" + t.question_no.astype(str)
    a = pd.read_csv(ROOT / "20260911/participant_level_revalidation/refined_fluency_features_120.csv", encoding="utf-8-sig")
    n = pd.read_csv(ROOT / "20260914/speaker_question_calibrated_gate/normal_refined_features_20.csv", encoding="utf-8-sig")
    d = t[["response_id", "participant_id", "question_id", "true_label", *TEXT]].merge(
        a[["response_id", *AUDIO]], on="response_id", validate="one_to_one"
    ).merge(n[["participant_id", *[f"normal_{x}" for x in AUDIO]]], on="participant_id", validate="many_to_one")
    d = d.sort_values(["participant_id", "question_id"]).reset_index(drop=True)
    assert len(d) == 120 and d.participant_id.nunique() == 20
    return d


def model():
    return make_pipeline(
        SimpleImputer(strategy="median"), RobustScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=42),
    )


def align(m, x):
    raw = m.predict_proba(x); p = np.zeros((len(x), 3))
    for j, lab in enumerate(m.classes_): p[:, np.where(LABELS == lab)[0][0]] = raw[:, j]
    return p


def transform(train, test, representation, qmode):
    av = train[AUDIO].to_numpy(float); nv = train[[f"normal_{x}" for x in AUDIO]].to_numpy(float)
    az = test[AUDIO].to_numpy(float); nz = test[[f"normal_{x}" for x in AUDIO]].to_numpy(float)
    delta = av - nv; dz = az - nz
    if representation == "raw": tr, te = av, az
    elif representation == "difference": tr, te = delta, dz
    elif representation == "symmetric":
        tr = 2 * delta / (np.abs(av) + np.abs(nv) + 1e-6)
        te = 2 * dz / (np.abs(az) + np.abs(nz) + 1e-6)
    elif representation == "stabilized":
        floor = np.maximum(np.nanmedian(np.abs(nv), axis=0) * .1, 1e-3)
        tr = delta / (np.abs(nv) + floor); te = dz / (np.abs(nz) + floor)
    elif representation == "train_iqr":
        scale = np.nanpercentile(delta, 75, axis=0) - np.nanpercentile(delta, 25, axis=0)
        scale[scale < 1e-6] = 1
        tr, te = delta / scale, dz / scale
    else: raise ValueError(representation)
    tr, te = tr.copy(), te.copy()
    if qmode != "none":
        gm = np.nanmedian(tr, axis=0); gi = np.nanpercentile(tr, 75, axis=0)-np.nanpercentile(tr, 25, axis=0); gi[gi < 1e-6] = 1
        for q in sorted(train.question_id.unique()):
            ii = train.question_id.eq(q).to_numpy(); jj = test.question_id.eq(q).to_numpy()
            qm = np.nanmedian(tr[ii], axis=0); qi = np.nanpercentile(tr[ii], 75, axis=0)-np.nanpercentile(tr[ii], 25, axis=0); qi[qi < 1e-6] = 1
            if qmode == "center": center, scale = qm, np.ones(4)
            elif qmode == "robust": center, scale = qm, qi
            elif qmode == "robust_shrink": center, scale = .5*qm+.5*gm, .5*qi+.5*gi
            else: raise ValueError(qmode)
            tr[ii] = (tr[ii]-center)/scale; te[jj] = (te[jj]-center)/scale
    return tr, te


def aggregate(p, how):
    if how == "mean": return p.mean(0)
    if how == "median":
        z = np.median(p, axis=0); return z/z.sum()
    if how == "trimmed":
        z = np.sort(p, axis=0)[1:-1].mean(0); return z/z.sum()
    if how == "confidence_weighted":
        w = np.maximum(np.sort(p, axis=1)[:, -1]-np.sort(p, axis=1)[:, -2], .05)
        return np.average(p, axis=0, weights=w)
    raise ValueError(how)


def metrics(y, p):
    pred = LABELS[p.argmax(1)]
    return dict(accuracy=float(accuracy_score(y,pred)), balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                macro_f1=float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
                confusion_matrix=confusion_matrix(y,pred,labels=LABELS).tolist(), correct=int(np.sum(y==pred)), total=len(y))


def participant_probs(df, answer_p, agg):
    yy=[]; pp=[]; ids=[]
    for pid,g in df.groupby("participant_id", sort=True):
        ids.append(pid); yy.append(g.true_label.iloc[0]); pp.append(aggregate(answer_p[g.index],agg))
    return np.array(ids),np.array(yy),np.stack(pp)


def candidate_name(sub, rep, q, agg): return f"f{''.join(str(x+1) for x in sub)}__{rep}__{q}__{agg}"


def fit_candidate(train, test, sub, rep, q):
    at, ae = transform(train,test,rep,q)
    xt = np.c_[train[TEXT].to_numpy(float),at[:,sub]]; xe=np.c_[test[TEXT].to_numpy(float),ae[:,sub]]
    return align(model().fit(xt,train.true_label),xe)


def oof_candidates(data, core_candidates):
    out={c:np.zeros((len(data),3)) for c in core_candidates}
    for pid in data.participant_id.unique():
        it=data.participant_id.ne(pid); iv=~it; tr=data[it]; va=data[iv]
        for c in core_candidates:
            sub,rep,q=c;out[c][iv]=fit_candidate(tr,va,sub,rep,q)
    return out


def rank_key(m, worsened, complexity):
    # Macro-F1 is primary; then middle recall, balanced accuracy, safety and simplicity.
    cm=np.asarray(m["confusion_matrix"]); mid=cm[1,1]/max(cm[1].sum(),1)
    return (m["macro_f1"],mid,m["balanced_accuracy"],m["accuracy"],-worsened,-complexity)


def main():
    OUT.mkdir(parents=True,exist_ok=True); data=load_data(); pids=sorted(data.participant_id.unique())
    subsets=[s for k in range(1,5) for s in combinations(range(4),k)]
    core_candidates=[(s,r,q) for s in subsets for r in REPRESENTATIONS for q in QUESTION]
    candidates=[(*c,a) for c in core_candidates for a in AGGREGATORS]
    base_answers=np.zeros((len(data),3)); selected_answers=np.zeros_like(base_answers); ensemble_answers=np.zeros_like(base_answers); safe_answers=np.zeros_like(base_answers)
    folds=[]; inner_rank_rows=[]
    for oi,held in enumerate(pids,1):
        tr=data[data.participant_id!=held].copy().reset_index(); te=data[data.participant_id==held].copy()
        # Text baseline, trained without held participant.
        bm=model().fit(tr[TEXT],tr.true_label); base_answers[te.index]=align(bm,te[TEXT])
        # Inner OOF probabilities; audio transformation parameters are inner-training-only.
        ioof=oof_candidates(tr,core_candidates)
        _,iy,bp=participant_probs(tr,align(model().fit(tr[TEXT],tr.true_label),tr[TEXT]),"mean")
        # The baseline used for the safety tie-break must itself be inner OOF.
        b_oof=np.zeros((len(tr),3))
        for ip in tr.participant_id.unique():
            it=tr.participant_id.ne(ip);iv=~it;b_oof[iv]=align(model().fit(tr.loc[it,TEXT],tr.loc[it,"true_label"]),tr.loc[iv,TEXT])
        _,iy,bp=participant_probs(tr,b_oof,"mean"); bok=LABELS[bp.argmax(1)]==iy
        ranked=[]
        for core,p in ioof.items():
          for agg in AGGREGATORS:
            c=(*core,agg);_,yy,pp=participant_probs(tr,p,agg);m=metrics(yy,pp);ok=LABELS[pp.argmax(1)]==yy;w=int(np.sum(bok&~ok))
            complexity=len(c[0])+(c[1]!="difference")+(c[2]!="none")+(c[3]!="mean")
            ranked.append((rank_key(m,w,complexity),c,m,w,pp))
        ranked.sort(key=lambda z:z[0],reverse=True); best=ranked[0]; top=ranked[:3]
        # Safety choice: at most one extra inner participant worsened vs text, then best score.
        safe_pool=[z for z in ranked if z[3]<=1] or ranked
        safest=safe_pool[0]
        for rank,z in enumerate(ranked[:10],1):
            _,c,m,w,_=z;inner_rank_rows.append({"outer_participant":held,"rank":rank,"candidate":candidate_name(*c),"features":";".join(AUDIO[i] for i in c[0]),"representation":c[1],"question_correction":c[2],"aggregator":c[3],"inner_macro_f1":m["macro_f1"],"inner_accuracy":m["accuracy"],"inner_worsened_vs_text":w})
        c=best[1]; selected_answers[te.index]=fit_candidate(tr,te,c[0],c[1],c[2])
        ep=[]
        for z in top:
            c2=z[1];ep.append(fit_candidate(tr,te,c2[0],c2[1],c2[2]))
        ensemble_answers[te.index]=np.mean(ep,axis=0)
        c3=safest[1];safe_answers[te.index]=fit_candidate(tr,te,c3[0],c3[1],c3[2])
        folds.append({"participant_id":held,"selected_candidate":candidate_name(*best[1]),"selected_features":";".join(AUDIO[i] for i in best[1][0]),"representation":best[1][1],"question_correction":best[1][2],"aggregator":best[1][3],"inner_macro_f1":best[2]["macro_f1"],"inner_worsened":best[3],"safe_candidate":candidate_name(*safest[1]),"safe_inner_worsened":safest[3],"top3_candidates":"|".join(candidate_name(*z[1]) for z in top)})
        print(f"[{oi:02d}/20] {held}: {candidate_name(*best[1])} innerF1={best[2]['macro_f1']:.3f}",flush=True)
    # Each outer-fold selected its aggregation rule. Apply it to its six held answers.
    methods={"text_only":(base_answers,{p:"mean" for p in pids}),"nested_best":(selected_answers,{r["participant_id"]:r["aggregator"] for r in folds}),"top3_probability_average":(ensemble_answers,{r["participant_id"]:r["aggregator"] for r in folds}),"safety_constrained":(safe_answers,{r["participant_id"]:next(c[3] for c in candidates if candidate_name(*c)==r["safe_candidate"]) for r in folds})}
    results={};predrows=[]
    for name,(pa,aggs) in methods.items():
        yy=[];pp=[]
        for pid,g in data.groupby("participant_id",sort=True):yy.append(g.true_label.iloc[0]);pp.append(aggregate(pa[g.index],aggs[pid]))
        yy=np.array(yy);pp=np.stack(pp);results[name]=metrics(yy,pp)
        for pid,y,p in zip(pids,yy,pp):predrows.append({"method":name,"participant_id":pid,"true_label":y,"predicted_label":LABELS[p.argmax()],"correct":y==LABELS[p.argmax()],**{f"prob_{l}":p[j] for j,l in enumerate(LABELS)}})
    pd.DataFrame(folds).to_csv(OUT/"outer_fold_selections.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(inner_rank_rows).to_csv(OUT/"inner_top10_candidates.csv",index=False,encoding="utf-8-sig")
    pred=pd.DataFrame(predrows);pred.to_csv(OUT/"participant_predictions.csv",index=False,encoding="utf-8-sig")
    # Selection stability and paired bootstrap CI vs text.
    stability=pd.DataFrame(folds).groupby(["selected_features","representation","question_correction","aggregator"],dropna=False).size().reset_index(name="selected_folds").sort_values("selected_folds",ascending=False)
    stability.to_csv(OUT/"selection_stability.csv",index=False,encoding="utf-8-sig")
    base=pred[pred.method.eq("text_only")].set_index("participant_id");rng=np.random.default_rng(42);comparisons={}
    for name in methods:
        z=pred[pred.method.eq(name)].set_index("participant_id");delta=z.correct.astype(int).to_numpy()-base.correct.astype(int).to_numpy();boot=delta[rng.integers(0,20,(100000,20))].mean(1)
        comparisons[name]={"improved":int(np.sum(delta==1)),"worsened":int(np.sum(delta==-1)),"accuracy_difference":float(delta.mean()),"bootstrap_95ci":[float(x) for x in np.quantile(boot,[.025,.975])]}
    payload={"protocol":"outer participant LOPO; all candidate selection in inner participant LOPO","candidate_count":len(candidates),"feature_subsets":len(subsets),"representations":REPRESENTATIONS,"question_corrections":QUESTION,"aggregators":AGGREGATORS,"fixed_C":C,"results":results,"comparisons_vs_text":comparisons}
    (OUT/"results.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# 理論制約付き綿密探索の結果","","## 探索方法","",f"4音声特徴の全15組合せ、話者相対化5方式、質問補正4方式、6回答集約4方式の計{len(candidates)}条件を比較した。評価参加者1名の6回答は外側LOPOで完全に除外し、条件選択は残り参加者に対する内側LOPOだけで行った。分類器は探索自由度を増やさないため、従来のRobustScaler＋クラス重み付き多クラスロジスティック回帰（C={C}）に固定した。","","## 被験者単位結果","","|方式|Accuracy|Macro-F1|中Recall|改善|悪化|Accuracy差の95%区間|","|---|---:|---:|---:|---:|---:|---:|"]
    for name in methods:
        m=results[name];cm=np.asarray(m["confusion_matrix"]);mid=cm[1,1]/max(cm[1].sum(),1);co=comparisons[name];ci=co["bootstrap_95ci"]
        lines.append(f"|{name}|{m['accuracy']:.1%} ({m['correct']}/20)|{m['macro_f1']:.3f}|{mid:.1%}|{co['improved']}|{co['worsened']}|{ci[0]:+.1%}～{ci[1]:+.1%}|")
    lines += ["","## 選択安定性","",f"外側20分割で選ばれた仕様は{pd.DataFrame(folds).selected_candidate.nunique()}種類だった。頻度上位を以下に示す。","","|特徴|相対化|質問補正|集約|選択fold|","|---|---|---|---|---:|"]
    for r in stability.head(10).itertuples():lines.append(f"|{r.selected_features}|{r.representation}|{r.question_correction}|{r.aggregator}|{r.selected_folds}/20|")
    lines += ["","## 解釈上の注意","","これは現在の20名の中で条件選択も入れ子化した推定である。ただし、研究全体では同じ20名を使った試行が既に多数あるため、ここで得た方式も最終的な外部検証結果ではない。選択仕様がfold間で安定し、テキストからの悪化が少ないことを確認したうえで仕様を固定し、新規参加者へ一度だけ適用する必要がある。"]
    (OUT/"綿密探索_結果と考察.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
