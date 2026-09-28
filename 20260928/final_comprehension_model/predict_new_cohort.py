#!/usr/bin/env python3
"""Prepare five features and predict a new cohort with the frozen model.

Manifest columns (required): participant_id, question_id, answer_audio, normal_audio
Text input: either sentence_score + vocabulary_score, or transcript_file with --score-text-from-db.
Optional evaluation column: true_label
"""
from pathlib import Path
import argparse, json, os, sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"20260915"))
import run_interim_robustness_analyses as core

BASELINE = {"alpha":.35,"peak_cap":30,"min_speech":.10,"fill_gap":.15,
            "pause_cut":.5,"peak_normalize":False,"highpass":False}


def path_from(base, value):
    p = Path(str(value))
    return p if p.is_absolute() else (base/p).resolve()


def score_texts_from_db(frame, base):
    # This reproduces the RAG-based scoring family used to create the training text scores.
    from embedding_utils import PlamoEmbedder
    from new_main import estimate_sentence_difficulty
    from specialized_utils import extract_named_entities, get_specialized_difficulty_for_terms
    embedder = PlamoEmbedder(device="cpu")
    sentence=[]; vocab=[]
    for i, row in frame.iterrows():
        text = path_from(base, row.transcript_file).read_text(encoding="utf-8-sig").strip()
        sentence.append(float(estimate_sentence_difficulty(text, embedder)))
        terms = extract_named_entities(text)
        vocab.append(float(get_specialized_difficulty_for_terms(terms, embedder)))
        print(f"[text {i+1}/{len(frame)}] {row.participant_id} {row.question_id}", flush=True)
    frame["sentence_score"] = sentence; frame["vocabulary_score"] = vocab
    return frame


def extract_audio(frame, base, audio_features):
    cache={}; rows=[]
    for i, row in frame.iterrows():
        answer = path_from(base, row.answer_audio); normal = path_from(base, row.normal_audio)
        for p in (answer, normal):
            if not p.exists(): raise FileNotFoundError(p)
            if str(p) not in cache: cache[str(p)] = core.extract(p, BASELINE)
        item = {"participant_id":row.participant_id,"question_id":str(row.question_id),
                "answer_audio":str(answer),"normal_audio":str(normal)}
        for f in audio_features:
            item[f]=cache[str(answer)][f];item["normal_"+f]=cache[str(normal)][f]
        rows.append(item)
        print(f"[audio {i+1}/{len(frame)}] {row.participant_id} {row.question_id}", flush=True)
    return pd.DataFrame(rows)


def question_center_loo(frame, relative, audio_features):
    out=relative.copy(); fallback=[]
    for i,row in frame.iterrows():
        mask=(frame.question_id.astype(str)==str(row.question_id)) & (frame.participant_id!=row.participant_id)
        if mask.sum()==0:
            med=np.zeros(len(audio_features));fallback.append(i)
        else: med=np.nanmedian(relative[mask.to_numpy()],axis=0)
        out[i]-=med
    return out,fallback


def aggregate(prob):
    s=np.sort(prob,axis=1);w=np.maximum(s[:,-1]-s[:,-2],.05)
    z=np.average(prob,axis=0,weights=w);return z/z.sum()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("manifest", help="CSV containing participant/question/audio paths and text scores")
    ap.add_argument("--model", default=str(HERE/"final_five_feature_model.joblib"))
    ap.add_argument("--output-dir", default=str(HERE/"new_cohort_output"))
    ap.add_argument("--score-text-from-db", action="store_true",
                    help="derive text scores from transcript_file using the existing RAG DB")
    ap.add_argument("--allow-non-six", action="store_true")
    args=ap.parse_args()
    manifest_path=Path(args.manifest).resolve();base=manifest_path.parent
    out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(manifest_path,encoding="utf-8-sig")
    required={"participant_id","question_id","answer_audio","normal_audio"}
    missing=required-set(d.columns)
    if missing:raise ValueError(f"Missing manifest columns: {sorted(missing)}")
    d["participant_id"]=d.participant_id.astype(str);d["question_id"]=d.question_id.astype(str)
    if d.duplicated(["participant_id","question_id"]).any():raise ValueError("Duplicate participant/question rows")
    counts=d.groupby("participant_id").size()
    if not args.allow_non_six and not (counts==6).all():raise ValueError(f"Expected six answers per participant: {counts.to_dict()}")
    if args.score_text_from_db:d=score_texts_from_db(d,base)
    elif not {"sentence_score","vocabulary_score"}.issubset(d.columns):
        raise ValueError("Provide sentence_score and vocabulary_score, or use --score-text-from-db with transcript_file")

    bundle=joblib.load(args.model);af=bundle["audio_features"]
    a=extract_audio(d,base,af);d=d.reset_index(drop=True);a=a.reset_index(drop=True)
    for c in [*af,*["normal_"+f for f in af]]:d[c]=a[c]
    ans=d[af].to_numpy(float);normal=d[["normal_"+f for f in af]].to_numpy(float)
    floor=np.asarray(bundle["speaker_floors"],float)
    relative=(ans-normal)/(np.abs(normal)+floor)
    centered,fallback=question_center_loo(d,relative,af)
    x=np.c_[d[bundle["text_features"]].to_numpy(float),centered]
    raw=bundle["pipeline"].predict_proba(x);labels=np.asarray(bundle["labels"])
    prob=np.zeros((len(d),len(labels)))
    for j,c in enumerate(bundle["pipeline"].classes_):prob[:,np.where(labels==c)[0][0]]=raw[:,j]
    for i,z in enumerate(labels):d[f"prob_{z}"]=prob[:,i]
    d["answer_predicted_label"]=labels[prob.argmax(1)]
    d.to_csv(out/"response_predictions.csv",index=False,encoding="utf-8-sig")

    participants=[]
    for pid,g in d.groupby("participant_id",sort=True):
        q=aggregate(prob[g.index]);pred=labels[q.argmax()]
        r={"participant_id":pid,"predicted_label":pred,**{f"prob_{z}":q[i] for i,z in enumerate(labels)}}
        if "true_label" in d.columns:
            vals=g.true_label.dropna().astype(str).unique()
            if len(vals)!=1:raise ValueError(f"{pid}: expected one true_label, got {vals}")
            r.update(true_label=vals[0],correct=vals[0]==pred)
        participants.append(r)
    part=pd.DataFrame(participants);part.to_csv(out/"participant_predictions.csv",index=False,encoding="utf-8-sig")
    result={"model":bundle["model_version"],"participants":len(part),"responses":len(d),
            "question_centering":"leave-one-participant-out median of the new unlabeled cohort",
            "centering_fallback_rows":fallback,"model_retrained":False}
    if "true_label" in part.columns:
        cm=confusion_matrix(part.true_label,part.predicted_label,labels=labels)
        result["evaluation"]={"accuracy":accuracy_score(part.true_label,part.predicted_label),
                              "macro_f1":f1_score(part.true_label,part.predicted_label,labels=labels,average="macro",zero_division=0),
                              "middle_recall":cm[1,1]/max(cm[1].sum(),1),"confusion_matrix":cm.tolist()}
    (out/"run_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
