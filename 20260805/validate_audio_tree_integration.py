#!/usr/bin/env python3
"""20260728音声7特徴へPerovskite_tree_db特徴を追加する完全ネストLOPO比較。"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psycopg2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "0618_features.csv"
TEXT = ROOT / "20260803/audio_level_scores.csv"
CACHE = ROOT / "20260803/hierarchy_retrieval_validation/query_embeddings.npz"
LABELS = ["低", "中", "高"]
RAW_AUDIO = ["MFCC7_標準偏差", "0.5秒超ポーズ数", "MFCC11_最小", "MFCC6_標準偏差",
             "沈黙時間割合", "最初の発話開始位置割合", "発話時間割合"]
BASE = ["sentence", "vocabulary"] + [f"audio__{x}" for x in RAW_AUDIO]
HIER = ["L0_ratio", "L1_ratio", "L2_ratio", "mean_level", "level_entropy",
        "max_similarity", "mean_similarity", "similarity_std", "similarity_gap",
        "type_概要_ratio", "type_背景_ratio", "type_手法_ratio", "type_評価_ratio",
        "type_結果_ratio", "type_考察_ratio", "type_課題_ratio", "type_本文_ratio"]
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)


def read_csv(path: Path):
    for encoding in ("utf-8-sig", "cp932"):
        try:
            with path.open(encoding=encoding, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            pass
    raise ValueError(path)


def participant(filename: str) -> str:
    return re.sub(r"_q\d+$", "", Path(filename).stem, flags=re.I)


def vector_literal(vector) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


def extract_tree_features(top_k: int = 10) -> list[dict]:
    raw = read_csv(RAW)
    cached = np.load(CACHE, allow_pickle=True)
    vectors = cached["vectors"]
    if len(raw) != 120 or len(vectors) != len(raw):
        raise RuntimeError("Expected the same 120 answers in raw data and embedding cache")
    password = os.environ["PEROVSKITE_PG_PASSWORD"]
    conn = psycopg2.connect(host="localhost", port=5432, user=os.getenv("PEROVSKITE_PG_USER", "postgres"),
                            password=password, dbname="Perovskite_tree_db")
    conn.set_session(readonly=True, autocommit=True)
    output = []
    try:
        with conn.cursor() as cur:
            for index, (row, vector) in enumerate(zip(raw, vectors), 1):
                literal = vector_literal(vector)
                cur.execute(
                    """SELECT level,type,1-(embedding <=> %s::vector) similarity
                       FROM hierarchy_nodes ORDER BY embedding <=> %s::vector LIMIT %s""",
                    (literal, literal, top_k),
                )
                hits = cur.fetchall(); levels = Counter(int(x[0]) for x in hits)
                types = Counter(str(x[1]) for x in hits); sims = [float(x[2]) for x in hits]
                total = len(hits)
                item = {"audio_file": row["ファイル名"], "participant_id": participant(row["ファイル名"])}
                for level in range(3): item[f"L{level}_ratio"] = levels[level] / total
                item["mean_level"] = sum(level * levels[level] for level in range(3)) / total
                item["level_entropy"] = -sum((n/total)*math.log2(n/total) for n in levels.values() if n)
                item["max_similarity"] = max(sims); item["mean_similarity"] = sum(sims)/total
                item["similarity_std"] = float(np.std(sims)); item["similarity_gap"] = sims[0]-sims[-1]
                for name in ("概要", "背景", "手法", "評価", "結果", "考察", "課題", "本文"):
                    item[f"type_{name}_ratio"] = types[name] / total
                output.append(item)
                if index % 20 == 0: print(f"tree retrieval {index}/120", flush=True)
    finally:
        conn.close()
    with (HERE / "tree_answer_features.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    return output


def prepare(tree: list[dict]) -> list[dict]:
    raw = read_csv(RAW); text = {r["audio_file"]: r for r in read_csv(TEXT)}
    tree_by_file = {r["audio_file"]: r for r in tree}; grouped = defaultdict(list)
    for row in raw:
        name = row["ファイル名"]; t = text[name]; h = tree_by_file[name]
        item = {"sentence": float(t["sentence_difficulty_score"]),
                "vocabulary": float(t["technical_vocabulary_score"]), "true_label": t["true_label"]}
        item.update({f"audio__{x}": float(row[x]) for x in RAW_AUDIO})
        item.update({x: float(h[x]) for x in HIER}); grouped[participant(name)].append(item)
    data = []
    for pid, rows in sorted(grouped.items()):
        out = {"participant_id": pid, "true_label": rows[0]["true_label"]}
        for key in BASE + HIER: out[key] = sum(r[key] for r in rows) / len(rows)
        data.append(out)
    with (HERE / "audio_tree_participant_features.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    return data


def model(c):
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
        LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=5000, random_state=42))


def inner_score(train: list[dict], features: list[str], c: float) -> tuple[float,float]:
    x=np.array([[r[f] for f in features] for r in train]); y=np.array([r["true_label"] for r in train])
    pred=np.empty(len(train),dtype=object)
    for tr,va in LeaveOneOut().split(x):
        m=model(c); m.fit(x[tr],y[tr]); pred[va]=m.predict(x[va])
    return f1_score(y,pred,labels=LABELS,average="macro",zero_division=0),accuracy_score(y,pred)


def choose(train: list[dict], with_tree: bool):
    # 20 participantsに対して基礎9特徴があるため、階層特徴は1個だけ追加する。
    # 特徴選択は各outer-train内のinner LOPOだけで完結させる。
    subsets = [()] if not with_tree else [(x,) for x in HIER]
    best=None
    for subset in subsets:
        features=BASE+list(subset)
        for c in C_VALUES:
            macro,accuracy=inner_score(train,features,c)
            key=(macro,accuracy,-len(subset),-abs(math.log10(c)+1),-c)
            if best is None or key>best[0]: best=(key,features,c,subset,macro,accuracy)
    return best[1:]


def nested(data: list[dict], with_tree: bool, name: str) -> list[dict]:
    rows=[]
    for i,test in enumerate(data):
        train=data[:i]+data[i+1:]; features,c,subset,inner_macro,inner_accuracy=choose(train,with_tree)
        x=np.array([[r[f] for f in features] for r in train]); y=np.array([r["true_label"] for r in train])
        m=model(c); m.fit(x,y); pred=m.predict([[test[f] for f in features]])[0]
        rows.append({"method":name,"participant_id":test["participant_id"],"true_label":test["true_label"],
                     "prediction":pred,"correct":pred==test["true_label"],"selected_C":c,
                     "selected_tree_features":"|".join(subset),"inner_macro_f1":inner_macro,
                     "inner_accuracy":inner_accuracy})
        print(f"{name} outer {i+1}/20",flush=True)
    return rows


def report(rows: list[dict]) -> dict:
    y=[r["true_label"] for r in rows]; p=[r["prediction"] for r in rows]
    precision,recall,f1,support=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
    return {"correct":sum(a==b for a,b in zip(y,p)),"total":len(y),"accuracy":accuracy_score(y,p),
            "balanced_accuracy":balanced_accuracy_score(y,p),"macro_f1":f1_score(y,p,labels=LABELS,average="macro",zero_division=0),
            "per_class":{label:{"precision":precision[i],"recall":recall[i],"f1":f1[i],"support":int(support[i])} for i,label in enumerate(LABELS)},
            "confusion_matrix":confusion_matrix(y,p,labels=LABELS).tolist()}


def main():
    data=prepare(extract_tree_features())
    base=nested(data,False,"B_text_audio7"); tree=nested(data,True,"D_text_audio7_tree")
    all_rows=base+tree
    with (HERE/"audio_tree_nested_lopo_predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    paired=[]
    for b,d in zip(base,tree):
        paired.append({"participant_id":b["participant_id"],"true_label":b["true_label"],
            "B_prediction":b["prediction"],"D_prediction":d["prediction"],"B_correct":b["correct"],"D_correct":d["correct"]})
    b_only=sum(r["B_correct"] and not r["D_correct"] for r in paired); d_only=sum(not r["B_correct"] and r["D_correct"] for r in paired)
    n=b_only+d_only
    pvalue=1.0 if n==0 else min(1.0,2*sum(math.comb(n,k) for k in range(min(b_only,d_only)+1))/2**n)
    result={"protocol":"outer LOPO; inner LOPO selects C and, for D, one tree feature using macro-F1",
            "B":report(base),"D":report(tree),"paired":{"B_only_correct":b_only,"D_only_correct":d_only,
            "discordant":n,"mcnemar_exact_two_sided_p":pvalue},
            "tree_feature_selection_counts":dict(Counter(r["selected_tree_features"] for r in tree))}
    (HERE/"audio_tree_integration_report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=float),encoding="utf-8")
    with (HERE/"audio_tree_paired_predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=float))

if __name__=="__main__": main()
