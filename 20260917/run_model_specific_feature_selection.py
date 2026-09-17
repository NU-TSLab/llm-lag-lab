#!/usr/bin/env python3
"""Nested model-specific acoustic feature selection on 20 participants."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'model_specific_feature_selection';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'20260916'));import run_defensible_feature_optimization as feat
sys.path.insert(0,str(ROOT/'20260917'));import run_classification_limit_fixed3 as cls

MODELS=[('ロジスティック回帰','LR_C0.1','lr',.1),('線形SVM','LinearSVM_C1','linear',1.),
        ('RBF-SVM','RBF_SVM_C1','rbf',1.),('Shrinkage LDA','ShrinkageLDA','lda',0.),
        ('単純ベイズ','GaussianNB','gnb',0.),('順序ロジスティック回帰','OrdinalLR_C0.1','ordinal',.1)]
LABELS=feat.LABELS;MAX_K=5

def predict(tr,te,fs,spec):
    x,z=feat.transform(tr,te,fs);return cls.fitpred(spec[2],spec[3],x,tr.true_label,z)
def pmetric(d,p):return feat.core.pmetrics(d.reset_index(drop=True),p,'confidence_weighted')[0]
def cv(d,fs,spec):
    p=np.zeros((len(d),3))
    for pid in d.participant_id.unique():
        a=d.participant_id.ne(pid);p[np.flatnonzero(~a)]=predict(d[a],d[~a],fs,spec)
    return pmetric(d,p)
def rank(m,fs):return (m['macro_f1'],m['middle_recall'],m['accuracy'],-len(fs))
def forward_select(tr,pool,spec):
    selected=[];stages=[]
    for k in range(1,min(MAX_K,len(pool))+1):
        trial=[]
        for f in pool:
            if f in selected:continue
            fs=selected+[f];m=cv(tr,fs,spec);trial.append((rank(m,fs),f,fs,m))
        b=max(trial,key=lambda x:x[0]);selected=b[2];stages.append(b)
    return max(stages,key=lambda x:x[0]),stages
def final_metrics(rows):
    y=np.array([r['true_label'] for r in rows]);p=np.array([r['predicted_label'] for r in rows]);cm=confusion_matrix(y,p,labels=LABELS)
    return {'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),
            'middle_recall':cm[1,1]/max(cm[1].sum(),1),'confusion_matrix':cm.tolist()}

def main():
    d=feat.load().sort_values(['participant_id','question_id']).reset_index(drop=True)
    predictions=[];folds=[]
    for mi,spec in enumerate(MODELS,1):
        for no,held in enumerate(sorted(d.participant_id.unique()),1):
            tr=d[d.participant_id.ne(held)].reset_index(drop=True);te=d[d.participant_id.eq(held)]
            pool,_=feat.screen(tr);best,stages=forward_select(tr,pool,spec);fs=best[2]
            q=feat.core.aggregate(predict(tr,te,fs,spec),'confidence_weighted');pr=LABELS[q.argmax()]
            predictions.append({'model':spec[0],'participant_id':held,'true_label':te.true_label.iloc[0],'predicted_label':pr,'correct':pr==te.true_label.iloc[0],**{f'prob_{z}':q[i] for i,z in enumerate(LABELS)}})
            folds.append({'model':spec[0],'participant_id':held,'selected_features':';'.join(fs),'feature_count':len(fs),
                          'inner_macro_f1':best[3]['macro_f1'],'inner_middle_recall':best[3]['middle_recall'],'inner_accuracy':best[3]['accuracy']})
            print(f'[{spec[0]} {no}/20] {held}: {";".join(feat.JP[x] for x in fs)}',flush=True)
    pred=pd.DataFrame(predictions);fd=pd.DataFrame(folds);pred.to_csv(OUT/'nested_predictions.csv',index=False,encoding='utf-8-sig');fd.to_csv(OUT/'fold_selections.csv',index=False,encoding='utf-8-sig')
    results=[];freq=[]
    for spec in MODELS:
        name=spec[0];r=pred[pred.model.eq(name)].to_dict('records');m=final_metrics(r);results.append({'model':name,**{k:v for k,v in m.items() if k!='confusion_matrix'},'confusion_matrix':json.dumps(m['confusion_matrix'])})
        z=fd[fd.model.eq(name)];cnt=Counter(f for s in z.selected_features for f in s.split(';'))
        for f in feat.FEATURES:freq.append({'model':name,'feature':f,'feature_japanese':feat.JP[f],'selected_folds':cnt[f],'selection_rate':cnt[f]/20})
    res=pd.DataFrame(results).sort_values(['macro_f1','middle_recall','accuracy'],ascending=False);fr=pd.DataFrame(freq)
    res.to_csv(OUT/'model_results.csv',index=False,encoding='utf-8-sig');fr.to_csv(OUT/'model_feature_frequencies.csv',index=False,encoding='utf-8-sig')
    payload={'protocol':'outer LOPO; model-specific greedy forward selection (1-5 features) in inner LOPO; fixed stabilized speaker correction, question centering and confidence-weighted aggregation','results':res.to_dict('records')}
    (OUT/'results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    table='\n'.join(f"|{r.model}|{r.accuracy:.1%}|{r.macro_f1:.3f}|{r.middle_recall:.1%}|" for r in res.itertuples())
    ft=[]
    for name in res.model:
        z=fr[(fr.model.eq(name))&(fr.selected_folds.gt(0))].sort_values('selected_folds',ascending=False)
        ft.append(f"|{name}|"+'、'.join(f"{r.feature_japanese} {r.selected_folds}/20" for r in z.head(5).itertuples())+'|')
    md=f'''# 分類モデル別の音声特徴選択検証

## 方法

6種類の分類モデルごとに、11候補から特徴選択を最初からやり直した。評価者1名を外側LOPOで除外し、残る19名だけで相関スクリーニングと1～5特徴の前進選択を行った。各追加候補は内側LOPOのMacro-F1、中Recall、Accuracyの順で評価した。話者補正、質問補正、6回答集約は固定した。

## 未知被験者想定結果

|モデル|Accuracy|Macro-F1|中Recall|
|---|---:|---:|---:|
{table}

## モデル別の選択頻度上位

|モデル|特徴と選択回数|
|---|---|
{chr(10).join(ft)}

## 解釈

モデルを変えても同じ特徴が高頻度ならモデル依存性が低い。モデルごとに特徴が大きく変わる場合、「普遍的に最適」ではなくモデル依存の候補として扱う。外側評価者は特徴選択に使用していないが、同じ20名を過去の探索にも使用しているため、最終確認には新規参加者が必要である。
''';(OUT/'モデル別特徴選択_検証報告.md').write_text(md,encoding='utf-8');print(res.to_string(index=False))
if __name__=='__main__':main()
