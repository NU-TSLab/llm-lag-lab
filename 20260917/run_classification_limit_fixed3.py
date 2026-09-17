#!/usr/bin/env python3
"""Classification-method limit study with the three acoustic features frozen."""
from pathlib import Path
from itertools import product
from collections import Counter
import json, sys
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'classification_limit_fixed3';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'20260915'))
import run_interim_robustness_analyses as core

F=['response_onset_latency_seconds','internal_speech_ratio','continuous_speech_mean_seconds']
MODELS=[(f'LR_C{c}','lr',c) for c in [.03,.1,.3,1.0]] + [
        ('LinearSVM_C0.1','linear',.1),('LinearSVM_C1','linear',1.),
        ('RBF_SVM_C0.1','rbf',.1),('RBF_SVM_C1','rbf',1.),
        ('ShrinkageLDA','lda',0.),('GaussianNB','gnb',0.),
        ('OrdinalLR_C0.1','ordinal',.1),('OrdinalLR_C1','ordinal',1.)]
QMODES=['none','center','robust']; AGGS=['mean','median','trimmed','confidence_weighted']
LABELS=core.LABELS

def aligned(classes,r):
 p=np.zeros((len(r),3))
 for j,c in enumerate(classes):p[:,np.where(LABELS==c)[0][0]]=r[:,j]
 return p
def fitpred(kind,param,x,y,z):
 if kind=='ordinal':
  yi=np.array([np.where(LABELS==v)[0][0] for v in y]);ps=[]
  for cut in [0,1]:
   m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=param,class_weight='balanced',max_iter=3000,random_state=42)).fit(x,yi>cut)
   ps.append(m.predict_proba(z)[:,list(m.classes_).index(True)])
  p0=1-ps[0];p2=ps[1];p1=np.maximum(ps[0]-ps[1],0);p=np.c_[p0,p1,p2];return p/np.maximum(p.sum(1,keepdims=True),1e-12)
 if kind=='lr':m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=param,class_weight='balanced',max_iter=3000,random_state=42))
 elif kind in ('linear','rbf'):m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),SVC(C=param,kernel='linear' if kind=='linear' else 'rbf',class_weight='balanced',probability=True,random_state=42))
 elif kind=='lda':m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
 else:m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),GaussianNB())
 m.fit(x,y);return aligned(m.classes_,m.predict_proba(z))
def oof(d,spec,qmode):
 p=np.zeros((len(d),3));_,kind,param=spec
 for pid in d.participant_id.unique():
  tr=d.participant_id.ne(pid);te=~tr;x,z=core.xform(d[tr],d[te],F,.1,qmode);p[np.flatnonzero(te)]=fitpred(kind,param,x,d.loc[tr,'true_label'],z)
 return p
def pm(d,p,agg):return core.pmetrics(d.reset_index(drop=True),p,agg)
def main():
 d=core.load();candidates=list(product(MODELS,QMODES,AGGS));fixed=[];cache={}
 for spec,q,a in candidates:
  key=(spec[0],q);cache.setdefault(key,oof(d,spec,q));m,_=pm(d,cache[key],a)
  fixed.append({'model':spec[0],'question_correction':q,'aggregator':a,**{k:v for k,v in m.items() if k!='confusion_matrix'},'confusion_matrix':json.dumps(m['confusion_matrix'])})
 fx=pd.DataFrame(fixed).sort_values(['macro_f1','middle_recall','accuracy'],ascending=False);fx.to_csv(OUT/'fixed_144_conditions.csv',index=False,encoding='utf-8-sig')
 # Full nested selection: held participant is excluded from all method selection.
 outp=np.zeros((len(d),3));fold=[]
 for no,held in enumerate(d.participant_id.unique(),1):
  tr=d[d.participant_id.ne(held)].reset_index(drop=True);te=d[d.participant_id.eq(held)];rank=[]
  local={}
  for spec,q,a in candidates:
   key=(spec[0],q);local.setdefault(key,oof(tr,spec,q));m,_=pm(tr,local[key],a)
   rank.append((m['macro_f1'],m['middle_recall'],m['accuracy'],spec[0],q,a,spec))
  b=max(rank,key=lambda x:x[:3]);spec,q,a=b[6],b[4],b[5];x,z=core.xform(tr,te,F,.1,q);outp[te.index]=fitpred(spec[1],spec[2],x,tr.true_label,z)
  fold.append({'participant_id':held,'model':spec[0],'question_correction':q,'aggregator':a,'inner_macro_f1':b[0],'inner_middle_recall':b[1],'inner_accuracy':b[2]})
  print(f'[{no}/20] {held}: {spec[0]}, {q}, {a}',flush=True)
 # Aggregator varies by held fold, so aggregate explicitly.
 ys=[];pred=[];prows=[]
 for r in fold:
  g=d[d.participant_id.eq(r['participant_id'])];q=core.aggregate(outp[g.index],r['aggregator']);pr=LABELS[q.argmax()];ys.append(g.true_label.iloc[0]);pred.append(pr);prows.append({'participant_id':r['participant_id'],'true_label':ys[-1],'predicted_label':pr,'correct':pr==ys[-1],**{f'prob_{z}':q[i] for i,z in enumerate(LABELS)}})
 cm=confusion_matrix(ys,pred,labels=LABELS);nm={'accuracy':accuracy_score(ys,pred),'macro_f1':f1_score(ys,pred,labels=LABELS,average='macro',zero_division=0),'middle_recall':cm[1,1]/cm[1].sum(),'confusion_matrix':cm.tolist()}
 pd.DataFrame(fold).to_csv(OUT/'nested_fold_selections.csv',index=False,encoding='utf-8-sig');pd.DataFrame(prows).to_csv(OUT/'nested_predictions.csv',index=False,encoding='utf-8-sig')
 best=fx.iloc[0];base=fx.query("model=='LR_C0.1' and question_correction=='center' and aggregator=='confidence_weighted'").iloc[0]
 counts=pd.DataFrame(fold).groupby(['model','question_correction','aggregator']).size().reset_index(name='selected_folds').sort_values('selected_folds',ascending=False);counts.to_csv(OUT/'selection_stability.csv',index=False,encoding='utf-8-sig')
 res={'features':F,'candidate_count':len(candidates),'nested_unknown_participant':nm,'prefixed_reference':base.to_dict(),'exploratory_best':best.to_dict(),'unique_selected_methods':len(counts)}
 (OUT/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2,default=float),encoding='utf-8')
 top='\n'.join(f"|{r.model}|{r.question_correction}|{r.aggregator}|{r.selected_folds}/20|" for r in counts.head(10).itertuples())
 md=f'''# 固定3特徴による分類精度の到達点検証

## 方法

音声特徴を回答開始潜時・内部発話割合・連続発話時間に固定した。ロジスティック回帰、線形SVM、RBF-SVM、Shrinkage LDA、Gaussian Naive Bayes、順序ロジスティック回帰の12仕様、質問補正3方式、6回答集約4方式の計{len(candidates)}条件を比較した。探索的最高値と、評価者を条件選択から除外したNested LOPOを分けた。

## 結果

|評価|Accuracy|Macro-F1|中Recall|意味|
|---|---:|---:|---:|---|
|事前固定LR条件|{base.accuracy:.1%}|{base.macro_f1:.3f}|{base.middle_recall:.1%}|従来の80%候補|
|144条件中の探索的最高|{best.accuracy:.1%}|{best.macro_f1:.3f}|{best.middle_recall:.1%}|現データを見た最高値|
|条件選択込みNested LOPO|{nm['accuracy']:.1%}|{nm['macro_f1']:.3f}|{nm['middle_recall']:.1%}|未知被験者想定|

探索的最高条件は `{best.model}`、質問補正 `{best.question_correction}`、集約 `{best.aggregator}` だった。Nested LOPO混同行列（行・列とも低、中、高）は `{nm['confusion_matrix']}`。

## 条件選択の安定性

|分類器|質問補正|集約|選択回数|
|---|---|---|---:|
{top}

## 結論

固定3特徴の現データ上の探索的到達値と、分類方法の選択を含む未知被験者想定値は分けて解釈する。探索的最高値は新規被験者へ保証されない。多数の分類器を比較してもNested LOPOが改善しない場合、現在の情報から分類器だけを変更して伸ばせる余地は小さい。
''';(OUT/'固定3特徴_分類精度到達点報告.md').write_text(md,encoding='utf-8');print(json.dumps(res,ensure_ascii=False,indent=2,default=float))
if __name__=='__main__':main()
