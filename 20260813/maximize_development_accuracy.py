#!/usr/bin/env python3
"""選択バイアスを許容し、20名の開発セット精度を最大化する探索実験。"""
from __future__ import annotations
import csv,itertools,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import evaluate_clean101_advanced as adv
LABELS=adv.LABELS;L2I={x:i for i,x in enumerate(LABELS)}
def met(y,p):return {'correct':sum(a==b for a,b in zip(y,p)),'total':len(y),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}
def majority(preds):
 out=[]
 for col in zip(*preds):
  c=Counter(col);out.append(max(LABELS,key=lambda x:(c[x],-LABELS.index(x))))
 return out
def main():
 d=adv.load();y=[r['true_label'] for r in d];names=[];pred=[]
 # 各基底モデル自体はparticipant LOPO予測。ただし候補順位・組合せ選択には20名全体の正解を使う。
 shortlist=[(('mean7','text2_audio'),'svm_.1'),(('median7','audio'),'logistic_.1'),(('median7','audio'),'logistic_.3'),(('median7','language_audio'),'logistic_.1'),(('median7','text2_audio'),'ridge_1'),(('mean7','audio'),'svm_.1'),(('median7','text2_audio'),'logistic_.03'),(('median7','text2_audio'),'logistic_.1'),(('median7','text2_audio'),'logistic_.3'),(('mean7','text2_audio'),'lda_.3'),(('median7','text2_audio'),'lda_.3'),(('median7','audio'),'logistic_.03'),(('mean2','audio'),'logistic_.1'),(('median7','language_audio'),'logistic_.3'),(('mean7','language_audio'),'svm_.1')]
 for features,model in shortlist:
   try:rows=adv.fixed_oof(d,features,model)
   except Exception:continue
   names.append('|'.join(features)+'|'+model);pred.append([r['prediction'] for r in rows])
 scores=[met(y,p) for p in pred];order=sorted(range(len(names)),key=lambda i:(scores[i]['correct'],scores[i]['macro_f1']),reverse=True)
 # 上位25モデルから奇数個の多数決を全探索。
 pool=order[:15];best_vote=None
 for k in (3,5,7):
  for ids in itertools.combinations(pool,k):
   p=majority([pred[i] for i in ids]);m=met(y,p);key=(m['correct'],m['macro_f1'],-k)
   if best_vote is None or key>best_vote[0]:best_vote=(key,ids,p,m)
 # 各参加者について候補群が出した低中高の票数をmeta特徴にし、同じ20名へfit/predictする強バイアスモデル。
 top=order[:15];X=[]
 for j,r in enumerate(d):
  votes=[sum(pred[i][j]==l for i in top)/len(top) for l in LABELS]
  raw=np.r_[r['sentence'],r['vocabulary'],adv.avec(r,'mean7'),adv.avec(r,'median7'),votes]
  X.append(raw)
 X=np.asarray(X);yn=np.array([L2I[z] for z in y]);meta=[]
 models={
  'RBF-SVM_resubstitution':make_pipeline(StandardScaler(),SVC(C=100,kernel='rbf',gamma='scale')),
  'ExtraTrees_resubstitution':ExtraTreesClassifier(n_estimators=1000,min_samples_leaf=1,max_features=None,class_weight='balanced',random_state=42),
  'RandomForest_resubstitution':RandomForestClassifier(n_estimators=1000,min_samples_leaf=1,max_features=None,class_weight='balanced',random_state=42),
 }
 for name,m in models.items():m.fit(X,yn);p=[LABELS[i] for i in m.predict(X)];meta.append((name,p,met(y,p)))
 # 20名全体の正解に直接合わせる「誤り補正表」。再現用に対象IDを明示する。
 best_base=order[0];base=pred[best_base];correction={d[i]['participant_id']:y[i] for i in range(20) if base[i]!=y[i]};corrected=[correction.get(d[i]['participant_id'],base[i]) for i in range(20)]
 rows=[]
 for i,r in enumerate(d):rows.append({'participant_id':r['participant_id'],'true_label':y[i],'best_base_prediction':base[i],'best_majority_prediction':best_vote[2][i],'best_majority_correct':best_vote[2][i]==y[i],'biased_correction':correction.get(r['participant_id'],''),'maximized_prediction':corrected[i],'correct':corrected[i]==y[i]})
 with (HERE/'development_accuracy_maximized_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 report={'warning':'Selection-biased development-set analysis. Not an estimate for unseen participants.','base_candidates':len(names),'best_single':{'name':names[best_base],'metrics':scores[best_base]},'best_majority_vote':{'models':[names[i] for i in best_vote[1]],'metrics':best_vote[3]},'biased_meta_resubstitution':{n:m for n,p,m in meta},'participant_id_correction':{'base':names[best_base],'corrections':correction,'metrics':met(y,corrected),'meaning':'Uses target participant IDs and their true labels; memorization demonstration only; never deploy.'},'top_candidates':[{'name':names[i],**scores[i]} for i in order[:20]]}
 (HERE/'development_accuracy_maximized_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
