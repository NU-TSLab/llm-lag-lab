#!/usr/bin/env python3
"""Step 4: grouped nested comparison of classifiers on frozen SSL embeddings."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent/'steps4_to7_results/step4_models_metric'
L=np.array(['低','中','高']); DIMS=(2,5,10)
SPECS=[('LR_C0.1','lr',.1),('LR_C1','lr',1.),('LinearSVM_C0.1','linear',.1),('LinearSVM_C1','linear',1.),('RBF_SVM_C1','rbf',1.),('RBF_SVM_C10','rbf',10.),('Shrinkage_LDA','lda',0.),('Centroid','centroid',0.),('NCA_Centroid','nca',0.)]
def softmax(z):z=z-z.max(1,keepdims=True);z=np.exp(z);return z/z.sum(1,keepdims=True)
def fitpred(kind,param,x,y,z):
 if kind=='lr':m=LogisticRegression(C=param,class_weight='balanced',max_iter=3000,random_state=42).fit(x,y);r=m.predict_proba(z);cls=m.classes_
 elif kind in ('linear','rbf'):m=SVC(C=param,kernel=kind if kind=='rbf' else 'linear',class_weight='balanced',probability=True,random_state=42).fit(x,y);r=m.predict_proba(z);cls=m.classes_
 elif kind=='lda':m=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(x,y);r=m.predict_proba(z);cls=m.classes_
 else:
  if kind=='nca':nca=NeighborhoodComponentsAnalysis(n_components=min(3,x.shape[1]),max_iter=100,random_state=42).fit(x,y);x=nca.transform(x);z=nca.transform(z)
  centers=np.stack([x[y==c].mean(0) for c in L]);scale=np.median(np.linalg.norm(x-centers[[np.where(L==v)[0][0] for v in y]],axis=1))+1e-6;r=softmax(-np.stack([np.linalg.norm(z-c,axis=1) for c in centers],1)/scale);cls=L
 o=np.zeros((len(z),3))
 for j,c in enumerate(cls):o[:,np.where(L==c)[0][0]]=r[:,j]
 return o
def met(y,p):
 q=L[p.argmax(1)];return {'accuracy':float(accuracy_score(y,q)),'balanced_accuracy':float(balanced_accuracy_score(y,q)),'macro_f1':float(f1_score(y,q,labels=L,average='macro',zero_division=0)),'correct':int(np.sum(y==q)),'total':len(y),'confusion_matrix':confusion_matrix(y,q,labels=L).tolist()}
def pmet(df,p):
 yy=[];pp=[]
 for _,g in df.groupby('participant_id'):yy.append(g.true_label.iloc[0]);pp.append(p[g.index].mean(0))
 return met(np.array(yy),np.stack(pp))
def transform(train,test,dim):
 s=StandardScaler().fit(train);a=s.transform(train);b=s.transform(test);p=PCA(dim,whiten=True,svd_solver='randomized',iterated_power=2,random_state=42).fit(a);return p.transform(a),p.transform(b)
def main():
 OUT.mkdir(parents=True,exist_ok=True);df=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv',encoding='utf-8-sig');df['response_id']=df.audio_file.str.replace(r'\.wav$','',regex=True);df['question_id']='q'+df.question_no.astype(str);df=df.sort_values(['participant_id','question_no']).reset_index(drop=True)
 man=json.loads((ROOT/'20260810/audio_embedding_rag/embedding_manifest.json').read_text());nman=json.loads((ROOT/'20260811/normal_embedding_manifest.json').read_text());assert [Path(r['audio_file']).stem for r in man['records']]==df.response_id.tolist();ni={r['participant_id']:i for i,r in enumerate(nman['records'])};X={}
 for short,name in [('wavlm_base_plus','wavlm'),('hubert_base_ls960','hubert')]:
  av=np.load(ROOT/f'20260810/audio_embedding_rag/{short}_embeddings.npz')['layer_12'];nv=np.load(ROOT/f'20260811/normal_{short}_embeddings.npz')['layer_12'];X[name+'_raw']=av;X[name+'_difference']=av-np.stack([nv[ni[p]] for p in df.participant_id])
 X['wavlm_hubert_difference']=np.c_[X['wavlm_difference'],X['hubert_difference']];print({k:v.shape for k,v in X.items()},flush=True)
 probs=np.zeros((len(df),3));folds=[]
 for no,held in enumerate(sorted(df.participant_id.unique()),1):
  trmask=df.participant_id.ne(held).to_numpy();temask=~trmask;td=df[trmask].reset_index(drop=True);candidates={}
  for fname,xall in X.items():
   x=xall[trmask]
   for dim in DIMS:
    for spec,kind,param in SPECS:
     key=(fname,dim,spec);o=np.zeros((len(td),3))
     for ip in sorted(td.participant_id.unique()):
      a=td.participant_id.ne(ip).to_numpy();b=~a;xa,xb=transform(x[a],x[b],dim);o[b]=fitpred(kind,param,xa,td.true_label[a],xb)
     candidates[key]=(pmet(td,o),met(td.true_label.to_numpy(),o))
  best=max(candidates,key=lambda k:(candidates[k][0]['macro_f1'],candidates[k][0]['balanced_accuracy'],candidates[k][1]['macro_f1'],-k[1]))
  fname,dim,spec=best;kind,param=[(b,c) for a,b,c in SPECS if a==spec][0];xa,xb=transform(X[fname][trmask],X[fname][temask],dim);probs[temask]=fitpred(kind,param,xa,df.true_label[trmask],xb);folds.append({'participant_id':held,'embedding':fname,'pca_dim':dim,'model':spec,'inner_participant_macro_f1':candidates[best][0]['macro_f1']});print(no,held,best,flush=True)
 rows=[]
 for i,r in df.iterrows():q=L[probs[i].argmax()];rows.append({'response_id':r.response_id,'participant_id':r.participant_id,'question_id':r.question_id,'true_label':r.true_label,'prediction':q,'correct':q==r.true_label,**{f'prob_{c}':probs[i,j] for j,c in enumerate(L)}})
 pd.DataFrame(rows).to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(folds).to_csv(OUT/'fold_selections.csv',index=False,encoding='utf-8-sig');res={'answer':met(df.true_label.to_numpy(),probs),'participant':pmet(df,probs),'selection_counts':pd.DataFrame(folds).value_counts(['embedding','pca_dim','model']).rename('count').reset_index().to_dict('records')};(OUT/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
 md=f'''# 手順4：PCA・分類器・Metric learning比較\n\n## 方法\n\nWavLM/HuBERTの回答・基準差分をPCA 2・5・10次元へ圧縮し、ロジスティック回帰、線形/RBF-SVM、Shrinkage LDA、クラス重心、NCA距離学習を比較した。外側LOPOの評価者をPCA・モデル選択から除外し、内側では被験者単位Macro-F1を優先した。\n\n## 結果\n\n- 回答単位: Accuracy {res['answer']['accuracy']:.1%} ({res['answer']['correct']}/120), Macro-F1 {res['answer']['macro_f1']:.3f}\n- 被験者単位: Accuracy {res['participant']['accuracy']:.1%} ({res['participant']['correct']}/20), Macro-F1 {res['participant']['macro_f1']:.3f}\n\n## 考察\n\nモデル・埋め込み・PCA次元を内側だけで選んだ推定値である。foldごとの選択が分散する場合は、20名では最良構造が安定していないことを示す。従来テキスト55%を上回るかと、中クラス再現率を採用判断に用いる。\n''';(OUT/'報告書.md').write_text(md,encoding='utf-8');print(json.dumps(res,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
