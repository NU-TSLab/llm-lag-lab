#!/usr/bin/env python3
"""状態分類の有力手法を比較し、結果に基づく再調整をNested LOPOで監査する。"""
from __future__ import annotations
import csv,json,sys,warnings
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier,ExtraTreesClassifier,GradientBoostingClassifier,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest,f_classif
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,RidgeClassifier,SGDClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier,NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.svm import SVC,LinearSVC
from sklearn.tree import DecisionTreeClassifier

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tune_until_100_percent as tune
L=['低','中','高']
warnings.filterwarnings('ignore')

class OrdinalLogit(BaseEstimator,ClassifierMixin):
    def __init__(self,C=.1,class_weight='balanced'):self.C=C;self.class_weight=class_weight
    def fit(self,X,y):
        self.classes_=np.array(L); yi=np.array([L.index(v) for v in y]);self.models_=[]
        for cut in (0,1):
            m=LogisticRegression(C=self.C,class_weight=self.class_weight,max_iter=5000,random_state=42);m.fit(X,(yi>cut).astype(int));self.models_.append(m)
        return self
    def predict(self,X):
        # P(y>0), P(y>1)を単調化し、最大確率の順序クラスを返す。
        p0=self.models_[0].predict_proba(X)[:,1];p1=np.minimum(p0,self.models_[1].predict_proba(X)[:,1])
        pr=np.c_[1-p0,p0-p1,p1];return self.classes_[np.argmax(pr,axis=1)]

def pipe(est,k=None,robust=True):
    steps=[SimpleImputer(strategy='median'),RobustScaler() if robust else StandardScaler()]
    if k:steps.append(SelectKBest(f_classif,k=k))
    steps.append(est);return make_pipeline(*steps)
def metric(y,p):return {'correct':int(sum(a==b for a,b in zip(y,p))),'total':len(y),'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=L,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,p,labels=L).tolist()}
def masks():
    return {'text':np.arange(0,3),'audio_mean':np.arange(3,10),'text_audio_mean':np.arange(0,10),'audio_statistics':np.arange(3,24),'text_audio_statistics':np.arange(0,24)}
def broad_specs():
    B='balanced';return [
      ('dummy_prior','text_audio_mean',lambda:DummyClassifier(strategy='prior')),
      ('multinomial_logistic','text_audio_mean',lambda:pipe(LogisticRegression(C=.1,class_weight=B,max_iter=5000,random_state=42))),
      ('ordinal_logistic','text_audio_mean',lambda:pipe(OrdinalLogit(C=.1))),
      ('ridge','text_audio_mean',lambda:pipe(RidgeClassifier(alpha=1,class_weight=B))),
      ('linear_svm','text_audio_mean',lambda:pipe(LinearSVC(C=.1,class_weight=B,random_state=42))),
      ('rbf_svm','text_audio_mean',lambda:pipe(SVC(C=1,gamma='scale',class_weight=B))),
      ('nearest_centroid','text_audio_mean',lambda:pipe(NearestCentroid())),
      ('knn_k3','text_audio_mean',lambda:pipe(KNeighborsClassifier(n_neighbors=3,weights='distance'))),
      ('gaussian_nb','text_audio_mean',lambda:make_pipeline(SimpleImputer(strategy='median'),GaussianNB(var_smoothing=.1))),
      ('lda_shrinkage','text_audio_mean',lambda:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))),
      ('qda_regularized','text_audio_mean',lambda:make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),QuadraticDiscriminantAnalysis(reg_param=.5))),
      ('decision_tree_pruned','text_audio_mean',lambda:DecisionTreeClassifier(max_depth=2,min_samples_leaf=3,class_weight=B,random_state=42)),
      ('random_forest','text_audio_statistics',lambda:RandomForestClassifier(n_estimators=300,max_depth=3,min_samples_leaf=2,max_features='sqrt',class_weight=B,random_state=42)),
      ('extra_trees','text_audio_statistics',lambda:ExtraTreesClassifier(n_estimators=300,max_depth=3,min_samples_leaf=2,max_features='sqrt',class_weight=B,random_state=42)),
      ('gradient_boosting','text_audio_mean',lambda:GradientBoostingClassifier(n_estimators=50,max_depth=1,learning_rate=.03,random_state=42)),
      ('hist_gradient_boosting','text_audio_mean',lambda:HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=5,l2_regularization=3,random_state=42)),
      ('adaboost','text_audio_mean',lambda:AdaBoostClassifier(n_estimators=50,learning_rate=.05,random_state=42)),
      ('gaussian_process','text_audio_mean',lambda:pipe(GaussianProcessClassifier(kernel=1.0*RBF(1.0),random_state=42,n_restarts_optimizer=0),robust=False)),
      ('sgd_hinge','text_audio_mean',lambda:pipe(SGDClassifier(loss='hinge',alpha=.1,class_weight=B,max_iter=5000,random_state=42))),
      ('mlp_small','text_audio_mean',lambda:pipe(MLPClassifier(hidden_layer_sizes=(4,),alpha=1,early_stopping=False,max_iter=3000,random_state=42),robust=False)),
      ('linear_svm_audio','audio_mean',lambda:pipe(LinearSVC(C=.1,class_weight=B,random_state=42))),
      ('linear_svm_text','text',lambda:pipe(LinearSVC(C=.1,class_weight=B,random_state=42))),
      ('ordinal_audio','audio_mean',lambda:pipe(OrdinalLogit(C=.1))),
      ('ordinal_statistics','text_audio_statistics',lambda:pipe(OrdinalLogit(C=.03),k=8)),
    ]
def targeted_specs():
    out=[]
    for mode in ('text_audio_mean','text_audio_statistics'):
      dim=len(masks()[mode])
      for C in (.01,.03,.1,.3,1.0):
       for k in ([4,8] if dim>10 else [4,None]):
        tag='all' if k is None else str(k);out.append((f'svm_{mode}_C{C}_k{tag}',mode,lambda C=C,k=k:pipe(LinearSVC(C=C,class_weight='balanced',random_state=42),k=k)))
    for C in (.03,.1,.3):out.append((f'ordinal_C{C}','text_audio_mean',lambda C=C:pipe(OrdinalLogit(C=C))))
    # 第1巡でGaussian NBが最高だったため、分散平滑化と入力範囲を追加検証。
    for mode in ('text','audio_mean','text_audio_mean'):
      for vs in (.01,.03,.1,.3,1.0):
        out.append((f'gnb_{mode}_vs{vs}',mode,lambda vs=vs:make_pipeline(SimpleImputer(strategy='median'),GaussianNB(var_smoothing=vs))))
    return out
def predict_one(spec,X,y,train_idx,test_idx):
    _,mode,f=spec;ix=masks()[mode];m=f();m.fit(X[train_idx][:,ix],y[train_idx]);return m.predict(X[test_idx][:,ix])[0]
def oof(spec,X,y,indices=None):
    ids=np.arange(len(y)) if indices is None else np.asarray(indices);out=[]
    for test in ids:
      train=ids[ids!=test];out.append(predict_one(spec,X,y,train,np.array([test])))
    return np.array(out)
def nested_select(specs,X,y,ensemble=False):
    out=[];chosen=[]
    allidx=np.arange(len(y))
    for test in allidx:
      outer=allidx[allidx!=test];scores=[]
      for s in specs:
        pp=oof(s,X,y,outer);mm=metric(y[outer],pp);scores.append((mm['macro_f1'],mm['accuracy'],s[0],s))
      ranked=sorted(scores,key=lambda z:(z[0],z[1],z[2]),reverse=True)
      use=[z[3] for z in ranked[:3 if ensemble else 1]];votes=[predict_one(s,X,y,outer,np.array([test])) for s in use]
      c=Counter(votes);pred=max(L,key=lambda z:(c[z],-L.index(z)));out.append(pred);chosen.append('|'.join(s[0] for s in use))
    return np.array(out),chosen
def main():
    X,y,ids,feature_names,_=tune.load_matrix(0);X=X[:,:24]
    results=[];predrows=[]
    broad=broad_specs();broad_oof={}
    for s in broad:
      p=oof(s,X,y);broad_oof[s[0]]=p;m=metric(y,p);results.append({'round':'1_broad_LOPO','method':s[0],'feature_set':s[1],**m})
    # 結果を受けた第2段階: 小標本向け線形モデルを正則化・特徴選択。
    targeted=targeted_specs();target_oof={}
    for s in targeted:
      p=oof(s,X,y);target_oof[s[0]]=p;m=metric(y,p);results.append({'round':'2_targeted_LOPO','method':s[0],'feature_set':s[1],**m})
    # 固定候補集合内でのモデル選択と上位3投票は、外側を見ないNested LOPO。
    plausible=[s for s in broad if s[0] in ('multinomial_logistic','ordinal_logistic','ridge','linear_svm','nearest_centroid','lda_shrinkage')]
    pn,ch=nested_select(plausible,X,y,False);results.append({'round':'3_nested','method':'nested_single_model_selection','feature_set':'inner_LOPO_selected',**metric(y,pn)})
    pe,che=nested_select(plausible,X,y,True);results.append({'round':'3_nested','method':'nested_top3_ensemble','feature_set':'inner_LOPO_selected',**metric(y,pe)})
    gnb_pool=[s for s in targeted if s[0].startswith('gnb_')]
    pg,ch_g=nested_select(gnb_pool,X,y,False);results.append({'round':'4_gnb_nested','method':'nested_gaussian_nb_tuning','feature_set':'inner_LOPO_selected',**metric(y,pg)})
    # 既存の事前固定3モデル（過去に確定済み）を比較基準として再掲。
    old=json.loads((HERE/'evidence_based_report.json').read_text(encoding='utf-8'))['point_prediction'];results.append({'round':'locked_reference','method':'locked_three_model_vote','feature_set':'text_audio+audio',**{k:v for k,v in old.items() if k!='wilson_95_ci'}})
    locked_rows=tune.base.read(HERE/'evidence_based_predictions.csv')
    for i,pid in enumerate(ids):predrows.append({'participant_id':pid,'true_label':y[i],'nested_selected_prediction':pn[i],'nested_selected_models':ch[i],'nested_ensemble_prediction':pe[i],'nested_ensemble_models':che[i],'nested_gnb_prediction':pg[i],'nested_gnb_model':ch_g[i],'locked_vote_prediction':locked_rows[i]['point_prediction']})
    with (HERE/'state_classification_method_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
      fields=['round','method','feature_set','correct','total','accuracy','balanced_accuracy','macro_f1','confusion_matrix'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(results)
    with (HERE/'state_classification_nested_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(predrows[0]));w.writeheader();w.writerows(predrows)
    ranked=sorted(results,key=lambda r:(r['accuracy'],r['macro_f1']),reverse=True)
    report={'privacy':'local-only; no external API/LLM/cloud','data':{'participants':20,'usable_responses':101,'classes':dict(Counter(y))},'evaluation':'participant LOPO; Nested LOPO for adaptive model selection','broad_methods_tested':len(broad),'targeted_variants_tested':len(targeted),'all_results':results,'best_observed_LOPO':ranked[0],'nested_single':metric(y,pn),'nested_top3_ensemble':metric(y,pe),'nested_gaussian_nb':metric(y,pg),'locked_reference':old,'caution':'best observed across many LOPO trials has selection bias; locked reference and nested results are primary'}
    (HERE/'state_classification_method_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    # 上位方式の混同行列
    plot=[('固定3モデル投票',np.array([r['locked_vote_prediction'] for r in predrows])),('Nested単一選択',pn),('Nested上位3投票',pe)]
    plt.rcParams['font.family']='Noto Sans CJK JP';fig,axs=plt.subplots(1,3,figsize=(11,3.6))
    for ax,(title,pred) in zip(axs,plot):
      cm=confusion_matrix(y,pred,labels=L);ax.imshow(cm,cmap='Blues',vmin=0,vmax=7)
      for a in range(3):
       for b in range(3):ax.text(b,a,str(cm[a,b]),ha='center',va='center')
      ax.set_xticks(range(3),L);ax.set_yticks(range(3),L);ax.set_xlabel('推定');ax.set_ylabel('正解');ax.set_title(f'{title}\nAcc {accuracy_score(y,pred):.0%}')
    fig.tight_layout();fig.savefig(HERE/'state_classification_confusion_matrices.png',dpi=180);plt.close(fig)
    print(json.dumps({'top10':[{k:r[k] for k in ('round','method','feature_set','accuracy','macro_f1')} for r in ranked[:10]],'nested_single':report['nested_single'],'nested_ensemble':report['nested_top3_ensemble'],'nested_gnb':report['nested_gaussian_nb'],'locked':old},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
