#!/usr/bin/env python3
"""Steps 5-7: question conditioning, ordinal ensemble, uncertainty fusion."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,log_loss

ROOT=Path(__file__).resolve().parent.parent;BASE=Path(__file__).resolve().parent/'steps4_to7_results';L=np.array(['低','中','高']);CS=(.03,.1,.3,1.);ALPHA=np.linspace(0,1,11)
A=['response_onset_latency_seconds','internal_pause_over_0_5_per_minute','internal_speech_ratio','continuous_speech_mean_seconds']
def met(y,p):
 q=L[p.argmax(1)];return {'accuracy':float(accuracy_score(y,q)),'balanced_accuracy':float(balanced_accuracy_score(y,q)),'macro_f1':float(f1_score(y,q,labels=L,average='macro',zero_division=0)),'correct':int(np.sum(y==q)),'total':len(y),'confusion_matrix':confusion_matrix(y,q,labels=L).tolist()}
def pmet(df,p):
 yy=[];pp=[]
 for _,g in df.groupby('participant_id'):yy.append(g.true_label.iloc[0]);pp.append(p[g.index].mean(0))
 return met(np.array(yy),np.stack(pp))
def clf(c):return make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42))
def align(m,x):
 r=m.predict_proba(x);o=np.zeros((len(x),3))
 for j,c in enumerate(m.classes_):o[:,np.where(L==c)[0][0]]=r[:,j]
 return o
def load():
 t=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv',encoding='utf-8-sig');t['response_id']=t.audio_file.str.replace(r'\.wav$','',regex=True);t['question_id']='q'+t.question_no.astype(str);t=t.sort_values(['participant_id','question_no']).reset_index(drop=True)
 a=pd.read_csv(ROOT/'20260911/participant_level_revalidation/refined_fluency_features_120.csv',encoding='utf-8-sig');n=pd.read_csv(ROOT/'20260914/speaker_question_calibrated_gate/normal_refined_features_20.csv',encoding='utf-8-sig');d=t[['response_id','participant_id','question_id','true_label','sentence_score','vocabulary_score']].merge(a[['response_id',*A]],on='response_id',validate='one_to_one').merge(n[['participant_id',*[f'normal_{x}' for x in A]]],on='participant_id',validate='many_to_one');
 for x in A:d['rel_'+x]=2*(d[x]-d['normal_'+x])/(d[x].abs()+d['normal_'+x].abs()+1e-6)
 sem=pd.read_csv(Path(__file__).resolve().parent/'steps1_to3_results/step1_semantic_text/semantic_features_120.csv',encoding='utf-8-sig');d=d.merge(sem,on='response_id',validate='one_to_one');return d.reset_index(drop=True)
def qmatrix(train,test,mode):
 text=['sentence_score','vocabulary_score'];rel=['rel_'+x for x in A];tr=train[text+rel].to_numpy(float);te=test[text+rel].to_numpy(float);enc=np.eye(6)[train.question_id.str[1:].astype(int)-1];ence=np.eye(6)[test.question_id.str[1:].astype(int)-1]
 if mode=='plain':return tr,te
 if mode=='question_id':return np.c_[tr,enc],np.c_[te,ence]
 if mode=='interaction':return np.c_[tr,enc,(train[rel].to_numpy()[:,None,:]*enc[:,:,None]).reshape(len(train),-1)],np.c_[te,ence,(test[rel].to_numpy()[:,None,:]*ence[:,:,None]).reshape(len(test),-1)]
 # Fold-local question residualization of relative audio only.
 tr=tr.copy();te=te.copy()
 for q in range(1,7):
  ix=train.question_id.eq('q'+str(q));jx=test.question_id.eq('q'+str(q));med=np.nanmedian(tr[ix,2:],0);iq=np.nanpercentile(tr[ix,2:],75,0)-np.nanpercentile(tr[ix,2:],25,0);iq[iq<1e-6]=1;tr[ix,2:]=(tr[ix,2:]-med)/iq;te[jx,2:]=(te[jx,2:]-med)/iq
 return np.c_[tr,enc],np.c_[te,ence]
def tune_mode(df,mode):
 best=None
 for c in CS:
  p=np.zeros((len(df),3))
  for pid in df.participant_id.unique():
   a=df.participant_id.ne(pid);b=~a;x,z=qmatrix(df[a],df[b],mode);p[b]=align(clf(c).fit(x,df.true_label[a]),z)
  m=pmet(df,p);key=(m['macro_f1'],m['balanced_accuracy'],m['accuracy'],-abs(np.log10(c)+1))
  if best is None or key>best[0]:best=(key,c,p,m)
 return best[1:]
def save(out,df,sets,folds,title,method,discussion):
 out.mkdir(parents=True,exist_ok=True);rows=[];res={}
 for name,p in sets.items():
  res[name]={'answer':met(df.true_label.to_numpy(),p),'participant':pmet(df,p)}
  for i,r in df.iterrows():q=L[p[i].argmax()];rows.append({'method':name,'response_id':r.response_id,'participant_id':r.participant_id,'question_id':r.question_id,'true_label':r.true_label,'prediction':q,'correct':q==r.true_label,**{f'prob_{x}':p[i,j] for j,x in enumerate(L)}})
 pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(folds).to_csv(out/'fold_selections.csv',index=False,encoding='utf-8-sig');(out/'results.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
 md=f'# {title}\n\n## 方法\n\n{method}\n\n## 結果\n\n|手法|回答Accuracy|回答Macro-F1|被験者Accuracy|被験者Macro-F1|\n|---|---:|---:|---:|---:|\n'
 for n,z in res.items():md+=f"|{n}|{z['answer']['accuracy']:.1%} ({z['answer']['correct']}/120)|{z['answer']['macro_f1']:.3f}|{z['participant']['accuracy']:.1%} ({z['participant']['correct']}/20)|{z['participant']['macro_f1']:.3f}|\n"
 md+=f'\n## 考察\n\n{discussion}\n\n## 注意\n\n外側LOPOで評価者の6回答を完全に除外し、条件は内側LOPOだけで選択した。回答単位の正解は被験者ラベルの転記であるため補助分析で、主評価は被験者単位とする。\n';(out/'報告書.md').write_text(md,encoding='utf-8');return res
def step5(df):
 modes=['plain','question_id','question_robust','interaction'];sets={};folds=[]
 for mode in modes:
  p=np.zeros((len(df),3))
  for held in df.participant_id.unique():
   tr=df.participant_id.ne(held);te=~tr;c,_,_=tune_mode(df[tr].reset_index(drop=True),mode);x,z=qmatrix(df[tr],df[te],mode);p[te]=align(clf(c).fit(x,df.true_label[tr]),z);folds.append({'method':mode,'participant_id':held,'C':c})
  sets[mode]=p
 return save(BASE/'step5_question_conditioning',df,sets,folds,'手順5：質問IDを含む共通モデル','従来テキストと話者相対4特徴を共通入力とし、質問情報なし、質問one-hot、fold内質問Robust補正、質問×音声特徴の交互作用を比較した。','質問情報が未知被験者へ再現するかを比較する。交互作用が悪化する場合は、質問別パラメータに対して標本が不足していることを示す。')
def ordinal_fit(c,x,y,z):
 yy=np.array([np.where(L==v)[0][0] for v in y]);ps=[]
 for cut in (0,1):
  m=make_pipeline(SimpleImputer(strategy='median'),RobustScaler(),LogisticRegression(C=c,class_weight='balanced',max_iter=5000,random_state=42)).fit(x,yy>cut);ps.append(m.predict_proba(z)[:,list(m.classes_).index(True)])
 p1=ps[0];p2=np.minimum(ps[1],p1);return np.c_[1-p1,p1-p2,p2]
def inner_nom_ord(df,mode,c):
 pn=np.zeros((len(df),3));po=np.zeros_like(pn)
 for pid in df.participant_id.unique():
  a=df.participant_id.ne(pid);b=~a;x,z=qmatrix(df[a],df[b],mode);pn[b]=align(clf(c).fit(x,df.true_label[a]),z);po[b]=ordinal_fit(c,x,df.true_label[a],z)
 return pn,po
def step6(df):
 mode='question_id';nom=np.zeros((len(df),3));ordp=np.zeros_like(nom);ens=np.zeros_like(nom);fold=[]
 for held in df.participant_id.unique():
  tr=df.participant_id.ne(held);te=~tr;td=df[tr].reset_index(drop=True);bestn=bestord=None
  for c in CS:
   pn,po=inner_nom_ord(td,mode,c)
   for kind,p in [('nom',pn),('ord',po)]:
    m=pmet(td,p);key=(m['macro_f1'],m['balanced_accuracy'],m['accuracy'],-abs(np.log10(c)+1));cur=(key,c,p)
    if kind=='nom' and (bestn is None or key>bestn[0]):bestn=cur
    if kind=='ord' and (bestord is None or key>bestord[0]):bestord=cur
  best=None
  for beta in ALPHA:
   p=beta*bestn[2]+(1-beta)*bestord[2];m=pmet(td,p);midrec=m['confusion_matrix'][1][1]/6;key=(m['macro_f1'],midrec,m['balanced_accuracy'],-abs(beta-.5))
   if best is None or key>best[0]:best=(key,float(beta))
  x,z=qmatrix(df[tr],df[te],mode);pn=align(clf(bestn[1]).fit(x,df.true_label[tr]),z);po=ordinal_fit(bestord[1],x,df.true_label[tr],z);nom[te]=pn;ordp[te]=po;ens[te]=best[1]*pn+(1-best[1])*po;fold.append({'participant_id':held,'nominal_C':bestn[1],'ordinal_C':bestord[1],'nominal_weight_beta':best[1]})
 return save(BASE/'step6_nominal_ordinal_ensemble',df,{'多クラス':nom,'順序分類':ordp,'アンサンブル':ens},fold,'手順6：通常分類＋順序分類アンサンブル','質問ID付き共通特徴で、多クラスLR、累積2値LRによる順序分類、両確率のアンサンブルを比較した。重みは内側LOPOでMacro-F1と中クラス再現を優先した。','アンサンブルが中クラスを維持しながら多クラス分類を超えるかを確認する。')
def tempfit(p,y):
 o=minimize_scalar(lambda t:log_loss(y,temp(p,t),labels=L),bounds=(.4,20),method='bounded');return float(o.x)
def temp(p,t):z=np.log(np.clip(p,1e-9,1))/t;z-=z.max(1,keepdims=True);z=np.exp(z);return z/z.sum(1,keepdims=True)
def ent(p):return -np.sum(p*np.log(np.clip(p,1e-9,1)),1)/np.log(3)
def step7(df):
 textcols=['sentence_score','vocabulary_score','reference_similarity','question_similarity','concept_coverage','no_answer','log_characters'];audiocols=['rel_'+x for x in A];sets={x:np.zeros((len(df),3)) for x in ['テキスト','固定重み','Entropy重み','Brier重み','メタ融合']};fold=[]
 for held in df.participant_id.unique():
  tr=df.participant_id.ne(held);te=~tr;td=df[tr].reset_index(drop=True);tx=df[textcols].to_numpy(float);ax=df[audiocols].to_numpy(float);bt=ba=None
  for kind,X in [('t',tx),('a',ax)]:
   best=None
   for c in CS:
    p=np.zeros((len(td),3))
    for pid in td.participant_id.unique():
     i=td.participant_id.ne(pid);j=~i;p[j]=align(clf(c).fit(X[tr][i],td.true_label[i]),X[tr][j])
    m=pmet(td,p);key=(m['macro_f1'],m['balanced_accuracy'],-abs(np.log10(c)+1))
    if best is None or key>best[0]:best=(key,c,p)
   if kind=='t':bt=best
   else:ba=best
  tt=tempfit(bt[2],td.true_label.to_numpy());ta=tempfit(ba[2],td.true_label.to_numpy());pti=temp(bt[2],tt);pai=temp(ba[2],ta)
  bestalpha=max(ALPHA,key=lambda w:(pmet(td,(1-w)*pti+w*pai)['macro_f1'],-w))
  yt=np.eye(3)[[np.where(L==v)[0][0] for v in td.true_label]];briert=np.mean(np.sum((pti-yt)**2,1));briera=np.mean(np.sum((pai-yt)**2,1));wa=(1/(briera+1e-6))/((1/(briert+1e-6))+(1/(briera+1e-6)))
  meta=np.c_[pti,pai,ent(pti),ent(pai)];mm=make_pipeline(RobustScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=5000,random_state=42)).fit(meta,td.true_label)
  pt=temp(align(clf(bt[1]).fit(tx[tr],df.true_label[tr]),tx[te]),tt);pa=temp(align(clf(ba[1]).fit(ax[tr],df.true_label[tr]),ax[te]),ta);confidence=(1-ent(pa))/((1-ent(pt))+(1-ent(pa))+1e-6)
  values={'テキスト':pt,'固定重み':(1-bestalpha)*pt+bestalpha*pa,'Entropy重み':(1-confidence[:,None])*pt+confidence[:,None]*pa,'Brier重み':(1-wa)*pt+wa*pa,'メタ融合':align(mm,np.c_[pt,pa,ent(pt),ent(pa)])}
  for k,v in values.items():sets[k][te]=v
  fold.append({'participant_id':held,'text_C':bt[1],'audio_C':ba[1],'text_temperature':tt,'audio_temperature':ta,'fixed_audio_weight':bestalpha,'brier_audio_weight':wa})
 return save(BASE/'step7_uncertainty_fusion',df,sets,fold,'手順7：不確実性重み付き融合','意味テキスト特徴と話者相対4特徴を別モデルで学習し、Temperature scaling後に固定重み、回答別Entropy重み、内側Brier重み、低自由度メタ分類器を比較した。','確率が高いことと正解が対応しているか、動的融合が固定重みより未知被験者へ再現するかを確認する。')
def main():
 df=load();stage=sys.argv[1] if len(sys.argv)>1 else 'all'
 if stage in ('all','5'):print('STEP5',flush=True);step5(df)
 if stage in ('all','6'):print('STEP6',flush=True);step6(df)
 if stage in ('all','7'):print('STEP7',flush=True);step7(df)
 print('DONE',flush=True)
if __name__=='__main__':main()
