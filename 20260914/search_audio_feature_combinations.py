from pathlib import Path
from itertools import combinations
from collections import Counter
import json, warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

ROOT = Path('/home/ts-lab/LLM/LLM_Main')
OUT = ROOT/'20260914'/'audio_feature_combination_search'
ANS = ROOT/'20260911'/'audio_inputs_feature_analysis'/'answer_features_120.csv'
NOR = ROOT/'20260911'/'audio_inputs_feature_analysis'/'normal_features_20.csv'
LABEL_ORDER = ['低','中','高']
YMAP = {'低':0,'中':1,'高':2}

EXACT_EXCLUDE = {'question_number','sample_rate_analysis','transcript_characters','transcript_available',
                 'speech_threshold_rms','dc_offset'}
TEXT_PATTERNS = ('transcript_', 'filler_', 'uncertainty_', 'explanation_', 'causal_',
                 'conclusion_', 'self_correction_', 'morph_')
UNRELIABLE_PATTERNS = ('hnr_autocorrelation_', 'formant_f1_', 'formant_f2_', 'formant_f3_')

def metrics(y, p):
    return {'accuracy':float(accuracy_score(y,p)),
            'balanced_accuracy':float(balanced_accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),
            'confusion_matrix':confusion_matrix(y,p,labels=[0,1,2]).tolist()}

def load_data():
    a=pd.read_csv(ANS); n=pd.read_csv(NOR)
    score=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','クラスタ':'label'})
    common=[]
    for c in a.columns:
        if c not in n.columns or c in EXACT_EXCLUDE: continue
        if any(x in c for x in TEXT_PATTERNS+UNRELIABLE_PATTERNS): continue
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(n[c]): common.append(c)
    am=a.groupby('participant_id')[common].mean(); ad=a.groupby('participant_id')[common].median(); nm=n.set_index('participant_id')[common]
    ids=score.participant_id.tolist(); y=score.label.map(YMAP).to_numpy()
    mats={
      '回答6件の平均':am.loc[ids].copy(),
      '回答6件の中央値':ad.loc[ids].copy(),
      '回答平均－通常音声':(am.loc[ids]-nm.loc[ids]).copy(),
    }
    comb=pd.concat([am.loc[ids].add_prefix('answer__'),(am.loc[ids]-nm.loc[ids]).add_prefix('delta__')],axis=1)
    mats['回答平均＋通常音声との差']=comb
    return ids,y,mats,common

def prep_rank(Xtr,ytr,Xte,k):
    imp=SimpleImputer(strategy='median'); A=imp.fit_transform(Xtr); B=imp.transform(Xte)
    finite=np.isfinite(A).all(axis=0); var=np.nanvar(A,axis=0)>1e-12; keep=finite&var
    A=A[:,keep]; B=B[:,keep]; names=np.asarray(Xtr.columns)[keep]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); scores=f_classif(A,ytr)[0]
    scores=np.nan_to_num(scores,nan=-np.inf,posinf=1e99,neginf=-np.inf)
    order=np.argsort(-scores,kind='stable')[:min(k,len(scores))]
    sc=RobustScaler(); A=sc.fit_transform(A[:,order]); B=sc.transform(B[:,order])
    return A,B,names[order].tolist()

def fit_predict(kind,param,A,y,B):
    if kind=='logistic':
        m=LogisticRegression(C=param,class_weight='balanced',solver='liblinear',max_iter=3000,random_state=0)
        m.fit(A,y); return m.predict(B)
    if kind=='linear_svm':
        m=SVC(C=param,kernel='linear',class_weight='balanced',random_state=0)
        m.fit(A,y); return m.predict(B)
    m=Ridge(alpha=param); m.fit(A,y); return np.clip(np.rint(m.predict(B)),0,2).astype(int)

MODELS=[(m,p) for m in ('logistic','linear_svm','ordinal_ridge') for p in (.1,1.,10.)]
KS=[1,2,3,5,7,10]

def inner_choose(X,y,outer_train):
    best=None
    for k in KS:
      prepared=[]
      for v in outer_train:
          tr=[i for i in outer_train if i!=v]
          A,B,_=prep_rank(X.iloc[tr],y[tr],X.iloc[[v]],k)
          prepared.append((tr,A,B,v))
      for kind,param in MODELS:
        true=[]; pred=[]
        for tr,A,B,v in prepared:
          with warnings.catch_warnings():
            warnings.simplefilter('ignore'); pred.extend(fit_predict(kind,param,A,y[tr],B))
          true.append(y[v])
        m=metrics(true,pred)
        key=(m['macro_f1'],m['accuracy'],-k,kind=='logistic',-param)
        if best is None or key>best[0]: best=(key,k,kind,param,m)
    return best[1:]

def nested_one(X,y):
    ps=[]; folds=[]
    for test in range(len(y)):
        tr=[i for i in range(len(y)) if i!=test]
        k,kind,param,im=inner_choose(X,y,tr)
        A,B,names=prep_rank(X.iloc[tr],y[tr],X.iloc[[test]],k)
        p=int(fit_predict(kind,param,A,y[tr],B)[0]); ps.append(p)
        folds.append({'test_index':test,'k':k,'model':kind,'parameter':param,'selected_features':';'.join(names),
                      'inner_macro_f1':im['macro_f1'],'true':int(y[test]),'pred':p})
    return np.array(ps),folds

def nested_select_rep(mats,y):
    pred=[]; rows=[]
    for test in range(len(y)):
      tr=[i for i in range(len(y)) if i!=test]; candidates=[]
      for rn,X in mats.items():
        k,kind,param,im=inner_choose(X,y,tr)
        candidates.append((im['macro_f1'],im['accuracy'],-k,rn,k,kind,param))
      _,_,_,rn,k,kind,param=max(candidates)
      X=mats[rn]; A,B,names=prep_rank(X.iloc[tr],y[tr],X.iloc[[test]],k)
      p=int(fit_predict(kind,param,A,y[tr],B)[0]); pred.append(p)
      rows.append({'test_index':test,'representation':rn,'k':k,'model':kind,'parameter':param,
                   'selected_features':';'.join(names),'true':int(y[test]),'pred':p})
    return np.array(pred),rows

def exploratory_beam(X,y,max_k=10,beam_width=30):
    # Deliberately exploratory: rank and subset evaluation both see all 20 labels.
    imp=SimpleImputer(strategy='median'); A=imp.fit_transform(X)
    var=np.nanvar(A,axis=0)>1e-12; A=A[:,var]; names=np.asarray(X.columns)[var]
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); fs=f_classif(A,y)[0]
    order=np.argsort(-np.nan_to_num(fs,nan=-np.inf))[:60]
    A=A[:,order]; names=names[order]; sc=RobustScaler(); A=sc.fit_transform(A)
    cache={}
    def ev(sub):
      key=tuple(sub)
      if key in cache:return cache[key]
      pp=[]
      for t in range(len(y)):
        tr=np.arange(len(y))!=t
        pp.append(fit_predict('logistic',1.,A[tr][:,sub],y[tr],A[[t]][:,sub])[0])
      mm=metrics(y,pp); cache[key]=(mm,np.array(pp)); return cache[key]
    beam=[]; records=[]
    for k in range(1,max_k+1):
      cand=[(j,) for j in range(len(names))] if k==1 else [tuple(sorted(s+(j,))) for s in beam for j in range(len(names)) if j not in s]
      cand=list(dict.fromkeys(cand)); scored=[]
      for s in cand:
        mm,_=ev(s); scored.append((mm['accuracy'],mm['macro_f1'],-len(s),s))
      scored.sort(reverse=True); beam=[z[3] for z in scored[:beam_width]]
      b=beam[0]; mm,_=ev(b); records.append({'k':k,**mm,'features':';'.join(names[list(b)])})
    best=max(records,key=lambda z:(z['accuracy'],z['macro_f1'],-z['k']))
    sub=tuple(np.where(np.isin(names,best['features'].split(';')))[0]); mm,pp=ev(sub)
    return pd.DataFrame(records),best,pp

def main():
    OUT.mkdir(parents=True,exist_ok=True); ids,y,mats,features=load_data()
    summaries=[]; allfold=[]; preds=pd.DataFrame({'participant_id':ids,'true_label':[LABEL_ORDER[i] for i in y]})
    for rn,X in mats.items():
      p,fold=nested_one(X,y); mm=metrics(y,p); summaries.append({'method':rn,**{k:v for k,v in mm.items() if k!='confusion_matrix'},'confusion_matrix':json.dumps(mm['confusion_matrix'],ensure_ascii=False)})
      preds[rn]=[LABEL_ORDER[i] for i in p]
      for z in fold: z['representation']=rn; z['evaluation_type']='fixed_representation'; z['participant_id']=ids[z['test_index']]
      allfold.extend(fold)
    p,fold=nested_select_rep(mats,y); mm=metrics(y,p); summaries.append({'method':'内側LOPOで表現も選択',**{k:v for k,v in mm.items() if k!='confusion_matrix'},'confusion_matrix':json.dumps(mm['confusion_matrix'],ensure_ascii=False)})
    preds['内側LOPOで表現も選択']=[LABEL_ORDER[i] for i in p]
    for z in fold: z['evaluation_type']='nested_representation_selection'; z['participant_id']=ids[z['test_index']]
    allfold.extend(fold)
    # One explicitly optimization-biased search, on the best fixed representation by nested macro-F1.
    best_rep=max(summaries[:-1],key=lambda z:(z['macro_f1'],z['accuracy']))['method']
    beam,best,ep=exploratory_beam(mats[best_rep],y)
    beam.to_csv(OUT/'exploratory_beam_search_by_k.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(summaries).to_csv(OUT/'nested_lopo_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(allfold).to_csv(OUT/'nested_lopo_fold_details.csv',index=False,encoding='utf-8-sig')
    preds.to_csv(OUT/'participant_predictions.csv',index=False,encoding='utf-8-sig')
    freq=Counter()
    for z in allfold:
      if z.get('representation')==best_rep and z.get('evaluation_type')=='fixed_representation':
        freq.update(z['selected_features'].split(';'))
    pd.DataFrame(freq.most_common(),columns=['feature','selected_outer_folds']).to_csv(OUT/'feature_selection_stability.csv',index=False,encoding='utf-8-sig')
    meta={'n_participants':20,'n_answers':120,'usable_acoustic_features':len(features),'best_nested_fixed_representation':best_rep,
          'exploratory_best':best,'artificial_augmentation_used':False,
          'exclusion_reason':'文字起こし由来列、定数・処理用列、既報で測定不安定だったHNR/フォルマント近似を除外'}
    (OUT/'results.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False)); print('exploratory',best)

if __name__=='__main__': main()
