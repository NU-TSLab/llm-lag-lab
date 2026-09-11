from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
import joblib

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent/'score_correlation_logistic'
LABELS=['低','中','高']

def save(d,name): d.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def bh(p):
    p=np.asarray(p); ix=np.argsort(p); out=np.empty(len(p));out[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return out

def rank(train,features):
    g=train.groupby('participant_id')[features+['score']].mean()
    corr=g[features].corrwith(g.score,method='spearman').abs().dropna().sort_values(ascending=False,kind='stable')
    selected=[]
    for f in corr.index:
        if not selected or all(abs(g[f].corr(g[c],method='spearman'))<.90 for c in selected): selected.append(f)
        if len(selected)==10: break
    return selected

def fit(train,cols):
    model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1.0,max_iter=2000,solver='lbfgs'))
    model.fit(train[cols],train.label)
    return model

def inner(train,features):
    scores=np.zeros((10,2))
    for pid in sorted(train.participant_id.unique()):
        tr=train[train.participant_id!=pid];te=train[train.participant_id==pid];cols=rank(tr,features)
        for k in range(1,11):
            model=fit(tr,cols[:k]); prob=model.predict_proba(te[cols[:k]])
            pred=model.classes_[np.argmax(prob.mean(axis=0))]
            scores[k-1,0]+=int(pred==te.label.iloc[0])
            scores[k-1,1]+=np.mean(model.classes_[prob.argmax(axis=1)]==te.label.to_numpy())
    # Participant correctness first, then answer accuracy, then fewer features.
    best=max(range(10),key=lambda i:(scores[i,0],scores[i,1],-i))+1
    return best,scores

def metric(y,p):
    return dict(accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),macro_f1=f1_score(y,p,labels=LABELS,average='macro',zero_division=0),confusion_matrix=confusion_matrix(y,p,labels=LABELS).tolist())

def main():
    OUT.mkdir(exist_ok=True)
    a=pd.read_csv(ROOT/'20260911/audio_inputs_feature_analysis/answer_features_120.csv')
    s=pd.read_csv(ROOT/'score.csv',encoding='cp932').rename(columns={'参加者ID':'participant_id','テスト点数':'score','クラスタ':'label'})
    assert s.participant_id.is_unique and set(s.participant_id)==set(a.participant_id)
    d=a.merge(s,on='participant_id',validate='many_to_one')
    excluded={'question_number','sample_rate_analysis','transcript_available','transcript_characters','transcript_chars_per_total_second','transcript_chars_per_speech_second','score','dc_offset','speech_threshold_rms'}
    features=[c for c in d.select_dtypes('number').columns if c not in excluded and not c.startswith(('hnr_autocorrelation','formant_'))]
    # HNR/LPC legacy frame alignment issues documented in the preceding extraction report.
    g=d.groupby('participant_id')[features+['score']].mean()
    rows=[]
    for c in features:
        z=g[[c,'score']].dropna()
        if len(z)<4 or z[c].nunique()<2: continue
        r,p=spearmanr(z[c],z.score);rp,pp=pearsonr(z[c],z.score)
        rows.append(dict(feature=c,spearman_rho=r,spearman_p=p,pearson_r=rp,pearson_p=pp,n_participants=len(z)))
    correlations=pd.DataFrame(rows);correlations['bh_fdr_q']=bh(correlations.spearman_p);correlations['abs_rho']=correlations.spearman_rho.abs()
    correlations=correlations.sort_values('abs_rho',ascending=False);save(correlations,'participant_score_correlations.csv')
    save(g.reset_index(),'participant_mean_features_and_score.csv')
    predictions=[];folds=[];fixed={k:[] for k in range(1,11)}
    for number,pid in enumerate(sorted(d.participant_id.unique()),1):
        train=d[d.participant_id!=pid];test=d[d.participant_id==pid]
        k,sc=inner(train,features);cols=rank(train,features)
        for kk in range(1,11):
            model=fit(train,cols[:kk]);probs=model.predict_proba(test[cols[:kk]])
            pred=model.classes_[np.argmax(probs.mean(axis=0))];fixed[kk].append((test.label.iloc[0],pred))
            if kk==k:
                for (_,r),pr in zip(test.iterrows(),probs):
                    entry=dict(response_id=r.response_id,participant_id=pid,question_id=r.question_id,true_label=r.label,score=r.score,k=k,predicted_label=model.classes_[pr.argmax()],participant_predicted_label=pred)
                    entry.update({f'prob_{label}':float(pr[list(model.classes_).index(label)]) for label in LABELS})
                    predictions.append(entry)
        folds.append(dict(participant_id=pid,k=k,features=cols[:k],inner_correct=sc[k-1,0],inner_participants=19))
        print(f'outer {number}/20 k={k}',flush=True)
    pred=pd.DataFrame(predictions);save(pred,'nested_lopo_answer_predictions_120.csv')
    participant=pred.groupby('participant_id').agg(true_label=('true_label','first'),predicted_label=('participant_predicted_label','first'),score=('score','first'),k=('k','first')).reset_index()
    save(participant,'nested_lopo_participant_predictions_20.csv')
    results=dict(answer=metric(pred.true_label,pred.predicted_label),participant=metric(participant.true_label,participant.predicted_label),majority_participant_accuracy=float(s.label.value_counts().max()/len(s)),n_features_considered=len(features))
    # CI resamples participants, preserving the six-answer clusters.
    rng=np.random.default_rng(20260911)
    participant_correct=(participant.true_label==participant.predicted_label).to_numpy(float)
    answer_correct=pred.assign(correct=pred.true_label==pred.predicted_label).groupby('participant_id').correct.mean().to_numpy()
    ix=rng.integers(0,20,size=(10000,20))
    results['participant']['bootstrap_95ci']=np.quantile(participant_correct[ix].mean(axis=1),[.025,.975]).tolist()
    results['answer']['participant_cluster_bootstrap_95ci']=np.quantile(answer_correct[ix].mean(axis=1),[.025,.975]).tolist()
    save(pd.DataFrame([dict(k=k,**{key:value for key,value in metric(*zip(*vals)).items() if key!='confusion_matrix'}) for k,vals in fixed.items()]),'fixed_k_exploratory_comparison.csv')
    finalk,sc=inner(d,features);selected=rank(d,features)[:finalk];model=fit(d,selected)
    joblib.dump(dict(model=model,features=selected,labels=LABELS,feature_definition='20260911 ASCOE-compatible; jitter_frame_period_proxy'),OUT/'final_logistic_model.joblib')
    save(correlations[correlations.feature.isin(selected)],'final_selected_features.csv')
    results['final_model']={'k':finalk,'features':selected,'note':'All 20 participants used for deployment fit; performance is nested held-out evaluation, not training fit.'}
    (OUT/'outer_fold_selections.json').write_text(json.dumps(folds,ensure_ascii=False,indent=2))
    (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    for unit in ['answer','participant']:
        cm=pd.DataFrame(results[unit]['confusion_matrix'],columns=LABELS,index=pd.Index(LABELS,name='true_label'))
        cm.to_csv(OUT/f'{unit}_confusion_matrix.csv',encoding='utf-8-sig')
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    warnings.filterwarnings('ignore',category=RuntimeWarning)
    main()
