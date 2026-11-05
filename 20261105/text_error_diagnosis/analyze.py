"""Diagnose saved text errors. Refit identical frozen folds only for logit attribution.
No parameter selection, no new labeling, no source/result edits or external services.
"""
from pathlib import Path
import sys,os,json,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent;SRC=R/'20261105/question_mixed_holdout'
s=importlib.util.spec_from_file_location('mixed_diagnostic_source',SRC/'run.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
L=['低','中','高'];P=['p_low','p_mid','p_high']
def save(z,n):pd.DataFrame(z).to_csv(O/(n+'.csv'),index=False,encoding='utf-8-sig')
def main():
    q.a.r.init();g=q.a.r.G;v,_=q.a.r.features(q.a.WIN);base=g['d'].copy()
    for j,f in enumerate(q.a.r.F):base[f]=v[g['aidx'],j];base['normal_'+f]=v[g['nidx'],j]
    ratings=pd.read_csv(R/'20261023/oral_answer_content_audit/content_ratings_168.csv')
    pred=pd.read_csv(SRC/'answer_predictions.csv');pt=pd.read_csv(SRC/'participant_predictions.csv')
    keep=['participant_LOPO','mixed_pooled'];pred=pred[pred.scheme.isin(keep)].copy();pt=pt[(pt.scheme.isin(keep))&(pt.aggregation=='weighted')].copy()
    features=base[['participant_id','question_id','sentence_score','vocabulary_score',*q.a.r.F,*['normal_'+f for f in q.a.r.F]]]
    answer=pred.merge(features,on=['participant_id','question_id'],validate='many_to_one').merge(ratings,on=['participant_id','question_id','cohort'],validate='many_to_one')
    summary=[];confusions=[];transitions=[]
    for (scope,scheme),d in answer.groupby(['scope','scheme'],sort=False):
        for target in ['truth','content_label']:
            for model,z in d.groupby('model',sort=False):
                cm=confusion_matrix(z[target],z.predicted,labels=L)
                summary.append(dict(unit='answer',scope=scope,scheme=scheme,target=target,model=model,n=len(z),correct=int(np.trace(cm)),accuracy=np.trace(cm)/len(z),macro_f1=f1_score(z[target],z.predicted,labels=L,average='macro',zero_division=0),cm=json.dumps(cm.tolist())))
            text=d[d.model=='text'].set_index(['participant_id','question_id'])
            for model in ['audio1','fusion1','audio3_relative','fusion3_relative']:
                other=d[d.model==model].set_index(['participant_id','question_id']).reindex(text.index)
                for key in text.index:
                    a=text.loc[key];b=other.loc[key];before=a.predicted==a[target];after=b.predicted==a[target]
                    transitions.append(dict(unit='answer',scope=scope,scheme=scheme,target=target,model=model,participant_id=key[0],question_id=key[1],truth=a[target],text=a.predicted,alternative=b.predicted,text_correct=before,alternative_correct=after,change=int(after)-int(before)))
        z=d[d.model=='text'];confusions.append(dict(scope=scope,scheme=scheme,n=len(z),participant_content_agree=int((z.truth==z.content_label).sum()),text_wrong_person=int((z.predicted!=z.truth).sum()),text_wrong_person_but_correct_content=int(((z.predicted!=z.truth)&(z.predicted==z.content_label)).sum()),review_required=int(z.review.sum())))
    for (scope,scheme),d in pt.groupby(['scope','scheme'],sort=False):
        for model,z in d.groupby('model',sort=False):
            cm=confusion_matrix(z.truth,z.predicted,labels=L);summary.append(dict(unit='participant',scope=scope,scheme=scheme,target='truth',model=model,n=len(z),correct=int(np.trace(cm)),accuracy=np.trace(cm)/len(z),macro_f1=f1_score(z.truth,z.predicted,labels=L,average='macro',zero_division=0),cm=json.dumps(cm.tolist())))
        text=d[d.model=='text'].set_index('participant_id')
        for model in ['audio1','fusion1','audio3_relative','fusion3_relative']:
            other=d[d.model==model].set_index('participant_id').reindex(text.index)
            for pid,a in text.iterrows():
                b=other.loc[pid];before=a.predicted==a.truth;after=b.predicted==a.truth
                transitions.append(dict(unit='participant',scope=scope,scheme=scheme,target='truth',model=model,participant_id=pid,question_id='',truth=a.truth,text=a.predicted,alternative=b.predicted,text_correct=before,alternative_correct=after,change=int(after)-int(before)))
    trans=pd.DataFrame(transitions);save(summary,'metrics_by_target');save(confusions,'label_mismatch');save(trans,'all_transitions')
    save(trans.groupby(['unit','scope','scheme','target','model']).agg(n=('change','size'),text_errors=('text_correct',lambda x:int((~x).sum())),rescued=('change',lambda x:int((x==1).sum())),harmed=('change',lambda x:int((x==-1).sum())),remaining_text_errors=('change',lambda x:0)).drop(columns='remaining_text_errors').reset_index(),'rescue_harm_counts')
    # Exactly reproduce text pipeline coefficients and standardized logit contributions.
    contributions=[];neutral=[];maxerr=0.
    for scope,ids in [('old20',g['old']),('all28',g['ids'])]:
        for scheme in keep:
            for fold,tr,te in q.folds(ids,scheme):
                xt=g['text'];clf=q.a.m.classifier().fit(xt[tr],g['y'][tr]);pp=q.a.m.probabilities(clf,xt[te]);z=clf[:-1].transform(xt[te]);classes=list(clf.classes_)
                saved=pred[(pred.scope==scope)&(pred.scheme==scheme)&(pred.model=='text')].set_index(['participant_id','question_id'])
                for i,p,x in zip(te,pp,z):
                    old=saved.loc[(g['who'][i],g['q'][i]),P].to_numpy(float);maxerr=max(maxerr,float(abs(old-p).max()));assert np.allclose(old,p,atol=1e-10)
                    yy=g['y'][i];yp=L[p.argmax()];iy=classes.index(yy);ip=classes.index(yp)
                    dc=clf[-1].coef_[ip]-clf[-1].coef_[iy];inter=clf[-1].intercept_[ip]-clf[-1].intercept_[iy];parts=dc*x
                    assert np.allclose(parts.sum()+inter,np.log(p[L.index(yp)]/p[L.index(yy)]))
                    contributions.append(dict(scope=scope,scheme=scheme,fold=fold+1,participant_id=g['who'][i],question_id=g['q'][i],truth=yy,predicted=yp,sentence_score=xt[i,0],vocabulary_score=xt[i,1],sentence_standardized=x[0],vocabulary_standardized=x[1],sentence_logit_contribution=parts[0],vocabulary_logit_contribution=parts[1],intercept_difference=inter,logit_pred_minus_truth=parts.sum()+inter))
    save(contributions,'text_logit_contributions')
    fusion_support=[]
    for scope,ids_scope in [('old20',g['old']),('all28',g['ids'])]:
        for scheme in keep:
            tx=pt[(pt.scope==scope)&(pt.scheme==scheme)&(pt.model=='text')].set_index('participant_id')
            for fold,tr,te in q.folds(ids_scope,scheme):
                for modelname in ['fusion1','fusion3_relative']:
                    xa=v[g['aidx']].copy();nn=v[g['nidx']]
                    if modelname=='fusion1':xa=xa[:,[1]];fn=['continuous_speech_mean_seconds']
                    else:
                        xa=(xa-nn)/(abs(nn)+np.maximum(np.median(abs(nn[tr]),axis=0)*.1,.001))
                        for qq in q.QUESTION:xa[g['q']==qq]-=np.median(xa[tr[g['q'][tr]==qq]],axis=0)
                        fn=q.a.r.F
                    xx=np.c_[g['text'],xa];clf=q.a.m.classifier().fit(xx[tr],g['y'][tr]);zz=clf[:-1].transform(xx[te]);pp=q.a.m.probabilities(clf,xx[te]);classes=list(clf.classes_)
                    saved=pred[(pred.scope==scope)&(pred.scheme==scheme)&(pred.model==modelname)].set_index(['participant_id','question_id'])
                    for i,x,p in zip(te,zz,pp):
                        pid=g['who'][i];qq=g['q'][i];old=saved.loc[(pid,qq),P].to_numpy(float);assert np.allclose(old,p,atol=1e-10)
                        ir=classes.index(tx.loc[pid,'truth']);ib=classes.index(tx.loc[pid,'predicted']);dc=clf[-1].coef_[ir]-clf[-1].coef_[ib];inter=clf[-1].intercept_[ir]-clf[-1].intercept_[ib];vals=dc*x
                        for j,name in enumerate(['sentence_score','vocabulary_score',*fn]):fusion_support.append(dict(scope=scope,scheme=scheme,model=modelname,participant_id=pid,question_id=qq,truth=tx.loc[pid,'truth'],text_participant_prediction=tx.loc[pid,'predicted'],feature=name,processed_value=xx[i,j],standardized_value=x[j],logit_support_true_vs_textclass=vals[j],coefficient_difference=dc[j],intercept_support=inter))
    save(fusion_support,'fusion_feature_support')
    # Exact answer contributions to participant-level aggregated probability margin.
    supports=[];cases=[]
    for (scope,scheme),d in pt.groupby(['scope','scheme']):
        t=d[d.model=='text'].set_index('participant_id')
        for pid,row in t.iterrows():
            az=answer[(answer.scope==scope)&(answer.scheme==scheme)&(answer.model=='text')&(answer.participant_id==pid)].copy().sort_values('question_id')
            p=az[P].to_numpy();ps=np.sort(p,axis=1);w=np.maximum(ps[:,-1]-ps[:,-2],.05);w/=w.sum();margin=w*(p[:,L.index(row.predicted)]-p[:,L.index(row.truth)])
            assert np.allclose(margin.sum(),row[P[L.index(row.predicted)]]-row[P[L.index(row.truth)]])
            for arow,ww,mm in zip(az.itertuples(),w,margin):supports.append(dict(scope=scope,scheme=scheme,participant_id=pid,question_id=arow.question_id,participant_truth=row.truth,participant_predicted=row.predicted,answer_predicted=arow.predicted,content_label=arow.content_label,review=arow.review,normalized_weight=ww,probability_margin_contribution=mm,reason=arow.reason))
            if row.predicted==row.truth:continue
            zs=d[d.participant_id==pid].set_index('model');top=az.iloc[int(np.argmax(margin))]
            cases.append(dict(scope=scope,scheme=scheme,participant_id=pid,truth=row.truth,text=row.predicted,audio1=zs.loc['audio1','predicted'],fusion1=zs.loc['fusion1','predicted'],audio3=zs.loc['audio3_relative','predicted'],fusion3=zs.loc['fusion3_relative','predicted'],text_probability_margin=float(row[P[L.index(row.predicted)]]-row[P[L.index(row.truth)]]),dominant_question=top.question_id,dominant_content_label=top.content_label,dominant_content_reason=top.reason,mean_sentence=az.sentence_score.mean(),mean_vocabulary=az.vocabulary_score.mean(),content_low=int((az.content_label=='低').sum()),content_middle=int((az.content_label=='中').sum()),content_high=int((az.content_label=='高').sum())))
    save(supports,'participant_answer_margin_support');save(cases,'participant_text_errors')
    # Full answer-case table for both targets; ratings are provisional, never used in fitting.
    texts=answer[answer.model=='text'].copy()
    for model in ['audio1','fusion1','audio3_relative','fusion3_relative']:
        z=answer[answer.model==model][['scope','scheme','participant_id','question_id','predicted']].rename(columns={'predicted':model})
        texts=texts.merge(z,on=['scope','scheme','participant_id','question_id'],validate='one_to_one')
    texts=texts.merge(pd.DataFrame(contributions),on=['scope','scheme','participant_id','question_id','truth','predicted','sentence_score','vocabulary_score'],validate='one_to_one')
    texts['text_wrong_person']=texts.predicted!=texts.truth;texts['text_wrong_content']=texts.predicted!=texts.content_label
    save(texts,'answer_case_table');save(texts[texts.text_wrong_person],'answer_text_errors_personlabel');save(texts[texts.text_wrong_content],'answer_text_errors_contentlabel')
    # Minimal participant-ID anonymized answer text cache, only cited cases; no remote calls.
    ids=json.loads((R/'20261022/onset_fluency_validation/private/id_map.json').read_text())
    old=pd.read_csv(R/'20261006/answer_content_validation/answer_ratings_120.csv');textmap={(ids[r.participant_id],r.question_id):r.answer_text for r in old.itertuples()}
    for raw,pid in ids.items():
        for qq in q.QUESTION:
            path=R/'20261019/comprehension_models/transcriptions/session1/text'/f'{raw}_{qq}.txt'
            if path.exists():textmap[(pid,qq)]=path.read_text().strip()
    selected=[('P004','q1'),('P008','q1'),('P025','q6'),('P028','q5'),('P023','q1'),('P024','q2'),('P001','q1'),('P008','q6')]
    z=texts[(texts.scope=='all28')&(texts.scheme=='mixed_pooled')].set_index(['participant_id','question_id']);examples=[]
    for key in selected:
        row=z.loc[key].to_dict();row.update(participant_id=key[0],question_id=key[1],transcript=textmap.get(key,''));examples.append(row)
    save(examples,'selected_answer_examples')
    (O/'validation.json').write_text(json.dumps(dict(text_probability_max_abs_error=maxerr,attribution='exact linear logit difference for text and exact weighted-probability margin for participants; descriptive not causal',content_labels='existing provisional AI grading, no retraining against content, no new grading',changes_to_originals=False,external_calls=False),ensure_ascii=False,indent=2))
    print(pd.DataFrame(summary)[(pd.DataFrame(summary).scope=='all28')&(pd.DataFrame(summary).scheme=='mixed_pooled')].to_string(index=False))
    print(trans.groupby(['unit','scope','scheme','target','model']).change.agg(lambda x:(int((x==1).sum()),int((x==-1).sum()))).to_string())
if __name__=='__main__':main()
