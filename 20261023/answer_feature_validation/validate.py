"""回答内容ラベルで再学習し、固定した特徴群を比較する探索的検証。"""
from pathlib import Path
import sys,json,itertools
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261022/evidence_based_improvement'))
import compare as base
m=base.m
A=base.AUDIO
spec={'text':([],True),'audio3':(A,False),'fusion3':(A,True)}
for i,f in enumerate(A):
    fs=[x for x in A if x!=f]
    spec[f'audio_drop_{i}']=(fs,False);spec[f'fusion_drop_{i}']=(fs,True)
    spec[f'audio_only_{i}']=([f],False)
spec.update({'audio_time3':([A[1],A[2],'pause_mean'],False),
 'fusion_time3':([A[1],A[2],'pause_mean'],True),
 'audio_plus_pause':(A+['pause_mean'],False),
 'audio_plus_rate_filler':(A+['articulation_rate','filler_rate'],False),
 'fusion_plus_rate_filler':(A+['articulation_rate','filler_rate'],True)})

def fit(tr,te,fs,txt):
    if fs: x,z=base.transform(tr,te,fs)
    else: x,z=np.empty((len(tr),0)),np.empty((len(te),0))
    if txt: x=np.c_[tr[base.TEXT].to_numpy(float),x];z=np.c_[te[base.TEXT].to_numpy(float),z]
    clf=m.classifier().fit(x,tr.label)
    return m.probabilities(clf,z)

d=base.dataset()
extra=pd.read_csv(ROOT/'20261022/temporal_dependency_validation/answer_features_168.csv')
d=d.merge(extra[['participant_id','question_id','articulation_rate','filler_rate']],on=['participant_id','question_id'],validate='one_to_one')
r=pd.read_csv(ROOT/'20261023/oral_answer_content_audit/content_ratings_168.csv')
d=d.merge(r[['participant_id','question_id','content_label','alt_label','review']],on=['participant_id','question_id'],validate='one_to_one')
assert len(d)==168 and d.content_label.notna().all() and d.alt_label.notna().all()
(OUT/'protocol.json').write_text(json.dumps({'features':spec,'classifier':'balanced L2 LR C=0.1','selection':'固定条件の比較。旧20名OOFのMacro-F1、Accuracy順で候補選定。選定後の旧20名値は探索値。','labels':'AI内容採点を学習・評価に使用。別採点案では両方変更。','split':'被験者分離。追加8名は研究内で既視。','baseline':'学習側最多クラス、質問別最多クラス'},ensure_ascii=False,indent=2))
records=[]
for grading,col in [('primary','content_label'),('alternative','alt_label')]:
    data=d.assign(label=d[col])
    for ev,whole in [('old20_LOPO',data[data.cohort=='old20']),('all28_LOPO',data),('old20_to_new8',data)]:
        ids=sorted(whole.participant_id.unique()) if ev!='old20_to_new8' else ['new8']
        for k,pid in enumerate(ids,1):
            tr=whole[whole.participant_id!=pid] if pid!='new8' else whole[whole.cohort=='old20']
            te=whole[whole.participant_id==pid] if pid!='new8' else whole[whole.cohort=='new8']
            assert not set(tr.participant_id)&set(te.participant_id)
            majority=tr.label.value_counts().index[0]
            modes={q:g.label.value_counts().index[0] for q,g in tr.groupby('question_id')}
            for name in ['majority','question_majority',*spec]:
                if name=='majority': pred=[majority]*len(te)
                elif name=='question_majority': pred=[modes[q] for q in te.question_id]
                else:
                    fs,txt=spec[name]; pp=fit(tr,te,fs,txt); pred=[m.LABELS[i] for i in pp.argmax(axis=1)]
                for (_,row),p in zip(te.iterrows(),pred):
                    records.append(dict(grading=grading,evaluation=ev,model=name,participant_id=row.participant_id,question_id=row.question_id,truth=row.label,predicted=p,review=row.review,correct=int(row.label==p)))
            if k%5==0 or k==len(ids):print(grading,ev,k,'/',len(ids),flush=True)
p=pd.DataFrame(records);p.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
summary=[]
for keys,g in p.groupby(['grading','evaluation','model']):
    cm=confusion_matrix(g.truth,g.predicted,labels=m.LABELS)
    summary.append(dict(zip(['grading','evaluation','model'],keys),n=len(g),correct=int(g.correct.sum()),accuracy=g.correct.mean(),macro_f1=f1_score(g.truth,g.predicted,labels=m.LABELS,average='macro',zero_division=0),middle_recall=cm[1,1]/max(1,cm[1].sum()),confusion_matrix=json.dumps(cm.tolist())))
s=pd.DataFrame(summary);s.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
pairs=[]; rng=np.random.default_rng(20261023)
for (grading,ev),g in p.groupby(['grading','evaluation']):
    w=g.pivot(index=['participant_id','question_id'],columns='model',values='correct')
    for reference in ['text','audio3','fusion3']:
        for candidate in w.columns:
            delta=(w[candidate]-w[reference]).groupby(level=0).mean().to_numpy()
            boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1)
            pairs.append(dict(grading=grading,evaluation=ev,reference=reference,candidate=candidate,improved=int(((w[reference]==0)&(w[candidate]==1)).sum()),worsened=int(((w[reference]==1)&(w[candidate]==0)).sum()),delta=delta.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
pd.DataFrame(pairs).to_csv(OUT/'paired_cluster_bootstrap.csv',index=False,encoding='utf-8-sig')
selected=[]
for grading in ['primary','alternative']:
    for family in ['audio','fusion']:
        old=s[(s.grading==grading)&(s.evaluation=='old20_LOPO')&s.model.str.startswith(family)].sort_values(['macro_f1','accuracy','model'],ascending=[False,False,True])
        name=old.iloc[0].model
        new=s[(s.grading==grading)&(s.evaluation=='old20_to_new8')&(s.model==name)].iloc[0]
        selected.append(dict(grading=grading,family=family,selected=name,old_f1=old.iloc[0].macro_f1,new_accuracy=new.accuracy,new_f1=new.macro_f1))
pd.DataFrame(selected).to_csv(OUT/'old20_selected_candidates.csv',index=False,encoding='utf-8-sig')
print(s[(s.grading=='primary')&(s.evaluation=='old20_to_new8')].to_string(index=False),flush=True)
