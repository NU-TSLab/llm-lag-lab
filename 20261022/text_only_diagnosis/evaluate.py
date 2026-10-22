"""保存特徴を固定してテキスト単独評価・分布診断を実施。新8名での調整なし。"""
from pathlib import Path
import sys,json,re
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'20261019/comprehension_models'))
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from model_utils import AUDIO,TEXT,LABELS,classifier,probabilities,aggregate,transform,sha256
src=ROOT/'20261022/text_audio_comparison'
oldpath=ROOT/'20261019/comprehension_models/artifacts/training_features_120.csv'
old=pd.read_csv(oldpath);new=pd.read_csv(src/'input_features_48.csv')
scores=pd.read_csv(src/'ground_truth.csv').rename(columns={'参加者ID':'participant_id','テスト点数':'test_score','クラスタ':'true_label'})
assert set(old.participant_id).isdisjoint(new.participant_id)
assert len(old)==120 and old.participant_id.nunique()==20 and len(new)==48
inputs=[oldpath,src/'input_features_48.csv',src/'ground_truth.csv',src/'participant_predictions.csv']
hashes={str(p):sha256(p) for p in inputs}
def save(d,name):d.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def fixed_rule(d):
    r=d.groupby('participant_id')[TEXT].mean().reset_index()
    r['language_score']=(.7*r.sentence_score+.3*r.vocabulary_score).clip(0,3)
    r['predicted_label']=np.where(r.language_score<=1.6,'低',np.where(r.language_score<=1.7,'中','高'))
    return r
# 従来の50%基準と同じ判定か確認。
oldrule=fixed_rule(old).merge(old[['participant_id','true_label']].drop_duplicates(),on='participant_id')
assert int(oldrule.predicted_label.eq(oldrule.true_label).sum())==10
save(oldrule,'historical_rule_reproduction.csv')
rule=fixed_rule(new).merge(scores,on='participant_id',validate='one_to_one');rule['mode']='text_rule'
rule['correct']=rule.predicted_label.eq(rule.true_label)
save(rule,'text_rule_predictions.csv')
# テキスト単独分類器は既存モデルを上書きせず、元20名だけで新規作成。
pipe=classifier().fit(old[TEXT].to_numpy(),old.true_label)
joblib.dump(dict(pipeline=pipe,features=TEXT,training_participants=sorted(old.participant_id.unique()),
    note='固定C=0.1。新8名で条件選択しない。テキスト抽出不一致のため暫定評価'),OUT/'text_only_fixed_lr.joblib')
prob=probabilities(pipe,new[TEXT].to_numpy());ap=[];pp=[]
for i,r in new.iterrows():ap.append(dict(participant_id=r.participant_id,question_id=r.question_id,
    predicted_label=LABELS[prob[i].argmax()],**{'prob_'+z:float(prob[i,j]) for j,z in enumerate(LABELS)}))
for pid,g in new.groupby('participant_id'):
    p=aggregate(prob[g.index]);pp.append(dict(mode='text_lr',participant_id=pid,predicted_label=LABELS[p.argmax()],
        **{'prob_'+z:float(p[j]) for j,z in enumerate(LABELS)}))
lr=pd.DataFrame(pp).merge(scores,on='participant_id',validate='one_to_one');lr['correct']=lr.predicted_label.eq(lr.true_label)
save(pd.DataFrame(ap),'text_lr_answer_predictions.csv');save(lr,'text_lr_participant_predictions.csv')
previous=pd.read_csv(src/'participant_predictions.csv')
allp=pd.concat([previous,rule,lr],ignore_index=True)
save(allp,'all_participant_predictions.csv')
metrics=[]
for mode,g in allp.groupby('mode',sort=False):
    cm=confusion_matrix(g.true_label,g.predicted_label,labels=LABELS)
    metrics.append(dict(mode=mode,accuracy=float(accuracy_score(g.true_label,g.predicted_label)),
        correct=int(g.correct.sum()),n=8,macro_f1_3class=float(f1_score(g.true_label,g.predicted_label,labels=LABELS,average='macro',zero_division=0)),
        low_recall=float(cm[0,0]/cm[0].sum()),middle_recall=float(cm[1,1]/cm[1].sum()),high_recall=None,confusion_matrix=cm.tolist()))
comp=scores.copy()
for mode,g in allp.groupby('mode'):comp=comp.merge(g[['participant_id','predicted_label']].rename(columns={'predicted_label':mode}),on='participant_id')
save(comp,'participant_comparison.csv')
bundle=joblib.load(ROOT/'20261019/comprehension_models/artifacts/audio_model.joblib')
dis=[]
for stage,ox,nx,features in [('raw',old[TEXT+AUDIO].to_numpy(),new[TEXT+AUDIO].to_numpy(),TEXT+AUDIO),
                           ('corrected_audio',transform(old,bundle['preprocessor'],'audio'),transform(new,bundle['preprocessor'],'audio'),AUDIO)]:
    for j,f in enumerate(features):
        lo,hi=np.min(ox[:,j]),np.max(ox[:,j])
        dis.append(dict(stage=stage,feature=f,old_min=float(lo),old_max=float(hi),old_median=float(np.median(ox[:,j])),new_min=float(np.min(nx[:,j])),new_max=float(np.max(nx[:,j])),new_median=float(np.median(nx[:,j])),new_outside_old_range=int(((nx[:,j]<lo)|(nx[:,j]>hi)).sum()),total=48))
save(pd.DataFrame(dis),'feature_distribution.csv')
merged=new.merge(pd.read_csv(src/'answer_predictions.csv').pivot(index=['participant_id','question_id'],columns='mode',values='diagnostic_label').reset_index(),on=['participant_id','question_id'])
merged['nonanswer_phrase_flag']=merged.transcription.str.contains(r'わから|わかん|分から|分かりません|分かん|覚えて|忘れ',regex=True)
save(merged[merged.nonanswer_phrase_flag][['participant_id','question_id','transcription',*TEXT,*AUDIO,'audio','text_audio']],'nonanswer_phrase_diagnostics.csv')
# 学習・評価の文字起こし長の差（意味の正確さの代用ではない）。
originaltext=pd.read_csv(ROOT/'20260810/best_model_predictions_all_120_answers.csv')
lengths=dict(old_chars_median=float(originaltext.corrected_transcription.str.len().median()),new_chars_median=float(new.transcription.str.len().median()),nonanswer_phrase_count=int(merged.nonanswer_phrase_flag.sum()),nonanswer_phrase_audio_high=int((merged.nonanswer_phrase_flag & merged.audio.eq('高')).sum()))
assert all(sha256(p)==h for p,h in hashes.items())
info=dict(metrics=metrics,input_hashes=hashes,retrained_existing_models=False,new_text_lr_trained_on='元20名・120回答のみ',new8_used_for_training_or_tuning=False,prior_text_features_frozen=True,text_pipeline_drift_unresolved=True,length_diagnostics=lengths)
(OUT/'evaluation.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(info['metrics'],ensure_ascii=False,indent=2));print(comp.to_string(index=False));print(pd.DataFrame(dis).to_string(index=False));print(lengths)
