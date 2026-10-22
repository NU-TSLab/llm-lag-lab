"""人手確認が完了した時刻だけを計算。空欄や質問終了欠落は0にしない。"""
from pathlib import Path
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent
r=pd.read_csv(OUT/'human_review_168.csv').fillna('')
features=pd.read_csv(OUT.parent/'answer_features_168.csv').set_index(['participant_id','question_id'])
rows=[]
for _,a in r.iterrows():
    f=features.loc[(a.participant_id,a.question_id)];errors=[]
    numeric={}
    for key in ['question_end_seconds','first_voice_seconds','first_substantive_answer_seconds']:
        try:numeric[key]=float(a[key]) if str(a[key]).strip() else np.nan
        except ValueError:numeric[key]=np.nan;errors.append(key+':数値ではない')
        if not np.isnan(numeric[key]) and (not np.isfinite(numeric[key]) or numeric[key]<0 or numeric[key]>f.duration):errors.append(key+':録音区間外')
    q,v,c=[numeric[k] for k in ['question_end_seconds','first_voice_seconds','first_substantive_answer_seconds']]
    if np.isfinite(v) and np.isfinite(c) and c<v:errors.append('実質回答が最初の発声より前')
    if np.isfinite(q) and np.isfinite(v) and q>v:errors.append('質問終了前に発声：重なりの個別確認が必要')
    if np.isfinite(q) and np.isfinite(c) and q>c:errors.append('質問終了前に実質回答')
    marked=bool(str(a.reviewer).strip() and str(a.review_date).strip())
    if marked and a.first_voice_type not in ['filler','acknowledgement','answer','nonanswer','other']:errors.append('first_voice_typeの確認が必要')
    has_question=a.question_in_recording in ['yes','external_verified']
    if np.isfinite(q) and not has_question:errors.append('質問終了時刻の根拠が未確認')
    if a.question_in_recording=='external_verified' and not str(a.notes).strip():errors.append('外部記録の同期根拠が必要')
    valid=marked and not errors
    rows.append(dict(participant_id=a.participant_id,question_id=a.question_id,status='error' if errors else ('reviewed' if marked else 'pending'),
        errors=';'.join(errors),question_to_voice=v-q if valid and has_question and np.isfinite(q) and np.isfinite(v) else np.nan,
        question_to_content=c-q if valid and has_question and np.isfinite(q) and np.isfinite(c) else np.nan,
        voice_to_content=c-v if valid and np.isfinite(v) and np.isfinite(c) else np.nan))
d=pd.DataFrame(rows);d.to_csv(OUT/'verified_latency_features.csv',index=False,encoding='utf-8-sig');print(d.status.value_counts().to_string());print('有効な質問→発声潜時',d.question_to_voice.notna().sum())
