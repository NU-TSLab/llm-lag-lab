"""Compare content-based provisional oral grades with paper proxies/predictions.

No model is retrained here. This reuses old 120 AI grades, adds 48 new AI grades,
and evaluates predictions already generated with participant-held-out folds.
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
PROXY=ROOT/'20261023/oral_answer_paper_proxy'
LABELS=['低','中','高']
SCORE_TO_LABEL={0:'低',1:'中',2:'高'}

def load_ratings():
    ids=json.loads((ROOT/'20261022/onset_fluency_validation/private/id_map.json').read_text())
    old=pd.read_csv(ROOT/'20261006/answer_content_validation/answer_ratings_120.csv')
    assert len(old)==120 and old.response_id.nunique()==120
    old_rows=[]
    for _,r in old.iterrows():
        raw=str(r.participant_id)
        assert raw in ids and re.fullmatch(r'q[1-6]',str(r.question_id))
        old_rows.append(dict(participant_id=ids[raw],question_id=r.question_id,
                             content_score=int(r.content_score),alt_score=int(r.alt_score),
                             review=int(r.review),reason=str(r.reason),
                             transcript_sha256=str(r.text_sha256),
                             grading_source='20261006既存AI暫定採点',cohort='old20'))
    new=pd.read_csv(OUT/'new8_manual_ratings.tsv',sep='\t')
    assert len(new)==48 and new.response_id.nunique()==48
    transcript_dir=ROOT/'20261019/comprehension_models/transcriptions/session1/text'
    new_rows=[]
    for _,r in new.iterrows():
        match=re.fullmatch(r'(.+)_q([1-6])',r.response_id)
        assert match is not None and match.group(1) in ids
        path=transcript_dir/(str(r.response_id)+'.txt')
        assert path.is_file(),path
        data=path.read_bytes()
        assert data.strip(),path
        new_rows.append(dict(participant_id=ids[match.group(1)],question_id='q'+match.group(2),
                             content_score=int(r.content_score),alt_score=int(r.alt_score),
                             review=int(r.review),reason=str(r.reason),
                             transcript_sha256=hashlib.sha256(data).hexdigest(),
                             grading_source='20261023新規AI暫定採点',cohort='new8'))
    ratings=pd.DataFrame(old_rows+new_rows)
    assert len(ratings)==168 and ratings[['participant_id','question_id']].duplicated().sum()==0
    assert ratings.groupby('participant_id').size().eq(6).all()
    assert set(ratings.content_score)=={0,1,2}
    ratings['content_label']=ratings.content_score.map(SCORE_TO_LABEL)
    ratings['alt_label']=ratings.alt_score.map(SCORE_TO_LABEL)
    return ratings

def main():
    ratings=load_ratings()
    ratings.to_csv(OUT/'content_ratings_168.csv',index=False,encoding='utf-8-sig')
    proxy=pd.read_csv(PROXY/'provisional_answer_labels.csv')
    compare=ratings.merge(proxy,on=['participant_id','question_id'],validate='one_to_one')
    compare['paper_content_agree']=np.where(compare.primary_eligible,
                                              compare.content_label.eq(compare.proxy_label),np.nan)
    compare.to_csv(OUT/'paper_vs_content_168.csv',index=False,encoding='utf-8-sig')
    preds=pd.read_csv(PROXY/'answer_predictions_vs_paper_proxy.csv')
    preds=preds.merge(ratings[['participant_id','question_id','content_label','content_score','review']],
                      on=['participant_id','question_id'],validate='many_to_one')
    preds['correct_content']=preds.predicted.eq(preds.content_label)
    preds.to_csv(OUT/'model_predictions_vs_content.csv',index=False,encoding='utf-8-sig')
    metrics=[]
    for (target,ev,model),g in preds.groupby(['training_target','evaluation','model']):
        y=g.content_label.to_numpy();yp=g.predicted.to_numpy()
        cm=confusion_matrix(y,yp,labels=LABELS)
        metrics.append(dict(training_target=target,evaluation=ev,model=model,
                            n_answers=len(g),correct=int(np.trace(cm)),
                            accuracy=float(np.trace(cm)/len(g)),
                            macro_f1=float(f1_score(y,yp,labels=LABELS,average='macro',zero_division=0)),
                            confusion_matrix=json.dumps(cm.tolist()),
                            true_distribution=json.dumps(dict(zip(LABELS,cm.sum(axis=1).tolist())),ensure_ascii=False)))
    pd.DataFrame(metrics).to_csv(OUT/'content_accuracy.csv',index=False,encoding='utf-8-sig')
    eligible=compare[compare.primary_eligible]
    summary=[]
    for name,g in [('all28',eligible),('old20',eligible[eligible.cohort=='old20']),
                   ('new8',eligible[eligible.cohort=='new8'])]:
        cm=confusion_matrix(g.content_label,g.proxy_label,labels=LABELS)
        summary.append(dict(cohort=name,n_answers=len(g),agreement=int(np.trace(cm)),
                            agreement_rate=float(np.trace(cm)/len(g)),
                            confusion_matrix=json.dumps(cm.tolist()),
                            review_required=int(g.review.sum())))
    pd.DataFrame(summary).to_csv(OUT/'paper_content_agreement.csv',index=False,encoding='utf-8-sig')
    print('content distribution',ratings.groupby('cohort').content_label.value_counts().to_dict())
    print('paper vs oral')
    print(pd.DataFrame(summary).to_string(index=False))
    print('model vs oral')
    print(pd.DataFrame(metrics)[['training_target','evaluation','model','n_answers','correct','accuracy','macro_f1']].to_string(index=False))
    print('review flags',int(ratings.review.sum()))

if __name__=='__main__':main()
