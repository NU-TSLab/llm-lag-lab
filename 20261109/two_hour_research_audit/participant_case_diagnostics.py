"""Where does the original participant decision come from? Fixed-model answer-weight audit."""
from common import *
from participant_target_control import ParticipantEvaluator,aggregate
from volume_without_question_id import VolumeData
from text_length_control import LengthData

class CaseData(VolumeData):
    def inputs(self,train,family):
        if family in ['text','audio','fusion']:return Data.inputs(self,train,family)
        return super().inputs(train,family)

def main():
    d=CaseData();ev=ParticipantEvaluator(d);length=pd.read_csv(OUT/'text_length/input_features.csv');length=d.frame[['participant_id','question_id']].merge(length,on=['participant_id','question_id'],validate='one_to_one');answers=[];persons=[]
    for scope in ['all28_LOPO','old20_to_new8']:
        for train,test in d.splits(scope):
            for family in ['text','audio','fusion','fusion_activity_no_qid']:
                p=ev.prob(train,test,family,0);ix=d.rows(test)
                for person in test:
                    rr=ix[d.who[ix]==person];pr=p[d.who[ix]==person];full=aggregate(pr);truth=ev.py[person];s=np.sort(pr,axis=1);w=np.maximum(s[:,-1]-s[:,-2],.05);w=w/w.sum()
                    omitted=[int(aggregate(np.delete(pr,k,axis=0)).argmax()) for k in range(len(rr))];dominant=int(np.argmax(w));refused=length.noanswer_phrase_present.to_numpy()[rr].astype(bool)
                    persons.append(dict(scope=scope,family=family,participant_id=d.ids[person],cohort=d.cohort[person],truth=LABELS[truth],predicted=LABELS[full.argmax()],correct=int(full.argmax()==truth),
                        max_answer_weight=float(w.max()),dominant_question=f'q{d.q[rr[dominant]]+1}',dominant_has_nonanswer_phrase=bool(refused[dominant]),
                        nonanswer_weight_sum=float(w[refused].sum()),n_nonanswer_phrases=int(refused.sum()),n_answer_votes_matching_person_truth=int((pr.argmax(1)==truth).sum()),
                        n_content_labels_matching_person_truth=int((d.y[rr]==truth).sum()),n_omissions_changing_decision=int(np.sum(np.array(omitted)!=full.argmax())),
                        n_omissions_correct=int(np.sum(np.array(omitted)==truth))))
                    for k,index in enumerate(rr):answers.append(dict(scope=scope,family=family,participant_id=d.ids[person],question_id=f'q{d.q[index]+1}',cohort=d.cohort[person],
                        person_truth=LABELS[truth],content_label=LABELS[d.y[index]],answer_predicted=LABELS[pr[k].argmax()],participant_predicted=LABELS[full.argmax()],weight=float(w[k]),p_low=pr[k,0],p_mid=pr[k,1],p_high=pr[k,2],
                        activity_seconds=float(d.S[index]),internal_ratio=float(d.v[d.g['aidx'][index],2]),nonanswer_phrase=bool(length.noanswer_phrase_present.iloc[index]),
                        prediction_without_this_answer=LABELS[omitted[k]],text=d.frame.iloc[index].transcript_original))
    pp=pd.DataFrame(persons);aa=pd.DataFrame(answers);csv_new('participant/person_diagnostics.csv',pp);csv_new('participant/answer_diagnostics.csv',aa)
    changed=[]
    for scope,z in pp.groupby('scope'):
        base=z[z.family=='text'].set_index('participant_id')
        for family in ['audio','fusion','fusion_activity_no_qid']:
            for r in z[z.family==family].itertuples():
                text=base.loc[r.participant_id];outcome='rescued' if not text.correct and r.correct else 'harmed' if text.correct and not r.correct else 'both_correct' if r.correct else 'both_wrong'
                changed.append(dict(scope=scope,family=family,participant_id=r.participant_id,truth=r.truth,text_predicted=text.predicted,audio_model_predicted=r.predicted,outcome=outcome,
                    n_content_matching=r.n_content_labels_matching_person_truth,n_votes_matching=r.n_answer_votes_matching_person_truth,dominant_question=r.dominant_question,dominant_weight=r.max_answer_weight,dominant_nonanswer=r.dominant_has_nonanswer_phrase,nonanswer_weight_sum=r.nonanswer_weight_sum,n_omissions_changing=r.n_omissions_changing_decision))
    csv_new('participant/changes_vs_text_detailed.csv',changed)
    md_new('participant/重み監査の注意.md','被験者得点ラベルで学習した固定C=.1モデル。6回答確率の最大値と2番目の差（下限.05）で加重平均。1回答除外は学習し直さず集約だけから除いた感度分析。内容ラベルQとの不一致は目標Pが違うため直ちに誤分類とは呼ばない。不明表現は正規表現の検出で、回答全体が無回答だと自動確定したものではない。')
    print(pd.DataFrame(changed).groupby(['scope','family','outcome']).size().to_string())
if __name__=='__main__':main()
