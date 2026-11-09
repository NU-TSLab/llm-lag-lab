"""Separate the added activity-duration effect from adding question-ID one-hot inputs."""
from common import *
from participant_target_control import ParticipantEvaluator

class VolumeData(Data):
    def inputs(self,train,family):
        if family=='fusion_activity_no_qid':return super().inputs(train,'question_fusion_activity')[:,6:]
        if family=='fusion_temporal5_no_qid':return super().inputs(train,'question_fusion_temporal5')[:,6:]
        if family=='audio_activity_no_qid':return super().inputs(train,'question_fusion_activity')[:,8:]
        if family=='audio_temporal5_no_qid':return super().inputs(train,'question_fusion_temporal5')[:,8:]
        raise ValueError(family)

def main():
    rows=[];choices=[];families=['fusion_activity_no_qid','fusion_temporal5_no_qid','audio_activity_no_qid','audio_temporal5_no_qid']
    for target in ['participant','answer_content']:
        d=VolumeData();ev=ParticipantEvaluator(d) if target=='participant' else Evaluator(d,d.y)
        for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
            for nested in [False,True]:
                rr,cc=ev.evaluate_person(scope,families,nested) if target=='participant' else ev.evaluate(scope,families,nested)
                for r in rr:r['target']=target
                for r in cc:r['target']=target
                rows+=rr;choices+=cc
        print('no-qid activity complete',target,flush=True)
    frame=pd.DataFrame(rows);summary=[]
    for key,z in frame.groupby(['target','scope','stage','family']):summary.append(dict(zip(['target','scope','stage','family'],key),**metric([LABELS.index(x) for x in z.truth],[LABELS.index(x) for x in z.predicted])))
    csv_new('no_qid_activity/predictions.csv',frame);csv_new('no_qid_activity/metrics.csv',summary);csv_new('no_qid_activity/choices.csv',choices)
    print(pd.DataFrame(summary).query("scope=='old20_to_new8'")[['target','stage','family','correct','n','macro_f1']].to_string(index=False))
if __name__=='__main__':main()
