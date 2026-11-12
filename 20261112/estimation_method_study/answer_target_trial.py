"""Auxiliary Q-only comparison. NEVER substitute these AI content labels for person P."""
from foundation_engine import *
from semantic_trial import SemanticData


class QData(SemanticData):
    def inputs(self,train,family):
        return np.c_[self.Q,super().inputs(train,family)]


def main():
    d=QData();y=d.y;oldengine=Evaluator(d,y);helper=FoundationEngine();pfn=helper.models['tabpfn35fast_class']
    families=['difficulty','semantic','semantic_audio'];rows=[];audits=[];start=time.monotonic()
    json_new('answer_target/protocol.json',dict(target='Q: existing unreviewed AI answer-content labels, NOT person score P',
        families=families,question_ID_in_all_inputs=True,
        labels_edited=False,grade_rationale_in_input=False,models=['fixedLR','nestedLR','TabPFN3.5Fast4'],
        selection='LR C and class weight chosen by training-subject LOPO answer MacroF1',
        warning='Auxiliary reproduction of AI labels only; does not establish human understanding or independent grading reliability. No aggregation to person P.'))
    for scope in ['old20_to_new8','old20_LOPO','all28_LOPO']:
        for fold,(train,test) in enumerate(d.splits(scope)):
            tr=d.rows(train);te=d.rows(test)
            for family in families:
                config=oldengine.choose(train,family)
                for method,c in [('fixed_lr',0),('nested_lr',config)]:
                    p=oldengine.prob(train,test,family,c)
                    for i,pp in zip(te,p):rows.append(dict(scope=scope,family=family,method=method,
                        participant_id=d.ids[d.who[i]],question_id=f'q{d.q[i]+1}',cohort=d.cohort[d.who[i]],
                        truth=LABELS[y[i]],predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
                x=d.matrix(train,family);pfn.fit(x[tr],y[tr])
                for i in te:
                    pp=np.zeros(3);pp[np.asarray(pfn.classes_,int)]=pfn.predict_proba(x[[i]])[0]
                    rows.append(dict(scope=scope,family=family,method='tabpfn35fast_class',
                        participant_id=d.ids[d.who[i]],question_id=f'q{d.q[i]+1}',cohort=d.cohort[d.who[i]],
                        truth=LABELS[y[i]],predicted=LABELS[pp.argmax()],p_low=pp[0],p_mid=pp[1],p_high=pp[2]))
                audits.append(dict(scope=scope,fold=fold,family=family,LR_config=config,
                    train_people=';'.join(d.ids[p] for p in train),test_people=';'.join(d.ids[p] for p in test)))
            if (fold+1)%7==0 or scope=='old20_to_new8':print('Auxiliary Q',scope,fold+1,'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.DataFrame(rows);summary=[]
    for key,z in f.groupby(['scope','family','method']):summary.append(dict(zip(['scope','family','method'],key),
        **metric([LABELS.index(a) for a in z.truth],[LABELS.index(a) for a in z.predicted])))
    csv_new('answer_target/predictions.csv',rows);csv_new('answer_target/metrics.csv',summary)
    csv_new('answer_target/choices.csv',audits)
    json_new('answer_target/validation.json',dict(seconds=time.monotonic()-start,
        main_person_label_unchanged=True,subject_grouped=True,network_attempts=helper.network_attempts,
        independent_human_validation=False))
    print(pd.DataFrame(summary).query("scope=='old20_to_new8'").to_string(index=False),flush=True)


if __name__=='__main__':main()
