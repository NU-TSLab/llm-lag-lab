"""Separate audio values from regularization changes in the auxiliary AI-label result."""
from research import *
from answer_target_trial import QData


def main():
    d=QData();tr=d.rows(d.old);te=d.rows(d.new);y=d.y
    choices=pd.read_csv(OUT/'answer_target/choices.csv').query("scope=='old20_to_new8'").set_index('family')
    selected={family:int(choices.loc[family,'LR_config']) for family in ['semantic','semantic_audio']}
    rows=[];contributions=[];metrics=[];baseline={};full={};models={}
    for family in ['semantic','semantic_audio']:
        x=d.matrix(tuple(d.old),family)
        for config,(c,w) in enumerate(CONFIGS):
            model=classifier(c,w).fit(x[tr],y[tr]);p=model.predict_proba(x[te])
            metrics.append(dict(family=family,config=config,C=c,class_weight=str(w),**metric(y[te],p.argmax(1))))
            for i,pp in zip(te,p):rows.append(dict(participant_id=d.ids[d.who[i]],question_id=f'q{d.q[i]+1}',
                family=family,config=config,C=c,class_weight=str(w),truth=LABELS[y[i]],predicted=LABELS[pp.argmax()],
                p_low=pp[0],p_mid=pp[1],p_high=pp[2],selected_by_old20=config==selected[family]))
            if config==selected[family]:
                models[family]=model
                for i,pp in zip(te,p):
                    (baseline if family=='semantic' else full)[int(i)]=pp
    x=d.matrix(tuple(d.old),'semantic_audio');model=models['semantic_audio'];neutral=x[te].copy();neutral[:,-3:]=0.
    neutral_p=model.predict_proba(neutral);columns=['relative_onset','relative_run','relative_ratio']
    for j,i in enumerate(te):
        truth=int(y[i]);before=int(baseline[int(i)].argmax());after=int(full[int(i)].argmax())
        if truth!=before:rival=before
        else:rival=after if after!=truth else (truth+1)%3
        contrast=model.coef_[truth]-model.coef_[rival]
        terms=contrast[-3:]*x[i,-3:]
        contribution=dict(participant_id=d.ids[d.who[i]],question_id=f'q{d.q[i]+1}',truth=LABELS[truth],
            text_prediction=LABELS[before],fusion_prediction=LABELS[after],audio_neutral_prediction=LABELS[neutral_p[j].argmax()],
            p_true_text=baseline[int(i)][truth],p_true_fusion=full[int(i)][truth],p_true_audio_neutral=neutral_p[j,truth],
            rival=LABELS[rival],audio_logit_sum=float(terms.sum()),
            status='rescued' if before!=truth and after==truth else 'harmed' if before==truth and after!=truth else 'maintained' if after==truth else 'still_wrong')
        contribution.update({name:float(value) for name,value in zip(columns,terms)})
        contributions.append(contribution)
    csv_new('answer_target/matched_config_metrics.csv',metrics);csv_new('answer_target/matched_config_predictions.csv',rows)
    csv_new('answer_target/new8_audio_contributions.csv',contributions)
    json_new('answer_target/diagnostic_protocol.json',dict(selected_config=selected,
        config_table=CONFIGS,reference_for_zero_audio='Training standardized median coordinates in the same fusion model',
        main_target='Unreviewed AI answer-content Q only',
        caveat='Selected text C and fusion C differ. Refit text-only control and within-model neutralization answer different questions. Synthetic zeroing is not a psychological intervention.'))
    print(pd.DataFrame(metrics)[['family','config','C','class_weight','correct','macro_f1']].to_string(index=False))
    print(pd.DataFrame(contributions).groupby('status').size().to_string())


if __name__=='__main__':main()
