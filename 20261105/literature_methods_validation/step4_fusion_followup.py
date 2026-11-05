"""Recheck feasibility after the audio classifier changes; exploratory follow-up.
Only old20 out-of-fold labels select a constant late-fusion weight for new8.
No all28 post-hoc weight is presented as a held-out accuracy.
"""
from common import *
from step1_probability_feasibility import feasible
O=OUT/'step4/fusion_followup';O.mkdir(exist_ok=True)
def paired(scope):
    t=pd.read_csv(OUT/'step2/predictions.csv');t=t[(t.scope==scope)&(t.method=='text')].set_index('participant_id').sort_index()
    aa=pd.read_csv(OUT/'step4/predictions.csv');aa=aa[(aa.scope==scope)&(aa.method=='TabICL_audio_original')].set_index('participant_id').reindex(t.index)
    assert (t.truth==aa.truth).all()
    return t,aa,t[['p_low','p_mid','p_high']].to_numpy(),aa[['p_low','p_mid','p_high']].to_numpy()
def main():
    intervals=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        t,aa,pt,pa=paired(scope)
        for (pid,row),p,q in zip(t.iterrows(),pt,pa):
            f=feasible(p,q,list(LABELS).index(row.truth))
            intervals.append(dict(scope=scope,participant_id=pid,truth=row.truth,text_prediction=row.predicted,
                new_audio_prediction=aa.loc[pid,'predicted'],mix_possible=f is not None,
                w_lower=f[0] if f else np.nan,w_upper=f[1] if f else np.nan,
                diagnostic_only=True))
    d=pd.DataFrame(intervals);save(d,O/'new_audio_feasible_intervals.csv')
    save(d.groupby('scope').agg(n=('participant_id','size'),oracle_mix_possible=('mix_possible','sum')).reset_index(),O/'feasibility_summary.csv')
    old,_,pt,pa=paired('old20_LOPO');candidates=[]
    for w in [0.,.25,.5,.75,1.]:candidates.append(dict(weight=w,**metrics(old.truth,(1-w)*pt+w*pa)))
    best=max(candidates,key=lambda z:(z['correct'],z['macro_f1'],-z['weight']));save(candidates,O/'old20_training_oof_weight_candidates.csv')
    t,aa,pt,pa=paired('old20_to_new8');p=(1-best['weight'])*pt+best['weight']*pa
    rows=[]
    for (pid,z),pp in zip(t.iterrows(),p):rows.append(dict(scope='old20_to_new8',method='training_selected_cross_unit_late_fusion',
        participant_id=pid,cohort='new8',truth=z.truth,predicted=LABELS[pp.argmax()],
        p_low=pp[0],p_mid=pp[1],p_high=pp[2],audio_weight=best['weight']))
    save(rows,O/'new8_predictions.csv');save(summarize(pd.DataFrame(rows)),O/'metrics.csv')
    new_intervals=d[d.scope=='old20_to_new8'];lo=float(new_intervals.w_lower.max());hi=float(new_intervals.w_upper.min())
    dump(dict(selected_audio_weight=best['weight'],selection='old20 OOF Accuracy, MacroF1, smaller audio weight',
        new8_all_people_common_feasible_interval=[lo,hi] if lo<=hi else None,
        text='existing answer-level LR + probability-weighted six-answer aggregation',
        audio='TabICLv2 on participant-first mean audio3 table',
        status='follow-up motivated by already inspected results; exploratory, not independent confirmation',
        no_new8_labels_in_weight_selection=True),O/'protocol.json')
    print('oracle diagnostic');print(d.groupby('scope').mix_possible.sum())
    print('selected weight',best['weight']);print(summarize(pd.DataFrame(rows)).to_string(index=False))
if __name__=='__main__':main()
