"""Participant-cluster uncertainty for Q and matched repeated-split diagnostics."""
from research import *


def main():
    f=pd.read_csv(OUT/'answer_target/predictions.csv');rows=[];rng=np.random.default_rng(2026111211)
    for scope in f.scope.unique():
        for method in ['fixed_lr','nested_lr','tabpfn35fast_class']:
            a=f[(f.scope==scope)&(f.method==method)&(f.family=='semantic')].set_index(['participant_id','question_id'])
            b=f[(f.scope==scope)&(f.method==method)&(f.family=='semantic_audio')].set_index(['participant_id','question_id']).reindex(a.index)
            assert a.truth.equals(b.truth)
            ca=a.truth.eq(a.predicted);cb=b.truth.eq(b.predicted)
            gains=(cb.astype(float)-ca).groupby('participant_id').mean()
            cohort=a.reset_index().groupby('participant_id').cohort.first().reindex(gains.index)
            draws=np.zeros(10000)
            for c in cohort.unique():
                x=gains[cohort==c].to_numpy();weights=rng.multinomial(len(x),np.ones(len(x))/len(x),size=10000)
                draws+=weights@x/len(gains)
            rows.append(dict(scope=scope,method=method,n_people=len(gains),n_answers=len(a),
                text_correct=int(ca.sum()),fusion_correct=int(cb.sum()),rescued_answers=int((~ca&cb).sum()),
                harmed_answers=int((ca&~cb).sum()),people_net_improved=int((gains>0).sum()),
                people_net_harmed=int((gains<0).sum()),accuracy_difference=float(gains.mean()),
                participant_bootstrap_low=float(np.quantile(draws,.025)),participant_bootstrap_high=float(np.quantile(draws,.975))))
    csv_new('comparisons/Q_participant_paired.csv',rows)
    matched=pd.read_csv(OUT/'answer_target/matched_config_metrics.csv')
    a=matched[matched.family=='semantic'].set_index('config');b=matched[matched.family=='semantic_audio'].set_index('config')
    csv_new('comparisons/Q_identical_C_audio_effect.csv',[dict(config=int(i),C=a.loc[i,'C'],class_weight=a.loc[i,'class_weight'],
        text_correct=int(a.loc[i,'correct']),fusion_correct=int(b.loc[i,'correct']),difference=int(b.loc[i,'correct']-a.loc[i,'correct'])) for i in a.index])
    core=pd.read_csv(OUT/'repeated/metrics.csv');foundation=pd.read_csv(OUT/'foundation_repeated/metrics.csv')
    common=sorted(set(core.repeat)&set(foundation.repeat));summaries=[]
    for scope in ['old20','all28']:
        reference=core[(core.scope==scope)&(core.family=='fusion')&(core.method=='legacy_answer_lr')].set_index('repeat').reindex(common)
        for source,table in [('core',core),('foundation',foundation)]:
            for (family,method),z in table[(table.scope==scope)&table.repeat.isin(common)].groupby(['family','method']):
                zz=z.set_index('repeat').reindex(common);delta=zz.accuracy-reference.accuracy
                summaries.append(dict(scope=scope,source=source,family=family,method=method,repeats=len(common),
                    accuracy_mean=float(zz.accuracy.mean()),accuracy_sd=float(zz.accuracy.std()),
                    delta_mean=float(delta.mean()),delta_min=float(delta.min()),delta_max=float(delta.max()),
                    delta_median=float(delta.median()),better_splits=int((delta>1e-10).sum()),
                    equal_splits=int((abs(delta)<1e-10).sum()),worse_splits=int((delta<-1e-10).sum()),
                    macro_f1_mean=float(zz.macro_f1.mean()),mid_recall_mean=float(zz.recall_mid.mean()),
                    macro_f1_delta_mean=float((zz.macro_f1-reference.macro_f1).mean()),
                    macro_f1_better_splits=int(((zz.macro_f1-reference.macro_f1)>1e-10).sum())))
    csv_new('comparisons/repeated_matched_summary.csv',summaries)
    json_new('comparisons/auxiliary_validation.json',dict(matched_repeats=common,
        Q_interval_unit='Participant, resampling all six answers together, stratified by cohort',
        Q_labels='Previously AI-scored, not independently human-validated; separate target from official person P',
        repeat_caveat='Repeated use of the same people; no independent-subject significance test performed',
        interval_caveat='Conditional on saved models/predictions, does not correct selection or AI-label errors'))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':main()
