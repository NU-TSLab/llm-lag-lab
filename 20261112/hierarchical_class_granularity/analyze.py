"""Paired original-three-class comparisons; finer-task metrics remain separate."""
from experiment import *
from scipy.stats import binomtest


def bh(p):
    p=np.asarray(p,float);ix=np.argsort(p);q=np.empty(len(p));raw=p[ix]*len(p)/np.arange(1,len(p)+1)
    q[ix]=np.minimum.accumulate(raw[::-1])[::-1].clip(0,1);return q


def main():
    d=Data();f=pd.read_csv(OUT/'participant_predictions.csv');inner=pd.read_csv(OUT/'inner_scores.csv')
    # Supplemental selection uses only already-saved inner results, never outer correctness.
    selection=[];selection_choices=[]
    for (scope,fold,family,model),z in inner.groupby(['scope','fold','family','model']):
        winner=max(z.to_dict('records'),key=lambda r:(r['macro_f1'],r['balanced_accuracy'],r['accuracy'],
            -len(SPECS[r['spec']][1]),-r['order']))
        p=f[(f.scope==scope)&(f.fold==fold)&(f.family==family)&(f.model==model)&
            (f.spec==winner['spec'])&(f.stage=='C_grid')&np.isclose(f.C,winner['C'])].copy()
        assert len(p)>0
        p['stage']='selected_K_and_C';p['variant']=model+'|select_K_C|'+family+'|original3|selected_K_and_C'
        selection.extend(p.to_dict('records'))
        selection_choices.append(dict(scope=scope,fold=fold,family=family,model=model,spec=winner['spec'],
            C=winner['C'],inner_macro_f1=winner['macro_f1'],inner_accuracy=winner['accuracy']))
    csv_new('supplement/selected_K_choices.csv',selection_choices)
    f=pd.concat([f,pd.DataFrame(selection)],ignore_index=True)
    csv_new('analysis/all_predictions.csv',f)
    allmetrics=[]
    for (scope,variant),z in f.groupby(['scope','variant']):
        r=z.iloc[0];m=metrics([LABELS.index(s) for s in z.truth],[LABELS.index(s) for s in z.predicted])
        extras={}
        if r.stage!='selected_K_and_C':
            fine=metrics(z.truth_fine,z.predicted_fine,int(r.n_classes))
            extras=dict(fine_correct=fine['correct'],fine_accuracy=fine['accuracy'],fine_macro_f1=fine['macro_f1'],fine_cm=fine['cm'])
        allmetrics.append(dict(scope=scope,variant=variant,model=r.model,family=r.family,
            spec='selected_per_training_fold' if r.stage=='selected_K_and_C' else r.spec,
            stage=r.stage,weighting=r.weighting,**m,**extras,auxiliary_score_mae=float(abs(z.expected_score-z.official_score).mean()),
            mapped_fine_argmax_accuracy=float(z.mapped_fine_argmax.eq(z.truth).mean()),
            fine_top_and_coarse_sum_disagree=int(z.mapped_fine_argmax.ne(z.predicted).sum())))
    csv_new('analysis/metrics.csv',allmetrics)
    paired=[];people=[];rng=np.random.default_rng(2026111209)
    for scope,block in f.groupby('scope'):
        ids=sorted(block.participant_id.unique());cohorts=block.groupby('participant_id').cohort.first().reindex(ids)
        weights=np.zeros((20000,len(ids)))
        for cohort in cohorts.unique():
            ix=np.flatnonzero(cohorts.to_numpy()==cohort);weights[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=20000)
        for variant,z in block.groupby('variant'):
            z=z.set_index('participant_id').reindex(ids);r=z.iloc[0]
            refstage='nested' if r.stage in ['nested','selected_K_and_C'] else 'C_grid' if r.stage=='C_grid' else 'fixed'
            ref=block[(block.model==r.model)&(block.family==r.family)&(block.spec=='k3')&
                (block.stage==refstage)&(block.weighting=='original3')]
            if refstage=='C_grid':ref=ref[np.isclose(ref.C,float(r.C))]
            ref=ref.set_index('participant_id').reindex(ids);assert not ref.truth.isna().any() and ref.truth.equals(z.truth)
            ca=ref.truth.eq(ref.predicted).to_numpy();cb=z.truth.eq(z.predicted).to_numpy();delta=cb.astype(float)-ca
            gain=int((~ca&cb).sum());harm=int((ca&~cb).sum());bootstrap=weights@delta/len(ids)
            paired.append(dict(scope=scope,variant=variant,reference=ref.variant.iloc[0],model=r.model,
                family=r.family,spec='selected_per_training_fold' if r.stage=='selected_K_and_C' else r.spec,
                stage=r.stage,weighting=r.weighting,n=len(ids),
                reference_correct=int(ca.sum()),correct=int(cb.sum()),improved=gain,harmed=harm,
                accuracy_difference=float(delta.mean()),bootstrap_low=float(np.quantile(bootstrap,.025)),
                bootstrap_high=float(np.quantile(bootstrap,.975)),
                mcnemar_p=float(binomtest(gain,gain+harm,.5).pvalue) if gain+harm else 1.))
            if r.stage in ['fixed','nested','selected_K_and_C']:
                for pid,a0,b0 in zip(ids,ca,cb):
                    people.append(dict(scope=scope,variant=variant,participant_id=pid,official_score=z.loc[pid,'official_score'],
                        truth=z.loc[pid,'truth'],reference_prediction=ref.loc[pid,'predicted'],prediction=z.loc[pid,'predicted'],
                        status='rescued' if b0 and not a0 else 'harmed' if a0 and not b0 else 'maintained' if b0 else 'still_wrong'))
    paired=pd.DataFrame(paired);paired['bh_q']=np.nan
    for _,ix in paired.groupby(['scope','model','family','stage','weighting']).groups.items():paired.loc[ix,'bh_q']=bh(paired.loc[ix,'mcnemar_p'])
    csv_new('analysis/paired_comparisons.csv',paired);csv_new('analysis/participant_changes.csv',people)
    cases=[];answers=pd.read_csv(OUT/'answer_probabilities.csv')
    for scope in ['all28_LOPO','old20_to_new8']:
        for model in ['nominal','ordinal']:
            base=f[(f.scope==scope)&(f.model==model)&(f.family=='fusion')&(f.spec=='k3')&(f.stage=='fixed')].set_index('participant_id')
            for spec in MAIN:
                z=f[(f.scope==scope)&(f.model==model)&(f.family=='fusion')&(f.spec==spec)&(f.stage=='fixed')].set_index('participant_id')
                fixedw=f[(f.scope==scope)&(f.model==model)&(f.family=='fusion')&(f.spec==spec)&(f.stage=='fixed_reference_weights')].set_index('participant_id')
                for pid,r in z.iterrows():
                    a0=base.loc[pid];b=fixedw.loc[pid];old=a0.predicted==r.truth;new=r.predicted==r.truth
                    aa=answers[(answers.scope==scope)&(answers.variant==a0.variant)&(answers.participant_id==pid)].sort_values('question_id')
                    bb=answers[(answers.scope==scope)&(answers.variant==r.variant)&(answers.participant_id==pid)].sort_values('question_id')
                    assert len(aa)==6 and len(bb)==6
                    cases.append(dict(scope=scope,model=model,spec=spec,participant_id=pid,official_score=r.official_score,
                        truth=r.truth,baseline_prediction=a0.predicted,fine_model_coarse_prediction=r.predicted,
                        using_baseline_answer_weights=b.predicted,mapped_top_fine_class=r.mapped_fine_argmax,
                        original_low=float(a0.p_low),original_mid=float(a0.p_mid),original_high=float(a0.p_high),
                        new_low=float(r.p_low),new_mid=float(r.p_mid),new_high=float(r.p_high),
                        original_max_answer_weight=float(a0.max_answer_weight),new_max_answer_weight=float(r.max_answer_weight),
                        answer_weight_L1_change=float(abs(aa.answer_weight.to_numpy()-bb.answer_weight.to_numpy()).sum()),
                        changed_by_probability_merging=r.predicted!=r.mapped_fine_argmax,
                        status='rescued' if new and not old else 'harmed' if old and not new else 'maintained' if new else 'still_wrong'))
    csv_new('analysis/mechanism_cases.csv',cases)
    perclass=[]
    for (scope,model,family,spec),z in f[(f.stage=='fixed')&(f.weighting=='original3')&f.spec.isin(MAIN)].groupby(['scope','model','family','spec']):
        for truth,b in z.groupby('truth'):
            perclass.append(dict(scope=scope,model=model,family=family,spec=spec,truth=truth,n=len(b),
                coarse_correct=int(b.predicted.eq(b.truth).sum()),fine_correct=int(b.predicted_fine.eq(b.truth_fine).sum()),
                fine_wrong_but_coarse_right=int((b.predicted.eq(b.truth)&b.predicted_fine.ne(b.truth_fine)).sum())))
    csv_new('analysis/per_class_results.csv',perclass)
    # Compare the added fine label target within original score bins; do not call different-K accuracy a gain.
    json_new('analysis/protocol.json',dict(bootstrap_samples=20000,bootstrap_unit='participant; cohort stratified for all28',
        interval='conditional on saved predictions, no full pipeline or previous search adjustment',
        selection_of_K='Supplemental: saved training-person inner scores, original3 F1/BA/accuracy, prefer fewer classes then fixed C order',
        primary='fixed nominal original3 weights; primary comparisons k4 and k5 versus k3, original3 decisions',
        no_final_model_replaced=True))
    print(pd.DataFrame(allmetrics).query("stage in ['fixed','nested','selected_K_and_C'] and family=='fusion'")
        [['scope','model','spec','stage','correct','macro_f1','recall_mid','fine_correct']].to_string(index=False),flush=True)


if __name__=='__main__':main()
