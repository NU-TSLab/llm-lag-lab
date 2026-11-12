"""All saved methods, strong historical controls, and paired individual changes."""
from research import *
from scipy.stats import binomtest,spearmanr,wilcoxon
from sklearn.metrics import cohen_kappa_score


def bh(p):
    p=np.asarray(p,float);order=np.argsort(p);q=np.empty(len(p));vals=p[order]*len(p)/np.arange(1,len(p)+1)
    q[order]=np.minimum.accumulate(vals[::-1])[::-1].clip(0,1);return q


def collect():
    tables=[]
    specifications=[('main','main/predictions.csv',['method','family','stage']),
      ('foundation','foundation/predictions.csv',['method','family']),
      ('posterior','posterior/predictions.csv',['method','family','stage']),
      ('semantic','semantic/predictions.csv',['method','family','stage']),
      ('ssl','ssl/predictions.csv',['method','family','stage']),
      ('controls','controls/predictions.csv',['method','view']),
      ('recipes','recipes/predictions.csv',['method','family']),
      ('stacking','stacking/predictions.csv',['method']),
      ('selection','selection/predictions.csv',['selection']),
      ('foundation_nested','foundation_nested/predictions.csv',['selection'])]
    for section,path,keys in specifications:
        f=pd.read_csv(OUT/path)
        f['variant']=section+':'+f[keys].astype(str).agg(':'.join,axis=1)
        f['section']=section
        tables.append(f[['scope','section','variant','participant_id','truth','predicted']])
    f=pd.concat(tables,ignore_index=True)
    assert not f.duplicated(['scope','variant','participant_id']).any()
    return f


def main():
    d=FollowData();f=collect();metric_rows=[];comparison=[];individual=[];rng=np.random.default_rng(2026111208)
    csv_new('comparisons/all_predictions.csv',f)
    for (scope,variant),z in f.groupby(['scope','variant']):
        y=np.array([LABELS.index(x) for x in z.truth]);p=np.array([LABELS.index(x) for x in z.predicted]);m=metric(y,p)
        m.update(ordinal_class_mae=float(abs(p-y).mean()),severe_errors=int((abs(p-y)==2).sum()),
            quadratic_kappa=float(cohen_kappa_score(y,p,labels=[0,1,2],weights='quadratic')))
        metric_rows.append(dict(scope=scope,variant=variant,**m))
    csv_new('comparisons/all_metrics.csv',metric_rows)
    refs=['main:legacy_answer_lr:text:fixed','main:legacy_answer_lr:fusion:fixed',
          'main:lr_mean:fusion:nested','controls:lr_person_weight1:raw_run']
    for scope,group in f.groupby('scope'):
        ids=sorted(group.participant_id.unique());cohorts=np.array([d.cohort[d.people[p]] for p in ids]);weights=np.zeros((10000,len(ids)))
        for cohort in set(cohorts):
            ix=np.flatnonzero(cohorts==cohort);weights[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=10000)
        for ref in refs:
            a=group[group.variant==ref].set_index('participant_id').reindex(ids)
            assert not a.truth.isna().any()
            correct_a=(a.predicted==a.truth).to_numpy()
            for variant,z in group.groupby('variant'):
                b=z.set_index('participant_id').reindex(ids);assert a.truth.equals(b.truth)
                correct_b=(b.predicted==b.truth).to_numpy();gain=correct_b.astype(float)-correct_a
                improved=int((~correct_a&correct_b).sum());harmed=int((correct_a&~correct_b).sum())
                delta=weights@gain/len(ids)
                p=float(binomtest(improved,improved+harmed,.5).pvalue) if improved+harmed else 1.
                comparison.append(dict(scope=scope,reference=ref,variant=variant,n=len(ids),
                    reference_correct=int(correct_a.sum()),new_correct=int(correct_b.sum()),
                    improved=improved,harmed=harmed,accuracy_difference=float(gain.mean()),
                    bootstrap_low=float(np.quantile(delta,.025)),bootstrap_high=float(np.quantile(delta,.975)),mcnemar_p=p))
                if ref=='main:legacy_answer_lr:text:fixed':
                    for pid,ca,cb in zip(ids,correct_a,correct_b):individual.append(dict(scope=scope,variant=variant,
                        participant_id=pid,truth=a.loc[pid,'truth'],text_prediction=a.loc[pid,'predicted'],
                        new_prediction=b.loc[pid,'predicted'],status='maintained' if ca and cb else 'rescued' if cb else 'harmed' if ca else 'still_wrong'))
    paired=pd.DataFrame(comparison)
    paired['bh_q']=np.nan
    for _,ix in paired.groupby(['scope','reference']).groups.items():paired.loc[ix,'bh_q']=bh(paired.loc[ix,'mcnemar_p'])
    csv_new('comparisons/paired_vs_controls.csv',paired);csv_new('comparisons/person_changes_vs_original_text.csv',individual)
    # Identical strengthened text vs audio-added input, not a weak control chosen afterward.
    audio_pairs=[]
    for section,methods in [('main',[(m,st) for m in ['legacy_answer_lr','lr_mean','spline_gam','quadratic','bag_kernel','matched_kernel','svc_mean','ridge_score','gp_score']
                                    for st in (['fixed'] if m=='legacy_answer_lr' else ['fixed','nested'])]),
                            ('foundation',[(m,None) for m in ['tabpfn35fast_class','tabpfn35fast_score','tabiclv2_score']])]:
        for method,stage in methods:
            left=f'{section}:{method}:text'+(':'+stage if stage else '')
            right=f'{section}:{method}:fusion'+(':'+stage if stage else '')
            for scope in f.scope.unique():
                a=f[(f.scope==scope)&(f.variant==left)].set_index('participant_id');b=f[(f.scope==scope)&(f.variant==right)].set_index('participant_id').reindex(a.index)
                ca=a.truth.eq(a.predicted);cb=b.truth.eq(b.predicted)
                audio_pairs.append(dict(scope=scope,section=section,method=method,stage=stage,text_correct=int(ca.sum()),fusion_correct=int(cb.sum()),
                    rescued=int((~ca&cb).sum()),harmed=int((ca&~cb).sum())))
    csv_new('comparisons/within_method_audio_effect.csv',audio_pairs)
    # Predictive score accuracy and direction of errors, separate from three-class accuracy.
    score_rows=[]
    for section,path in [('main','main/predictions.csv'),('foundation','foundation/predictions.csv')]:
        z=pd.read_csv(OUT/path)
        if 'stage' not in z:z['stage']='fixed'
        for key,block in z.groupby(['scope','family','method','stage']):
            if block.score.notna().all():
                err=block.score-block.actual_score
                score_rows.append(dict(section=section,**dict(zip(['scope','family','method','stage'],key)),
                    mae=float(abs(err).mean()),rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),
                    boundary_distance_mean=float(np.minimum(abs(block.score-36),abs(block.score-56)).mean()),
                    within_four_points_of_boundary=int((np.minimum(abs(block.score-36),abs(block.score-56))<=4).sum())))
    csv_new('comparisons/score_error_analysis.csv',score_rows)
    # Descriptive speaker-content entanglement of frozen representations.
    embedding=np.load(OUT/'ssl/recording_embeddings.npz')['embeddings'];aa=embedding[d.g['aidx']];bb=embedding[d.g['nidx']]
    aa=aa/np.linalg.norm(aa,axis=1,keepdims=True);bb=bb/np.linalg.norm(bb,axis=1,keepdims=True)
    baseline=np.array([bb[d.person_rows[p][0]] for p in range(28)]);similarity=aa@baseline.T
    speaker=[]
    for person in range(28):
        ix=d.person_rows[person];own=similarity[ix,person].mean();other=np.median(similarity[ix][:,[p for p in range(28) if p!=person]],axis=1).mean()
        speaker.append(dict(participant_id=d.ids[person],cohort=d.cohort[person],own_baseline_cosine=own,other_baseline_median_cosine=other,difference=own-other))
    csv_new('diagnostics/ssl_speaker_similarity.csv',speaker)
    values=np.array([r['difference'] for r in speaker]);test=wilcoxon(values,alternative='greater')
    json_new('diagnostics/ssl_speaker_similarity_summary.json',dict(n_people=28,median_difference=float(np.median(values)),
        positive_people=int((values>0).sum()),wilcoxon_one_sided_p=float(test.pvalue),
        warning='Descriptive speaker-similarity diagnosis; same baseline content/session also contributes. Not proof that speaker identity causes prediction error.'))
    json_new('comparisons/validation.json',dict(n_variants=int(f.variant.nunique()),all_paired_subjects_matched=True,
        bootstrap_samples=10000,bootstrap_unit='participant, cohort-stratified when both cohorts present',
        multiple_testing='BH separately within scope/reference; exploratory reference statistics only',
        caveat='Intervals condition on saved predictions, not full retraining or previous model/VAD search.'))
    print('Compared',f.variant.nunique(),'variants',flush=True)


if __name__=='__main__':main()
