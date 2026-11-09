from study import *

def main():
    agg=pd.read_csv(OUT/'aggregation/predictions.csv');unit=pd.read_csv(OUT/'unit/predictions.csv');pool=pd.read_csv(OUT/'pooling/predictions.csv')
    specs=[('baseline_text',agg[(agg.family=='text')&(agg.method=='confidence')&~agg.calibrated]),
      ('baseline_fusion',agg[(agg.family=='fusion')&(agg.method=='confidence')&~agg.calibrated]),
      ('fusion_uniform',agg[(agg.family=='fusion')&(agg.method=='uniform')&~agg.calibrated]),
      ('fusion_cap025',agg[(agg.family=='fusion')&(agg.method=='cap025')&~agg.calibrated]),
      ('fusion_postT',agg[(agg.family=='fusion')&(agg.method=='post_person_temperature')]),
      ('fusion_selected',agg[(agg.family=='fusion')&(agg.method=='selected')]),
      ('text_selected',agg[(agg.family=='text')&(agg.method=='selected')]),
      ('fusion_activity',agg[(agg.family=='fusion_activity')&(agg.method=='confidence')&~agg.calibrated]),
      ('person_mean_fusion',unit[(unit.family=='fusion')&(unit.representation=='person_mean')&(unit.stage=='nested')]),
      ('person_mean_text',unit[(unit.family=='text')&(unit.representation=='person_mean')&(unit.stage=='nested')]),
      ('mean_logits_fusion',pool[(pool.family=='fusion')&(pool.method=='mean_logits')])]
    frames={name:f.set_index(['scope','participant_id']) for name,f in specs};pairs=[('baseline_text','baseline_fusion'),('baseline_fusion','fusion_uniform'),('baseline_fusion','fusion_cap025'),('baseline_fusion','person_mean_fusion'),('person_mean_text','person_mean_fusion'),('baseline_text','person_mean_fusion'),('text_selected','fusion_selected'),('baseline_text','fusion_activity'),('baseline_fusion','mean_logits_fusion')]
    rng=np.random.default_rng(2026110912);summary=[];cases=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for left,right in pairs:
            a=frames[left].loc[scope].sort_index();b=frames[right].loc[scope].reindex(a.index);assert (a.truth==b.truth).all()
            ca=(a.predicted==a.truth).to_numpy();cb=(b.predicted==b.truth).to_numpy();delta=cb.astype(float)-ca.astype(float);weight=np.zeros((20000,len(a)),int)
            cohorts=a.cohort.fillna('unknown').to_numpy() if 'cohort' in a else np.repeat('unknown',len(a))
            for cohort in set(cohorts):
                ix=np.flatnonzero(cohorts==cohort);weight[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=20000)
            boot=weight@delta/len(a)
            summary.append(dict(scope=scope,left=left,right=right,n_people=len(a),left_correct=int(ca.sum()),right_correct=int(cb.sum()),rescued=int((~ca&cb).sum()),harmed=int((ca&~cb).sum()),accuracy_change=float(delta.mean()),bootstrap_low=float(np.quantile(boot,.025)),bootstrap_high=float(np.quantile(boot,.975))))
            for i,pid in enumerate(a.index):cases.append(dict(scope=scope,left=left,right=right,participant_id=pid,truth=a.iloc[i].truth,left_prediction=a.iloc[i].predicted,right_prediction=b.iloc[i].predicted,outcome='rescued' if not ca[i] and cb[i] else 'harmed' if ca[i] and not cb[i] else 'both_correct' if ca[i] else 'both_wrong'))
    csv_new('paired/comparisons.csv',summary);csv_new('paired/people.csv',cases)
    # Explicitly contrast against the stronger unchanged text-confidence baseline, too.
    external=pd.read_csv(OUT/'external_subsets/metrics.csv');out=[]
    for family,method in [('fusion','selected'),('fusion_activity','selected'),('fusion_activity','confidence')]:
        current=external[(external.family==family)&(external.method==method)].set_index('iteration')
        for reference in ['confidence','selected']:
            baseline=external[(external.family=='text')&(external.method==reference)].set_index('iteration');diff=current.accuracy-baseline.accuracy
            out.append(dict(family=family,method=method,text_reference=reference,n_subsets=len(diff),mean_delta=float(diff.mean()),n_better=int((diff>0).sum()),n_equal=int((diff==0).sum()),n_worse=int((diff<0).sum())))
    csv_new('external_subsets/paired_benchmarks.csv',out)
    print(pd.DataFrame(summary).query("scope=='old20_to_new8'")[['left','right','left_correct','right_correct','rescued','harmed','bootstrap_low','bootstrap_high']].to_string(index=False))
    print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':main()
