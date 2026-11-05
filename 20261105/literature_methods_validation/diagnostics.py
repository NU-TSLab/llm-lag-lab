"""Descriptives and missingness-only negative control; no new selection using test labels."""
from common import *
from experiment import Experiment
from step3_evaluate import RHYTHM,POSITION
from scipy.stats import spearmanr,mannwhitneyu
import warnings
def bh(frame,column='p'):
    d=frame.copy();d['bh_q']=np.nan;valid=d[column].notna()
    p=d.loc[valid,column].to_numpy();order=np.argsort(p)
    if len(p):
        adjusted=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1)
        d.loc[d.index[valid][order],'bh_q']=adjusted
    return d
def main():
    O=OUT/'step3';e=Experiment()
    r=pd.read_csv(O/'answer_rhythm_features.csv');p=pd.read_csv(O/'answer_position_features.csv')
    d=r.merge(p,on=['participant_id','question_id'],validate='one_to_one')
    scores=pd.read_csv(ROOT/'20261028/cohort_audit/participant_features.csv')[['participant_id','test_score','true_label','cohort']]
    person=d.groupby('participant_id')[RHYTHM+POSITION].mean().reset_index().merge(scores,on='participant_id',validate='one_to_one')
    save(person,O/'participant_new_features.csv');rows=[];shifts=[];availability=[]
    for name,pop in [('old20',person[person.cohort=='old20']),('new8',person[person.cohort=='new8']),('all28',person)]:
        for f in RHYTHM+POSITION:
            z=pop[['test_score',f]].dropna();rho,pv=(spearmanr(z.test_score,z[f]) if len(z)>=5 and z[f].nunique()>1 else (np.nan,np.nan))
            rows.append(dict(scope=name,feature=f,n=len(z),rho=rho,p=pv))
    save(bh(pd.DataFrame(rows)),O/'new_feature_score_correlations.csv')
    low=person[person.cohort=='new8'].test_score.min();high=person[person.cohort=='new8'].test_score.max()
    for name,pop in [('all_scores',person),('common_new8_score_range',person[person.test_score.between(low,high)])]:
        for f in RHYTHM+POSITION:
            old=pop.loc[pop.cohort=='old20',f].dropna();new=pop.loc[pop.cohort=='new8',f].dropna()
            if len(old)<3 or len(new)<3:continue
            u,pv=mannwhitneyu(new,old,alternative='two-sided')
            shifts.append(dict(scope=name,feature=f,n_old=len(old),n_new=len(new),median_old=old.median(),median_new=new.median(),cliffs_delta_new_minus_old=2*u/(len(new)*len(old))-1,p=pv))
    save(bh(pd.DataFrame(shifts)),O/'new_feature_cohort_shift.csv')
    for cohort,z in d.groupby('cohort'):
        for f in RHYTHM+POSITION:availability.append(dict(cohort=cohort,feature=f,n_answers=len(z),observed=int(z[f].notna().sum()),missing=int(z[f].isna().sum()),missing_fraction=float(z[f].isna().mean())))
    save(availability,O/'measurement_availability.csv')
    keys=pd.MultiIndex.from_tuples(list(zip(e.g['who'],e.g['q'])));pp=p.set_index(['participant_id','question_id']).reindex(keys)
    e.extras['relative_all__missing_only']=dict(base='relative_all',values=pp[POSITION].isna().to_numpy(float))
    rows=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        for train,test in splits(e.meta,scope):
            for mode in ['audio','fusion']:
                prob,_=e.infer(train,test,'relative_all__missing_only',mode)
                rows.extend(probrows(scope,mode+'_missingness_only_control',sorted(test),prob,e.meta))
    save(rows,O/'missingness_control_predictions.csv');save(summarize(pd.DataFrame(rows)),O/'missingness_control_metrics.csv')
    dump(dict(correlation='Spearman on person means, min5 complete cases; pooled BH over all reported correlation tests',
        cohort_comparison='Mann-Whitney U, Cliff delta; also restrict old/new to min-max new8 scores; not a causal adjustment',
        missingness_control='same baseline audio3 plus three binary missingness flags, no values of new position features',
        interpretation='Exploratory; failure of control to improve does not validate actual word/pause timing'),O/'diagnostic_protocol.json')
    log('diagnostics done')
if __name__=='__main__':main()
