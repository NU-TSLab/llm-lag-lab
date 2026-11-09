"""Exact 8-person permutation and score-range/leave-one-person sensitivity; descriptive."""
from common import *
from scipy.stats import rankdata,spearmanr

def rho(x,y):return float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else np.nan

def main():
    frame=pd.read_csv(OUT/'target_alignment/participant_target_profiles.csv');rng=np.random.default_rng(2026110908);rows=[];exact=[]
    for profile in ['primary','technical_strict','core_tolerant','prior_ai']:
        z=frame[frame.profile==profile];added=z[z.cohort=='new8'];old=z[z.cohort=='old20'];matched=old[old.paper_score.between(added.paper_score.min(),added.paper_score.max())]
        for name,part in [('old20_full',old),('old20_score_range_matched',matched),('new8',added)]:
            x=part.paper_score.to_numpy();y=part.content_mean.to_numpy();observed=rho(x,y);boot=[]
            for _ in range(3000):
                ix=rng.integers(0,len(part),len(part))
                if len(set(x[ix]))>1 and len(set(y[ix]))>1:boot.append(rho(x[ix],y[ix]))
            rows.append(dict(profile=profile,scope=name,n_people=len(part),score_min=float(x.min()),score_max=float(x.max()),rho=observed,bootstrap_low=float(np.quantile(boot,.025)),bootstrap_high=float(np.quantile(boot,.975))))
        x=rankdata(added.paper_score.to_numpy());y=rankdata(added.content_mean.to_numpy());x-=x.mean();y-=y.mean();den=np.sqrt((x*x).sum()*(y*y).sum());observed=float(x@y/den)
        perms=np.array(list(itertools.permutations(range(8))));null=x[perms]@y/den;exceed=int((abs(null)>=abs(observed)-1e-12).sum())
        exact.append(dict(profile=profile,n_people=8,n_index_permutations=len(perms),observed_rho=observed,two_sided_exact_p=exceed/len(perms),exceedances=exceed,
           warning='Eight already-explored people, four profiles; not independent replication or proof of population reversal.'))
        print('exact alignment sensitivity',profile,flush=True)
    csv_new('target_alignment/range_matched_correlations.csv',rows);csv_new('target_alignment/new8_exact_permutation.csv',exact)
    print(pd.DataFrame(rows).query("profile=='primary'").to_string(index=False));print(pd.DataFrame(exact)[['profile','observed_rho','two_sided_exact_p']].to_string(index=False))
if __name__=='__main__':main()
