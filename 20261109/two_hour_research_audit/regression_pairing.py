from common import *

def main():
    frame=pd.read_csv(OUT/'score_regression/predictions.csv');rng=np.random.default_rng(2026110910);rows=[]
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        f=frame[(frame.scope==scope)&(frame.stage=='nested')]
        for left,right in [('text','fusion'),('text','audio_activity'),('training_mean','audio_activity')]:
            a=f[f.family==left].set_index('participant_id');b=f[f.family==right].set_index('participant_id').reindex(a.index)
            assert np.array_equal(a.score,b.score);ea=abs(a.prediction-a.score).to_numpy();eb=abs(b.prediction-b.score).to_numpy();cohorts=a.cohort.to_numpy();weight=np.zeros((20000,len(a)),int)
            for group in set(cohorts):
                ix=np.flatnonzero(cohorts==group);weight[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=20000)
            gain=ea-eb;boot=weight@gain/len(a)
            rows.append(dict(scope=scope,left=left,right=right,n_people=len(a),mae_left=float(ea.mean()),mae_right=float(eb.mean()),mae_reduction=float(gain.mean()),bootstrap_low=float(np.quantile(boot,.025)),bootstrap_high=float(np.quantile(boot,.975))))
    csv_new('score_regression/paired_mae_differences.csv',rows);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
