"""Analytic diagnostic, NOT a deployable oracle predictor or early-fusion bound."""
from common import *
O=OUT/'step1';O.mkdir(exist_ok=True)
def feasible(pt,pa,c):
    lo,hi=0.,1.
    for j in range(3):
        if j==c:continue
        b=pt[c]-pt[j];s=(pa[c]-pa[j])-b
        if abs(s)<1e-14:
            if b < -1e-12:return None
        elif s>0:lo=max(lo,-b/s)
        else:hi=min(hi,-b/s)
    if lo>hi+1e-12:return None
    lo=max(0.,lo);hi=min(1.,hi)
    if lo>hi:return None
    # Resolve isolated ties according to np.argmax, rather than inequality alone.
    test=[lo,hi,(lo+hi)/2,np.nextafter(lo,hi),np.nextafter(hi,lo)]
    valid=[w for w in test if 0<=w<=1 and np.argmax((1-w)*pt+w*pa)==c]
    return (lo,hi,float(valid[len(valid)//2])) if valid else None
def main():
    assert feasible(np.array([.60,.35,.05]),np.array([.05,.35,.60]),1) is not None
    assert feasible(np.array([.70,.05,.25]),np.array([.20,.10,.70]),1) is None
    assert feasible(np.array([1.,0,0]),np.array([0.,0,1.]),0) is not None
    assert feasible(np.array([1.,0,0]),np.array([0.,0,1.]),1) is None
    source=ROOT/'20261105/selective_audio_gate/participant_predictions.csv'
    x=pd.read_csv(source);records=[]
    temps=pd.read_csv(ROOT/'20261105/selective_audio_gate/calibration_and_late_weights.csv')
    for scope,z in x.groupby('scope',sort=False):
        t=z[z.method=='text'].set_index('participant_id');aa=z[z.method=='audio'].set_index('participant_id').reindex(t.index)
        for calibration in ['raw','training_only_temperature']:
            for pid,row in t.iterrows():
                pt=row[['p_low','p_mid','p_high']].to_numpy(float);pa=aa.loc[pid,['p_low','p_mid','p_high']].to_numpy(float)
                if calibration!='raw':
                    cc=temps[(temps.scope==scope)&((temps.heldout==pid) if scope!='old20_to_new8' else True)].iloc[0]
                    for pp,T in [(pt,cc.text_T),(pa,cc.audio_T)]:
                        pp[:]=np.exp(np.log(np.maximum(pp,1e-12))/T);pp[:]/=pp.sum()
                c=list(LABELS).index(row.truth);f=feasible(pt,pa,c)
                # Dense grid independently checks the analytic result away from microscopic intervals.
                w=np.linspace(0,1,10001);ok=((1-w[:,None])*pt+w[:,None]*pa).argmax(1)==c
                assert f is not None or not ok.any()
                if f and f[1]-f[0]>0.00011:assert ok.any()
                records.append(dict(scope=scope,calibration=calibration,participant_id=pid,cohort=row.cohort,truth=row.truth,
                    text_predicted=LABELS[pt.argmax()],audio_predicted=LABELS[pa.argmax()],text_correct=pt.argmax()==c,
                    audio_correct=pa.argmax()==c,mix_possible=f is not None,
                    w_lower=f[0] if f else np.nan,w_upper=f[1] if f else np.nan,witness_w=f[2] if f else np.nan,
                    interval_width=f[1]-f[0] if f else 0,
                    diagnostic_only=True))
    d=pd.DataFrame(records);save(d,O/'feasible_intervals.csv')
    s=d.groupby(['scope','calibration']).agg(n=('participant_id','size'),text_correct=('text_correct','sum'),
        audio_correct=('audio_correct','sum'),oracle_mix_possible=('mix_possible','sum')).reset_index()
    s['potential_rescue']=s.oracle_mix_possible-s.text_correct;s['impossible']=s.n-s.oracle_mix_possible
    save(s,O/'summary.csv');dump(dict(source_sha256=a.m.sha256(source),dense_grid_checks_passed=True,
        synthetic_unit_tests_passed=True,oracle_uses_true_label=True,not_early_fusion_bound=True,not_deployable_accuracy=True),O/'validation.json')
    print(s.to_string(index=False))
if __name__=='__main__':main()
