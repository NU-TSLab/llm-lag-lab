"""Read-only source audit and descriptive score associations; no source updates."""
import analyze as a
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
def main():
    a.r.init();G=a.r.G;vb,_=a.r.features(a.BASE);vw,_=a.r.features(a.WIN)
    rows=[]
    for j,f in enumerate(a.r.F):
        v=vw.copy();v[:,j]=0
        _,p=a.infer(v,'drop_'+f,modes=('audio','fusion'));rows.append(p)
    p=pd.concat(rows,ignore_index=True);a.save(p,'supp_feature_removal_predictions');a.save(a.summarize(p),'supp_feature_removal_metrics')
    rows=[]
    for bits in a.itertools.product([0,1],repeat=3):
        n=vw[G['nidx']].copy()
        for j,b in enumerate(bits):
            if not b:n[:,j]=0
        # Zero baseline gives raw/.001; the subsequent training RobustScaler cancels
        # this common positive scale. No heldout statistics are used.
        _,p=a.infer(vw,'baseline_use_'+''.join(map(str,bits)),normal=n,modes=('audio','fusion'));rows.append(p)
    p=pd.concat(rows,ignore_index=True);a.save(p,'supp_selective_baseline_predictions');a.save(a.summarize(p),'supp_selective_baseline_metrics')
    no=pd.read_csv(a.OUT/'02_predictions.csv');no=no[(no.condition=='no_baseline')&no['mode'].isin(['audio','fusion'])]
    got=p[p.condition=='baseline_use_000'];check=no.merge(got,on=['evaluation','mode','participant_id'],suffixes=('_raw','_scaled'))
    assert (check.predicted_raw==check.predicted_scaled).all()
    pt=pd.read_csv(a.OUT/'04_participant_descriptives.csv');out=[];rng=np.random.default_rng(20261029)
    for scope,z in [('old20',pt[pt.cohort=='old20']),('new8',pt[pt.cohort=='new8']),('old20_range28to52',pt[(pt.cohort=='old20')&pt.score.between(28,52)]),('all28',pt)]:
        for f in [*a.r.F,*['relative_'+f for f in a.r.F]]:
            rho,pv=spearmanr(z[f],z.score);out.append(dict(scope=scope,feature=f,n=len(z),rho=rho,p=pv))
    a.save(pd.DataFrame(out),'supp_score_correlations')
    # Calibration diagnostics at the participant level, without fitting a calibrator.
    preds=pd.read_csv(a.OUT/'02_predictions.csv');cal=[]
    for (condition,ev,mode),z in preds[preds.condition.isin(['default','winner'])].groupby(['condition','evaluation','mode']):
        prob=z[['p_low','p_mid','p_high']].to_numpy();y=np.array([list(a.m.LABELS).index(v) for v in z.truth]);one=np.eye(3)[y];conf=prob.max(1);ok=z.predicted.eq(z.truth).to_numpy();ece=0.
        for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.00001]):
            mask=(conf>=lo)&(conf<hi)
            if mask.any():ece+=mask.mean()*abs(conf[mask].mean()-ok[mask].mean())
        cal.append(dict(condition=condition,evaluation=ev,mode=mode,n=len(z),brier_multiclass=float(np.mean(np.sum((prob-one)**2,axis=1))),log_loss=float(-np.log(np.clip(prob[np.arange(len(y)),y],1e-15,1)).mean()),ece5=ece,mean_maxprob_correct=conf[ok].mean() if ok.any() else np.nan,mean_maxprob_wrong=conf[~ok].mean() if (~ok).any() else np.nan))
    a.save(pd.DataFrame(cal),'supp_probability_calibration')
    # Verify every original wave still matches the source used to prepare the cache.
    qc=pd.read_csv(a.r.OUT/'source_hashes_private.csv');checks=[]
    for row in qc.itertuples():
        got=a.m.sha256(a.Path(row.path));checks.append(dict(recording=row.recording,sha256_matches=got==row.sha256))
    assert all(c['sha256_matches'] for c in checks)
    a.save(pd.DataFrame(checks),'source_audio_integrity_196')
    # Same official workbook as item analyses: explicitly show boundary sensitivity to the one discrepant score.
    labels=pd.read_csv(a.OUT/'06_boundary_labels.csv');diff=json.loads((a.OUT/'06_score_discrepancies.json').read_text());rows=[]
    for c in sorted(labels.condition.unique()):
        _,l,h=c.split('_');l,h=int(l),int(h)
        for d in diff:
            s=d['workbook_score'];new='低' if s<l else '中' if s<h else '高'
            old=labels[(labels.condition==c)&(labels.participant_id==d['participant_id'])].iloc[0].sensitivity
            rows.append(dict(condition=c,participant_id=d['participant_id'],score_csv=d['score_csv'],workbook_score=s,csv_label=old,workbook_label=new))
    a.save(pd.DataFrame(rows),'supp_score_discrepancy_boundary_effect')
    a.log('supplement: all 196 original audio hashes verified')
if __name__=='__main__':main()
