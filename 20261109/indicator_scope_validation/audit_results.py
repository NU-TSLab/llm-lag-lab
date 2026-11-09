"""Validate selections, weight bounds and unchanged-reference predictions."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import run as m
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=pd.read_csv(OUT/'participant_predictions.csv');a=pd.read_csv(OUT/'answer_probabilities_and_weights.csv')
    for df in [p,a]:
        assert np.isfinite(df[['p_low','p_mid','p_high']]).all().all()
        assert np.allclose(df[['p_low','p_mid','p_high']].sum(1),1)
    keys=['stage','evaluation','mode','participant_id','condition','aggregation']
    assert a.groupby(keys).size().eq(6).all()
    assert np.allclose(a.groupby(keys).answer_weight.sum(),1)
    for agg,cap in [('cap_033',1/3),('cap_025',.25),('cap_040',.4)]:assert a[a.aggregation==agg].answer_weight.max()<=cap+1e-12
    legacy=pd.read_csv(ROOT/'20261109/fixed_vad_classification_comparison/participant_predictions.csv')
    for mode in ['text','audio','fusion']:
        stage='reference' if mode=='text' else 'features_fixed';condition='text_reference' if mode=='text' else 'energy_current'
        new=p[(p.stage==stage)&(p.condition=='current')&(p['mode']==mode)]
        old=legacy[(legacy.condition==condition)&(legacy['mode']==mode)]
        z=new.merge(old,on=['evaluation','participant_id'],suffixes=('_new','_old'),validate='one_to_one')
        assert len(z)==56 and z.predicted_new.eq(z.predicted_old).all()
        assert np.allclose(z[['p_low_new','p_mid_new','p_high_new']],z[['p_low_old','p_mid_old','p_high_old']],atol=1e-12)
    # Confirm short-answer shrinkage is a convex mix, never zeroing the text branch.
    lookup={}
    for r in a[((a.stage=='reference')&(a['mode']=='text'))|((a.stage=='features_fixed')&(a.condition=='current')&(a['mode']=='fusion'))].itertuples():
        lookup[(r.evaluation,r.participant_id,r.question_id,r.mode)]=np.array([r.p_low,r.p_mid,r.p_high])
    shrink=a[a.aggregation.isin(m.SHRINK)]
    for r in shrink.itertuples():
        t=lookup[(r.evaluation,r.participant_id,r.question_id,'text')];f=lookup[(r.evaluation,r.participant_id,r.question_id,'fusion')]
        assert 0<r.audio_change_retained<1
        expected=t+r.audio_change_retained*(f-t)
        assert np.allclose(expected,[r.p_low,r.p_mid,r.p_high],atol=1e-12)
    choices=pd.read_csv(OUT/'selected_candidates.csv');inner=pd.read_csv(OUT/'inner_candidate_scores.csv')
    cohorts=pd.read_csv(ROOT/'20261028/cohort_audit/participant_features.csv').set_index('participant_id').cohort
    ids=sorted(cohorts.index);old=sorted(cohorts.index[cohorts=='old20'])
    for r in choices.itertuples():
        test=set(r.held_out_people.split(';'))
        train=old if r.evaluation=='old20_to_new8' else sorted(set(old if r.evaluation=='old20_LOPO' else ids)-test)
        assert not set(train)&test and len(train)==r.n_train_people
        candidates=m.FEATURES if r.stage=='features' else m.ONSETS if r.stage=='onset' else m.BASIC_AGG+(m.SHRINK if r.mode=='fusion' else [])
        x=inner[(inner.stage==r.stage)&(inner['mode']==r.mode)&(inner.train_people==';'.join(train))].set_index('candidate')
        assert len(x)==len(candidates)
        best=max((float(x.loc[c,'accuracy']),float(x.loc[c,'macro_f1']),-i,c) for i,c in enumerate(candidates))[-1]
        assert r.chosen==best,(r,best)
    # Existing raw-onset comparison should be reproduced, not rebranded as a new finding.
    current=pd.read_csv(OUT/'metrics.csv');prior=pd.read_csv(ROOT/'20261105/literature_methods_validation/step2/metrics.csv')
    for ev in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        value=current[(current.stage=='onset_fixed')&(current.method=='onset_raw|weighted')&(current['mode']=='fusion')&(current.evaluation==ev)].correct.item()
        expected=prior[(prior.scope==ev)&(prior.method=='fusion_relative_valid')].correct.item()
        assert value==expected
    sources=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv')
    for r in sources.itertuples():assert sha(Path(r.path))==r.sha256
    summary=dict(probability_vectors_valid=True,all_prediction_groups_six_answers=True,
        normalized_caps_guaranteed=True,shrink_convex_mixture_verified=True,
        nested_choices_audited=len(choices),nested_test_people_excluded=True,
        legacy_prediction_vectors_reproduced=168,previous_raw_onset_results_reproduced=True,
        source_audio_hashes_verified=196,original_models_unchanged=True,
        new_manual_labels_or_timestamps=False,independent_final_evaluation=False,
        script_hashes={p.name:sha(p) for p in OUT.glob('*.py')})
    (OUT/'final_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
