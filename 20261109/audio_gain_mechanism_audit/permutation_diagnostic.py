"""Participant-block label permutation of the FIXED selected specification.
Not a conditional test of audio given text; does not replay previous global feature/VAD selection.
"""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import json,time
import numpy as np
import pandas as pd
from sklearn.base import clone
import analyze as m
OUT=Path(__file__).resolve().parent

def main():
    meta=pd.read_csv(OUT/'permutation_metadata.csv');cache=np.load(OUT/'permutation_input_cache.npz')
    who=meta.participant_id.to_numpy();people=meta.groupby('participant_id',sort=True).agg(cohort=('cohort','first'),truth=('true_label','first'))
    ids=people.index.to_numpy();rng=np.random.default_rng(20261109);template=m.a.m.classifier().named_steps['logisticregression']
    def evaluate(labels):
        y=np.array([labels[p] for p in who]);correct=dict(text=0,fusion=0)
        for fold in range(28):
            tr=cache[f'{fold}_tr'];te=cache[f'{fold}_te'];assert len(set(who[te]))==1
            assert not set(who[tr])&set(who[te])
            for mode in correct:
                lr=clone(template).fit(cache[f'{fold}_{mode}_train'],y[tr]);probs=lr.predict_proba(cache[f'{fold}_{mode}_test'])
                order=[list(lr.classes_).index(k) for k in m.LABELS];p=m.aggregate(probs[:,order])
                correct[mode]+=m.pred(p)==y[te[0]]
        return {k:int(v) for k,v in correct.items()}
    true=evaluate(people.truth.to_dict());assert true==dict(text=14,fusion=23),true
    results=[];start=time.monotonic()
    for i in range(199):
        perm=people.truth.copy()
        for cohort,g in people.groupby('cohort'):
            perm.loc[g.index]=rng.permutation(g.truth.to_numpy())
        assert perm.groupby(people.cohort).value_counts().equals(people.truth.groupby(people.cohort).value_counts())
        correct=evaluate(perm.to_dict());results.append(dict(iteration=i+1,**correct,delta=correct['fusion']-correct['text']))
        if (i+1)%20==0:print(f'permutation {i+1}/199, {time.monotonic()-start:.1f}s',flush=True)
    d=pd.DataFrame(results);d.to_csv(OUT/'label_permutation_results.csv',index=False,encoding='utf-8-sig')
    summary=dict(n_permutations=199,seed=20261109,participant_label_block=True,within_cohort=True,
        actual_correct=true,actual_delta_correct=9,
        model_results={k:dict(null_median_correct=float(d[k].median()),null_min=int(d[k].min()),null_max=int(d[k].max()),
            fixed_specification_tail_p=float((1+(d[k]>=true[k]).sum())/200)) for k in ['text','fusion']},
        null_delta_median=float(d.delta.median()),null_delta_max=int(d.delta.max()),
        important_limits=['All previous feature/VAD selection NOT repeated. p is optimistic for the full research workflow.',
            'Labels shuffled, so text association is destroyed too. NOT a valid conditional test of audio incremental information given text.',
            'Observed cohorts and all28 already explored; no independent validation or psychological causality.'],elapsed_seconds=round(time.monotonic()-start,2))
    (OUT/'label_permutation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
