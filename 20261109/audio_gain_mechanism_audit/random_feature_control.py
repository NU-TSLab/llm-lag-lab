"""Negative control: retain real text/labels; add3 random participant-level numbers.
No model selection; not a distribution-matched conditional randomization test of audio.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import time,json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
import analyze as m
OUT=Path(__file__).resolve().parent

def main():
    meta=pd.read_csv(OUT/'permutation_metadata.csv');who=meta.participant_id.to_numpy();ids=sorted(set(who));pidx=np.array([ids.index(p) for p in who]);y=meta.true_label.to_numpy()
    cache=np.load(OUT/'permutation_input_cache.npz');rng=np.random.default_rng(20261110)
    template=m.a.m.classifier();lr_template=template.named_steps['logisticregression'];im_template=template.named_steps['simpleimputer'];scale_template=template.named_steps['robustscaler']
    rows=[];start=time.monotonic()
    for iteration in range(199):
        # One vector/person, repeated across6 answers. No label or text dependence.
        noise=rng.normal(size=(len(ids),3))[pidx];correct=0
        for fold in range(28):
            tr=cache[f'{fold}_tr'];te=cache[f'{fold}_te'];assert not set(who[tr])&set(who[te])
            prep=make_pipeline(clone(im_template),clone(scale_template)).fit(noise[tr])
            xx=np.c_[cache[f'{fold}_text_train'],prep.transform(noise[tr])]
            zz=np.c_[cache[f'{fold}_text_test'],prep.transform(noise[te])]
            clf=clone(lr_template).fit(xx,y[tr]);p=clf.predict_proba(zz);order=[list(clf.classes_).index(c) for c in m.LABELS]
            correct+=m.pred(m.aggregate(p[:,order]))==y[te[0]]
        rows.append(dict(iteration=iteration+1,correct=int(correct),delta_vs_text=int(correct)-14))
        if (iteration+1)%40==0:print(f'random features {iteration+1}/199, {time.monotonic()-start:.1f}s',flush=True)
    d=pd.DataFrame(rows);d.to_csv(OUT/'random_feature_control.csv',index=False,encoding='utf-8-sig')
    summary=dict(repetitions=199,seed=20261110,text_correct=14,actual_audio_fusion_correct=23,
        control_median_correct=float(d.correct.median()),control_min=int(d.correct.min()),control_max=int(d.correct.max()),
        n_controls_at_least_real_audio=int((d.correct>=23).sum()),
        monte_carlo_tail_fixed_spec=float((1+(d.correct>=23).sum())/200),
        control='3 iid standard-normal participant numbers repeated across6 answers, alongside unchanged real text2; each fold uses train-fitted scaling and same LR.',
        limits=['This is a negative control, NOT a conditional audio permutation test. Noise does not match true audio distributions/covariances.',
            'Previous global feature/VAD selection not replayed; no selection-corrected inference or independent validation.'],seconds=round(time.monotonic()-start,2))
    (OUT/'random_feature_control_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
