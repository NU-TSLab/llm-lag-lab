"""Independently validate all stored combinations, splits, and aggregate accuracies."""
from itertools import combinations
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=here/'pre_split_exclusion');out=ap.parse_args().out.resolve()
assert out.is_relative_to(here)
meta=json.loads((out/'validation.json').read_text())
z=np.load(out/'split_predictions.npz');names=z['participants'];ym=z['truth'];test=z['matched_baseline_tests'];ix=z['selected_index'];full=z['matched_baseline_predictions'];pred=z['predictions']
summary=pd.read_csv(out/'summary_by_combination.csv',keep_default_na=False).set_index(['excluded','model'])
assert list(z['exclusion'])==['+'.join(c) or 'none' for k in range(6) for c in combinations(meta['candidate_ids'],k)]
assert len(summary)==32*3 and summary.index.is_unique and ix.shape==(32,meta['n_trials_per_condition'])
assert pred.shape==(*ix.shape,3,6) and np.isin(pred,[0,1,2]).all()
assert np.array_equal(pred[0],full[ix[0]]) and len(np.unique(test,axis=0))==len(test)
assert (np.diff(test,axis=1)>0).all()
for i,name in enumerate(z['exclusion']):
    items=[] if name=='none' else name.split('+');exc=[int(np.flatnonzero(names==p)[0]) for p in items]
    t=test[ix[i]];y=ym[t];assert len(np.unique(ix[i]))==len(t) and not np.isin(t,exc).any()
    assert len(np.unique(t))==28-len(exc)
    for m,model in enumerate(z['models']):
        row=summary.loc[name,model]
        ok=pred[i,:,m]==y; ref=full[ix[i],m]==y
        diff=ok.astype('int8')-ref
        assert np.isclose(ok.mean(),row.accuracy) and np.isclose(ref.mean(),row.matched_no_removal_accuracy)
        assert np.isclose(diff.mean(),row.paired_train_change) and np.isclose(ok[y==1].mean(),row.middle_recall)
        assert (row.paired_improved_splits+row.paired_tied_splits+row.paired_worse_splits)==len(t)
        assert row.n_train==22-len(exc) and row.n_test==6
print('OK:',len(ix)-1,'exclusion combinations,',ix.shape[1],'distinct splits each, validated held-out members and reported scores')
