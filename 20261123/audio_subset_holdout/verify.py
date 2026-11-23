"""Re-fit saved folds and verify labels, paired metrics, and train-only transforms."""
from pathlib import Path
import sys,importlib.util,json
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('runner_verify',HERE/'run.py');r=importlib.util.module_from_spec(sp);sp.loader.exec_module(r)
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

def main():
    r.init();d=r.G['d'];summary=pd.read_csv(HERE/'summary_all_conditions.csv');checks=[]
    for scope in ['train22_test6','train25_test3','train27_test1']:
        a=np.load(HERE/f'{scope}_predictions.npz');p=a['probabilities'];tr=a['train_people'];te=a['test_people'];y=a['truth']
        assert sorted(set(te.ravel()))==list(range(28))
        assert all(not set(t)&set(v) for t,v in zip(tr,te))
        for k,scheme in enumerate(r.SCHEMES):
            for j,(model,sub,label) in enumerate(r.MODELS):
                pred=p[:,k,j].argmax(-1);z=summary[(summary.scope==scope)&(summary.scheme==scheme)&(summary.model==model)].iloc[0]
                assert np.isclose(accuracy_score(y[:,k].ravel(),pred.ravel()),z.accuracy)
                assert np.isclose(f1_score(y[:,k].ravel(),pred.ravel(),labels=[0,1,2],average='macro',zero_division=0),z.macro_f1)
                assert confusion_matrix(y[:,k].ravel(),pred.ravel(),labels=[0,1,2]).tolist()==json.loads(z.cm)
                base=p[:,k,0].argmax(-1);rescue=np.sum((base!=y[:,k])&(pred==y[:,k]));harm=np.sum((base==y[:,k])&(pred!=y[:,k]))
                assert int(rescue)==z.rescued_events and int(harm)==z.harmed_events
        # Recompute all15 conditions and3 scoring schemes from scratch for1 fold in each scope.
        result=r.job((scope,1,tuple(tr[0]),tuple(te[0])))
        assert np.allclose(result['prob'],p[0],atol=1e-12) and np.array_equal(result['truth'],y[0])
        checks.append(dict(scope=scope,all45_predictions_refit=True,metric_count=45,train_test_disjoint=True))
    # Inject extreme values into held-out features and baselines only; training transforms unchanged.
    a=np.load(HERE/'train22_test6_predictions.npz');tr=tuple(a['train_people'][0]);te=tuple(a['test_people'][0]);ix=d.rows(tr);tx=d.rows(te)
    d.matrices.clear();before={f:d.matrix(tr,f)[ix].copy() for f in ['text','audio','fusion']};d.matrices.clear()
    oldv=d.v.copy();oldt=d.g['text'].copy();records=np.unique(np.r_[d.g['aidx'][tx],d.g['nidx'][tx]])
    try:
        d.v[records]=np.array([100.,10.,.001]);d.g['text'][tx]=9999
        after={f:d.matrix(tr,f)[ix] for f in ['text','audio','fusion']}
        assert all(np.allclose(before[f],after[f]) for f in before)
    finally:d.v[:]=oldv;d.g['text'][:]=oldt;d.matrices.clear()
    p=pd.read_csv(HERE/'protected_before.csv');assert all(r.ex.sha(z.path)==z.sha256 for z in p.itertuples())
    r.jsonnew('independent_verification.json',dict(checks=checks,heldout_feature_and_baseline_mutation_leaves_training_transform_unchanged=True,
        all135_metrics_match_sklearn=True,paired_rescue_harm_verified=True,original_sources_unchanged=len(p)))
    print('PASS:135 metrics,135 model/score refit predictions, subject-disjoint splits and test-mutation leakage check.')
if __name__=='__main__':main()
