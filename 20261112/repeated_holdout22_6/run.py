"""20,000 distinct random 22/6 person holdouts; fixed specification, no cherry picking."""
import os,sys,time,warnings,argparse,json,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['GRANULARITY_OUTPUT_DIR']=str(HERE)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,str(HERE.parent/'hierarchical_class_granularity'))
from experiment import *
from sklearn.exceptions import ConvergenceWarning


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--trials',type=int,default=20000);args=parser.parse_args();N=args.trials
    assert 1<=N<=376740
    start=time.monotonic();d=Data();rng=np.random.default_rng(2026111201)
    protected=pd.read_csv(HERE.parent/'hierarchical_class_granularity/protected_before.csv')
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    testsets=[];seen=set()
    while len(testsets)<N:
        ids=tuple(sorted(rng.permutation(28)[22:]))
        if ids not in seen:seen.add(ids);testsets.append(ids)
    tests=np.array(testsets,int);trains=np.array([[p for p in range(28) if p not in set(te)] for te in tests],int)
    assert all(not set(tr)&set(te) for tr,te in zip(trains,tests))
    json_new('protocol.json',dict(trials=N,possible_distinct_splits=376740,seed=2026111201,
        sampling='unstratified distinct uniform person subsets from repeated permutations; duplicates rejected before modeling',
        first_split='exactly reproduces single previous random_holdout22_6 split',
        model='L2 multinomial logistic regression C=.1, original3 balanced sample weights, maxiter3000',
        preprocessing='same frozen text2/audio3, train22 only baseline floors/question medians/median imputer/RobustScaler',
        pooling='top2 probability gap floored .05, normalized within person six answers',
        objective='describe split/person/class instability and rescue/harm; no performance-based split or setting selection',
        stopping='fixed trial count, not results',no_claim='new data, independent repeats, causal knowledge effects, exhaustive optimum'))
    meta=[]
    for i in range(28):meta.append(dict(person_index=i,participant_id=d.ids[i],cohort=d.cohort[i],score=d.scores[i],truth=LABELS[d.coarse[i]]))
    csv_new('people.csv',meta)
    splitrows=[]
    for b,(tr,te) in enumerate(zip(trains,tests)):
        splitrows.append(dict(trial=b+1,train_people=';'.join(d.ids[i] for i in tr),test_people=';'.join(d.ids[i] for i in te),
            train_low=int((d.coarse[tr]==0).sum()),train_mid=int((d.coarse[tr]==1).sum()),train_high=int((d.coarse[tr]==2).sum()),
            test_low=int((d.coarse[te]==0).sum()),test_mid=int((d.coarse[te]==1).sum()),test_high=int((d.coarse[te]==2).sum()),
            train_new=int((d.cohort[tr]=='new8').sum()),test_new=int((d.cohort[te]=='new8').sum())))
    csv_new('splits.csv',splitrows)
    probs=np.empty((N,3,6,3));answerp=np.empty((N,3,6,6,3));weights=np.empty((N,3,6,6));coef=np.zeros((N,3,3,5));intercept=np.empty((N,3,3));
    fit_iterations=np.empty((N,3),int);family_seconds=np.zeros(3);failed=[]
    fitstart=time.monotonic()
    for b,(tr,te) in enumerate(zip(trains,tests)):
        ix=d.rows(tr);teix=np.concatenate([d.person_rows[i] for i in te]);y=d.coarse[d.who[ix]]
        counts=np.bincount(y,minlength=3);sample_weight=len(y)/(3*counts[y]);assert (counts>0).all()
        for f,family in enumerate(FAMILIES):
            t0=time.monotonic();X=d.matrix(tuple(tr),family)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                model=classifier(.1,None).fit(X[ix],y,sample_weight=sample_weight)
                if any(issubclass(w.category,ConvergenceWarning) for w in caught):failed.append(dict(trial=b+1,family=family))
            raw=model.predict_proba(X[teix]).reshape(6,6,3);answerp[b,f]=raw
            for j in range(6):
                rr=pool(raw[j],[0,1,2]);probs[b,f,j]=rr['three'];weights[b,f,j]=rr['weights']
            coef[b,f,:,:X.shape[1]]=model.coef_;intercept[b,f]=model.intercept_;fit_iterations[b,f]=model.n_iter_.max()
            family_seconds[f]+=time.monotonic()-t0
        d.matrices.clear()
        if b==0:
            ref=pd.read_csv(HERE.parent/'random_holdout22_6/predictions.csv')
            for f,family in enumerate(FAMILIES):
                rr=ref[ref.family==family].set_index('participant_id').loc[[d.ids[i] for i in te]]
                assert np.allclose(probs[0,f],rr[['p_low','p_mid','p_high']],atol=1e-10)
        if (b+1)%500==0:
            elapsed=time.monotonic()-fitstart
            print(f'{b+1}/{N} unique splits, {3*(b+1)} fits, {elapsed:.1f}s, ETA {elapsed/(b+1)*(N-b-1):.1f}s',flush=True)
    fitend=time.monotonic()
    with new_path('predictions_and_models.npz').open('xb') as out:
        np.savez_compressed(out,test_people=tests,train_people=trains,person_ids=np.array(d.ids),truth=d.coarse,
            families=np.array(FAMILIES),probabilities=probs,answer_probabilities=answerp,answer_weights=weights,
            coefficients_scaled=coef,intercepts_scaled=intercept,fit_iterations=fit_iterations)
    assert not failed,failed
    assert np.isfinite(probs).all() and np.allclose(probs.sum(-1),1) and np.allclose(weights.sum(-1),1)
    assert np.allclose(np.einsum('bfja,bfjak->bfjk',weights,answerp),probs)
    assert all(sha(r.path)==r.sha256 for r in protected.itertuples())
    json_new('validation.json',dict(trials=N,unique_splits=len(seen),n_fits=3*N,all_converged=True,
        person_disjoint=True,preprocessing_train_only=True,first_split_reproduced=True,
        probabilities_and_aggregation_verified=True,protected_files_unchanged=len(protected)))
    json_new('timing.json',dict(training_and_prediction_seconds=fitend-fitstart,total_seconds=time.monotonic()-start,
        family_compute_seconds=dict(zip(FAMILIES,family_seconds)),mean_training_prediction_seconds_per_split=(fitend-fitstart)/N,
        include='cached features, all fits and predictions; no ASR or fresh feature extraction',write_compressed_probabilities=True))
    print('ALL FINISHED',N,'unique splits',3*N,'fits',flush=True)


if __name__=='__main__':main()
