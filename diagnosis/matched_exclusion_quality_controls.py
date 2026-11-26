"""Fixed-test, fixed-training-size exclusion controls; unchanged historical inputs."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
import json
import time

from pre_split_exclusion import Data, G, HERE, MODELS, fit, init, np, pd, sha, write

SOURCE = HERE / 'pre_split_exclusion/split_predictions.npz'
OUT = HERE / 'candidate_data_quality_recheck'
SEED = 2026112607


def fit_batch(batch):
    out = []
    for test, drop in batch:
        train = tuple(i for i in G['full'] if i not in drop and i not in test)
        assert len(train)==17 and not set(drop)&set(test)
        out.append(fit(train, test).argmax(axis=2))
    return np.asarray(out,dtype=np.int8)


def main():
    t = time.monotonic()
    OUT.mkdir(exist_ok=True)
    stamp=OUT/'対照比較_検証.json'
    if any(OUT.glob('対照比較_*')):
        raise FileExistsError('Will not overwrite previous outputs.')
    initial = sha(SOURCE)
    archive=np.load(SOURCE)
    d=Data()
    assert list(archive['participants'])==d.ids and list(archive['models'])==list(MODELS)
    idx=31
    candidates=tuple(d.ids.index(x) for x in archive['exclusion'][idx].split('+'))
    assert len(candidates)==5 and (d.coarse[list(candidates)]==1).all()
    tests=archive['matched_baseline_tests'][archive['selected_index'][idx]]
    prior=archive['predictions'][idx]
    assert tests.shape==(5000,6) and prior.shape==(5000,3,6)
    middle=tuple(np.flatnonzero(d.coarse==1))
    rng=np.random.default_rng(SEED)
    cases={}
    lookup={}
    fit_jobs=[]

    def add(key,b,test,drop,restored=None):
        drop=tuple(sorted(drop))
        cache=(b,drop)
        if cache not in lookup:
            lookup[cache]=len(fit_jobs)
            fit_jobs.append((test,drop))
        cases.setdefault(key,[]).append((b,lookup[cache],int(len(set(candidates)-set(drop))),
                                         int(sum(d.cohort[i]=='new8' for i in drop)), restored))

    old_drop_n_new=sum(d.cohort[i]=='new8' for i in candidates)
    for b, row in enumerate(tests):
        te=tuple(map(int,row));assert not set(te)&set(candidates)
        eligible_mid=tuple(i for i in middle if i not in te)
        alts=[z for z in combinations(eligible_mid,5) if z!=candidates]
        by_cohort=[z for z in alts if sum(d.cohort[i]=='new8' for i in z)==old_drop_n_new]
        for key,opts in [('同クラス・同収集群_最大差し替え',by_cohort),('同クラス_最大差し替え',alts)]:
            if opts:
                nmax=max(len(set(candidates)-set(s)) for s in opts)
                opts=[s for s in opts if len(set(candidates)-set(s))==nmax]
                add(key,b,te,opts[int(rng.integers(len(opts)))])
        for candidate in candidates:
            for other in eligible_mid:
                if other in candidates:
                    continue
                alt=tuple(set(candidates)-{candidate}|{other})
                add('中理解度同士_1名ずつ総当たり',b,te,alt,restored=candidate)
                if d.cohort[candidate]==d.cohort[other]:
                    add('中理解度・収集群同じ_1名ずつ総当たり',b,te,alt,restored=candidate)
        # Same 17 train/6 test and no overlap in the two dropped sets.
        # Necessarily removes non-middle cases, so this contrast confounds class mix.
        others=[i for i in range(28) if i not in te and i not in candidates]
        add('候補と重複しない無作為5名_クラス非統一',b,te,rng.choice(others,5,replace=False))

    # Independently verify selected saved candidate-drop predictions with same fitter.
    init()
    for b in np.linspace(0,len(tests)-1,30,dtype=int):
        te=tuple(tests[b]);tr=tuple(i for i in range(28) if i not in candidates and i not in te)
        assert np.array_equal(fit(tr,te).argmax(axis=2),prior[b])
    del G['d']
    jobs=[fit_jobs[i:i+120] for i in range(0,len(fit_jobs),120)]
    pred_parts=[]
    print(f'{len(fit_jobs)} unique alternate two-way splits for 3 models',flush=True)
    with ProcessPoolExecutor(max_workers=16,initializer=init,mp_context=get_context('spawn')) as pool:
        for i,result in enumerate(pool.map(fit_batch,jobs,chunksize=1)):
            pred_parts.append(result)
            if i%100==99:
                print(f'{min((i+1)*120,len(fit_jobs))}/{len(fit_jobs)}',flush=True)
    preds=np.concatenate(pred_parts)
    truth=d.coarse[tests]
    summary=[];per_swap=[];design=[]
    for key,args in cases.items():
        a=pd.DataFrame(args,columns=['test_id','control_prediction_index','n_restored','control_excluded_new8','restored_id'])
        rs=d.coarse[tests[a.test_id.to_numpy()]]
        design.append(dict(control=key,n_fixed_test_splits=a.test_id.nunique(),n_comparisons=len(a),
                           n_restored_min=a.n_restored.min(),n_restored_mean=a.n_restored.mean(),
                           n_restored_max=a.n_restored.max(),same_cohort_fraction=(a.control_excluded_new8==old_drop_n_new).mean()))
        for j,model in enumerate(MODELS):
            left=(prior[a.test_id.to_numpy(),j]==rs)
            right=(preds[a.control_prediction_index.to_numpy(),j]==rs)
            event=(left.astype(int)-right)
            per=(pd.DataFrame(dict(split=a.test_id,left=left.mean(1),right=right.mean(1),
                                   left_mid=(left&(rs==1)).sum(1),right_mid=(right&(rs==1)).sum(1),mid=(rs==1).sum(1)))
                 .groupby('split').mean())
            diff=per.left-per.right
            summary.append(dict(control=key,model=model,n_fixed_test_splits=len(per),n_comparisons=len(a),
                                candidate_exclusion_accuracy=per.left.mean(),control_exclusion_accuracy=per.right.mean(),
                                candidate_minus_control=diff.mean(),candidate_better_splits=int((diff>1e-12).sum()),
                                tied_splits=int((abs(diff)<=1e-12).sum()),candidate_worse_splits=int((diff< -1e-12).sum()),
                                candidate_exclusion_middle_recall=per.left_mid.sum()/per.mid.sum(),
                                control_exclusion_middle_recall=per.right_mid.sum()/per.mid.sum()))
            if a.restored_id.notna().any():
                p=pd.DataFrame(dict(restored=a.restored_id,fold=a.test_id,delta=-event.mean(1)))
                for who,g in p.groupby('restored'):
                    z=g.groupby('fold').delta.mean()
                    per_swap.append(dict(control=key,model=model,restored=d.ids[int(who)],n_fixed_test_splits=len(z),
                                         comparisons=len(g),restore_candidate_minus_original=z.mean()))
    write(OUT,'対照比較_平均正解率.csv',summary)
    write(OUT,'対照比較_設計と制約.csv',design)
    write(OUT,'対照比較_候補を1名戻した場合.csv',per_swap)
    assert sha(SOURCE)==initial
    stamp.write_text(json.dumps(dict(original_candidate_aliases=[d.ids[i] for i in candidates],
                                      seed=SEED,training_n=17,test_n=6,test_sets=5000,
                                      historical_recheck_splits=30,new_models_fit=3*len(preds),
                                      fixed_test_and_n=True,source_unchanged=True,
                                      aggregation='equal across test splits, then equal across alternatives within the split',
                                      limitation='Exploratory, repeats reuse the same 28 people; all noncandidate middle participants are old20.',
                                      seconds=time.monotonic()-t),ensure_ascii=False,indent=2))
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
