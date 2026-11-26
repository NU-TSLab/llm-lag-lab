"""Exclude subjects first, then draw 6-person tests; all subsets of the 5 candidates."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
import json
import time

from run import HERE, ROOT, SOURCE, AUDIT, Data, argparse, np, pd, sha, write, ex

SPLIT_SEED = 2026112603
MODELS = ('text', 'audio', 'fusion')
G = {}


def init():
    d = Data()
    G['d'] = d
    G['full'] = np.arange(len(d.ids))
    G['lr'] = ex.classifier(.1, None)
    assert len(G['full']) == 28


def fit(train_index, test_index):
    """Share the exact per-column transforms for the three nested input families."""
    d = G['d']
    tr = d.rows(train_index)
    tt = np.concatenate([d.person_rows[j] for j in test_index])
    z = d.features('fusion', tr)
    y = d.coarse[d.who[tr]]
    counts = np.bincount(y, minlength=3)
    assert (counts > 0).sum() >= 2
    w = len(tr) / ((counts > 0).sum()*counts[y])
    out = []
    for cols in (slice(0, 2), slice(2, 5), slice(0, 5)):
        lr = G['lr'].fit(z[tr, cols], y, sample_weight=w)
        assert lr.n_iter_.max() < lr.max_iter
        p = np.zeros((len(tt), 3))
        p[:, lr.classes_] = lr.predict_proba(z[tt, cols])
        p = p.reshape(6, 6, 3)
        s = np.sort(p, axis=2)
        wa = np.maximum(s[:, :, -1] - s[:, :, -2], .05)
        wa /= wa.sum(axis=1, keepdims=True)
        out.append(np.einsum('nq,nqc->nc', wa, p))
    d.fit_cache.clear()
    return np.asarray(out)


def run_batch(job):
    cond, first, excluded, tests = job
    exclude_set = set(excluded)
    answers, absent_middle_train = [], []
    for te in tests:
        test = tuple(int(j) for j in te)
        assert not set(test) & exclude_set
        pool = set(test) | exclude_set
        train = tuple(j for j in G['full'] if j not in pool)
        assert len(train) == 22 - len(excluded)
        absent_middle_train.append(not np.any(G['d'].coarse[list(train)] == 1))
        answers.append(fit(train, test).argmax(axis=2))
    return cond, first, np.asarray(answers, dtype=np.int8), np.asarray(absent_middle_train, dtype=bool)


def score(y, p):
    cm = np.bincount(3*y.ravel()+p.ravel(), minlength=9).reshape(3, 3)
    supp = cm.sum(1)
    rec = np.divide(cm.diagonal(), supp, out=np.zeros(3), where=supp>0)
    allsupport = supp + cm.sum(0)
    f1 = np.divide(2*cm.diagonal(), allsupport, out=np.zeros(3), where=allsupport>0)
    split_acc = (p==y).mean(axis=1)
    return dict(accuracy=(p==y).mean(), middle_recall=rec[1], macro_f1=f1.mean(), uar=rec[supp>0].mean(),
                recall_low=rec[0], recall_high=rec[2], split_accuracy_sd=split_acc.std(ddof=1),
                split_accuracy_p025=np.quantile(split_acc,.025), split_accuracy_p975=np.quantile(split_acc,.975),
                perfect_splits=int((split_acc==1).sum()), cm=cm.tolist())


def summarize(out, d, combos, selections, union, pred, absent):
    y0 = d.coarse[union[selections[0]]]
    base = [score(y0, pred[0][selections[0],m]) for m in range(3)]
    summary, people = [], []
    rng = np.random.default_rng(SPLIT_SEED+1)
    count = len(selections[0]); n_people = len(d.ids)
    # Each held-out subject gets equal weight in these descriptive resamples.
    draws = {k: rng.integers(0,k,(10000,k)) for k in range(23, 29)}
    for i,drop in enumerate(combos):
        name = '+'.join(d.ids[j] for j in drop) or 'none'
        tests = union[selections[i]]
        y = d.coarse[tests]
        full_p = pred[0][selections[i]]
        p = full_p if i==0 else pred[i]
        size = np.bincount(tests.ravel(), minlength=n_people)
        assert ((size==0).sum()==len(drop)) and (size[list(drop)]==0).all()
        for m,model in enumerate(MODELS):
            sc = score(y,p[:,m]); ref = score(y,full_p[:,m]); origin = base[m]
            delta = (p[:,m]==y).astype(np.int8)-(full_p[:,m]==y)
            fold_delta = delta.mean(1)
            pp = np.bincount(tests.ravel(), weights=delta.ravel(), minlength=n_people)
            pdiff = pp[size>0]/size[size>0]
            boot = pdiff[draws[len(pdiff)]].mean(1)
            assert np.isclose(sc['accuracy']-ref['accuracy'],delta.mean())
            summary.append(dict(excluded=name, n_excluded=len(drop), model=model, n_trials=count, n_train=22-len(drop),
                                n_test=6, n_distinct_test_people=int(sum(size>0)),
                                test_middle_events=int((y==1).sum()), n_train_without_middle=int(absent[i].sum()),
                                unrestricted_baseline=origin['accuracy'], total_delta_vs_unrestricted=sc['accuracy']-origin['accuracy'],
                                matched_no_removal_accuracy=ref['accuracy'], matched_no_removal_middle=ref['middle_recall'],
                                matched_no_removal_macro_f1=ref['macro_f1'],
                                composition_component=ref['accuracy']-origin['accuracy'],
                                paired_train_change=delta.mean(), paired_train_change_middle=delta[y==1].mean(),
                                paired_improved_splits=int((fold_delta>0).sum()), paired_tied_splits=int((fold_delta==0).sum()),
                                paired_worse_splits=int((fold_delta<0).sum()), rescued_events=int((delta>0).sum()),
                                worsened_events=int((delta<0).sum()), person_equal_delta=pdiff.mean(),
                                descriptive_person_boot_p025=np.quantile(boot,.025), descriptive_person_boot_p975=np.quantile(boot,.975), **sc))
            for j in range(n_people):
                if not size[j]:continue
                use = tests==j
                people.append(dict(excluded=name, model=model, participant_id=d.ids[j], label=int(d.coarse[j]),
                                   n_tests=int(size[j]), accuracy=float((p[:,m][use]==y[use]).mean()),
                                   matched_accuracy=float((full_p[:,m][use]==y[use]).mean()), paired_delta=float(pp[j]/size[j])))
    table = pd.DataFrame(summary)
    ranges=[]
    for (size,m),g in table.groupby(['n_excluded','model']):
        b = g.loc[g.accuracy.idxmax()]; w = g.loc[g.accuracy.idxmin()]
        adj = g.loc[g.paired_train_change.idxmax()]; bad = g.loc[g.paired_train_change.idxmin()]
        ranges.append(dict(n_excluded=size, model=m, combinations=len(g), min_accuracy=w.accuracy, lowest_accuracy=w.excluded,
                           average_accuracy=g.accuracy.mean(), max_accuracy=b.accuracy, highest_accuracy=b.excluded,
                           min_paired_delta=bad.paired_train_change, min_paired_excluded=bad.excluded,
                           max_paired_delta=adj.paired_train_change, max_paired_excluded=adj.excluded,
                           n_paired_improvements=int((g.paired_train_change>1e-12).sum()),
                           n_paired_ties=int((g.paired_train_change.abs()<=1e-12).sum()),
                           n_paired_worse=int((g.paired_train_change< -1e-12).sum())))
    write(out,'summary_by_combination.csv',summary);write(out,'ranges_by_count.csv',ranges)
    write(out,'effects_by_retained_participant.csv',people)


def main(n, workers, out):
    start=time.perf_counter();init();d=G['d']
    suspect_file=HERE/'middle_error_cases/対象者一覧.csv'
    candidates=sorted(d.ids.index(s) for s in pd.read_csv(suspect_file)['被験者ID'])
    assert len(candidates)==5 and (d.coarse[candidates]==1).all()
    combos=[z for k in range(6) for z in combinations(candidates,k)]
    out.mkdir(parents=True,exist_ok=False)
    carry=[suspect_file,SOURCE/'energy_cache.npz',SOURCE/'input_snapshot.csv',SOURCE/'recording_map.csv',
           AUDIT/'score_regression/official_scores.csv',ROOT/'20261112/random_holdout22_6/predictions.csv']
    before={p:sha(p) for p in carry}

    # One uniformly shuffled list of all sets of six. Condition-specific sampling is
    # uniform without replacement from only the retained people. Sharing the order
    # limits split noise across choices and does not use any outcomes.
    sets=np.array(list(combinations(range(28),6)),dtype=np.int8)
    rng=np.random.default_rng(SPLIT_SEED)
    sets=sets[rng.permutation(len(sets))]
    masks=(1 << sets.astype('uint32')).sum(axis=1,dtype='uint32')
    chosen=[]
    for drop in combos:
        valid=(masks & sum(1 << j for j in drop))==0
        found=np.flatnonzero(valid)[:n]
        assert len(found)==n and len(np.unique(found))==n
        chosen.append(found)
    rows=np.unique(np.concatenate(chosen)); union=sets[rows]
    selections=[np.searchsorted(rows,k) for k in chosen]
    assert np.array_equal(rows[selections[0]],chosen[0])
    tests=[union]+[union[k] for k in selections[1:]]
    pred=[np.full((len(t),3,6),-1,dtype=np.int8) for t in tests]
    absent=[np.zeros(len(t), dtype=bool) for t in tests]

    # Match the published seed's probabilities; also verify the fast path against
    # the reference functions on ordinary and missing-class-train splits.
    orig_test=tuple(sorted(np.random.default_rng(2026111201).permutation(28)[22:]));
    orig_train=tuple(j for j in range(28) if j not in orig_test)
    old=pd.read_csv(ROOT/'20261112/random_holdout22_6/predictions.csv')
    old_p=np.stack([old[old.family==m].set_index('participant_id').loc[[d.ids[j] for j in orig_test],['p_low','p_mid','p_high']].to_numpy() for m in MODELS])
    err0=float(abs(fit(orig_train,orig_test)-old_p).max()); assert err0<1e-7
    from run import patient_aggregate
    fast_error=0.
    nonflag_mids=[j for j in range(28) if d.coarse[j]==1 and j not in candidates]
    special=tuple(sorted(nonflag_mids+[j for j in range(28) if d.coarse[j]!=1][:2]))
    for drop,te in [(combos[k],tuple(tests[k][0 if k!=0 else selections[0][0]])) for k in (0,1,8,18,28,31)]+[(tuple(candidates),special)]:
        train=tuple(j for j in range(28) if j not in drop and j not in te)
        p=fit(train,te)
        for m,model in enumerate(MODELS):
            tr,ti=d.rows(train),d.rows(te);_,ref,_=patient_aggregate(d,ti,d.predict(model,tr,ti)[0]);
            fast_error=max(fast_error,float(abs(p[m]-ref).max()))
        d.fit_cache.clear()
    assert fast_error<1e-7

    jobs=[(i,j,combos[i],t[j:j+100]) for i,t in enumerate(tests) for j in range(0,len(t),100)]
    total=sum(map(len,tests));print('START',total,'train/test sets; model fits',total*3,'workers',workers,flush=True)
    done=0; milestone=15000
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),initializer=init) as pool:
        for i,j,xx,missing in pool.map(run_batch,jobs,chunksize=1):
            pred[i][j:j+len(xx)]=xx;absent[i][j:j+len(xx)]=missing;done+=len(xx)
            if done>=milestone or done==total:
                print('DONE',done,'/',total,'seconds',round(time.perf_counter()-start,1),flush=True)
                milestone=done+15000
    assert done==total and all((x>=0).all() for x in pred)
    # The fixed baseline predictions for every matched split are stored once.
    baseline_absent=absent[0]; baseline_full=pred[0]
    summarize(out,d,combos,selections,union,pred,[baseline_absent[selections[0]],*absent[1:]])
    np.savez_compressed(out/'split_predictions.npz',participants=np.array(d.ids),truth=d.coarse,
                        matched_baseline_tests=union,matched_baseline_predictions=baseline_full,
                        selected_index=np.array(selections),predictions=np.stack([baseline_full[selections[0]],*pred[1:]]),
                        no_middle_training=np.stack([baseline_absent[selections[0]],*absent[1:]]),
                        exclusion=np.array(['+'.join(d.ids[j] for j in k) or 'none' for k in combos]),models=np.array(MODELS))
    assert all(sha(p)==before[p] for p in carry)
    meta=dict(seed=SPLIT_SEED, n_trials_per_condition=n, n_exclusion_conditions=len(combos)-1, candidate_ids=[d.ids[i] for i in candidates],
              n_unique_original_designs=n*len(combos), n_unique_full_train_baseline_splits=len(union),
              n_extra_matched_baseline_splits=len(union)-n, n_models=3,n_fits_in_simulation=total*3,
              original_seed_max_copy_diff=err0, reference_fast_path_max_diff=fast_error, sources_unchanged=len(carry),
              evaluation='Uniform without replacement; after exclusion 28-k remain; fixed 6 test, 22-k train; no class stratification. Matched comparison adds excluded participants back only into training.',
              boot_interpretation='descriptive reweighting of per-person effects; correlated training sets; conditional on excluded subjects, exploratory, not independent-population confidence intervals',
              seconds=round(time.perf_counter()-start,2))
    (out/'validation.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(meta,flush=True)


if __name__=='__main__':
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument('--trials',type=int,default=5000);ap.add_argument('--workers',type=int,default=16)
    ap.add_argument('--out',type=Path,default=HERE/'pre_split_exclusion');a=ap.parse_args();target=a.out.resolve()
    if not target.is_relative_to(HERE) or a.trials<2 or a.trials>100947 or a.workers<1:ap.error('invalid settings')
    main(a.trials,a.workers,target)
