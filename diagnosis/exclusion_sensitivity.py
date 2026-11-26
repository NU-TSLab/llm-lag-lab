"""Paired subject exclusion tests; no original files or labels are edited."""
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter
import argparse
import json
import time

from run import HERE,ROOT,AI,Data,patient_aggregate,measure,sha,write,np,pd

SEED=2026112602
MODELS=('text','audio','fusion')
COLOURS=('低','中','高')
G={}


def init():
    G['d']=Data()
    G['ids']=tuple(pd.read_csv(HERE/'middle_error_cases/対象者一覧.csv')['被験者ID'])
    G['suspects']=tuple(G['d'].ids.index(p) for p in G['ids'])
    assert len(G['suspects'])==5 and np.all(G['d'].coarse[list(G['suspects'])]==1)


def fit(train,test):
    d=G['d']
    assert not (set(train)&set(test)) and len(set(train))==len(train)
    tr,te=d.rows(train),d.rows(test)
    prob=[]
    for m in MODELS:
        out,_,_=d.predict(m,tr,te)
        ids,p,_=patient_aggregate(d,te,out)
        assert tuple(ids)==tuple(test) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
        prob.append(p)
    return np.asarray(prob)


def trial(arg):
    no,test,paired=arg;d=G['d'];flag=G['suspects'];n0=d.unconverged
    train=tuple(i for i in range(28) if i not in test)
    cases={'keep_all_22': ()}
    if paired:
        rng=np.random.default_rng(np.random.SeedSequence([SEED,no]))
        cases['exclude_all_5']=flag
        candidates=[i for i in train if d.coarse[i]==1]
        matched5=[c for c in combinations(candidates,5) if c!=flag]
        if matched5:cases['control_drop_5_middle']=matched5[int(rng.integers(len(matched5)))]
        clean_mid=[i for i in candidates if i not in flag]
        if clean_mid:cases['control_drop_1_other_middle']=(int(rng.choice(clean_mid)),)
        for i in flag:cases['exclude_'+d.ids[i]]=(i,)
    result={}
    for k,removed in cases.items():
        assert set(removed).issubset(train)
        result[k]=(tuple(d.ids[i] for i in removed),fit(tuple(i for i in train if i not in removed),test))
    d.fit_cache.clear()
    assert d.unconverged==n0
    return no,test,result


def choose_splits(pop,n,rng):
    universe=list(combinations(pop,6))
    return [universe[i] for i in rng.choice(len(universe),n,replace=False)]


def summaries(block):
    out=[]
    for (panel,name,model),g in block.groupby(['panel','condition','model'],sort=False):
        metrics=measure(g.true,g.pred)
        by_split=g.assign(correct=g.true.eq(g.pred)).groupby('trial').correct.mean()
        f1s=[]
        for _,fold in g.groupby('trial',sort=False):
            c=np.bincount(fold.true.to_numpy()*3+fold.pred.to_numpy(),minlength=9).reshape(3,3)
            support=c.sum(0)+c.sum(1);f1s.append(np.divide(2*c.diagonal(),support,out=np.zeros(3),where=support>0).mean())
        out.append(dict(panel=panel,condition=name,model=model,folds=len(by_split),unique_people=g.participant_id.nunique(),
                        n_train=int(g.n_train.iloc[0]),n_middle=int(g.true.eq(1).sum()),
                        sd_split_accuracy=by_split.std(ddof=1),min_split=by_split.min(),max_split=by_split.max(),
                        perfect_splits=int(by_split.eq(1).sum()),mean_fold_macro_f1_fixed3=np.mean(f1s),**metrics))
    return out


def paired_comparisons(data,out):
    q=data[data.panel=='same_test_6']; bases=['keep_all_22','control_drop_1_other_middle','control_drop_5_middle'];outrows=[];persons=[]
    rng=np.random.default_rng(SEED)
    for m,b in q.groupby('model'):
        piv=b.assign(correct=b.true.eq(b.pred)).pivot(index=['trial','participant_id','true'],columns='condition',values='correct')
        for tag in sorted(set(piv.columns)-set(bases)):
            base1=bases[2] if tag=='exclude_all_5' else bases[1]
            for ref in ('keep_all_22',base1):
                pair=piv[[tag,ref]].dropna().astype(int); delta=pair[tag]-pair[ref]
                idx=delta.index; mid=idx.get_level_values('true')==1; dd=delta.to_numpy()
                byperson=delta.groupby('participant_id').mean()
                boot=byperson.to_numpy()[rng.integers(0,len(byperson),(10000,len(byperson)))].mean(axis=1)
                byfold=delta.groupby('trial').mean()
                outrows.append(dict(model=m,condition=tag,ref=ref,splits=idx.get_level_values('trial').nunique(),
                   events=len(pair),accuracy_ref=pair[ref].mean(),accuracy_test=pair[tag].mean(),delta=dd.mean(),
                   middle_delta=dd[mid].mean(),rescued=int((dd>0).sum()),harmed=int((dd<0).sum()),
                   improved_splits=int(byfold.gt(0).sum()),worse_splits=int(byfold.lt(0).sum()),tied_splits=int(byfold.eq(0).sum()),
                   paired_fold_sd=byfold.std(),person_equal_delta=byperson.mean(),
                   descriptive_person_boot_p025=np.quantile(boot,.025),descriptive_person_boot_p975=np.quantile(boot,.975)))
                for pid,g in delta.groupby('participant_id'):
                    persons.append(dict(model=m,condition=tag,ref=ref,participant_id=pid,n=len(g),delta=g.mean(),
                                        rescued=int(g.gt(0).sum()),harmed=int(g.lt(0).sum())))
    write(out,'paired_effects.csv',outrows);write(out,'paired_changes_by_evaluated_person.csv',persons)


def check_quality(out):
    d=G['d']; people=set(G['ids'])
    inv=pd.read_csv(HERE/'tables/audio_inventory.csv');raw=pd.read_csv(ROOT/'20261109/two_hour_research_audit/raw_quality/recordings.csv')
    tr=pd.read_csv(AI/'新規_回答内容ラベル168.csv');s=pd.read_csv(ROOT/'20261112/item_difficulty_weighting/再採点_全28名.csv').set_index('participant_id')
    review=pd.read_csv(ROOT/'20261109/listening_audit_review/annotation_review.csv');quality=[];checks=[]
    for i,p in enumerate(d.ids):
        b=inv[inv.participant_id==p];a=b[b.kind=='answer'];r=raw[raw.recording.isin(b.recording)];q=tr[tr.participant_id==p]
        assert a.question_id.nunique()==6 and len(b)==len(r)==7 and len(q)==6
        score=float(s.loc[p,[f'問{j}_正誤' for j in range(1,26)]].astype(float).sum()*4)
        finite=np.isfinite(a[['duration_s','rms_dbfs','vad_active_s','non_activity_fraction']]).all().all()
        qflags={k:int(r[k].sum()) for k in r.columns if k.startswith('flag_')}
        row=dict(participant_id=p,suspect=p in people,cohort=d.cohort[i],paper_score=d.scores[i],score_recalc=score,
                 score_reconciles=score==d.scores[i],paper_class=COLOURS[d.coarse[i]],
                 answer_files=len(a),baseline_files=int(b.kind.eq('baseline').sum()),answer_texts_nonempty=int(q.transcript_original.fillna('').str.strip().ne('').sum()),
                 seconds_min=a.duration_s.min(),seconds_median=a.duration_s.median(),mean_rms_dbfs=a.rms_dbfs.mean(),
                 activity_level_gap_median=a.level_contrast_db.median(),
                 exact_near_duplicate_flags=0,finite_audio_qc=bool(finite),
                 provisional_oral_low=int(q.answer_label.eq('低').sum()),
                 previous_listening_windows=int(review.participant_id.eq(p).sum()),**qflags)
        if p in people:
            for f in b.itertuples():
                actual=sha(ROOT/f.file);checks.append(dict(participant_id=p,recording=f.recording,sha_match=actual==f.sha256))
            row['current_wav_hash_match']=all(z['sha_match'] for z in checks if z['participant_id']==p)
        quality.append(row)
    current=json.loads((HERE/'tables/run_summary.json').read_text())
    assert current['raw_quality']['n_exact_pairs']==current['raw_quality']['n_near_flags']==0
    write(out,'data_quality_by_person.csv',quality);write(out,'candidate_hash_recheck.csv',checks)
    assert len(checks)==35 and all(z['sha_match'] for z in checks)


def main(n,workers,out):
    start=time.perf_counter();init();d=G['d'];flag=set(G['suspects']);keep=[i for i in range(28) if i not in flag]
    out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(SEED)
    overall=choose_splits(list(range(28)),n,rng);paired=choose_splits(keep,n,rng)
    seed_order=np.random.default_rng(2026111201).permutation(28);origin=tuple(sorted(seed_order[22:]));assert not flag.intersection(origin)
    orig_trial=[(0,origin,True)]
    tasks=list(enumerate(overall,1))+list(enumerate(paired,n+1))
    tasks=[(k,t,k>n) for k,t in tasks]+orig_trial
    rows=[];splitrows=[];fitcounts=Counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),initializer=init) as pool:
        for k,(no,te,conditions) in enumerate(pool.map(trial,tasks,chunksize=12),1):
            panel='original_seed' if no==0 else 'same_test_6' if no>n else 'all28_random'
            for con,(removed,ps) in conditions.items():
                fitcounts[panel]+=len(MODELS)
                splitrows.append(dict(panel=panel,trial=no,condition=con,evaluated=';'.join(d.ids[i] for i in te),
                                      removed_from_training=';'.join(removed),n_train=22-len(removed)))
                for m,prob in zip(MODELS,ps):
                    for i,q in zip(te,prob):
                        row=dict(panel=panel,trial=no,condition=con,model=m,participant_id=d.ids[i],
                                 n_train=22-len(removed),true=d.coarse[i],pred=int(q.argmax()),p_low=q[0],p_mid=q[1],p_high=q[2],
                                 suspect=i in flag,cohort=d.cohort[i]);rows.append(row)
            if k%500==0 or k==len(tasks): print('split',k,'/',len(tasks),'seconds',round(time.perf_counter()-start,1),flush=True)
    block=pd.DataFrame(rows);write(out,'split_manifest.csv',splitrows)
    block.to_csv(out/'all_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    write(out,'model_summary.csv',summaries(block))
    paired_comparisons(block,out)
    test=block[block.panel=='all28_random'].copy();test['correct']=test.true==test.pred
    per=test.groupby(['model','participant_id','true','suspect']).correct.agg(['size','sum','mean']).reset_index()
    write(out,'person_error_rates_all28.csv',per.assign(error_rate=1-per['mean']))
    test_only=[]
    for m,z in test.groupby('model'):
        for label,k in [('whole_test',z),('same_predictions_after_hiding_flagged',z[~z.suspect]),
                        ('flagged_middle_only',z[z.suspect]),('unflagged_middle_only',z[~z.suspect & z.true.eq(1)])]:
            test_only.append(dict(model=m,view=label,test_events=len(k),unique_people=k.participant_id.nunique(),
                                  class_counts=np.bincount(k.true,minlength=3).tolist(),correct=int(k.correct.sum()),accuracy=k.correct.mean()))
    write(out,'test_filter_only.csv',test_only)
    check_quality(out)
    old=pd.read_csv(ROOT/'20261112/random_holdout22_6/predictions.csv').sort_values(['family','participant_id'])
    rr=block[(block.panel=='original_seed') & (block.condition=='keep_all_22')].sort_values(['model','participant_id']);assert list(rr.participant_id)==list(old.participant_id)
    diff=float(abs(rr[['p_low','p_mid','p_high']].to_numpy()-old[['p_low','p_mid','p_high']].to_numpy()).max())
    assert diff<1e-6
    (out/'run_summary.json').write_text(json.dumps(dict(seed=SEED,repeat_per_panel=n,models=list(MODELS),prespecified_candidates=list(G['ids']),
        unique_people_total=len(d.ids),unique_people_common_test=len(keep),old_single_seed_max_prob_diff=diff,
        fits_by_panel=fitcounts,seconds=round(time.perf_counter()-start,2),
        notes='No folds tuned or persons removed from input data. Replicates are not independent people. Control removals preserve the labels and size of treatment removals, but not necessarily the cohort. Group control may contain other flagged candidates.'),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trials',type=int,default=2000);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--out',type=Path,default=HERE/'exclusion_sensitivity');args=p.parse_args();out=args.out.resolve()
    if not out.is_relative_to(HERE) or not 1<=args.trials<=100947 or args.workers<1:p.error('invalid output or counts')
    main(args.trials,args.workers,out)
