"""One-knob VAD perturbations, text repetition, and acquisition/prediction provenance."""
from pathlib import Path
from run import ROOT,HERE,SOURCE,AI,AUDIT,HISTORY,SEED,Data,evaluate,write,sha,argparse,np,pd,pool,patient_aggregate,measure
import re,unicodedata,json


def run(outdir):
    t=outdir/'tables';t.mkdir(parents=True,exist_ok=True)
    d=Data();lopo=d.splits('all28');transfer=d.splits('old20_to_new8')
    default=dict(zip(d.feature_adapter.PARAMS,[.35,30.,0.,.15,.1]))
    selected=dict(zip(d.feature_adapter.PARAMS,[.425,25.,1.,.2,.08]))
    a,n=d.map.answer.to_numpy(),d.map.baseline.to_numpy()
    archive=ROOT/'20261019/comprehension_models/artifacts'
    source={}
    for f in (SOURCE/'energy_cache.npz', SOURCE/'input_snapshot.csv', SOURCE/'recording_map.csv',
              SOURCE/'source_hashes_private.csv', HISTORY/'train27_test1_predictions.npz', HISTORY/'splits.csv',
              ROOT/'20261028/extended_vad_search/run.py', ROOT/'20261112/hierarchical_class_granularity/experiment.py',
              ROOT/'20261019/comprehension_models/model_utils.py', ROOT/'20261019/comprehension_models/train_models.py',
              ROOT/'20261019/comprehension_models/predict.py', ROOT/'20261022/onset_fluency_validation/private/source_manifest.csv',
              AUDIT/'score_regression/official_scores.csv', AUDIT/'review_packet/人間確認_記入欄.csv',
              AUDIT/'labels/profiles.csv', AUDIT/'labels/agreement_with_prior_ai.csv',
              AI/'新規_回答内容ラベル168.csv',ROOT/'20261112/item_difficulty_weighting/再採点_全28名.csv',
              archive/'training_features_120.csv',archive/'lopo_participant_predictions.csv'):
        source[f]=sha(f)
    rows=[]
    for model,cfg in [('legacy_deploy',default),('frozen_selected',selected)]+[(f'only_revert_{k}',dict(selected,**{k:default[k]})) for k in default]:
        vv,qc=d.feature_adapter.features(cfg);assert vv is not None,qc
        d.raw=vv[a];d.reference=vv[n];d.fit_cache.clear()
        for scope,splits in [('lopo',lopo),('old20_new8',transfer)]:
            for fam in ('fusion','audio'):
                z,_,_=evaluate(d,splits,scope,fam)
                rows.append(dict(vad=model,**cfg,**z))
    write(t,'vad_one_factor.csv',rows)
    # Refit the older packaged-method LOPO without invoking its write-producing train_models.py.
    model_api=d.feature_adapter.m
    old=pd.read_csv(archive/'training_features_120.csv');anchor=pd.read_csv(archive/'lopo_participant_predictions.csv')
    legacy=[]
    for family in ('audio','text_audio'):
        count=correct=matches=0;maximum=0.
        for pid in old.participant_id.unique():
            tr=old[old.participant_id!=pid];te=old[old.participant_id==pid];prep=model_api.fit_preprocessor(tr)
            model=model_api.classifier().fit(model_api.transform(tr,prep,family),tr.true_label)
            p=model_api.aggregate(model_api.probabilities(model,model_api.transform(te,prep,family)))
            rr=anchor[(anchor.participant_id==pid)&(anchor['mode']==family)].iloc[0]
            maximum=max(maximum,float(abs(p-rr[['prob_低','prob_中','prob_高']].to_numpy(float)).max()))
            correct+=int(model_api.LABELS[p.argmax()]==te.true_label.iloc[0]);matches+=int(model_api.LABELS[p.argmax()]==rr.predicted_label);count+=1
        assert matches==count and maximum<1e-6
        legacy.append(dict(mode=family,n=count,correct=correct,reproduced_preds=matches,max_abs_diff=maximum))
    write(t,'legacy_package_reproduction.csv',legacy)
    d.raw=d.v[a];d.reference=d.v[n];d.fit_cache.clear()
    rng=np.random.default_rng(SEED);matched=[]
    for rep in range(100):
        for target in d.new:
            peers=np.array([i for i in d.new if i!=target]); drop=[]
            for cl in (0,1,2):
                nmatch=int(sum(d.coarse[peers]==cl)); eligible=d.old[d.coarse[d.old]==cl]
                drop.extend(rng.choice(eligible,nmatch,replace=False))
            mixed=np.r_[np.setdiff1d(d.old,drop),peers]
            assert len(mixed)==20 and target not in mixed and all(np.bincount(d.coarse[mixed],minlength=3)==np.bincount(d.coarse[d.old],minlength=3))
            x=d.rows(mixed);te=d.rows([target]);pp,_,_=d.predict('fusion',x,te);v,_=pool(pp)
            matched.append(dict(repeat=rep+1,participant_id=d.ids[target],truth=int(d.coarse[target]),prediction=int(v.argmax()),
                                correct=bool(v.argmax()==d.coarse[target]),train_ids=';'.join(d.ids[i] for i in mixed)))
    write(t,'cohort_matched_replacement.csv',matched)
    by=pd.DataFrame(matched).groupby('participant_id').agg(n=('correct','size'),correct=('correct','sum'),accuracy=('correct','mean')).reset_index()
    write(t,'cohort_matched_replacement_summary.csv',by)

    # Same test answer, training size, class-by-question counts and basis recipe.
    # In the intentionally invalid arm, five answers of the test speaker replace
    # one same-class donor response per question, not the evaluated answer itself.
    mf=pd.read_csv(t/'mfcc_recordings.csv').set_index('recording').loc[a]
    d.extras['mfcc']=mf[[f'mfcc_{i}' for i in range(26)]].to_numpy()
    overlap=[]; n_rows=len(d.x);rng=np.random.default_rng(SEED)
    for family in ('fusion','mfcc'):
        # Same donor schedule for both classifiers.
        rng=np.random.default_rng(SEED);normal=np.zeros((n_rows,3));broken=np.zeros_like(normal)
        for j in range(n_rows):
            who=d.who[j];grp=d.coarse[who];others=d.person_rows[who];peers=others[others!=j]
            proper=np.flatnonzero(d.who!=who);removed=[]
            for r in peers:
                pool0=proper[(d.slots[proper]==d.slots[r])&(d.coarse[d.who[proper]]==grp)]
                removed.append(rng.choice(pool0))
            spoiled=np.r_[np.setdiff1d(proper,removed),peers];te=np.array([j])
            column=lambda z:np.bincount(6*d.coarse[d.who[z]]+d.slots[z],minlength=18)
            assert len(proper)==len(spoiled)==162 and np.array_equal(column(proper),column(spoiled)) and j not in spoiled
            normal[j]=d.predict(family,proper,te)[0][0];broken[j]=d.predict(family,spoiled,te)[0][0]
        for name,ps in [('speaker_disjoint',normal),('speaker_overlap_intentional',broken)]:
            ppl,pagg,_=patient_aggregate(d,np.arange(n_rows),ps)
            for unit,y,p in [('subject',d.coarse[ppl],pagg.argmax(1)),('answer_inherited_not_gold',d.coarse[d.who],ps.argmax(1))]:
                overlap.append(dict(model=family,overlap=name,unit=unit,**measure(y,p)))
    write(t,'matched_answer_overlap_control.csv',overlap)

    q=pd.read_csv(AI/'新規_回答内容ラベル168.csv')
    q['transcript_key']=q.transcript_original.fillna('').map(lambda s:re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s).lower()))
    same=q[q.transcript_key.ne('')].groupby('transcript_key'); repeated=[]
    for _,g in same:
        if g.participant_id.nunique()>1:
            repeated.append(dict(n_answers=len(g),n_people=g.participant_id.nunique(),normalized_characters=len(g.transcript_key.iloc[0]),
                                 anonymized_answer_ids=';'.join(g.participant_id+'_'+g.question_id)))
    write(t,'cross_person_exact_transcript_groups.csv',repeated)
    note=dict(repeated_cross_person_groups=len(repeated),empty_normalized=int(q.transcript_key.eq('').sum()),
              class_matched_replacement_mean_accuracy=float(pd.DataFrame(matched).correct.mean()),
              audio_timing_target='clip origin to first target activity; not original question offset',
              training_pipeline='16 kHz mono, RMS 512 samples / 160 hop, per-recording percentiles',
              package_check='training calls extract_audio(path); prediction passes audio_settings bundled with the model')
    (t/'additional_summary.json').write_text(json.dumps(note,ensure_ascii=False,indent=2))
    write(t,'source_integrity.csv',[dict(path=str(p.relative_to(ROOT)),sha256=h,unchanged_during_additional_run=sha(p)==h) for p,h in source.items()])
    assert all(sha(p)==h for p,h in source.items())
    print(json.dumps(note,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);out=p.parse_args().out.resolve()
    if not out.is_relative_to(HERE):p.error('Output must stay under diagnosis/')
    run(out)
