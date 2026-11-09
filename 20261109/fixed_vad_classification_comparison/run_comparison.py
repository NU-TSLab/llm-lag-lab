"""Fixed-classifier VAD comparison, all processing local; no source/model overwrite."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,hashlib,importlib.util,warnings,time
import numpy as np
import pandas as pd
from scipy.stats import binomtest,spearmanr
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
AUD=ROOT/'20261107/vad_listening_audit'
sys.path.insert(0,str(ROOT/'20261029/six_step_diagnostics'));import analyze as a
spec=importlib.util.spec_from_file_location('human_scorer',AUD/'score_annotations.py')
hs=importlib.util.module_from_spec(spec);spec.loader.exec_module(hs)
F=['response_onset_latency_seconds','continuous_speech_mean_seconds','internal_speech_ratio']
CONDITIONS=['energy_current','rvad_native','energy_separated','rvad_separated']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(x,name):pd.DataFrame(x).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def dump(x,name):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def runs(mask):return a.m.spans(mask)
def join(mask):
    mask=mask.copy()
    for s,e in runs(~mask):
        if s>0 and e<len(mask) and e-s<20:mask[s:e]=True
    return mask
def features(activity,grouping=None):
    group=activity if grouping is None else grouping;r=runs(group)
    if not len(r):return [np.nan]*3
    first,last=r[0][0],r[-1][1]
    # Same operation order as existing ratio implementation for exact baseline reproduction.
    pauses=np.array([(e-s)*.01 for s,e in runs(~activity) if s>first and e<last])
    return [first*.01,float(np.mean([(e-s)*.01 for s,e in r])),float(1-pauses.sum()/((last-first)*.01))]
def bh(p):
    p=np.asarray(p);order=np.argsort(p);q=np.empty(len(p))
    q[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def infer(v,name,modes):
    G=a.r.G;rows=[];folds=[]
    for ev,tr,te,_ in G['folds']:
        assert not set(G['who'][tr])&set(G['who'][te])
        x0=v[G['aidx']];n=v[G['nidx']]
        floor=np.maximum(np.nanmedian(abs(n[tr]),axis=0)*.1,.001)
        assert np.isfinite(floor).all()
        x=(x0-n)/(abs(n)+floor)
        for q in np.unique(G['q']):
            med=np.nanmedian(x[tr[G['q'][tr]==q]],axis=0);assert np.isfinite(med).all()
            x[G['q']==q]-=med
        for mode in modes:
            xx=G['text'] if mode=='text' else x if mode=='audio' else np.c_[G['text'],x]
            clf=a.m.classifier().fit(xx[tr],G['y'][tr]);p=a.m.probabilities(clf,xx[te])
            assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
            for i,pp in zip(te,p):
                row=a.probrow(name,ev,mode,int(i),pp,G['y'][i]);row['audio_features_missing']=int(np.isnan(x[i]).sum());rows.append(row)
            lr=clf.named_steps['logisticregression']
            assert int(lr.n_iter_.max())<lr.max_iter
            folds.append(dict(condition=name,evaluation=ev,mode=mode,
                held_out=';'.join(sorted(set(G['who'][te]))),n_train_people=len(set(G['who'][tr])),
                n_test_people=len(set(G['who'][te])),n_train_answers=len(tr),n_test_answers=len(te),
                train_missing_cells=int(np.isnan(xx[tr]).sum()),test_missing_cells=int(np.isnan(xx[te]).sum()),
                iterations=int(lr.n_iter_.max()),disjoint_people=True))
    ans=pd.DataFrame(rows);return ans,a.aggregate_answers(ans),folds

def human_audit(masks):
    source=AUD/'聴取確認_回答 (1).json';before=sha(source)
    rows=json.loads(source.read_text(encoding='utf-8-sig'))
    base={x['audit_id']:x for x in json.loads((AUD/'reviewer/items.json').read_text())}
    key=pd.read_csv(AUD/'private/selection_key.csv').set_index('audit_id');counts=[]
    for row in rows:
        rid=row['audit_id']
        if rid=='A028':continue # Almost entirely laughter, no exact linguistic boundaries confirmed.
        b=base[rid];k=key.loc[rid];rec=int(k.recording)
        iv=hs.parse_intervals(row['speech_intervals_clip_seconds'],b['focus_start_clip_s'],b['focus_end_clip_s']);assert iv is not None
        z=np.load(AUD/'private'/f'recording_{rec:03d}.npz');t=z['times'];ix=(t>=k.start)&(t<k.end);t=t[ix]-b['clip_start_original_s']
        h=np.zeros(len(t),bool);guard=np.ones(len(t),bool)
        for s,e in iv:h|=(t>=s)&(t<e);guard&=(abs(t-s)>=.1)&(abs(t-e)>=.1)
        for condition,all_masks in masks.items():
            for scope,g in [('all_frames',np.ones(len(t),bool)),('guard100ms',guard)]:
                p=all_masks[rec][ix][g];y=h[g]
                counts.append(dict(condition=condition,audit_id=rid,participant_id=k.participant_id,
                    selection=k.selection,population_cells=k.population_cells,boundary_scope=scope,
                    tp=float(np.sum(p&y)*.01),fp=float(np.sum(p&~y)*.01),fn=float(np.sum(~p&y)*.01),tn=float(np.sum(~p&~y)*.01)))
    d=pd.DataFrame(counts);summary=[]
    for keys,g in d.groupby(['condition','selection','boundary_scope']):
        summary.append(dict(zip(['condition','selection','boundary_scope'],keys),n_items=len(g),**hs.metrics(g)))
    for keys,g in d[d.selection=='random'].groupby(['condition','boundary_scope']):
        assert len(g)==24;w=g.copy()
        for c in ['tp','fp','fn','tn']:w[c]*=w.population_cells/6
        summary.append(dict(condition=keys[0],selection='random_stratum_weighted_complete24',boundary_scope=keys[1],n_items=24,**hs.metrics(w)))
    save(d,'human_audit_per_item.csv');save(summary,'human_audit_metrics.csv');assert sha(source)==before

def main():
    start=time.monotonic();a.r.init();G=a.r.G
    sources=pd.read_csv(a.r.OUT/'source_hashes_private.csv');mapping=pd.read_csv(a.r.OUT/'recording_map.csv')
    assert mapping.participant_id.tolist()==list(G['who'])
    protocol=dict(classifier=a.m.classifier().get_params()['logisticregression'].get_params(),
        conditions=CONDITIONS,reference='energy_current',feature_order=F,selection='Fixed conditions; no parameter search or classifier selection.',
        human_rule='Linguistic speech, fillers and voiced hesitation included; breath/laughter/noise separate. Automatic binary VAD cannot enforce all event classes. A028 excluded only from human validation, not from classification.',
        missing='All 168 answers retained. No-activity=>NaN; train-only nanmedian for floors/question centers; original train-median imputer and RobustScaler.',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),OUT/'測定ルールと比較計画.md',AUD/'聴取確認_回答 (1).json',a.r.OUT/'input_snapshot.csv',AUD/'protocol.json',ROOT/'20261029/six_step_diagnostics/analyze.py',ROOT/'20261019/comprehension_models/model_utils.py']})
    dump(protocol,'protocol.json')
    arrays={c:[] for c in CONDITIONS};masks={c:[] for c in CONDITIONS};features_rows=[];metadata={}
    for i,row in enumerate(G['d'].itertuples()):
        metadata[int(G['aidx'][i])]=dict(participant_id=row.participant_id,question_id=row.question_id,cohort=row.cohort,kind='answer')
        metadata[int(G['nidx'][i])]=dict(participant_id=row.participant_id,question_id='baseline',cohort=row.cohort,kind='baseline')
    for rec,r in enumerate(sources.itertuples()):
        assert rec==r.recording and sha(Path(r.path))==r.sha256
        z=np.load(AUD/'private'/f'recording_{rec:03d}.npz');assert str(z['sha'])==r.sha256
        n=len(z['times']);eraw=z['energy_unmerged'][:n];energy=z['energy'];rv=z['rvad'];assert len(eraw)==n
        measured={'energy_current':(energy,energy),'rvad_native':(rv,rv),
                  'energy_separated':(eraw,energy),'rvad_separated':(rv,join(rv))}
        for c,(activity,group) in measured.items():
            v=features(activity,group);arrays[c].append(v);masks[c].append(activity)
            features_rows.append(dict(condition=c,recording=rec,**metadata[rec],
                **dict(zip(F,v)),detected_activity_seconds=float(activity.sum()*.01),
                grouping_count=len(runs(group)),duration_seconds=r.duration,activity_missing=not np.isfinite(v).any()))
    arrays={k:np.asarray(v) for k,v in arrays.items()}
    legacy,_=a.r.features(a.WIN);assert np.allclose(legacy,arrays['energy_current'],atol=1e-10,rtol=1e-10)
    # Separation leaves onset fixed; energy separation changes only ratio, rVAD separation only run mean.
    assert np.allclose(arrays['energy_current'][:,:2],arrays['energy_separated'][:,:2],equal_nan=True)
    assert np.allclose(arrays['rvad_native'][:,[0,2]],arrays['rvad_separated'][:,[0,2]],equal_nan=True)
    save(features_rows,'recording_features.csv');human_audit(masks)
    answers=[];people=[];folds=[]
    aa,pp,ff=infer(arrays['energy_current'],'text_reference',('text',));answers.append(aa);people.append(pp);folds+=ff
    for c,v in arrays.items():
        aa,pp,ff=infer(v,c,('audio','fusion'));answers.append(aa);people.append(pp);folds+=ff
        print(c,'complete',round(time.monotonic()-start,1),'s',flush=True)
    ans=pd.concat(answers,ignore_index=True);person=pd.concat(people,ignore_index=True)
    metrics=a.summarize(person);save(ans,'answer_probabilities.csv');save(person,'participant_predictions.csv');save(metrics,'classification_metrics.csv');save(folds,'fold_audit.csv')
    expected={'old20_LOPO':dict(text=9,audio=17,fusion=17),'all28_LOPO':dict(text=14,audio=22,fusion=23),'old20_to_new8':dict(text=6,audio=3,fusion=4)}
    for ev,mm in expected.items():
        for mode,num in mm.items():
            c='text_reference' if mode=='text' else 'energy_current'
            actual=metrics[(metrics.condition==c)&(metrics.evaluation==ev)&(metrics['mode']==mode)].correct.item()
            assert actual==num,(ev,mode,actual,num)
    comparisons=[];changes=[];rng=np.random.default_rng(20261109)
    pairs=[('energy_current','rvad_native'),('energy_current','energy_separated'),('rvad_native','rvad_separated')]
    for ev in a.r.EVALS:
        for mode in ['audio','fusion']:
            for old,new in pairs:
                b=person[(person.evaluation==ev)&(person['mode']==mode)&(person.condition==old)].set_index('participant_id').sort_index()
                v=person[(person.evaluation==ev)&(person['mode']==mode)&(person.condition==new)].set_index('participant_id').reindex(b.index)
                delta=(v.predicted==v.truth).to_numpy(int)-(b.predicted==b.truth).to_numpy(int)
                up=int(np.sum(delta>0));down=int(np.sum(delta<0));ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975])
                comparisons.append(dict(evaluation=ev,mode=mode,before=old,after=new,n=len(v),improved=up,worsened=down,
                    accuracy_difference=float(delta.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),
                    mcnemar_p=float(binomtest(up,up+down,.5).pvalue) if up+down else 1.,interval_scope='Fixed paired predictions, participant bootstrap; exploratory, not model-refit or independent validation.'))
                for pid in b.index:
                    changes.append(dict(evaluation=ev,mode=mode,before_condition=old,after_condition=new,
                        participant_id=pid,cohort=b.loc[pid].cohort,truth=b.loc[pid].truth,
                        before=b.loc[pid].predicted,after=v.loc[pid].predicted,
                        improved=bool(b.loc[pid].predicted!=b.loc[pid].truth and v.loc[pid].predicted==v.loc[pid].truth),
                        worsened=bool(b.loc[pid].predicted==b.loc[pid].truth and v.loc[pid].predicted!=v.loc[pid].truth)))
    comparisons=pd.DataFrame(comparisons);comparisons['mcnemar_bh_q_18']=bh(comparisons.mcnemar_p)
    save(comparisons,'paired_comparisons.csv');save(changes,'participant_changes.csv')
    # Audio effect relative to exactly the same text-only predictions.
    text_changes=[]
    for ev in a.r.EVALS:
        t=person[(person.evaluation==ev)&(person['mode']=='text')].set_index('participant_id')
        for c in CONDITIONS:
            p=person[(person.evaluation==ev)&(person['mode']=='fusion')&(person.condition==c)].set_index('participant_id')
            for pid in t.index:
                text_changes.append(dict(condition=c,evaluation=ev,participant_id=pid,cohort=t.loc[pid].cohort,truth=t.loc[pid].truth,text=t.loc[pid].predicted,fusion=p.loc[pid].predicted,
                    improved=bool(t.loc[pid].predicted!=t.loc[pid].truth and p.loc[pid].predicted==p.loc[pid].truth),
                    worsened=bool(t.loc[pid].predicted==t.loc[pid].truth and p.loc[pid].predicted!=p.loc[pid].truth)))
    save(text_changes,'audio_effect_vs_text.csv')
    # Descriptive raw-feature changes and person-median score correlations (not168 independent people).
    fr=pd.DataFrame(features_rows);diffs=[];corr=[]
    scores=pd.read_csv(ROOT/'20261028/cohort_audit/participant_features.csv').set_index('participant_id').test_score
    for kind in ['answer','baseline']:
        base=fr[(fr.condition=='energy_current')&(fr.kind==kind)].set_index('recording')
        for c in CONDITIONS[1:]:
            cur=fr[(fr.condition==c)&(fr.kind==kind)].set_index('recording').reindex(base.index)
            for cohort in ['old20','new8','all28']:
                ix=np.ones(len(base),bool) if cohort=='all28' else base.cohort.to_numpy()==cohort
                for f in F:
                    b=base.loc[ix,f].to_numpy();v=cur.loc[ix,f].to_numpy();ok=np.isfinite(b)&np.isfinite(v);dd=v[ok]-b[ok]
                    diffs.append(dict(kind=kind,cohort=cohort,condition=c,feature=f,n_pairs=int(ok.sum()),n_missing_pairs=int((~ok).sum()),
                        reference_median=float(np.nanmedian(b)),new_median=float(np.nanmedian(v)),median_paired_change=float(np.median(dd)),
                        increased=int(np.sum(dd>1e-10)),decreased=int(np.sum(dd< -1e-10)),unchanged=int(np.sum(abs(dd)<=1e-10))))
    for c,g in fr[fr.kind=='answer'].groupby('condition'):
        med=g.groupby('participant_id')[F].median()
        for cohort,ids in [('old20',G['old']),('new8',sorted(set(G['ids'])-set(G['old']))),('all28',G['ids'])]:
            for f in F:
                x=med.reindex(ids)[f];y=scores.reindex(ids);ok=x.notna()&y.notna();rho,p=spearmanr(x[ok],y[ok])
                corr.append(dict(condition=c,cohort=cohort,feature=f,n_people=int(ok.sum()),rho=float(rho),p=float(p)))
    corr=pd.DataFrame(corr);corr['bh_q_36']=bh(corr.p);save(corr,'person_median_score_correlations.csv');save(diffs,'feature_changes.csv')
    for r in sources.itertuples():assert sha(Path(r.path))==r.sha256
    validation=dict(original_energy_features_reproduced=True,original_classification_counts_reproduced=True,
        original_audio_hashes_verified=196,answer_rows=168,participants=28,baseline_recordings=28,
        recording_rows=len(fr),participant_prediction_rows=len(person),answer_prediction_rows=len(ans),
        no_activity_recordings={c:np.flatnonzero(np.isnan(v).all(1)).tolist() for c,v in arrays.items()},
        disjoint_participants_all_folds=bool(pd.DataFrame(folds).disjoint_people.all()),
        all_models_converged=True,labels_unchanged=True,original_models_unchanged=True,
        breath_laughter_automatically_classified=False,manual_label_overrides_used_for_classification=False,
        independent_final_validation=False,seconds=round(time.monotonic()-start,2))
    dump(validation,'validation.json');print(json.dumps(validation,ensure_ascii=False,indent=2))
    print(metrics[metrics.evaluation.isin(a.r.EVALS)][['condition','evaluation','mode','correct','n','macro_f1','middle_recall']].to_string(index=False))

if __name__=='__main__':main()
