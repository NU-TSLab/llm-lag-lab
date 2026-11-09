"""Review human annotation return, preserving original and all previous outputs.
No model training, label-based selection, denoising, or source edits.
"""
from pathlib import Path
import sys,json,hashlib,importlib.util
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
AUD=ROOT/'20261107/vad_listening_audit';INPUT=AUD/'聴取確認_回答.json'
spec=importlib.util.spec_from_file_location('prior_scorer',AUD/'score_annotations.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(x,name):pd.DataFrame(x).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def dump(x,name):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    OUT.mkdir(exist_ok=True);before=sha(INPUT)
    rows=json.loads(INPUT.read_text(encoding='utf-8-sig'))
    base={x['audit_id']:x for x in json.loads((AUD/'reviewer/items.json').read_text())}
    key=pd.read_csv(AUD/'private/selection_key.csv').set_index('audit_id')
    assert len(rows)==len({x['audit_id'] for x in rows})==48
    assert {x['audit_id'] for x in rows}==set(base)
    review=[];counts=[];corrections=[];followup=[];cached=[]
    for x in rows:
        rid=x['audit_id'];b=base[rid];k=key.loc[rid]
        for field in ['filename','focus_start_original_s','focus_end_original_s','focus_start_clip_s','focus_end_clip_s','clip_file']:
            assert x[field]==b[field],(rid,field)
        text=x['speech_intervals_clip_seconds'];strict_valid=True
        try:iv=s.parse_intervals(text,b['focus_start_clip_s'],b['focus_end_clip_s'])
        except ValueError:
            strict_valid=False
            # Single explicitly logged syntactic cleanup, no boundary invention.
            assert rid=='A015' and text=='2.40-3.2-',(rid,text)
            clean='2.40-3.2';iv=s.parse_intervals(clean,b['focus_start_clip_s'],b['focus_end_clip_s'])
            corrections.append(dict(audit_id=rid,original=text,derived=clean,
                reason='末尾の余分なハイフンのみを派生データ内で削除。時刻は変更しない。原本未変更。',confirmed_by_user=False))
        state='time_missing' if iv is None else 'laughter_definition_pending' if rid=='A028' else 'syntax_cleanup_unconfirmed' if not strict_valid else 'usable_as_written'
        review.append(dict(audit_id=rid,filename=b['filename'],source_path=b['source_path'],
            original_focus_start=b['focus_start_original_s'],original_focus_end=b['focus_end_original_s'],
            clip_focus_start=b['focus_start_clip_s'],clip_focus_end=b['focus_end_clip_s'],
            events=x['events'],intervals_original=text,status=state,notes=x['notes'],
            selection=k.selection,cohort=k.cohort,kind=k.kind,participant_id=k.participant_id))
        if state!='usable_as_written':
            followup.append(dict(audit_id=rid,filename=b['filename'],original_start=b['focus_start_original_s'],
                original_end=b['focus_end_original_s'],clip_start=b['focus_start_clip_s'],clip_end=b['focus_end_clip_s'],
                issue=state,current_intervals=text,current_events=x['events'],notes=x['notes'],
                request='発話がある区間の時刻を記入。空欄から全2秒が発話とは推測しない。' if iv is None else
                    '「2.40-3.20」の意図でよいか確認。' if rid=='A015' else
                    '笑い以外の説明やフィラーもあるか。笑いだけなら非言語的発声として別に保存する案。'))
        if iv is None:continue
        z=np.load(AUD/'private'/f'recording_{int(k.recording):03d}.npz')
        times=z['times'];ix=(times>=k.start)&(times<k.end);t=times[ix]-b['clip_start_original_s']
        human=np.zeros(len(t),bool);guard=np.ones(len(t),bool)
        for lo,hi in iv:
            human|=(t>=lo)&(t<hi);guard&=(abs(t-lo)>=.1)&(abs(t-hi)>=.1)
        for scenario in ['strict_as_written','syntax_cleanup','laughter_included','laughter_excluded']:
            if rid=='A015' and scenario=='strict_as_written':continue
            if rid=='A028' and scenario in ['strict_as_written','syntax_cleanup']:continue
            h=human if not(rid=='A028' and scenario=='laughter_excluded') else np.zeros(len(t),bool)
            # Boundary guard remains identical between the two laughter conventions.
            for boundary,g in [('all_frames',np.ones(len(t),bool)),('guard100ms',guard)]:
                for m in s.METHODS:
                    p=z[m][ix][g];q=h[g]
                    counts.append(dict(scenario=scenario,audit_id=rid,participant_id=k.participant_id,
                        filename=b['filename'],selection=k.selection,cohort=k.cohort,kind=k.kind,
                        method=m,boundary_scope=boundary,
                        tp=float(np.sum(p&q)*.01),fp=float(np.sum(p&~q)*.01),
                        fn=float(np.sum(~p&q)*.01),tn=float(np.sum(~p&~q)*.01)))
    d=pd.DataFrame(counts);summary=[]
    for keys,g in d.groupby(['scenario','selection','boundary_scope','method']):
        summary.append(dict(zip(['scenario','selection','boundary_scope','method'],keys),
            n_items=g.audit_id.nunique(),n_participants=g.participant_id.nunique(),**s.metrics(g)))
    save(review,'annotation_review.csv');save(corrections,'logged_syntax_cleanup.csv');save(followup,'followup_items.csv')
    save(d,'per_item_counts.csv');save(summary,'detector_metrics.csv')
    # Descriptive subgroup results. Overlapping event categories are never summed together.
    rev=pd.DataFrame(review).set_index('audit_id');sub=[]
    main=d[(d.scenario=='syntax_cleanup')&(d.boundary_scope=='all_frames')]
    for name,pred in [('filler',lambda a:'フィラー' in a.events),('breath',lambda a:'呼吸' in a.events),
                      ('noise',lambda a:'物音' in a.events),('quiet_note',lambda a:'小さな声' in a.notes)]:
        ids=[r.audit_id for r in rev.reset_index().itertuples() if pred(r)]
        for m,g in main[main.audit_id.isin(ids)].groupby('method'):
            sub.append(dict(subgroup=name,method=m,n_items=len(g),**s.metrics(g)))
    save(sub,'event_subgroups_descriptive.csv')
    # Participant-level paired bootstrap: conditional on observed random clips, not whole-corpus accuracy.
    rand=d[(d.scenario=='syntax_cleanup')&(d.boundary_scope=='all_frames')&(d.selection=='random')]
    clustered=rand.groupby(['participant_id','method'])[['tp','fp','fn','tn']].sum()
    people=sorted(rand.participant_id.unique());rng=np.random.default_rng(20261109);ci=[]
    def f1(v):
        tp,fp,fn,tn=np.moveaxis(v,-1,0);den=2*tp+fp+fn
        return np.divide(2*tp,den,out=np.full_like(tp,np.nan,dtype=float),where=den>0)
    for other in ['energy','silero']:
        a=clustered.xs('rvad',level='method').reindex(people).to_numpy()
        b=clustered.xs(other,level='method').reindex(people).to_numpy()
        draws=rng.integers(0,len(people),(10000,len(people)))
        delta=f1(a[draws].sum(1))-f1(b[draws].sum(1));bounds=np.nanquantile(delta,[.025,.975])
        ci.append(dict(comparison='rvad-minus-'+other,n_participants=len(people),n_items=rand.audit_id.nunique(),
            delta_f1=float(f1(a.sum(0))-f1(b.sum(0))),ci_low=float(bounds[0]),ci_high=float(bounds[1]),
            scope='Exploratory paired participant bootstrap of observed22 random cells; incomplete random audit, unweighted, no population performance claim.'))
    save(ci,'paired_bootstrap_random_observed.csv')
    assert sha(INPUT)==before
    # Independent source validation, not full listening validation.
    sources=pd.read_csv(ROOT/'20261028/extended_vad_search/source_hashes_private.csv')
    for r in sources.itertuples():assert sha(Path(r.path))==r.sha256
    validation=dict(annotation_source_sha256=before,annotation_original_unchanged=True,
        source_audio_hashes_verified=len(sources),rows_received=48,strict_usable_items=42,
        syntax_cleaned_usable_items=43,missing_timing_ids=[r['audit_id'] for r in review if r['status']=='time_missing'],
        laughter_pending_id='A028',syntax_cleanup_id='A015',random_timing_usable=22,
        population_estimate_computed=False,reason_no_population_estimate='Two random cells have missing timing; do not assume missing-at-random or count blanks as silence.',
        human_reference='One reviewer, approximate0.1s speech spans; not validated phonetic-frame truth.',
        classification_accuracy_evaluated=False,model_changed=False,external_audio_upload=False)
    dump(validation,'validation.json')
    print(json.dumps(validation,ensure_ascii=False,indent=2))
    print(pd.DataFrame(summary).query("scenario=='syntax_cleanup' and boundary_scope=='all_frames'")[['selection','method','n_items','precision','recall','f1','fp_seconds','fn_seconds']].to_string(index=False))

if __name__=='__main__':main()
