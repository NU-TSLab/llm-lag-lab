"""Validate and score the revised return; never overwrite source annotations."""
from pathlib import Path
import json,hashlib,importlib.util
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
AUD=ROOT/'20261107/vad_listening_audit';INPUT=AUD/'聴取確認_回答 (1).json'
spec=importlib.util.spec_from_file_location('scorer',AUD/'score_annotations.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(rows,name):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def main():
    before=sha(INPUT);rows=json.loads(INPUT.read_text(encoding='utf-8-sig'))
    base={x['audit_id']:x for x in json.loads((AUD/'reviewer/items.json').read_text())}
    old={x['audit_id']:x for x in json.loads((AUD/'聴取確認_回答.json').read_text())}
    key=pd.read_csv(AUD/'private/selection_key.csv').set_index('audit_id')
    assert len(rows)==len({x['audit_id'] for x in rows})==48
    assert {x['audit_id'] for x in rows}==set(base)
    changes=[];counts=[]
    for row in rows:
        rid=row['audit_id'];b=base[rid];k=key.loc[rid]
        for field in ['filename','focus_start_original_s','focus_end_original_s','focus_start_clip_s','focus_end_clip_s','clip_file']:
            assert row[field]==b[field],(rid,field)
        for field,value in row.items():
            if value!=old[rid].get(field):changes.append(dict(audit_id=rid,filename=b['filename'],field=field,before=old[rid].get(field),after=value))
        iv=s.parse_intervals(row['speech_intervals_clip_seconds'],b['focus_start_clip_s'],b['focus_end_clip_s'])
        assert iv is not None and not s.truthy(row.get('uncertain',False)),rid
        z=np.load(AUD/'private'/f'recording_{int(k.recording):03d}.npz');times=z['times']
        ix=(times>=k.start)&(times<k.end);t=times[ix]-b['clip_start_original_s']
        truth=np.zeros(len(t),bool);guard=np.ones(len(t),bool)
        for lo,hi in iv:truth|=(t>=lo)&(t<hi);guard&=(abs(t-lo)>=.1)&(abs(t-hi)>=.1)
        for scenario in ['main_laughter_pending','laughter_as_vocal','laughter_as_nonlinguistic']:
            if rid=='A028' and scenario=='main_laughter_pending':continue
            h=truth if not(rid=='A028' and scenario=='laughter_as_nonlinguistic') else np.zeros(len(t),bool)
            for scope,g in [('all_frames',np.ones(len(t),bool)),('guard100ms',guard)]:
                for m in s.METHODS:
                    a=z[m][ix][g];q=h[g]
                    counts.append(dict(scenario=scenario,audit_id=rid,filename=b['filename'],
                        participant_id=k.participant_id,selection=k.selection,stratum=k.stratum,
                        population_cells=k.population_cells,method=m,boundary_scope=scope,
                        tp=float(np.sum(a&q)*.01),fp=float(np.sum(a&~q)*.01),fn=float(np.sum(~a&q)*.01),tn=float(np.sum(~a&~q)*.01)))
    d=pd.DataFrame(counts);metrics=[]
    for keys,g in d.groupby(['scenario','selection','method','boundary_scope']):
        metrics.append(dict(zip(['scenario','selection','method','boundary_scope'],keys),n_items=len(g),**s.metrics(g)))
    for keys,g in d[d.selection=='random'].groupby(['scenario','method','boundary_scope']):
        assert g.audit_id.nunique()==24
        w=g.copy()
        for c in ['tp','fp','fn','tn']:w[c]*=w.population_cells/6
        metrics.append(dict(scenario=keys[0],selection='random_stratum_weighted_complete24',method=keys[1],boundary_scope=keys[2],n_items=24,**s.metrics(w)))
    save(changes,'changes.csv');save(d,'per_item_counts.csv');save(metrics,'detector_metrics.csv')
    assert sha(INPUT)==before
    validation=dict(input_sha256=before,input_unchanged=True,rows=48,unique_ids=48,valid_interval_items=48,
        missing_time_items=0,syntax_errors=0,changed_items=sorted({x['audit_id'] for x in changes}),
        unchanged_laughter_id='A028',main_items=47,random_complete_items=24,
        weighted_estimate_scope='Complete 2-second cells only; four strata weighted by population_cells/6; one approximate human reference; no whole-file or knowledge-classification accuracy guarantee.',
        classification_model_modified=False,classification_accuracy_evaluated=False)
    (OUT/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(validation,ensure_ascii=False,indent=2))
    m=pd.DataFrame(metrics);print(m[(m.scenario=='main_laughter_pending')&(m.boundary_scope=='all_frames')][['selection','method','n_items','precision','recall','f1']].to_string(index=False))
if __name__=='__main__':main()
