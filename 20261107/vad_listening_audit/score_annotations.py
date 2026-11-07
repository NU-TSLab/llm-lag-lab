"""Score returned listening audit JSON/CSV; never treat blank entries as silence.
Usage: ./rakuten-env/bin/python .../score_annotations.py /path/to/聴取確認_回答.json
"""
from pathlib import Path
import sys,json,argparse,re
from datetime import datetime
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
METHODS=['energy','silero','rvad']

def parse_intervals(value,lo,hi):
    value=str(value).strip()
    if value.lower()=='none':return []
    if not value or value.lower()=='nan':return None
    result=[]
    for part in value.split(';'):
        match=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*[-–〜~]\s*(\d+(?:\.\d+)?)\s*',part)
        if not match:raise ValueError(f'Invalid interval: {part}')
        s,e=map(float,match.groups())
        if not lo-1e-6<=s<e<=hi+1e-6:raise ValueError(f'Interval outside target {lo}-{hi}: {s}-{e}')
        result.append((s,e))
    result.sort()
    if any(result[i][1]>result[i+1][0] for i in range(len(result)-1)):raise ValueError('Overlapping intervals')
    return result

def truthy(x):return x is True or str(x).strip().lower() in ['true','1','yes','はい']
def metrics(z):
    tp,fp,fn,tn=[float(z[c].sum()) for c in ['tp','fp','fn','tn']]
    return dict(tp_seconds=tp,fp_seconds=fp,fn_seconds=fn,tn_seconds=tn,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        false_positive_rate=fp/(fp+tn) if fp+tn else None,
        accuracy=(tp+tn)/(tp+fp+fn+tn) if tp+fp+fn+tn else None)

def main():
    p=argparse.ArgumentParser();p.add_argument('annotations',type=Path);args=p.parse_args()
    rows=pd.read_csv(args.annotations,keep_default_na=False).to_dict('records') if args.annotations.suffix.lower()=='.csv' else json.loads(args.annotations.read_text(encoding='utf-8-sig'))
    base={r['audit_id']:r for r in json.loads((OUT/'reviewer/items.json').read_text())}
    keys=pd.read_csv(OUT/'private/selection_key.csv').set_index('audit_id')
    observed=set();scored=[];status=[]
    for row in rows:
        rid=row['audit_id']
        if rid not in base or rid in observed:raise ValueError(f'Unknown/duplicate ID: {rid}')
        observed.add(rid);r=base[rid];key=keys.loc[rid]
        iv=parse_intervals(row.get('speech_intervals_clip_seconds',''),r['focus_start_clip_s'],r['focus_end_clip_s'])
        state='unreviewed' if iv is None else 'uncertain' if truthy(row.get('uncertain',False)) else 'usable'
        status.append(dict(audit_id=rid,status=state,events=row.get('events',''),notes=row.get('notes','')))
        if state!='usable':continue
        z=np.load(OUT/'private'/f"recording_{int(key.recording):03d}.npz")
        times=z['times'];ix=(times>=key.start)&(times<key.end);t=times[ix]-r['clip_start_original_s']
        human=np.zeros(len(t),bool);guard=np.ones(len(t),bool)
        for s,e in iv:
            human|=(t>=s)&(t<e)
            # Coarse human boundaries are not used to certify 10ms detector timing.
            guard&=(abs(t-s)>=.1)&(abs(t-e)>=.1)
        for method in METHODS:
            pred=z[method][ix]
            for scope,mask in [('all_target_frames',np.ones(len(t),bool)),('excluding_100ms_near_human_boundaries',guard)]:
                a=pred[mask];b=human[mask]
                scored.append(dict(audit_id=rid,selection=key.selection,stratum=key.stratum,
                    population_cells=key.population_cells,method=method,boundary_scope=scope,
                    tp=float(np.sum(a&b)*.01),fp=float(np.sum(a&~b)*.01),
                    fn=float(np.sum(~a&b)*.01),tn=float(np.sum(~a&~b)*.01)))
    dest=OUT/'annotation_results'/datetime.now().strftime('%Y%m%d_%H%M%S');dest.mkdir(parents=True,exist_ok=False)
    statuses=pd.DataFrame(status);statuses.to_csv(dest/'review_status.csv',index=False,encoding='utf-8-sig')
    data=pd.DataFrame(scored);summary=[]
    if len(data):
        data.to_csv(dest/'per_item_counts.csv',index=False,encoding='utf-8-sig')
        for (group,method,boundary),z in data.groupby(['selection','method','boundary_scope']):
            summary.append(dict(selection=group,method=method,boundary_scope=boundary,n_items=len(z),**metrics(z)))
        # Only publish population-weighted random estimate when ALL 24 random cells are usable.
        allrandom=set(keys.index[keys.selection=='random']);good=set(statuses.loc[statuses.status=='usable','audit_id'])
        if allrandom<=good:
            random=data[data.selection=='random'].copy()
            for c in ['tp','fp','fn','tn']:random[c]*=random.population_cells/6
            for (method,boundary),z in random.groupby(['method','boundary_scope']):
                summary.append(dict(selection='random_stratum_weighted_complete_24',method=method,boundary_scope=boundary,n_items=24,**metrics(z)))
    pd.DataFrame(summary).to_csv(dest/'detector_metrics.csv',index=False,encoding='utf-8-sig')
    note={'status_counts':statuses.status.value_counts().to_dict(),'missing_ids':sorted(set(base)-observed),
        'warning':'Human annotations are coarse reference judgments, not ground truth for knowledge or exact phonetic boundaries. Disagreement-selected metrics are diagnostic and not overall accuracy. Population random estimate requires all24 usable. Incomplete final<2s omitted from sampling frame.'}
    (dest/'summary.json').write_text(json.dumps(note,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(note,ensure_ascii=False,indent=2));print(dest)

if __name__=='__main__':main()
