"""Check the numerical claims and report links after a complete diagnostic run."""
import argparse
import ast
import json
import re
from pathlib import Path
import pandas as pd

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=here);args=p.parse_args()
out=args.out.resolve();assert out.is_relative_to(here)
t=out/'tables'
m=pd.read_csv(t/'metrics.csv').set_index(['scope','model'])
for scope,models in [('lopo',[12,14,22,23,11,14]),('old20_new8',[5,6,3,4,2,1])]:
    for name,val in zip(['majority','text','audio','fusion','mfcc','quiet_mfcc'],models):
        row=m.loc[scope,name];cm=ast.literal_eval(row.cm)
        assert sum(cm[i][i] for i in range(3))==val==row.correct
        assert sum(sum(x) for x in cm)==row.n
a=pd.read_csv(t/'fold_split_audit.csv')
assert len(a)==133 and (a.shared_speakers==0).all() and (a.shared_recording_ids==0).all() and (a.shared_question_ids==6).all()
r=pd.read_csv(t/'reproduction.csv');assert (r.match_predictions==28).all() and r.prob_max_abs_difference.max()<1e-6
link=re.compile(r'\]\(([^)]+)\)|\]\(<([^>]+)>\)')
for matches in re.findall(r'\]\(<([^>]+)>\)|\]\(([^)]+)\)',(here/'REPORT.md').read_text()):
    f=next(x for x in matches if x)
    assert (here/f).exists(),f
s=json.loads((t/'run_summary.json').read_text());assert s['raw_quality']['input_raw_unchanged_during_run']
assert s['raw_quality']['n_matches_saved_source']==196 and s['raw_quality']['max_cached_rms_error']==0
assert s['raw_quality']['n_exact_pairs']==0 and s['raw_quality']['n_near_flags']==0 and s['raw_quality']['near_control_detected']
assert s['labels']['labels_changed_weighting']==12 and s['errors']['review_count']==27
assert pd.read_csv(t/'listening_candidates_private.csv').shape[0]==27
assert pd.read_csv(t/'source_integrity.csv').unchanged_during_additional_run.all()
assert all(x.stat().st_size>10000 for x in (out/'figures').glob('*.png')) and len(list((out/'figures').glob('*.png')))==3
print('OK: report links, reproduction, split audit, metrical consistency, raw integrity, review candidates, figures')
