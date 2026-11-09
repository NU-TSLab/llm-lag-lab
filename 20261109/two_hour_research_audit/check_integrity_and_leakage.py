"""Read-only protection checks and evaluation-label isolation smoke tests."""
from common import *
import ast

def main():
    d=Data();checks=[]
    def ok(name,value,detail=''):
        assert bool(value),(name,detail);checks.append(dict(check=name,passed=True,detail=str(detail)))
    ok('unique_participant_question',not d.frame.duplicated(['participant_id','question_id']).any())
    ok('28_people_six_answers',len(d.ids)==28 and all(len(r)==6 for r in d.person_rows.values()))
    ok('20_old_8_added',len(d.old)==20 and len(d.new)==8)
    ok('original_input_features_finite',np.isfinite(d.text).all() and np.isfinite(d.v).all())
    ok('old_added_disjoint',not set(d.old)&set(d.new))
    counts={}
    for scope in ['old20_LOPO','all28_LOPO','old20_to_new8']:
        covered=[]
        for train,test in d.splits(scope):
            ok(f'{scope}_group_split_{len(covered)}',not set(train)&set(test))
            covered+=list(d.rows(test))
        ok(f'{scope}_test_rows_used_once',len(covered)==len(set(covered)));counts[scope]=len(covered)
    # Test metadata label leakage: alter the held-out person's labels only, rerun all inner selection.
    # This does not change original labels on disk or in Data; the copy is strictly in memory.
    train=tuple(d.old);test=tuple(d.new);changed=d.y.copy();changed[d.rows(test)]=(changed[d.rows(test)]+1)%3
    ev1=Evaluator(d,d.y);ev2=Evaluator(d,changed)
    for family in ['question_text','question_fusion','question_fusion_activity']:
        c1=ev1.choose(train,family);c2=ev2.choose(train,family)
        ok(f'{family}_heldout_labels_do_not_affect_selection',c1==c2)
        p1=ev1.prob(train,test,family,c1);p2=ev2.prob(train,test,family,c2)
        ok(f'{family}_heldout_labels_do_not_affect_prediction',np.array_equal(p1,p2))
    # Numerical identity of run/ratio/pause from the very same joined mask.
    errors=[];units=[]
    for recording in range(196):
        z=np.load(ROOT/'20261107/vad_listening_audit/private'/f'recording_{recording:03d}.npz');mask=z['energy'];runs=a.m.spans(mask)
        first,last=runs[0][0],runs[-1][1];gaps=[(e-s)*.01 for s,e in a.m.spans(~mask) if s>first and e<last]
        S=float(mask[first:last].sum()*.01);P=float(sum(gaps));N=len(gaps);L=float(np.mean([(e-s)*.01 for s,e in runs]));ratio=float(mask[first:last].mean())
        e1=abs(L-S/(N+1));e2=abs(ratio-S/(S+P));e3=abs((last-first)*.01-S-P);errors.append(max(e1,e2,e3))
        units.append(dict(recording=recording,joined_active_seconds=S,internal_pause_seconds=P,internal_pause_count=N,run_mean=L,internal_ratio=ratio,mean_pause=(P/N if N else np.nan),identity_error=max(e1,e2,e3)))
    ok('same_mask_time_feature_identities',max(errors)<1e-10,max(errors));csv_new('verification/time_feature_identities.csv',units)
    # File-content protection from the previous turn's 379-input manifest, without rewriting it.
    manifest=pd.read_csv(SOURCE/'protected_input_hashes.csv');print('manifest columns',list(manifest),flush=True)
    pathcol=next(c for c in manifest if c in ['path','file','relative_path']);hashcol=next(c for c in manifest if c in ['sha256','hash'])
    protected=[]
    for r in manifest.to_dict('records'):
        p=Path(r[pathcol]);p=p if p.is_absolute() else ROOT/p
        actual=sha(p);protected.append(dict(path=str(p),unchanged=actual==r[hashcol],expected=r[hashcol],actual=actual))
    ok('protected_input_hashes_unchanged',all(r['unchanged'] for r in protected),len(protected));csv_new('verification/protected_inputs_recheck.csv',protected)
    for path in Path(__file__).resolve().parent.glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    ok('new_scripts_ast_parse',True)
    json_new('verification/checks.json',dict(checks=checks,counts=counts,n_protected=len(protected),max_time_identity_error=max(errors),
      limitation='Smoke checks are not a proof against every historical selection bias; labels/features/VAD were already explored.'))
    print('all checks passed',len(checks),flush=True)
if __name__=='__main__':main()
