"""Final saved-artifact, isolation, probability, baseline and preservation checks."""
from experiment import *
import ast,re,platform


def main():
    checks={}
    protected=pd.read_csv(OUT/'protected_before.csv')
    changed=[str(r.path) for r in protected.itertuples() if not Path(r.path).is_file() or sha(r.path)!=r.sha256]
    assert not changed,changed
    checks['protected_files_unchanged']=len(protected)
    scripts=Path(__file__).parent
    for p in scripts.glob('*.py'):ast.parse(p.read_text())
    checks['new_script_syntax']=True
    pred=pd.read_csv(OUT/'participant_predictions.csv')
    for r in pred.itertuples():
        assert not set(r.train_people.split(';'))&set(r.test_people.split(';'))
        prob=np.array([getattr(r,f'p_fine{i}') for i in range(r.n_classes)])
        assert np.isfinite(prob).all() and (prob>=0).all() and np.isclose(prob.sum(),1)
        q=merge(prob[None,:],SPECS[r.spec][1])[0]
        assert np.allclose(q,[r.p_low,r.p_mid,r.p_high])
        assert LABELS[q.argmax()]==r.predicted
    checks['all_saved_train_test_disjoint']=True
    checks['all_saved_fine_to_coarse_probabilities_consistent']=True
    ans=pd.read_csv(OUT/'answer_probabilities.csv')
    for key,z in ans.groupby(['scope','variant','participant_id']):
        assert len(z)==6 and z.question_id.nunique()==6
        assert np.isclose(z.answer_weight.sum(),1) and (z.answer_weight>0).all()
        rr=pred[(pred.scope==key[0])&(pred.variant==key[1])&(pred.participant_id==key[2])]
        assert len(rr)==1
        q=z.answer_weight.to_numpy()@z[['p_low','p_mid','p_high']].to_numpy()
        assert np.allclose(q,rr[['p_low','p_mid','p_high']].iloc[0].to_numpy(float))
    checks['all_six_answer_aggregations_consistent']=True
    legacy=pd.read_csv(ROOT/'20261112/estimation_method_study/main/predictions.csv')
    for scope in ['all28_LOPO','old20_to_new8']:
        for family in FAMILIES:
            z=pred[(pred.scope==scope)&(pred.family==family)&(pred.model=='nominal')&(pred.spec=='k3')&(pred.stage=='fixed')].sort_values('participant_id')
            old=legacy[(legacy.scope==scope)&(legacy.family==family)&(legacy.method=='legacy_answer_lr')].sort_values('participant_id')
            assert z.participant_id.tolist()==old.participant_id.tolist()
            assert np.allclose(z[['p_low','p_mid','p_high']].to_numpy(),old[['p_low','p_mid','p_high']].to_numpy(),atol=1e-8)
        base=pred[(pred.scope==scope)&(pred.family=='fusion')&(pred.model=='nominal')&(pred.stage=='fixed')]
        a0=base[base.spec=='k3'].set_index('participant_id').predicted.sort_index()
        for spec in ['k4','k5']:assert a0.equals(base[base.spec==spec].set_index('participant_id').predicted.sort_index())
    checks['legacy_predictions_reproduced']=True
    checks['primary_fusion_all_classes_identical_predictions']=True
    fits=pd.read_csv(OUT/'fit_audit.csv');extra=pd.read_csv(OUT/'supplement/within_coarse_weight_fit_audit.csv')
    assert fits.converged.all() and extra.converged.all()
    checks['fits']=dict(main=len(fits),supplement=len(extra),all_converged=True)
    tests=json.loads((OUT/'unit_tests.json').read_text());assert tests['all_passed']
    checks['unit_tests_passed']=len(tests['checks'])
    labels=pd.read_csv(OUT/'derived_labels_separate.csv')
    assert np.array_equal(np.searchsorted([36.,56.],labels.official_score,side='right'),[LABELS.index(s) for s in labels.original3])
    checks['formal_score_label_consistency']=True
    report=(OUT/'3・4・5分類_検証報告.md').read_text()
    for link in re.findall(r'\]\(([^)]+)\)',report):
        if not link.startswith('http'):assert (OUT/link).is_file(),link
    plots=list((OUT/'figures/final').glob('*'));assert len(plots)==18
    checks['six_figures_three_formats_and_report_links']=True
    checks['environment']=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__)
    checks['all_passed']=True
    json_new('validation_final.json',checks)
    artifacts=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p))
        for p in OUT.rglob('*') if p.is_file() and 'runtime_cache' not in p.parts]
    csv_new('artifact_manifest.csv',artifacts)
    print(json.dumps(checks,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
