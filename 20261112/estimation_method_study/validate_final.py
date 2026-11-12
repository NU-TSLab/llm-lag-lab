"""Final data-integrity, split, probability, figure and source checks."""
from research import *
from sklearn.metrics import accuracy_score,f1_score
import ast,re,hashlib,argparse


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--review',action='store_true');args=parser.parse_args()
    prefix='reviewed_' if args.review else ''
    checks=[]
    def check(name,condition,**details):
        if not bool(condition):raise AssertionError((name,details))
        checks.append(dict(test=name,passed=True,**details))
    for manifest in ['protected_before.csv','semantic/readonly_sources.csv','ssl/readonly_model_sources.csv','controls/readonly_sources.csv']:
        f=pd.read_csv(OUT/manifest)
        for r in f.itertuples():check('original_hash',sha(r.path)==r.sha256,path=r.path)
    d=FollowData();e=Engine(d);truth=dict(zip(d.ids,[LABELS[v] for v in e.py]))
    f=pd.read_csv(OUT/'comparisons/all_predictions.csv');metrics=pd.read_csv(OUT/'comparisons/all_metrics.csv')
    check('unique_person_prediction',not f.duplicated(['scope','variant','participant_id']).any())
    check('official_P_not_Q',all(truth[r.participant_id]==r.truth for r in f.itertuples()))
    for (scope,variant),z in f.groupby(['scope','variant']):
        n={'all28_LOPO':28,'old20_LOPO':20,'old20_to_new8':8}[scope]
        check('all_persons_predicted',len(z)==n,scope=scope,variant=variant)
        m=metrics[(metrics.scope==scope)&(metrics.variant==variant)].iloc[0]
        check('metric_recomputed',np.isclose(accuracy_score(z.truth,z.predicted),m.accuracy) and
            np.isclose(f1_score(z.truth,z.predicted,labels=LABELS,average='macro',zero_division=0),m.macro_f1),scope=scope,variant=variant)
    for scope,expected in [('old20_LOPO',10),('all28_LOPO',18),('old20_to_new8',7)]:
        m=metrics[(metrics.scope==scope)&(metrics.variant=='controls:lr_person_weight1:raw_run')].iloc[0]
        check('strong_historical_control_reproduced',int(m.correct)==expected,scope=scope,correct=int(m.correct))
    # Saved probabilities are normalized output scores; some kernel/SVM outputs are not calibration claims.
    for folder in ['main','foundation','posterior','semantic','ssl','controls','recipes','answer_target','stacking']:
        z=pd.read_csv(OUT/folder/'predictions.csv')
        if all(c in z for c in ['p_low','p_mid','p_high']):
            p=z[['p_low','p_mid','p_high']].to_numpy(float)
            check('probability_values',np.isfinite(p).all() and (p>=-1e-7).all() and np.allclose(p.sum(1),1,atol=1e-5),folder=folder)
    for path in OUT.rglob('*.csv'):
        if any(x in path.parts for x in ['vendor','runtime_cache','.models','tmp']):continue
        z=pd.read_csv(path)
        if 'train_people' in z and 'test_people' in z:
            for r in z.itertuples():
                a=set(str(r.train_people).split(';'));b=set(str(r.test_people).split(';'))
                check('saved_split_disjoint',not a&b,file=str(path.relative_to(OUT)))
    for folder in ['repeated','foundation_repeated']:
        metrics_r=pd.read_csv(OUT/folder/'metrics.csv');files=sorted((OUT/folder/'replicates').glob('repeat_*.json'))
        check('repeat_checkpoints_complete',len(files)==metrics_r.repeat.nunique(),folder=folder,repeats=len(files))
        for file in files:
            payload=json.loads(file.read_text());z=pd.DataFrame(payload['predictions'])
            check('repeat_predictions_unique',not z.duplicated(['scope','family','method','participant_id']).any(),file=file.name,folder=folder)
            for (scope,family,method),block in z.groupby(['scope','family','method']):
                check('repeat_full_subject_coverage',len(block)==(28 if scope=='all28' else 20),folder=folder,repeat=payload['repeat'])
                check('repeat_true_P',all(truth[r.participant_id]==LABELS[int(r.truth)] for r in block.itertuples()),folder=folder,repeat=payload['repeat'])
                saved=metrics_r[(metrics_r.repeat==payload['repeat'])&(metrics_r.scope==scope)&
                    (metrics_r.family==family)&(metrics_r.method==method)].iloc[0]
                actual=metric(block.truth,block.predicted)
                check('repeat_metrics_recomputed',np.isclose(saved.accuracy,actual['accuracy']) and np.isclose(saved.macro_f1,actual['macro_f1']),
                    folder=folder,repeat=payload['repeat'])
    common=sorted(set(pd.read_csv(OUT/'repeated/metrics.csv').repeat)&set(pd.read_csv(OUT/'foundation_repeated/metrics.csv').repeat))
    for repeat in common:
        tables=[]
        for folder in ['repeated','foundation_repeated']:
            z=pd.DataFrame(json.loads((OUT/folder/'replicates'/f'repeat_{repeat:04}.json').read_text())['predictions'])
            tables.append(z[z.method=='legacy_answer_lr'].set_index(['scope','family','method','participant_id']).sort_index()[['truth','predicted']])
        check('matched_repeated_splits_legacy_identical',tables[0].equals(tables[1]),repeat=repeat)
    meta=json.loads((OUT/'verification/metamorphic_tests.json').read_text())
    check('metamorphic_tests',all(r['passed'] for r in meta['checks']),n=len(meta['checks']))
    for py in HERE.glob('*.py'):ast.parse(py.read_text(),filename=str(py))
    check('source_syntax',True,n=len(list(HERE.glob('*.py'))))
    for ext in ['png','pdf','svg']:
        figures=list((OUT/'figures').glob('*.'+ext));check('six_figures_and_optional_layout_revision',len(figures) in [6,7],extension=ext)
        check('nonempty_figures',all(p.stat().st_size>1000 for p in figures),extension=ext)
    for name in ['推定方法検討_総合報告.md','研究進捗報告用_要約.md']:
        text=(OUT/name).read_text()
        for target in re.findall(r'\]\((figures/[^)]+)\)',text):check('report_figure_link',(OUT/target).is_file(),target=target)
    # Avoid hashing multiple GB of public weights again; each download already has a dedicated SHA manifest.
    exclude={'vendor','.models','.pip_cache','tmp','runtime_cache','weights'}
    manifest=[]
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and not any(x in path.relative_to(OUT).parts for x in exclude):
            manifest.append(dict(path=str(path.relative_to(OUT)),bytes=path.stat().st_size,sha256=sha(path)))
    csv_new('verification/'+prefix+'artifacts_sha256.csv',manifest)
    json_new('verification/'+prefix+'final_validation.json',dict(all_passed=True,n_checks=len(checks),checks=checks,
        original_files_unchanged=True,main_target='Official person P',auxiliary_Q_separate=True,
        caveat='Validation verifies implementation and preservation, not psychological validity or external generalization'))
    print('FINAL VALIDATION PASSED:',len(checks),'checks;',len(manifest),'new artifacts',flush=True)


if __name__=='__main__':main()
