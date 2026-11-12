"""Execute the saved study into a NEW directory, never overwrite this run."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,ast,csv,hashlib,json,os,subprocess,sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
BASE=ROOT/'rakuten-env/bin/python'
FOUNDATION=ROOT/'20261105/literature_methods_validation/.venv/bin/python'


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--check-only',action='store_true')
    p.add_argument('--repeat-minutes',type=float,default=30.);p.add_argument('--main-repeats',type=int,default=100)
    p.add_argument('--foundation-repeats',type=int,default=20);args=p.parse_args()
    if args.repeat_minutes<3 or args.main_repeats<1 or args.foundation_repeats<1:p.error('Positive repeats and at least3 minutes required')
    with (HERE/'protected_before.csv').open(encoding='utf-8-sig') as f:protected=list(csv.DictReader(f))
    for row in protected:
        with Path(row['path']).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=row['sha256']:raise RuntimeError('Original protected input changed: '+row['path'])
    for file in HERE.glob('*.py'):ast.parse(file.read_text(),filename=str(file))
    print('Read-only checks passed:',len(protected),'files',flush=True)
    if args.check_only:return
    if args.output is None:p.error('--output is required for execution')
    out=args.output.resolve();out.relative_to(ROOT)
    if out.exists():raise FileExistsError('Use a NEW output directory: '+str(out))
    out.mkdir(parents=True,exist_ok=False)
    for name in ['vendor','.pip_cache','tmp','logs']:(out/name).mkdir()
    env=dict(os.environ,ESTIMATION_OUTPUT_DIR=str(out),PYTHONDONTWRITEBYTECODE='1',
        PIP_CACHE_DIR=str(out/'.pip_cache'),TMPDIR=str(out/'tmp'),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        STUDY_STARTED_UTC=datetime.now(timezone.utc).isoformat())
    def run(script,foundation=False,*arguments):
        interpreter=FOUNDATION if foundation else BASE
        print('RUN',script,flush=True)
        with (out/'logs'/(Path(script).stem+'.log')).open('x') as log:
            subprocess.run([str(interpreter),'-B',str(HERE/script),*map(str,arguments)],cwd=ROOT,env=env,
                stdout=log,stderr=subprocess.STDOUT,check=True)
    run('research.py')
    with (out/'logs'/'dependencies.log').open('x') as log:
        subprocess.run([str(FOUNDATION),'-B','-m','pip','install','--target',str(out/'vendor'),'--no-deps',
            'tabpfn==9.2.0','lightgbm==4.6.0','skrub==0.9.0'],cwd=ROOT,env=env,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    for script in ['prepare_foundation.py','prepare_tabpfn.py','prepare_tabpfn_full.py']:run(script,True)
    for script in ['methods.py','nested_method_selection.py']:run(script)
    for script in ['foundation_trial.py','posterior_trial.py','semantic_features.py']:run(script,True)
    run('semantic_trial.py');run('ssl_features.py',True);run('ssl_trial.py')
    for script in ['historical_controls.py','foundation_recipe_controls.py','foundation_diagnostics.py',
                   'answer_target_trial.py','answer_target_diagnostics.py','foundation_nested.py','convex_stacking.py']:run(script,True)
    run('metamorphic_checks.py')
    deadline=(datetime.now(timezone.utc)+timedelta(minutes=args.repeat_minutes)).isoformat()
    active=[]
    for script,interpreter,maximum in [('repeated_methods.py',BASE,args.main_repeats),
                                        ('foundation_repeated.py',FOUNDATION,args.foundation_repeats)]:
        stream=(out/'logs'/(Path(script).stem+'.log')).open('x')
        proc=subprocess.Popen([str(interpreter),'-B',str(HERE/script),'--until-utc',deadline,
            '--max-repeats',str(maximum)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        active.append((proc,stream,script));print('RUN',script,flush=True)
    for proc,stream,script in active:
        code=proc.wait();stream.close()
        if code:raise RuntimeError(script+' failed: '+str(code))
    for script in ['analyze_comparisons.py','analyze_auxiliary.py','selection_diagnostics.py','plot_results.py','make_report.py','validate_final.py']:
        run(script)
    print('Completed:',out,flush=True)


if __name__=='__main__':main()
