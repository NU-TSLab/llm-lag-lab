"""Rerun the four requested stages in sequence; raw audio/text remain read-only."""
from pathlib import Path
import subprocess,os
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
BASE=ROOT/'rakuten-env/bin/python';EXTRA=HERE/'.venv/bin/python'
def main():
    if not BASE.exists() or not EXTRA.exists():raise RuntimeError('See README.md for the two Python environments')
    jobs=[(BASE,'step1_probability_feasibility.py',[]),
        (BASE,'step2_baseline_covariates.py',['--nested']),
        (BASE,'step2_covariate_sensitivity.py',[]),
        (EXTRA,'step3_align.py',['--batch-size','2','--threads','4']),
        (BASE,'step3_rhythm.py',[]),(BASE,'step3_pause_positions.py',[]),
        (BASE,'step3_evaluate.py',['--nested']),(BASE,'diagnostics.py',[]),
        (EXTRA,'step4_tabicl.py',[]),(BASE,'step4_fusion_followup.py',[]),(BASE,'reports.py',[]),(BASE,'figures.py',[]),
        (BASE,'finalize.py',[])]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_DISABLE_TELEMETRY='1')
    for i,(python,script,args) in enumerate(jobs,1):
        print(f'[{i}/{len(jobs)}] {script}',flush=True)
        subprocess.run([str(python),str(HERE/script),*args],cwd=ROOT,env=env,check=True)
if __name__=='__main__':main()
