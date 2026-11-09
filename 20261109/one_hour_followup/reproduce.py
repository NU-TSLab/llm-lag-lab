"""Re-run the follow-up into a NEW directory; never overwrite any existing output."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEPS = [
    'run_aggregation.py', 'run_feature_unit.py', 'aggregation_feasibility.py',
    'oracle_certificates.py',
    'external_training_pairs.py', 'pooling_controls.py', 'select_feature_unit.py',
    'scaler_control.py', 'explain_aggregation_cases.py', 'trace_unit_change.py',
    'analyze_pairs.py', 'unit_repeated_cv.py', 'missing_answer_stress.py',
    'create_figures.py', 'create_stress_figure.py',
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeat-minutes', type=float, default=20.)
    parser.add_argument('--max-repeats', type=int, default=399)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.repeat_minutes < 2 or args.max_repeats < 1:
        parser.error('repeat-minutes must be >=2; max-repeats must be >=1')
    with (HERE / 'protected_before.csv').open(encoding='utf-8-sig') as stream:
        protected = list(csv.DictReader(stream))
    for row in protected:
        if digest(row['path']) != row['sha256']:
            raise RuntimeError('Protected input changed: ' + row['path'])
    for filename in STEPS + ['repeated_cv.py', 'repeated_summary.py', 'write_report.py', 'seal_outputs.py']:
        ast.parse((HERE / filename).read_text(), filename=filename)
    packages = {name: importlib.metadata.version(name) for name in
                ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib']}
    print(json.dumps({'protected_inputs_checked': len(protected),
                      'packages': packages, 'steps': STEPS}, ensure_ascii=False), flush=True)
    if args.check_only:
        return
    if args.output is None:
        parser.error('--output is required unless --check-only is supplied')
    output = args.output.resolve()
    output.relative_to(ROOT)
    if output.exists():
        raise FileExistsError('Use a NEW output directory: ' + str(output))
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, FOLLOWUP_OUTPUT_DIR=str(output), PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               FOLLOWUP_STARTED_UTC=datetime.now(timezone.utc).isoformat())

    def run(arguments):
        print('RUN', ' '.join(map(str, arguments)), flush=True)
        subprocess.run([sys.executable, '-B', *map(str, arguments)], cwd=ROOT,
                       env=env, check=True)

    run(['-c', "import sys;sys.path.insert(0," + repr(str(HERE)) +
         ");from study import preserved_input_manifest;print(preserved_input_manifest())"])
    for filename in STEPS:
        run([HERE / filename])
    deadline = datetime.now(timezone.utc) + timedelta(minutes=args.repeat_minutes)
    run([HERE / 'repeated_cv.py', '--until-utc', deadline.isoformat(),
         '--max-repeats', args.max_repeats])
    run([HERE / 'repeated_summary.py'])
    run([HERE / 'write_report.py'])
    run([HERE / 'seal_outputs.py'])
    print('Completed:', output, flush=True)


if __name__ == '__main__':
    main()
