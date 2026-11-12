"""New study only: old sources are imported read-only; outputs are exclusive."""
from pathlib import Path
import os, sys
CURRENT = Path(__file__).resolve().parent
ROOT_STUDY = CURRENT.parents[1]
OUTPUT = Path(os.environ.get('ESTIMATION_OUTPUT_DIR', str(CURRENT))).resolve()
OUTPUT.relative_to(ROOT_STUDY)
os.environ['FOLLOWUP_OUTPUT_DIR'] = str(OUTPUT)
os.environ['AUDIT_OUTPUT_DIR'] = str(OUTPUT)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
sys.path.insert(0, str(ROOT_STUDY / '20261109/one_hour_followup'))
from study import *
from datetime import datetime, timezone
HERE = CURRENT


def protect():
    paths = set()
    for row in pd.read_csv(ROOT / '20261109/one_hour_followup/protected_before.csv').itertuples():
        assert sha(row.path) == row.sha256, row.path
        paths.add(Path(row.path))
    for directory in ['20261109/one_hour_followup', '20261105/literature_methods_validation']:
        paths.update(p for p in (ROOT / directory).rglob('*')
                     if p.is_file() and not any(a in p.parts for a in ['.venv', '.models', 'runtime_cache', '__pycache__']))
    csv_new('protected_before.csv', [dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)
                                    for p in sorted(paths)])
    d = FollowData()
    json_new('input_structure.json', dict(columns=list(d.g['d']), global_keys=list(d.g),
        n_people=len(d.ids), old20=d.ids and len(d.old), new8=len(d.new),
        source_labels='Original person paper-test class P; Q is NOT used as input or training target',
        baseline='Fixed LR C=.1 balanced, training-only baseline correction/question medians/scaling, six-answer confidence pool'))
    print('Protected files', len(paths), 'data', d.g['d'].shape, 'columns', list(d.g['d']), flush=True)


if __name__ == '__main__':
    protect()
