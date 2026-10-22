"""既存仮想環境から呼ぶ再実行入口。研究原本・既存モデルは更新しない。"""
from pathlib import Path
import os,sys,subprocess
HERE=Path(__file__).resolve().parent
env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
for name in ['extract.py','analyze.py','measurement_checks.py','figures.py','report.py']:
    print(f'=== {name} ===',flush=True)
    subprocess.run([sys.executable,str(HERE/name)],cwd=HERE.parents[1],env=env,check=True)
