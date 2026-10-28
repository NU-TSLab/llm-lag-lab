#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$script_dir/../.." && pwd)"
python_path="$project_dir/rakuten-env/bin/python"
if [[ ! -x "$python_path" ]]; then
  echo "仮想環境が見つかりません: $python_path" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$python_path" "$script_dir/resume_remaining.py" "$@"
