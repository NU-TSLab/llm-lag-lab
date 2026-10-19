#!/usr/bin/env bash
set -euo pipefail
transcribe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$transcribe_dir/../.." && pwd)"
python_bin="$project_dir/rakuten-env/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "既存仮想環境が見つかりません: $python_bin" >&2
  exit 1
fi
exec "$python_bin" "$transcribe_dir/transcribe_answers.py" "$@"
