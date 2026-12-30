#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export UV_CONCURRENT_INSTALLS=4 UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_BUILDS=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
ENV_DIR="${VAD_ENV:-$PWD/.venv}"
PY="$ENV_DIR/bin/python"
if command -v uv >/dev/null 2>&1; then
    if [ ! -x "$PY" ]; then uv venv --no-project --python 3.11 "$ENV_DIR"; fi
    uv pip install --python "$PY" --only-binary :all: -r requirements.txt
else
    if [ ! -x "$PY" ]; then "${PYTHON:-python3.11}" -m venv "$ENV_DIR"; fi
    "$PY" -m pip install --only-binary :all: -r requirements.txt
fi
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,11), "Use CPython 3.11 for the recorded run"'
exec "$PY" -B bench.py reproduce "$@"
