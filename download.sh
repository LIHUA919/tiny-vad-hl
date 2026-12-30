#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# No Python packages needed to fetch and check the source files.
exec "${PYTHON:-python3}" -B bench.py download "$@"
