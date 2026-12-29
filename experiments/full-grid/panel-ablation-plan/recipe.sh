#!/usr/bin/env bash
# Portable entry point. Use the active Python environment.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:$PWD/../panel-pilot/reference:$PWD/../panel-pilot${PYTHONPATH:+:$PYTHONPATH}"
exec python -Bu "$@"
