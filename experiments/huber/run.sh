#!/usr/bin/env bash
# Run the appendix in the private full-grid workspace.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${RUN:?Set RUN to the directory created by full-grid/prepare.py}" && pwd)
export HUBER_WORK="$root/panel-prior/huber100"
test -f "$root/panel-ablation-plan/revision_test/bank.py"
cd "$HUBER_WORK"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
w="$here/../wombat"
export PYTHONPATH="$here:$root/panel-ablation-plan:$root/panel-pilot/reference:$root/panel-pilot:$w/panel-ablation-plan:$w/panel-pilot/reference:$here/../../src${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    stream|fit|banks|assess|report|smoke) module="$1"; shift ;;
    *) echo 'Expected stream, fit, banks, assess, report or smoke' >&2; exit 1 ;;
esac
exec python -Bu "$here/$module.py" "$@"
