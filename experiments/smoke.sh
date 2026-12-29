#!/usr/bin/env bash
# No private inputs, network calls, GPU or external checkpoints.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=""
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python experiments/full-grid/prepare.py "$tmp/run"
python experiments/full-grid/fit.py --help >/dev/null
python experiments/full-grid/check_results.py
python experiments/learning/check.py
python experiments/saha/check.py
python experiments/huber/report.py --table
(
    cd experiments/wombat
    python check_width.py --models
    python check_qwen.py --mock
    python check_run.py
    python panel-prior/extract.py
    python figures.py
)
(
    cd "$tmp/run/panel-ablation-plan"
    bash build_warm_mc.sh
    bash recipe.sh -m pytest -q -p no:cacheprovider revision_test/test_protocol.py \
        revision_test/test_extra_estimators.py test_archive.py test_replicate.py
    bash recipe.sh draw_simulations.py "$tmp/holdout.npz"
    bash recipe.sh replicate.py synthetic "$tmp" --check-data
)
