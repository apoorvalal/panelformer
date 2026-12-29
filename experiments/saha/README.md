# Appendix F · Saha et al. placebo benchmarks

The first nine rows of the [paper's Appendix F figure](../../paper/warm-start.qmd) are transcribed from [Saha et al., Figure 3c–d](https://arxiv.org/pdf/2610.06751v2#page=4). The authors describe their [frozen draw bundle](https://github.com/jacobf18/MatrixFormer/blob/f19471082ce791cbbcea7c53f35d58c3178a327c/experiments/DATA.md#frozen-tabular-and-causal-bundles) separately. We could not obtain that bundle. The last three rows use the same 3,000 new draws for the frozen parent and the six paired warm and cold fits.

## Setup

Use the Python 3.12 environment in [full-grid](../full-grid/README.md) with a CUDA build of PyTorch. The CPU fixture works without the external repositories, model files or datasets. From the repository root, set `DATA` to a private directory outside the checkout as in [learning](../learning/README.md).

```sh
python experiments/saha/check.py
SAHA="$PWD/experiments/saha"
python -m pip install pyreadr==0.5.9
mkdir -p "$DATA/saha/california" "$DATA/saha/cps" "$DATA/saha/kansas"
cd "$DATA/saha"
git clone https://github.com/jacobf18/MatrixFormer.git upstream
git -C upstream checkout --detach f19471082ce791cbbcea7c53f35d58c3178a327c
git clone --branch sdid-paper https://github.com/synth-inference/synthdid.git cps/synthdid
git -C cps/synthdid checkout --detach 369231928217e430acc092d64466ffeb766bd0e8
curl --fail --location https://raw.githubusercontent.com/ebenmichael/augsynth/master/data/kansas.rda -o kansas/kansas.rda
hf download Tabimpute/TabImpute matrixformer/impute/config.json matrixformer/impute/best_validation_checkpoint.pth --revision 727574989ddebe71860141c9a8b9f6e7958e3cce --local-dir .
```

The generators verify SHA-256 for the three source files. The Kansas input is the [augsynth](https://github.com/ebenmichael/augsynth) Git blob `ee788f11b9ca42ba01d81a1987ed1c79b4e9bece`. The frozen model is the public initialization for the warm fits. Supply the six raw state dictionaries ending in `-50000.pt` from [the checkpoint registry](../learning/checkpoints.json) under `$DATA/weights/`. For newly trained equivalents, add `--rerun` to the comparison command. This still verifies the frozen parent.

## Generate, score and compare

Run these commands in the same private `$DATA/saha` directory. Its subdirectories hold all inputs and generated files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$SAHA/california/generate.py"
python "$SAHA/cps/make_cps.py"
python "$SAHA/kansas/extract.py"
python "$SAHA/kansas/generate.py"
python "$SAHA/compare.py" cuda
python "$SAHA/summarize.py"
python "$SAHA/outcome_mix.py"
python "$SAHA/check.py" .
```

Each generator saves `draws.npz` with full outcomes `y` and Boolean target `mask` in draw, unit, time order plus one `design` string per draw.
The designs follow [Appendix D](https://arxiv.org/html/2610.06751v2#A4).

| Bank | Seed | Dimensions | Sampling |
|---|---:|---:|---|
| California | 261006753 | 1,000 × 38 × 31 | All donor states, 100 draws at each of five pre-period lengths for both calendars. Randomize eight simultaneous or 35 staggered adopters. |
| CPS | 261006751 | 1,800 × 50 × 40 | Three labor outcomes crossed with three policy logits on four estimated loadings. Simulate 200 panels per combination with fitted AR(2) residual covariance. |
| Kansas | 261006752 | 200 × 50 × 105 | Fit three factors to log GDP per person. Select one state using a logistic function of the simulated intercept and loadings. |

The runner masks outcomes before scaling, checks that changing hidden values leaves the inputs unchanged, and compares a batched prediction with the upstream single-panel path for every design and fit. It calls the upstream `compute_metrics` for every completion. It saves private scores and signature files in `results/`. The figure uses `results.csv` rows with design `all`, columns `parent`, `warm` and `cold`. These are averages of within-draw cell RMSE or absolute ATT error across fits and draws, weighting designs equally. The paired contrasts and the squared-error decomposition are in `paired.csv` and `components.csv`.

The paragraph below the figure uses `standardized-att-rmse.csv`. Here we divide by the SD before the first adoption, square the ATT error and take the square root after averaging. The last command checks the 18 new figure coordinates at the paper's precision by default. To allow for bfloat16 and hardware differences, `--atol` sets an additional absolute tolerance in outcome units.
