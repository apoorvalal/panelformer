# Wombat scaling experiments

[Appendix D](https://lalten.org/quomodoc/raw/panelformer#sec-wombat) uses the same 500 simulated panels and 25 validation studies throughout. All commands below start in `experiments/wombat` in a complete checkout.

| Figure in the [manuscript](../../paper/warm-start.qmd) | Published estimates | Reconstruction |
| --- | --- | --- |
| `fig-wombat-size` | [Matched width scores](aggregates/size_figure.csv), [198M vs 78M](aggregates/size_contrasts.csv) | [Width](WIDTH.md), 50 epochs, seeds 7201 and 7202 |
| `fig-wombat-duration` | [Fresh and replay scores](aggregates/duration.csv) | [Continuation](WIDTH.md), seed 7201 |
| `fig-wombat-mix` | [Change relative to the original curriculum](aggregates/curriculum.csv) | [Calibration](CURRICULUM.md), 5 epochs, seeds 7201 and 7202 |
| `fig-wombat-qwen` | [Five-epoch cell losses](aggregates/qwen_training.csv), [ATT RMSE](aggregates/qwen_scores.csv), [validation contrasts](aggregates/qwen_contrasts.csv) | [Qwen adapters](QWEN.md), seed 7201 |

## Check and draw the figures

The first four checks need only Python 3.11 or newer. The last command executes the four original figure cells and saves PNGs. Install NumPy and Matplotlib for that step. IBM Plex Sans is the manuscript font.

```sh
python check_width.py
python check_qwen.py
python panel-prior/extract.py
python figures.py
python figures.py --out plots
```

The released warm model uses the [main validation summary](../full-grid/results/validation/summary.csv). Its archived validation score agrees to five decimal places. The Qwen3 interval in the draft starts at 36.8%. The saved paired comparison starts at 42.7%. Both give an 82.1% estimate and a 141.1% upper endpoint. The CSV preserves the archived comparison.

## Run on generated panels

Use Linux and Python 3.12. The CPU fixture includes a full optimizer update, checkpoint reload, hidden-outcome perturbation, source weighting and paired bootstrap. It runs without external model downloads. The optional calibration fixture also needs the dependencies in [CURRICULUM.md](CURRICULUM.md).

```sh
python -m pip install '../..[train]' matplotlib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python check_width.py --models
python check_qwen.py --mock
python check_run.py
```

## Refit and score

Set `RUN` to a fresh private output directory and `DATA` to the private input directory. Use the [full-grid generator](../full-grid/README.md) to create `$DATA/holdout.npz` with seed 920500. The synthetic bank has four assignment masks on each of four outcome families for each latent panel. The reader verifies the bank and transformed outcomes by SHA-256.

Validation requires the request-only `$DATA/validation-lock.json` and `$DATA/validation/<paper>/<rep>.npz` files. The [common loader](../full-grid/panel-ablation-plan/revision_test/bank.py) verifies each payload, censoring at actual adoption, natural gaps, placebo masks and pre-treatment standard deviation. The lock has 250 rows, one per study and replication, with paper, source, rep, idx, bank, n, t, t0, sha and mask_hash. The arrays are y, masks, placebo and optionally actual and sd. No model receives the outcomes behind the masks.

```sh
mkdir -p "$RUN"
python run_width.py 192 "$RUN/w192-s7201" --device xpu
python score.py width "$RUN/w192-s7201/step-12500.pt" synthetic "$DATA" --device xpu
python score.py width "$RUN/w192-s7201/step-12500.pt" validation "$DATA" --device xpu --out "$RUN/192-7201.npy"
python score.py warm meanmrmustard/panelformer validation "$DATA" --device cuda
```

Score each checkpoint separately. `--out` saves a private vector of block MSEs. Every recorded target cell receives equal weight within its assignment. Normalize the ATT error by the pre-adoption SD, square it and average equally across rules, giving equal weight to calendars and strengths within rule. Average replications and studies within each source, then average the 21 sources equally. The synthetic comparison weights each of 500 latent panels equally.

Pass one file per fit to [paired.py](paired.py) in matched seed order. The script averages MSEs before taking square roots. Positive changes mean higher error. The 10,000 paired resamples of blocks condition on the fitted models. All files in a comparison must come from the same lock.

```sh
python paired.py --axis width --candidate "$RUN/1248-7201.npy" "$RUN/1248-7202.npy" \
    --reference "$RUN/768-7201.npy" "$RUN/768-7202.npy"
```

The [package](../../src/panelformer) supplies the portable initializer, optimizer step, simulator and inference code. Archived research sources in `panel-ablation-plan/`, `panel-pilot/` and `wombat-long/` document the original implementation and serve as inputs for the full-grid reconstruction. The historical job scripts expect local upstream checkouts and old logs. Use the entry points above for new fits. Hardware, library versions, inference batching and floating-point reductions can affect scores. The archive contains no private panels, per-case scores or trained weights.
