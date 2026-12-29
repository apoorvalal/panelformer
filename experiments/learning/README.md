# Appendix A · Learning curves

[The paper](../../paper/warm-start.qmd) holds all plot coordinates in its Quarto source.
[The scorer](curves.py) reconstructs the balanced checkpoint comparisons in Figures 3 and 4 and the training curves in Figure 5.
It uses the full validation matrices, including their natural gaps, and never reads Test.

## Run

Use the Python 3.12 environment from [full-grid](../full-grid/README.md), including the installed PanelFormer package. Run from the repository root. Set `DATA` to a private working directory outside the checkout. The first command uses generated CPU fixtures only.

```sh
python experiments/learning/check.py
python experiments/learning/curves.py training "$DATA"
python experiments/learning/curves.py synthetic "$DATA" --device cuda
python experiments/learning/curves.py published "$DATA" --device cuda
python experiments/learning/check.py "$DATA"
```

The two evaluation commands accept `--did-only` to compute the references on CPU without model files. Full evaluation supports `cuda`, `xpu` and `cpu`. The public scorer uses the package's complete-panel imputation path for both banks. The original run used batched inference on synthetic panels and tiled CUDA/XPU inference on the published ones. Hardware, batching and bfloat16 rounding can change the last digits. The final command compares the outputs with the plotted precision by default. Use `--atol` to report a chosen additional tolerance for inference.

## Inputs under DATA

* **Synthetic.** Place `holdout.npz` from [draw_simulations.py](../full-grid/panel-ablation-plan/draw_simulations.py) here. That command generates and verifies 500 latent panels with seed 920500. In the private full-grid workspace, use `bash recipe.sh draw_simulations.py "$DATA/holdout.npz"`. We reuse its transformations and mask order.
* **Validation.** Supply `validation-lock.json` and `validation/<paper>/<rep>.npz` from the private replication inputs. The lock is the list of 250 records produced by [bank.py](../full-grid/panel-ablation-plan/revision_test/bank.py) with keys `paper, source, rep, idx, bank, n, t, t0, sha, mask_hash`. The file layout matches `work/observed/panels` in the original archive. Each NPZ has `y` of shape (N,T), with unavailable outcomes coded NaN, `masks` of shape (18,N,T) covering recorded targets, and `placebo` of shape (18,N) with zero-based starts and −1 for nonadopters. Include the original (N,T) Boolean `actual` treatment indicator for the DiD donor exclusions. The reader defaults to all false when there are no actual adoptions. The optional scalar `sd` equals the population SD of available outcomes before `t0`.
* **Weights.** [Checkpoint hashes](checkpoints.json) identify the 36 raw PyTorch state dictionaries under `weights/`. Each filename takes the form `{TabImpute,scratch}-0-{7201,7202,7203}-{panels}.pt`, where panels equals 1,000 times the epoch (1, 2, 5, 10, 25, 50). Use the four-outcome, cell-loss states from [link_train.py](../wombat/panel-ablation-plan/link_train.py), originally under `work/links/weights`. The public Hub release is one final warm fit. For new training runs with the same filenames and architecture, supply `--rerun` to allow different trained-state hashes.
* **Training.** Under `logs/` supply the six corresponding `{TabImpute,scratch}-0-{seed}.csv` files from `work/links/logs`. Each has 12,500 updates in order. Required fields are `step` starting at 1, `panels` equal to four times step, `units` and `periods` for the batch shape, `loss` equal to `cell`, and `att`. Both cell and ATT losses are squared errors scaled using the SD of visible outcomes.

## Figure inputs

Figures 3 and 4 use `synthetic.csv` and `published.csv`. In each panel, divide observed minus imputed outcomes at target cells by the pre-adoption SD. Square the mean for ATT and average the squares for cell loss. Average those losses within source, weight sources equally and take square roots. DiD uses the same tasks. The two output files include the pooled scores and the synthetic output also separates outcome families. The descriptive 23-study check removes the two largest increases in warm-start study MSE from epoch 5 to 10 only for that diagnostic.

* The synthetic permutation (seed 921252) assigns a mask by remainder modulo four and a paired training seed by remainder modulo three. Each mask occurs on 125 panels. All four outcomes receive the same mask and seed, giving 2,000 cases.
* In alphabetical study order, each study contributes one mask per replication. The replicate permutation uses seed 20261225. Both calendars occur for each of five rules. Each nonrandom rule uses each strength once, alternating which calendar receives the higher value. The paired seed cycles by study and assignment slot. Each checkpoint uses these same 250 cases from 21 sources.

Figure 5 uses `training.csv`. Each point takes the square root after averaging the squared errors over three fits and 250 updates. Its denominator differs from the evaluation plots.
