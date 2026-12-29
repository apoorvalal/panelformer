# PanelFormer

Estimate the average treatment effect on the treated (ATT) from a matrix of outcomes and a matrix of treatment indicators. PanelFormer predicts the untreated outcome in every treated cell, subtracts it from the recorded outcome, and averages the differences. The estimate is in the original outcome units.

The package accompanies [*Counterfactual Prediction in Panel Data via Tailored Pretraining*](https://lalten.org/quomodoc/docs/panelformer) by Apoorva Lal. The [public checkpoint](https://huggingface.co/meanmrmustard/panelformer) is the first warm-start fit, seed 7201 at epoch 50. Its pooled ATT RMSE is 0.139 on the 25 validation studies and 0.194 on the 14 test studies.

[Replicate the paper](experiments/README.md) · [Manuscript and plotting code](paper/warm-start.qmd) · [Training and evaluation](experiments/full-grid/README.md)

## Install

With Python 3.10 or newer and Git installed, run

```sh
python -m pip install git+https://github.com/apoorvalal/panelformer.git@v0.1.0
```

The first call downloads about 298 MiB of weights from Hugging Face. The model, predictions and any further training run on your machine. No account or access token is required. To use a populated cache without a connection, call `PanelFormer.from_pretrained(local_files_only=True)`. If you already have the source directory, install with `python -m pip install .` there.

## Estimate an ATT

Rows are units and columns are chronological dates. Here the first unit adopts in period four and the second in period six. The other two units remain untreated.

```python
import numpy as np
from panelformer import PanelFormer

Y = np.array([[10, 11, 12, 16, 17, 18],
              [ 6,  7,  8,  9, 10, 13],
              [ 4,  5,  6,  7,  8,  9],
              [ 7,  8,  9, 10, 11, 12]], dtype=float)
W = np.zeros_like(Y, dtype=bool)
W[0, 3:] = True
W[1, 5:] = True

model = PanelFormer.from_pretrained(device="cpu")
result = model.estimate_att(Y, W)
print(round(result.att, 3), result.n_treated)  # 3.533 4
```

Use numeric arrays of the same shape or pandas DataFrames with matching row and column labels. Put `np.nan` in missing outcome cells. Supply a 0 or 1 for treatment status even when an outcome is missing. Leave all recorded outcomes in `Y`. The package saves the treated observations for the final subtraction and hides them before scaling or predicting.

| Field | Meaning |
|---|---|
| `result.att` | Mean effect over recorded treated unit-periods, with equal weight per cell |
| `result.n_treated` | Number of cells in that average, four in the example |
| `result.counterfactual` | Untreated predictions in all treated cells, with untreated observations and gaps left as supplied |
| `result.effects` | Observed minus predicted in recorded treated cells and NaN elsewhere |

For a single call, use `from panelformer import estimate_att` and `estimate_att(Y, W).att`. For several panels, reuse the loaded model. For predictions alone, use `model.impute(Y, W)`. A causal interpretation requires accurate prediction of the treated cells’ mean untreated outcome. A useful diagnostic is to mask known untreated outcomes using a plausible adoption rule and measure the resulting placebo ATT.

The default device is CUDA, XPU or CPU in that order. The example requests CPU for reproducibility. On a large panel try `model.estimate_att(Y, W, tile_size=8192, host_memory=True)`. These settings reduce peak device memory while preserving all units, dates and attention keys. When no untreated outcomes are visible at a date, the model scales its predictions using the other visible observations in the panel.

## Train on synthetic panels

The training extra installs the [PyPanelSim](https://github.com/apoorvalal/pypanelsim) revision used for the paper.

```sh
python -m pip install "panelformer[train] @ git+https://github.com/apoorvalal/panelformer.git@v0.1.0"
```

### Continue from the released fit

```python
from panelformer import PanelFormer
from panelformer.training import continue_training

model = PanelFormer.from_pretrained()
continue_training(model, epochs=1, output_dir="runs/mixed")
restored = PanelFormer.from_pretrained("runs/mixed")
```

This updates all weights in place on 1,000 new synthetic panels. Each continuation starts a fresh AdamW optimizer and learning rate schedule. With the same seed the generator continues from the next batch. Use a new output directory for each run. For a quick check pass `max_steps=1`.

### Simulate from your own study

The following uses `Y`, `W` and `model` from the estimation example. For GPU training, first call `model.to("auto")`.

```python
from panelformer.calibration import SeedPanel
from panelformer.training import continue_training

generator = SeedPanel.fit(Y, W)
Y0_sim, W_sim = generator.sample(seed=7)
adapted = continue_training(
    model, generator=generator, epochs=1, output_dir="runs/local"
)
print(adapted.estimate_att(Y, W).att)
```

`SeedPanel.fit` uses only recorded untreated outcomes. Supply at least one adopter and one never-treated unit. Treatment must remain on after adoption. The common pre-adoption period must include at least two observed dates and at least one observation per unit.

Each draw is a full, synthetic untreated panel with the original dimensions and adoption calendar. The simulator approximates dependence between units and over time conditional on that calendar.

1. Transform the observed outcomes to normal scores using their ranks. Estimate unit levels and up to four factor loadings before first adoption. Fit common paths at each date using untreated observations.
2. Resample levels, loadings and residual scales jointly within adoption cohorts. Retain trends, resample blocks of common shocks and simulate serially correlated unit disturbances.
3. Map the draws back to the empirical distribution of the visible outcomes. The simulation fills gaps and keeps the observed outcome support. Individual observed values can recur. Treat the fitted generator and its draws as private when the seed data are sensitive.

`sample` draws one panel for inspection. During training the generator supplies four new panels at each step. Large seed panels can require substantially more memory for gradients than for prediction. Use `microbatch_size=1` to process one panel at a time and recompute activations. This is the CUDA default.

### Reproduce the warm and cold starts

The [replication scripts](examples) are in the source tree. To run the original mixed curriculum with the same seed in each arm, use the following commands. Append `--max-steps 1 --output runs/check-warm` to the warm-start command for a one-update trial.

```sh
git clone --branch v0.1.0 https://github.com/apoorvalal/panelformer.git
cd panelformer
python -m pip install ".[train]"
python examples/train.py warm --seed 7201
python examples/train.py cold --seed 7201
```

For the other paired fits use seeds 7202 and 7203. The equivalent Python call for one warm fit is

```python
from panelformer.training import train

model = train(start="warm", seed=7201, epochs=50, output_dir="runs/replication")
```

- `start="warm"` loads the [original MatrixFormer-Impute weights](https://huggingface.co/Tabimpute/TabImpute/tree/727574989ddebe71860141c9a8b9f6e7958e3cce/matrixformer/impute). To evaluate those weights directly, call `PanelFormer.from_base()`.
- `start="cold"` initializes the same architecture at random using `PanelFormer.from_scratch(seed=7201)`. The two starts see identical synthetic panels and masks at a given seed and step.

Each update uses four panels, one each with continuous, binary, Poisson and beta outcomes. PyPanelSim generates interactive fixed effects. Adopters are chosen at random or selected on the pre-treatment level, trend, recent shock or first factor loading. Adoption can be common or staggered. Inspect any training batch with `panelformer.curriculum.mixed_batch(seed=7201, step=0)` after importing the module.

The objective averages each panel’s hidden-cell MSE divided by the variance of its visible outcomes. One epoch is 250 AdamW updates. The paper uses 50 epochs, with peak learning rates of 1e-6 for warm and 3e-5 for cold, a 600-step warmup and cosine decay. Optional `att_weight` mixes squared mean error into cell MSE with relative weights `att_weight` and 1. The default is zero. Use `"ATT_only"` for squared mean error alone.

Each run stores `training.csv`, checkpoints at epochs 1, 2, 5, 10, 25 and 50, and a final model in the output directory. Pass `save_epochs=()` to store only the final model and history. Model directories contain `config.json` and `model.safetensors`.

## Tests

Run these commands from the source directory.

```sh
python -m pip install ".[train,test]"
python -m pytest -q
PANELFORMER_CHECKPOINT=hub python -m pytest -q
```

The first test command uses local fixtures. The last also runs the example with the public weights. Set `PANELFORMER_CHECKPOINT` to a saved model directory to test a local copy of the release.

## Attribution

The architecture and output bin means are adapted from [MatrixFormer](https://github.com/jacobf18/tabular). See LICENSE and NOTICE for attribution and the Apache 2.0 license.
