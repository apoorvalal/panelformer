# Full-panel evaluation of PanelFormer

The primary comparison changes the distribution of simulated training outcomes while holding the latent panels, assignments, initialization and training budget fixed. We compare the released mixed-outcome checkpoint (`warm`) with the continuous-outcome checkpoint (`continuous`). A separate comparison starts from the released checkpoint and continues training for 100 more epochs on either the ordinary curriculum (`original`) or a curriculum with rare shocks (`huber`). Both use squared loss.

[The protocol](panel-ablation-plan/revision_test/protocol.md) records the eligibility rules, model choices, primary contrast, subgroups and weighting. [The original lock](plan-lock.json) fixes the code hashes, six 78M checkpoints, seeds and scenario order. [Provenance](provenance.json) records the bank digests, synthetic input score digests and additional dependencies. The aggregate checks use no models or data files.

| Split | Evaluation units | Assignments | Role |
|---|---:|---:|---|
| Validation | 25 studies, 21 data sources | 4,500 | Informed curriculum design |
| Test | 14 studies, 14 sources | 2,520 | Fresh archive sample selected before scoring |
| Synthetic | 500 latent panels | 8,000 | Four outcome families and four treatment masks per panel |
| Prior | 20 sources | 3,600 | Historical shock experiment in Appendix E only |

The [test roster](test-roster.csv) gives article and package DOIs, study windows, outcome definitions and panel dimensions. Of 262 archive records, 144 were excluded at intake, including five sealed studies. Of the 118 screened for a defensible untreated outcome, a usable longitudinal grid and distinct underlying data, 14 passed. All supported the planned masks. The 14 grids contain 54,512 recorded untreated outcomes in 105,160 cells. We retained all 377 empty rows within the specified samples. [Selection flow](selection-flow.csv) gives mutually exclusive counts by reason and stage. This cohort is distinct from the 14 supplemental studies in [the earlier scaling experiments](../wombat/WIDTH.md).

Figure 2 calls the archived `twfe` series **BJS imputation**. The [additive imputation code](panel-ablation-plan/revision_test/classical.py) fits unit and date effects on untreated observations, then averages observed minus imputed outcomes for recorded treated cells, following [Borusyak, Jaravel and Spiess (2024)](https://doi.org/10.1093/restud/rdae007). It never estimates a treatment coefficient. The `did` series uses donor changes and `asof` allows donors still untreated at the target date. Appendix A documents the extrapolations for unsupported units and dates.

## Reproduce the pooled comparison from aggregates

Run `python check_results.py` here with NumPy installed. It compares the [public summaries](results/) with Figures 1, 2 and 7 and all six rows in Table 1. The full source and study tables, paired intervals and leave-one-out calculations can be regenerated privately from the prepared inputs. Use `--private-results PATH` with the complete original results to check the source-weighted calculations and Figure 6.

## Rebuild and test the code

From this directory in the PanelFormer checkout, use Linux, Python 3.12, Git, a C++17 compiler and OpenBLAS with `libopenblas.so.0`. The first command verifies the archived code and dependencies with the Python standard library. The remaining commands create a fresh private working directory outside the checkout. Pick an unused location for `RUN`.

```sh
python3.12 prepare.py
ARCHIVE="$PWD"
RUN="$HOME/panelformer-full-grid"
python3.12 prepare.py "$RUN"
python3.12 -m venv "$RUN/venv"
source "$RUN/venv/bin/activate"
python -m pip install -r "$ARCHIVE/requirements.txt" "$ARCHIVE/../.."
cd "$RUN/panel-ablation-plan"
bash build_warm_mc.sh
bash recipe.sh -m pytest -q -p no:cacheprovider revision_test/test_protocol.py revision_test/test_extra_estimators.py test_archive.py test_replicate.py
```

The 30 fixture tests use generated panels. They check redaction, assignment pairing, estimator behavior, missing donors, pooling, simulated draws and the synthetic-control tie solver. The archive reuses the exact locked `design.py` and `full_observed.py` and other shared helpers from [Wombat](../wombat). The working copy supplies two guarded imports for an unrelated legacy pilot. Its wrapper uses the active Python environment for all three shell-script names found in the original comments.

## Run from prepared panels

Use the private workspace created above. This path works without any saved predictions. The author can supply prepared panels on request. The simulation bank is generated locally. The following commands assume the working directory is `$RUN/panel-ablation-plan` and an active environment with the package installed.

```sh
export RUN ARCHIVE
DATA="$RUN/inputs"
export DATA
mkdir -p "$DATA"
bash recipe.sh draw_simulations.py "$DATA/holdout.npz"
bash recipe.sh replicate.py synthetic "$DATA" --check-data
# After receiving the empirical inputs, check the three corresponding banks.
for split in validation test prior; do
  bash recipe.sh replicate.py "$split" "$DATA" --check-data
done
```

For each split the request-only inputs are `$DATA/<split>-lock.json`, an ordered array of records, and `$DATA/<split>/<paper>/<rep>.npz`. The complete manifest SHA-256 values are in [provenance.json](provenance.json) under `portable_locks` and `masks_and_provenance`. The [packing script](pack.py) converts the author's locked archive with `python pack.py ARCHIVE_ROOT NEW_PRIVATE_DIRECTORY`. It checks the original hashes and strips unit labels, dates and ancillary fields. Both formats have the same five arrays, with defaults for two optional fields in the original files.

| Field | Meaning |
|---|---|
| `paper, source, rep` | Study key, source block and replication (0–9). Preserve source keys and ordering for the paired bootstrap. |
| `idx, bank, n, t, t0` | Draw index, bank index for MC folds, full numbers of units and periods, first possible adoption index (zero-based). |
| `sha, mask_hash` | SHA-256 of the complete NPZ and of the C-order bytes of its Boolean masks. |
| `y` | Float matrix of shape (n,t). Natural gaps and outcomes at or after actual exposure are NaN. Placebo outcomes are still observed by the scorer. |
| `actual` | Boolean matrix of shape (n,t) indicating actual treatment. Absent means all false. |
| `placebo` | Integer array (18,n) of zero-based placebo adoption dates, −1 for nonadopters. |
| `masks` | Boolean array (18,n,t). Each mask selects recorded cells from placebo adoption onward. The order is fixed in [plan-lock.json](plan-lock.json). |
| `sd` | Optional scalar. Population SD of the available cells in the first t0 columns. Recomputed on load. |

Each assignment hides its targets before fitting, normalization or prediction. The score uses the held-out outcomes only after inference. Files are checked before loading and no panel is cropped. Use the original NumPy wheel with OpenBLAS. Under Intel MKL, rounding in the covariance distances can change which equidistant donor enters the nearest-neighbor set in the noiseless fixture.

### Rebuild model states

Skip this step if you have the archived states. The public frozen parent and released mixed checkpoint are pinned in [model.py](../../src/panelformer/model.py). Download them into the Hugging Face cache once before using the offline scoring wrapper. The continuous fit uses the same seed, latent outcomes and assignment stream as the mixed fit. Only the transformation of the latent outcome changes. All use squared cell loss, 250 updates per epoch and four fresh panels per update.

```sh
python -c 'from panelformer import PanelFormer as P; P.from_base(device="cpu"); P.from_pretrained(device="cpu")'
python "$ARCHIVE/fit.py" "$DATA" continuous --device cuda
# For Appendix A and the Saha comparison, also run the six paired fits.
for model in warm cold; do
  for seed in 7201 7202 7203; do
    python "$ARCHIVE/fit.py" "$DATA" "$model" --seed "$seed" --device cuda --export
  done
done
```

[fit.py](fit.py) invokes the [package training implementation](../../src/panelformer/training.py) and [simulator](../../src/panelformer/curriculum.py). The public checkpoint is the original mixed warm start at epoch 50, seed 7201. Refit directories under `$DATA/fits/<model>-<seed>` contain snapshot subdirectories, a final model and training log. The export option also writes mixed raw states and logs in the [learning curve format](../learning/README.md) for the `--rerun` readers. Keep refits separate from the original states. Optimizer kernels, microbatching, device and numerical precision can affect trained weights. Replica fits need not hash to the archived states.

### Score without prediction caches

```sh
# Synthetic assignments use no study inputs. Use cpu or xpu as appropriate.
for split in synthetic validation test; do
  bash recipe.sh replicate.py "$split" "$DATA" --device cuda \
    --weights frozen=public --weights warm=public \
    --weights continuous="$DATA/fits/continuous-7201"
done
```

The default computes all nine rows of Figure 2. The columns are in `work/revision-test/results/<split>/summary.csv` (group `all`). Synthetic family rows also give Figure 1. Each split can run independently. `--methods twfe did synth mc sdid nn` scores just the conventional estimators. Use `--collect --methods ...` to pool a chosen set once all requested methods have finished. For an empirical job without a planned pair, the script prints pooled RMSE and leaves individual scores ready for collection. Each full report replaces that split's prior summary, keeping the per-method files. A rerun with identical settings resumes completed replications. Use a new workspace to change a checkpoint or device. Never start two writers for the same split and method.

The exact-state alternative below scores all 13 methods in the protocol, including the paired continuations and the additional donor sensitivity. Put the six original state dictionaries at the relative paths in [networks.py](panel-ablation-plan/revision_test/networks.py). Each default state is checked against its SHA-256. Alternatively pass an explicit `--weights NAME=PATH` for each replacement directory or raw state file, including the two [Appendix E continuations](../huber/README.md). Run in a separate workspace if you used the public converted checkpoint above.

```sh
for split in synthetic validation test prior; do
  bash recipe.sh replicate.py "$split" "$DATA" --device cuda \
    --methods frozen continuous warm cold original huber twfe did asof synth mc sdid nn
done
python "$ARCHIVE/check_results.py" --private-results work/revision-test/results
```

The last command checks the original estimates at publication precision. For a new fit or different hardware, compare the reported estimates with [the reference values](results/) directly. For Figure 6 take the square roots of `continuous, warm, synth, sdid` in the private test `studies.csv` and the signed mean `warm_bias`. For Figure 7 select the `warm` versus `continuous` rows of the empirical contrasts. Keep private outputs outside Git.

## Historical archive replay

The remaining instructions document the original lab layout for reconstructing banks from source packages or verifying the recorded runs. They are optional for the prepared-panel path. This route uses a separate fresh workspace and the original state and prediction caches.

Study archives, private metadata, case-level predictions, model states and outcome arrays remain outside this repository. The exact run requires authorized copies of the following inputs. All paths below are relative to the prepared `panel-ablation-plan` directory.

* **Test.** Supply `../panel-prior/huber100/ledger-extended.csv`, `../panel-prior/corpus/papers.csv`, the corpus index at `metadata/DiD-Replication-Library/index/INDEX.csv` and the 14 approved packages under `mac/DiD-Replication-Library/` within that corpus. The extractor checks each package against the recorded terms, size and hash. It opens only the 14 selected packages. The extraction environment uses pandas 3.1.2 and the scorers use 3.1.1.
* **Validation.** Supply `work/observed/{by-study.csv,index.json,errors.csv}`, `panels/<paper>/<rep>.npz` and `bench/{baselines.csv,did/,synth/,mc/,frozen/}` under `work/observed`, plus `work/outcome-ablation/eval/continuous-mixture/*/*-7201.json`.
* **Prior and historical predictions.** Under `../panel-prior/huber100`, supply `bank.json`, `replication/candidates.json` and the panel files referenced by their final entries. Supply the CSV and JSON pairs for `warm-0`, `original-100` and `huber-100` under each of `eval/{legacy,final,replication_final}`.
* **Neural checkpoints.** Supply the original state files at the relative paths in [the network registry](panel-ablation-plan/revision_test/networks.py). The [released model](https://huggingface.co/meanmrmustard/panelformer) is a converted copy of the warm checkpoint. The exact scorer verifies each original state by hash. An optional local release at `work/panelformer-release` enables an additional conversion parity check.
* **Synthetic scores.** Supply `work/cold-warm/{audit.json,checkpoint-audit.json,manifest.json}`, the synthetic bank generated by `bash recipe.sh draw_simulations.py work/cold-warm/banks/holdout.npz`, `work/goal/baselines/{did,synth,mc}.csv`, and the network CSV and JSON pairs listed in [simulation.py](panel-ablation-plan/revision_test/simulation.py) under `work/links/sim` and `../panel-prior/huber100/eval/synthetic`. These are the historical matched cases. The simulation script computes the four additional estimators and checks task order and scaling before pooling all 13 methods.

### Construct the three empirical banks

The first cohort command writes immutable files in a new workspace. Use the verification command on subsequent passes. Run the scoring and mask commands in the pinned environment from the setup above.

```sh
python3.12 -m venv "$RUN/cohort-env"
"$RUN/cohort-env/bin/python" -m pip install numpy==2.5.5 pandas==3.1.2
"$RUN/cohort-env/bin/python" -B revision_test/cohort.py --mode lock
"$RUN/cohort-env/bin/python" -B revision_test/cohort.py --mode verify
bash recipe.sh -m revision_test.bank
bash recipe.sh -m revision_test.lock_test
python "$ARCHIVE/prepare.py" --verify-locks "$RUN"
```

The test seed is 9242567. Each source supplies ten draws of 18 masks, covering five assignment rules, two adoption calendars, and two strengths for each nonrandom rule. The unit order, onset, lotteries and calendars use separate indexed streams. The scorer excludes observed outcomes from first actual exposure onward. It preserves natural gaps and all rows and dates in each defined window, including empty margins. Only recorded untreated outcomes hidden by the placebo masks count toward error.

### Evaluate the fixed models

Use the Linux hardware monitors in the original workers. The CPU guard requires `k10temp` and stops at 90 °C. CUDA requires `nvidia-smi` and XPU uses the `xe` sensors. The GPU stops are 82 °C and 88 °C respectively. The original run used BF16 on a GeForce RTX 5070 and an Arc Pro B60 with device-specific PyTorch 2.13 builds. The following commands use one worker at a time. Replace `cuda` with `xpu` in an XPU environment or `cpu` for CPU inference. Device rounding can change the last digits.

```sh
bash recipe.sh -m revision_test.networks manifest
bash recipe.sh -m revision_test.networks smoke cpu
bash recipe.sh -m revision_test.networks score validation cpu
bash recipe.sh -m revision_test.networks score prior cuda
bash recipe.sh -m revision_test.networks score test cuda
```

The worker restores the six neural models’ recorded errors on Validation and the errors of `warm`, `original` and `huber` on Prior. It computes all other neural predictions with the target outcomes blanked before scaling. Separate workers can share the queue through per-bundle locks.

```sh
for split in validation prior
do
  bash recipe.sh -m revision_test.classical "$split" support,twfe,asof,did,synth,mc,sdid,nn -j 4
done
bash recipe.sh -m revision_test.classical test support,twfe,asof,did,synth,mc,sdid,nn -j 4
```

The validation pass reuses the archived DiD, synthetic control and matrix completion predictions. [Estimator notes](panel-ablation-plan/revision_test/extra_estimators.md) describe cohort SDID and the finite-panel covariance-profile neighbor rule. Duplicate histories in the British county wage panel caused active-set failures in test replications 1, 2 and 4. The first pass returns status 2 if any bundles failed. Check the errors. For this tie problem, run the following command to finish the affected bundles.

```sh
bash recipe.sh retry_synth.py test support,twfe,asof,did,synth,mc,sdid,nn -j 1
```

[The numerical repair](panel-ablation-plan/retry_synth.py) factors distinct histories with multiplicity weights and checks the minimum-norm tie with a linear-program certificate. It preserves the original simplex objective, tuning and cases, and skips existing outputs. Its digest appears separately in the archive provenance because it followed the initial code lock.

```sh
bash recipe.sh -m revision_test.report validation prior test
bash recipe.sh -m revision_test.simulation
```

### Read the estimates

The reports write to `work/revision-test/results/<split>`. In `summary.csv`, `rmse` is the root mean square of signed ATT errors, `bias` is their mean, and `cell` is cell RMSE. Signed error is the average observed minus imputed outcome on recorded masked cells divided by the pre-treatment population standard deviation. Average squared errors over draws, calendars and strengths within rule, then equally over rules, papers within source and sources. Take the square root last. Synthetic draws instead receive equal weight by latent panel.

In `contrasts.csv`, a positive `gain` is a percentage reduction in RMSE relative to the named baseline. In the empirical contrasts a negative `difference` favors the first model. The 10,000 paired draws resample whole sources or synthetic latent panels with seed 983144 and hold the models fixed. In the empirical reports `all` includes fallbacks, `supported` requires every method and target to have support, and `rectangular` restricts to common adoption on complete panels. See `coverage.csv` for fallback use. Keep the private workspace and its case records outside version control.

### Numerical checks for the archived run

Two Arc batches returned a nonfinite prediction before any scores from those batches were written. A fresh worker finished each on the same device, inputs, checkpoint and precision. The affected batches were Huber on service exports (replication 4) and continuous-only on Thai consumption (replication 6). A separate RTX check of all six fits on both replications and two adjacent replications compared 432 standardized ATT errors. The mean absolute difference was 0.000112 and the maximum was 0.001521. The maximum differences on the two retried batches were 0.000244 and 0.000302. The archive retains the original finite Arc results.

The synthetic control retry for British county wages in replication 4 was initially resolved by an independent minimum-norm linear-program certificate. Replaying that batch with the final duplicate-aware solver changed the 18 standardized ATT errors by at most 2 × 10⁻¹³. The solver and the fallback counts in the results distinguish numerical retries from lack of donor support.

The figure on outcome mix uses squared errors from the released warm checkpoint and its matched continuous fit. The fraction of the MSE improvement from a study group equals its source share times the difference in its two squared RMSEs, divided by the difference in squared overall RMSEs. For validation the four studies form four of 21 sources. For test the three form three of 14. Simulation weights each family by one quarter. Historical learning curves and the Saha replication average over fits as indicated in the text.

## Shock experiment sources

The historical `prior` directory preserves the full-panel comparisons from the shock experiment, including the SDID and matrix completion results. Its original size rules allowed two panels with over 100 dates. The manuscript uses these sources only in Appendix E.

| Panel | Units × dates | Sample |
|:--|--:|:--|
| [California ZIP hospitalization](https://doi.org/10.1257/pol.20180230) | 33 × 12 | Primary |
| [Cold War trade](https://doi.org/10.1257/aer.103.2.863) | 22 × 43 | Primary |
| [Greek fuel prices](https://doi.org/10.1257/app.20200863) | 32 × 40 | Primary |
| [Sunday liquor laws](https://doi.org/10.1257/pol.20130351) | 23 × 38 | Primary |
| [Math subject collaboration](https://doi.org/10.1257/app.20140135) | 33 × 21 | Primary |
| [Orissa wage records](https://doi.org/10.1257/pol.5.4.230) | 114 × 61 | Primary |
| [Postal errors](https://doi.org/10.1257/aer.20230019) | 1,013 × 22 | Primary |
| [Sri Lanka firms](https://doi.org/10.1257/app.20170497) | 286 × 12 | Primary |
| [Taipei air quality](https://doi.org/10.1257/pol.4.1.58) | 10 × 117 | Primary |
| [Title I finance](https://doi.org/10.1257/pol.5.3.126) | 1,011 × 5 | Primary |
| [Vehicle maintenance](https://doi.org/10.1257/aer.20210987) | 59 × 320 | Primary |
| [Williams elementary schools](https://doi.org/10.1257/app.20150112) | 4,268 × 10 | Primary |
| [Colombia college access](https://doi.org/10.1257/pol.20180131) | 1,113 × 6 | Replication |
| [EITC employment](https://doi.org/10.1257/pol.6.2.258) | 51 × 9 | Replication |
| [European football](https://doi.org/10.1257/aer.103.5.1892) | 14 × 7 | Replication |
| [French presence](https://doi.org/10.1257/aer.101.7.3286) | 11 × 11 | Replication |
| [Japan energy saving](https://doi.org/10.1257/app.20200505) | 132 × 28 | Replication |
| [Newspaper coverage](https://doi.org/10.1257/aer.20170947) | 331 × 5 | Replication |
| [Swedish carbon tax](https://doi.org/10.1257/pol.20170144) | 15 × 30 | Replication |
| [US non-oil imports](https://doi.org/10.1257/aer.20211519) | 232 × 24 | Replication |
