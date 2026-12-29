# Appendix E · Huber contamination

From this directory run `python report.py --table` with NumPy installed. It rebuilds all six rows of the Huber table from the published [full-grid summaries](../full-grid/results/). Each percentage is 100 times the ratio of Huber to ordinary ATT RMSE minus 100, computed before rounding. Give `--table` a replacement results directory to use a fresh run.

## CPU fixture and schedule

Use Linux and Python 3.12. [Full-grid setup](../full-grid/README.md) supplies shared modules and the C++ matrix completion solver. Keep its environment for the final full-grid comparisons. For the shock experiment use a separate environment with the earlier simulator revision below. Use the PyTorch wheel for the selected device. The fixture requires a C++17 compiler and OpenBLAS, with no study files or model downloads.

```sh
# If full-grid/prepare.py has already created RUN, reuse it and skip the next two lines.
RUN="$HOME/panelformer-full-grid"
python3.12 ../full-grid/prepare.py "$RUN"
export RUN
python3.12 -m venv "$RUN/huber-env"
source "$RUN/huber-env/bin/activate"
python -m pip install -r requirements.txt ../..
bash "$RUN/panel-ablation-plan/build_warm_mc.sh"
bash run.sh stream
bash run.sh smoke
```

[The schedule](stream.py) contains 100,000 draws. The smoke test verifies the original SHA-256, parameter counts for all four architectures, shared masks, full and balanced panel generation, three conventional estimators, redaction, a small random network on synthetic data, and paired aggregation. All generated files stay in the private workspace. Set `H=$RUN/panel-prior/huber100` and `P=$RUN/panel-ablation-plan` for the paths below.

## Initial states and continuation

Use the original CPU-loadable PyTorch state dictionaries. [spec.py](spec.py) records the SHA-256 of each start and [assess.py](assess.py) records the five endpoints. The [released checkpoint](https://huggingface.co/meanmrmustard/panelformer) has the warm model's parameters in a different serialization. The archived runs use the original PyTorch files. To reproduce a continuation from independently regenerated weights, set `HUBER_SHA_768`, `HUBER_SHA_192`, `HUBER_SHA_384` or `HUBER_SHA_1248` to that starting file's SHA-256. Use separate workspaces for separate fits. The full-grid protocol verifies the original archived hashes.

| Start after 50 epochs | Initial state relative to P |
|---|---|
| Released warm 78M | `work/links/weights/TabImpute-0-7201-50000.pt` |
| Cold 6.34M | `work/wombat/grid/weights/w192-s7201-50000.pt` |
| Cold 21.45M | `work/wombat/grid/weights/w384-s7201-50000.pt` |
| Cold 198M | `work/wombat/large/weights/w1248-s7201-50000.pt` |

The [width experiment](../wombat/WIDTH.md) supplies the cold starts. [fit.py](fit.py) uses the original cell loss and update functions with a new draw stream and learning rate schedule. [adapter.py](adapter.py) connects these archived imports to the package network and output bins. Each continuation resets AdamW, uses seed 7201 and starts at draw 50,000. It processes four panels per update for 25,000 updates. The learning rate rises to 0.000001 over 100 updates and then follows a cosine decay to one tenth of the peak. Huber refers to the contamination process. Every fit minimizes squared loss.

For a new run without the original PyTorch files, [initial.py](initial.py) writes a raw state dictionary and prints its local checksum. Set `WIDTH_RUN` to the directory containing the fits from the [width commands](../wombat/WIDTH.md#refit-the-grid-and-continuation). The first conversion alone suffices for both warm continuations. Run each conversion once and retain the printed digests for subsequent sessions.

```sh
HUBER_SHA_768=$(python initial.py "$RUN" 768)
export HUBER_SHA_768
for width in 192 384 1248; do
  digest=$(python initial.py "$RUN" "$width" --checkpoint "$WIDTH_RUN/w$width-s7201/step-12500.pt")
  export "HUBER_SHA_$width=$digest"
done
```

Run the Huber warm arm first. Its mask digests check the ordinary arm. Both outcomes and masks check the three cold arms. The original warm runs used CUDA with activation recomputation. The cold runs used XPU without recomputation. Each device needs BF16 support. These commands are optional when scoring the archived states.

```sh
bash run.sh fit huber 100 cuda
bash run.sh fit original 100 cuda
for arm in w192 w384 w1248; do bash run.sh fit "$arm" 100 xpu; done
```

Checkpoints in `$H/runs/<arm>/eNNN/` contain `weights.pt`, `state.pt` and `metadata.json`. The final directory is `e100`. For an exact archived endpoint only `weights.pt` is needed. For a regenerated endpoint keep all three files. Warm comparisons isolate the change in training draws. The cold comparisons include the extra 100 epochs. The per-checkpoint `seconds` field measures elapsed training time on the machine used.

## Private panels

Request either the prepared assignments or the harmonized untreated matrices from the author. Keep original ordering and the study indices used as random seeds.

* **Prepared bank.** Under H put `bank.json` for the 12 primary sources and `replication/candidates.json` for eight replication sources. Each has an `entries` array. Each selected entry has `role` equal to `final`, `source`, `paper`, `support`, and ten `panels`. Primary entries also have four `balanced` panels. Each panel record supplies an integer `rep`, relative `path`, `sha` (SHA-256), boolean `pre_extreme`, and dimensions and calendar metadata from [banks.py](banks.py). The referenced NPZ contains the untreated matrix `y` (units by dates, NaN for unavailable cells), boolean `masks` with shape (18, units, dates), and scalar `sd` from recorded pre-adoption cells. Full grids retain `rows` and `placebo` adoption dates, balanced draws retain `unit_positions`.
* **Harmonized grids.** In a fresh H, run `bash run.sh banks "$RUN/roster.json"`. The private JSON array contains one record per source with keys `group` (primary or replication), `paper` (original prefix, hyphen and integer index), `source` (preserve the ordering for bootstrap parity), `support` (outcome category) and `path` (absolute or relative to H). Each input is a numeric unit-by-date NPY in original order, after application of the study-specific sample rules and exclusion of actual exposure. Preserve NaNs. The generator removes all-empty margins for the historical full grids, uses assignment seed 9242567 and draw index 568130 + 100 times the study index + replication. The balanced sensitivity uses the longest eligible window up to 36 dates and samples up to 96 complete units. The pre-treatment extreme indicator compares the maximum absolute deviation with four pre-treatment standard deviations.

## Scoring and inference

```sh
for bank in final replication_final final_balanced; do
  bash run.sh assess "$bank" warm 0 cuda
  bash run.sh assess "$bank" original 100 cuda
  bash run.sh assess "$bank" huber 100 cuda
done
bash run.sh assess final_balanced classical 0 cpu
for arm in original huber; do bash run.sh assess stress "$arm" 100 cuda; done
bash run.sh report --full --sensitivity
for bank in final replication_final; do
  for arm in w192 w384 w1248; do
    for epoch in 0 100; do bash run.sh assess "$bank" "$arm" "$epoch" xpu; done
  done
done
bash run.sh report --cold
```

The scorer writes CSV residuals and JSON summaries to `$H/eval/<bank>/<arm>-<epoch>.*` and refuses to overwrite them. The first two assignments each receive weight 0.1 and the other 16 each receive 0.05. Average squared ATT errors across replications within each source, then average across sources before taking a root. [report.py](report.py) resamples paired sources 10,000 times with seed 983144, reports leave-one-out ranges and compares widths at the endpoint. The 128 isolated-shock simulations use seed 938501, shock probability 0.015 and scale factor 6. They reuse predictions for the realized and shock-free targets. Only the balanced sensitivity uses the 864-mask bank.

The [full-grid commands](../full-grid/README.md) produce the other table rows, primary and pooled SDID comparisons, common-support and rectangular restrictions, and test intervals. In that workflow the 20 historical sources correspond to `prior`. To rebuild the historical neural caches for validation and simulation, supply the full-grid validation inputs, synthetic bank and audit files. Run these commands before the full-grid network and simulation workers. Skip any caches already supplied.

```sh
bash run.sh assess legacy warm 0 cuda
for arm in original huber; do
  bash run.sh assess legacy "$arm" 100 cuda
  bash run.sh assess synthetic "$arm" 100 cuda
done
python report.py --table "$RUN/panel-ablation-plan/work/revision-test/results"
```

Here `legacy` reads only the 25 validation studies. The simulator version for continuation differs from the one used to construct the evaluation bank. Keep the fixed evaluation inputs unchanged. For exact historical rows use the archived checkpoints and original device precision. Fresh fits can differ due to device arithmetic.
