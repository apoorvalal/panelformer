# Wombat model size and training duration

## Checking this archive

From this directory, run the first command with Python 3.11 or newer. The optional second command instantiates only the shapes of the five networks and needs the PanelFormer package dependencies. Neither command runs training or model evaluation.

```sh
python3 check_width.py
PYTHONPATH=../../src python3 check_width.py --models
```

[The provenance record](width-provenance.json) lists the SHA-256 digests of the original sources, archived versions, configurations, external dependencies and evaluation banks. [The grid](width-config/grid.json), [large model configuration](width-config/large.json) and [original mixed-outcome manifest](width-config/links.json) are exact copies. [The fit index](width-config/fits.json) records the device, rate and weight digest for each completed fit. [Continuation records](width-config/continuations.json) identify the starting weights, optimizer resume files, learning rates, stream digests and checkpoint hashes.

## Design

| Embedding width | Parameters | Seeds | Peak learning rate |
|---:|---:|---|---:|
| 48 | 766,976 | 7201–7203 | 0.00003 |
| 192 | 6,342,944 | 7201–7203 | 0.00010 |
| 384 | 21,454,496 | 7201–7203 | 0.00010 |
| 768 | 77,998,496 | 7201–7203 | 0.00003 |
| 1,248 | 198,030,176 | 7201–7202 | 0.00003 |

All networks start from random weights. Each has eight layers, 48 channels per head, a feedforward width twice the embedding dimension and 5,000 output bins. The 78M reference comes from the earlier mixed-outcome experiment. The figure uses seeds 7201 and 7202 for every width. The table lists the historical inventory. The 198M third seed and the 1B experiment were canceled. The original configuration retains the planned sizes.

[The training driver](panel-ablation-plan/wombat_train.py) uses 800 updates for each candidate rate with seed 7291. It selects the rate by ATT MSE on a separate 64-panel tuning set with seed 920064. The 78M fit retains the previously selected cold-start rate. An epoch is 250 AdamW updates on 1,000 simulated panels. Each update draws one continuous, binary, Poisson and fractional outcome panel. The four panels share dimensions and have distinct latent realizations. All fits minimize squared errors on hidden cells. The learning rate rises for 600 steps, then decays to 5% of peak at step 12,500.

[Long training for 6.34M and 78M](wombat-long/train.py) and the [198M extension](wombat-long/train198.py) start from each model’s epoch 50 weights and AdamW moments for seed 7201. We hold the learning rate at its terminal value (0.000005 for 6.34M and 0.0000015 for 78M and 198M) and save full state every ten epochs. For 198M, only epochs 50, 60, 70 and 100 have complete evaluations. Scoring stopped during epoch 80 and never began for epoch 90. Both checkpoints remain available locally. Fresh draws use zero-based panel IDs 50,000–99,999 from the same simulator. The separate 6.34M replay branch repeats IDs 0–9,999. Each four-update cycle uses the same four shapes, in a potentially different order.

The original resume files lack mutable RNG states. Simulator draws are indexed by seed and update, and dropout is zero. The archive records the common cumulative outcome and mask hashes at each continuation checkpoint.

## Refit the grid and continuation

Set `RUN` and `DATA` as in the [overview](README.md). For the original hardware mapping see [fits.json](width-config/fits.json). The 78M runs use one panel per microbatch. The remaining runs use two for 100 × 54 panels and four otherwise. The archived environment used NumPy 2.5.5 and PyTorch 2.13.0 with BF16 support. Use the PyTorch build for your device.

```sh
for width in 48 192 384 768 1248; do
  for seed in 7201 7202; do
    python run_width.py "$width" "$RUN/w$width-s$seed" --seed "$seed" --device cuda
  done
done
for width in 192 768 1248; do
  python run_width.py "$width" "$RUN/long-$width" --device cuda \
      --resume "$RUN/w$width-s7201/step-12500.pt"
done
python run_width.py 192 "$RUN/replay" --arm replay --device cuda \
    --resume "$RUN/w192-s7201/step-12500.pt"
```

The checkpoint name records cumulative optimizer updates. Use `score.py width` on the epoch-50 originals and every 2,500-step continuation checkpoint through step 25,000, skipping 20,000 and 22,500 for width 1248. Compare each endpoint against the same width at epoch 50 with `paired.py --axis duration`. Compare replay and fresh training at step 15,000. From historical summaries, `python extract_size.py "$PRIVATE_RUN/panel-ablation-plan/work/wombat" --out "$RUN/export"` and `python extract_duration.py "$PRIVATE_RUN/wombat-long/report" --out "$RUN/export"` recover the chart inputs.
