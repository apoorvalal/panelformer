# Curriculum experiment at 5,000 panels

## Training design

[The plan](panel-prior/axis.toml) fixes training seeds 7201 and 7202, calibration seed 264127 and three curricula. All twelve models start from random weights. Each gets 1,250 updates on four panels per update, the first five epochs of the 50-epoch schedule. The learning rate warms up for 600 steps to 0.0001 at width 192 or 0.00003 at width 768. Each seed uses one common sequence of shapes and treatment masks across the six fits.

| Arm | Latent outcomes | Marginal outcomes |
| --- | --- | --- |
| `old` | Original interactive fixed effects | Original continuous, binary, count and fractional links |
| `dependence` | Fitted dependence | Same four links |
| `fitted` | Fitted dependence | Map ranks to fitted quantiles |

The seven calibration sources receive equal probability. None enters validation. [The calibration code](panel-prior/model.py) fits unit and date effects, common factors, persistence and heterogeneous volatility on rank scores. [The adapter](panel-prior/curriculum.py) aligns the latent selection ranks to the original mask. The strength of selection in outcome units can vary.

## Refit

Use the [package](README.md) with the pinned [calibration dependencies](panel-prior/requirements.txt), PyPanelSim at `9ce7eaf1c67ef4f3a07d6cf7650a5dfbe866f251` and torchonometrics (`trex`) at `5fcb7a987a981a6ccdaee8bb72f38d6276d65230`. Install both source dependencies in the calibration environment with `python -m pip install git+https://github.com/apoorvalal/pypanelsim.git@9ce7eaf1c67ef4f3a07d6cf7650a5dfbe866f251 git+https://github.com/apoorvalal/torchonometrics.git@5fcb7a987a981a6ccdaee8bb72f38d6276d65230`. Only profile fitting requires trex. If you receive fitted profiles, supply those directly.

The private inputs are seven numbered files `$DATA/calibration/0.npz` through `6.npz` in calibration draw order. Each contains the full outcome matrix `y`, a Boolean matrix `actual` from first exposure onward, and an integer `source_rank` from 0 to 6 preserving the original source sort. Average repeated observations within a unit and date before export. Retain unobserved cells as NaN. The fitter drops fully unobserved rows and dates after censoring actual exposure. Seed 264127 plus the file index determines profile fitting. Only the private input holder needs the original mapping.

```sh
python check_run.py --calibration
python panel-prior/calibrate.py "$DATA/calibration" "$RUN/profiles.json"
for width in 192 768; do
  for seed in 7201 7202; do
    for arm in old dependence fitted; do
      dir="$RUN/$arm-$width-$seed"
      python run_width.py "$width" "$dir" --seed "$seed" --device cuda --arm "$arm" --profiles "$RUN/profiles.json"
      python score.py width "$dir/step-1250.pt" validation "$DATA" --device cuda --out "$dir/mse.npy"
    done
  done
done
python paired.py --axis calibration --candidate "$RUN/fitted-192-7201/mse.npy" "$RUN/fitted-192-7202/mse.npy" \
    --reference "$RUN/old-192-7201/mse.npy" "$RUN/old-192-7202/mse.npy"
```

Use the same comparison for each width and arm. The calibration bootstrap uses the original stream index 3. The [archive extractor](panel-prior/extract.py) accepts `--axis "$PRIVATE_RUN/panel-prior/axis" --output "$RUN/curriculum.csv"` for the original summaries.
