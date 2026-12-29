# Replicating PanelFormer

[Read the paper](https://lalten.org/quomodoc/docs/panelformer) · [Editable manuscript](../paper/warm-start.qmd) · [Public checkpoint](https://huggingface.co/meanmrmustard/panelformer)

The two main comparisons hold the target cells fixed. Figure 1 compares frozen MatrixFormer, continued training on continuous outcomes and continued training with four outcome families. Figure 2 compares those models with six conventional estimators. The released model is the mixed fit at epoch 50 with seed 7201. Its pooled ATT RMSE is 0.13242 in simulation, 0.13932 on Validation and 0.19362 on Test.

## Start here

From the repository root, run the following with Python 3.12 and NumPy to check the published aggregates. These checks need neither restricted inputs nor fitted models.

```sh
python experiments/full-grid/prepare.py
python experiments/full-grid/check_results.py
python experiments/huber/report.py --table
(cd experiments/wombat && python check_width.py && python check_qwen.py && python panel-prior/extract.py && python figures.py)
```

To reproduce the HTML and all twelve plots from the published numbers, follow the [render instructions](../paper/README.md) and run `bash paper/render.sh`. The Quarto document holds the plot coordinates and code. Training and scoring write separate outputs so a new run cannot silently change a published figure.

For a fresh run, follow [full-grid setup](full-grid/README.md#rebuild-and-test-the-code). It builds the matrix-completion solver and tests the estimators on generated data. The [input specification and commands](full-grid/README.md#run-from-prepared-panels) regenerate 500 latent panels and all 8,000 synthetic cases, check the fixed masks, and score the models without stored predictions. For a quicker CPU check after installing the dependencies, run `bash experiments/smoke.sh` in the checkout. The script creates a temporary workspace.

## Figure and table index

Run each command in the linked experiment directory unless otherwise indicated. Full-grid commands using `recipe.sh` run in the **prepared** `$RUN/panel-ablation-plan` directory. Set `DATA` to the absolute path of the private input directory. In the table, `RESULTS` means `$RUN/panel-ablation-plan/work/revision-test/results`. Each guide includes the exact arguments, checkpoint names and dependencies.

| Paper | Recompute | Where to read the result |
|---|---|---|
| Fig. 1, outcome ablation | [Full grid](full-grid/README.md#score-without-prediction-caches) · `bash recipe.sh replicate.py SPLIT "$DATA" --device cuda` for synthetic, validation and test with the registered weights or the documented overrides | `RESULTS/SPLIT/summary.csv`, family and all rows, columns for frozen, continuous and warm after pivoting on model |
| Fig. 2, baseline comparison | Same run, including `twfe` (BJS imputation), `did`, `synth`, `mc`, `sdid` and `nn` | Same CSV, group all. Pairwise reductions and intervals appear in `contrasts.csv`. |
| Figs. 3–4, initialization and outcome curves | [Learning](learning/README.md) · `python curves.py synthetic "$DATA" --device cuda` and `python curves.py published "$DATA" --device cuda` | `$DATA/synthetic.csv` and `published.csv`. These curves use the historical balanced checkpoint allocation. |
| Fig. 5, training errors | [Learning](learning/README.md) · `python curves.py training "$DATA"` | `$DATA/training.csv`, six paired logs |
| Fig. 6, study-level errors | Full-grid test run, then [study transformation](full-grid/README.md#score-without-prediction-caches) | Private `RESULTS/test/studies.csv`. Root the MSEs and preserve signed bias. |
| Fig. 7, support strata | Full-grid validation and test runs, `python check_results.py` in [full-grid](full-grid/) for published estimates | `contrasts.csv`, warm versus continuous. Group definitions in [report.py](full-grid/panel-ablation-plan/revision_test/report.py). |
| Fig. 8, model size | [Wombat widths](wombat/WIDTH.md) · `run_width.py`, `score.py`, `paired.py --axis width` | [size_figure.csv](wombat/aggregates/size_figure.csv) and matched contrasts |
| Fig. 9, longer training | [Continuation](wombat/WIDTH.md#refit-the-grid-and-continuation) · `run_width.py --resume` and the replay branch, then `score.py` | [duration.csv](wombat/aggregates/duration.csv). The 198M series has four completed checkpoints. |
| Fig. 10, semi-synthetic calibration | [Curricula](wombat/CURRICULUM.md) · `panel-prior/calibrate.py`, `run_width.py --arm`, `score.py`, `paired.py --axis calibration` | [curriculum.csv](wombat/aggregates/curriculum.csv) |
| Fig. 11, language transformers | [Qwen](wombat/QWEN.md) · `run_qwen.py`, `score.py`, `paired.py --axis qwen` | [Training curves](wombat/aggregates/qwen_training.csv) and [held-out scores](wombat/aggregates/qwen_scores.csv). See [interval discrepancy](wombat/README.md#check-and-draw-the-figures). |
| Table 1 and Appendix E | [Huber](huber/README.md) · `run.sh stream`, `fit`, `assess` and `report`. Score the full grid including prior and both continuations. Run `python report.py --table "$RESULTS"`. | Six rows from four sets of summaries. The guide also covers cold starts, balanced panels and isolated shocks. |
| Fig. 12, Saha et al. | [Saha](saha/README.md) · regenerate the three panels, then run `compare.py`, `summarize.py` and `check.py` | Original nine methods transcribed from the cited figure. The three added rows use the same 3,000 new draws. |

## Inputs and interpretation

* **Study data are available from the author on request.** Ask for the Validation and Test prepared banks, including their matching manifest files. Validation has 25 studies from 21 sources and Test has 14 new studies. For Appendix E also request the earlier 20-source bank and its balanced sensitivity inputs. For Figure 10 request the seven calibration inputs in the [profile format](wombat/CURRICULUM.md). None of these panels, masks or case predictions are distributed here.
* **Models.** The public frozen and PanelFormer weights are pinned in [model.py](../src/panelformer/model.py). Other trained states are identified by hash. Refit them with [fit.py](full-grid/fit.py) and the appendix-specific commands, or use original states if available. Exact archived scores require the original states and matching numerical environment. The learning and Saha readers accept newly trained states with `--rerun`.
* **Scoring.** The full-grid study reports average squared errors within assignment rule, then across rules, papers within each source and sources, before taking square roots. Source resampling holds the fits fixed. The earlier shock benchmark appears only in Appendix E. The scaling appendix uses Validation. Appendix C contains examples of the [package API](../README.md), with no additional benchmark.
* **Software.** The [main requirements](full-grid/requirements.txt) pin the simulator and scoring environment. Use the separate simulator revisions for [calibration](wombat/CURRICULUM.md) and [contamination](huber/requirements.txt), and the model-specific dependencies for [Qwen](wombat/QWEN.md) and [Saha](saha/README.md). The historical drivers document the original jobs. Use the linked portable commands for new runs.
