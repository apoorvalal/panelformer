# Qwen panel experiments

The comparison uses the same 50,000 simulated panels, treatment masks and training order for the two language models and the seed 7201 PanelFormer fits. The shared budget is 12,500 optimizer updates. The small Qwen fit also continued to 25,000 updates.

## Models

| Pretrained checkpoint | Transformer parameters used | Updated weights | Trainable parameters |
|---|---:|---|---:|
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) | 357,898,112 | All 24 layers and the numeric interface | 358,373,122 |
| [Qwen3-14B-Base](https://huggingface.co/Qwen/Qwen3-14B-Base/tree/0b0bd3732e2c374d483664439ea334928b65f304) | 13,212,482,560 | Query and value adapters in all 40 layers and the numeric interface | 7,956,610 |

Both models omit vocabulary embeddings and the language output head. Each unit and date has one token. Before computing any feature, we remove treated cells and natural gaps. We standardize each date using its observed untreated units. Unit tokens summarize the histories of outcomes, availability and adoption with 64 cosine coefficients per series. Date tokens include the calendar position and summaries of the visible donor histories. Attention runs in both directions. All units share one rotary position. Dates retain their order. A rank-64 interaction and unit and date adjustments correct the unit’s standardized historical mean. We then restore the date’s scale and location.

The [large model](wombat-qwen-large/model.py) keeps the original projections fixed in [rowwise INT8 storage](wombat-qwen-large/int8.py) and computes products in BF16. The LoRA adapters have rank 8 and scale 2. The larger model scores one complete panel per forward pass because BF16 predictions varied with the panel’s batch position. The [small model](wombat-qwen/model.py) scores whole panels in batches. Neither estimator subsets a panel. These runs compare complete systems with different parameter updates and a shared numeric representation.

## Checking the archive

Run these commands in `experiments/wombat`. The first uses Python 3.11 or newer. The second also needs NumPy and PyTorch. Neither requires study data, model weights or a GPU. The mock check runs each scorer’s own parity test against the original scoring functions on generated examples, with private data readers disabled.

```sh
python3 -B check_qwen.py
python3 -B check_qwen.py --mock
```

The [provenance file](qwen-provenance.json) records source hashes, seeds, rates and checkpoint identifiers. The two model directories contain the original model definitions, upstream configurations and selected optimization steps. The [small](wombat-qwen/base/revision.json) and [large](wombat-qwen-large/base/rev14.json) artifact lists retain the model revision, file sizes, config and index Git blob IDs and weight SHA-256 digests. Run `python3 -B check_qwen.py --hub` to regenerate those fields in memory from the pinned public Hugging Face revisions and compare them with the archive. The download commands below verify the actual files. The original licenses accompany the [small](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/LICENSE) and [large](https://huggingface.co/Qwen/Qwen3-14B-Base/blob/0b0bd3732e2c374d483664439ea334928b65f304/LICENSE) releases.

## Training design

Each update draws one continuous, one binary, one Poisson and one fractional panel from the [shared simulator](panel-ablation-plan/link_data.py). We average the four panel losses. Each is the mean squared error over hidden cells divided by the variance of visible outcomes. An epoch is 250 updates on 1,000 fresh panels. AdamW uses a 600-update warmup, cosine decay to 5% of peak at epoch 50, weight decay 0.02 and gradient clipping at 0.5. The small model retains the terminal rate through epoch 100.

Pilots use training seed 7291. We score 1,024 cases from 64 separate tuning panels with seed 920064. The initial screen was 1.25 times the 6.34M model’s tuning ATT RMSE, or 0.229.

- **Small model.** The first pilot uses peak rates 0.00001 for the transformer and 0.0001 for the interface. Further pilots multiply both by 0.3 or 2. Each rate has a frozen-backbone control. We pick the lowest tuning error among the fully updated fits after 800 steps. The main fit uses 0.000003 and 0.00003.
- **Large model.** The two pilots use 0.00003 or 0.0001 for both adapters and interface. Both missed the screen after 800 steps. We extended the better rate, 0.0001. The first 800 logged steps reproduced exactly. Tuning ATT RMSE was 0.237 at step 800, 0.216 at step 1,600 and 0.247 at step 2,400. We ran the 50-epoch comparison after the intermediate result passed the screen.

Both main fits restart from their pretrained checkpoints with seed 7201. The 14B run stops at 12,500 steps. Every ten epochs the original drivers saved trainable weights, AdamW state, random number generator states and a digest of the panel and mask stream. The digest restarts at epoch 50 for the small model’s continuation. The large checkpoint requires the pinned base weights at reload.

## Refit the selected models

Use Linux, the [package training dependencies](README.md), NumPy 2.5.5, PyTorch 2.13.0+xpu, Transformers 5.25.1, safetensors 0.8.0 and triton-xpu 3.7.2. The 14B optimization uses Intel XPU kernels and reached 18.8 GiB allocated memory on the Arc Pro B60. Keep the downloaded base weights with the experiment code. The larger model needs the original frozen projections when scoring.

Run one model at a time. The [runner](run_qwen.py) checks outcome and mask digests and saves model weights every ten epochs. Set `RUN` to an absolute path outside the checkout. The optional Linux launcher `python qwen_guard.py small run_qwen.py "$RUN/small"` wraps the same fit and checks k10temp.

```sh
export ONEDNN_DETERMINISTIC=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python wombat-qwen/get_weights.py
python wombat-qwen-large/get_weights.py 14
for model in small large; do
    python run_qwen.py "$model" "$RUN/$model"
    for split in synthetic validation; do
        python score.py "$model" "$RUN/$model/step-12500.pt" "$split" "$DATA" --device xpu --out "$RUN/$model-$split.npy"
    done
done
python score.py small "$RUN/small/step-25000.pt" validation "$DATA" --device xpu
python paired.py --axis qwen --candidate "$RUN/large-validation.npy" --reference "$RUN/768-7201.npy"
```

The validation comparison uses the 78M cold start at epoch 50, seed 7201. The portable scorer processes one panel at a time. The original small model batched assignments. Bin the `cell` column of each training log over consecutive groups of 1,250 rows through update 12,500. The panel-model comparators use the corresponding width runs and `python ../../examples/train.py warm --seed 7201`. The optional historical exporter `python extract_qwen.py "$PRIVATE_RUN" --out "$RUN/export"` reads the archived fit logs, scorer summaries, stream metadata and contrasts.
