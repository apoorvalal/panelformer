"""Train PanelFormer on synthetic untreated outcomes with simulated treatment masks."""

from __future__ import annotations

import csv
import math
from operator import index
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from ._network import predict
from .curriculum import FAMILIES, family_order, mixed_batch
from .model import PanelFormer

_PEAK = {"warm": 1e-6, "cold": 3e-5}
_RESTART_PEAK = {"warm": 1e-6, "cold": 5e-6}
_SAVE_EPOCHS = (1, 2, 5, 10, 25, 50)
_FIELDS = ("step", "panels", "units", "periods", "lr", "loss", "cell", "att", "grad")


def _learning_rate(step, peak, total, restart):
    """One-based update. Short initial runs follow the same prefix as the full run."""
    if restart:
        warmup, floor = min(100, total // 5), 0.10
    else:
        total = max(12_500, total)
        warmup, floor = 600, 0.05
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def _batch(y, mask, device):
    """Scale with visible cells only. The hidden synthetic Y(0) supplies labels."""
    visible = np.where(mask, np.nan, y)
    mean = np.nanmean(visible, axis=1, keepdims=True)
    sd = np.nanstd(visible, axis=1, keepdims=True) + 1e-16
    scale = np.nanstd(visible, axis=(1, 2), keepdims=True)
    scale[scale < 1e-8] = 1.0

    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=device)

    x = tensor((visible - mean) / sd)
    indices = torch.as_tensor(np.flatnonzero(mask), device=device)
    # Subtract the two centered quantities in panel SD units. Dividing labels
    # by the column SD would explode when the observed donors all agree.
    target = tensor(((y - mean) / scale)[mask])
    weight = tensor(np.broadcast_to(sd / scale, y.shape)[mask])
    return x, indices, target, weight, mask.sum(axis=(1, 2)).tolist()


def _update(model, optimizer, y, mask, lr, att_weight, microbatch_size):
    y, mask = np.asarray(y, dtype=np.float64), np.asarray(mask)
    if (
        y.ndim != 3
        or len(y) != 4
        or mask.shape != y.shape
        or mask.dtype != bool
        or not np.isfinite(y).all()
        or not mask.any(axis=(1, 2)).all()
        or mask.all(axis=1).any()
    ):
        raise ValueError(
            "Expected four finite panels with boolean masks, targets and donors"
        )
    net, device = model.network, model.device
    use_bf16 = (
        device.type in ("cuda", "xpu")
        and getattr(torch, device.type).is_bf16_supported()
    )
    chunk = microbatch_size or (2 if y.shape[1:] == (100, 54) else 4)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(3, device=device)
    cells = []
    for j in range(0, 4, chunk):
        x, idx, target, weight, lengths = _batch(
            y[j : j + chunk], mask[j : j + chunk], device
        )
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred = predict(net, model.bucket_means, x, idx, recompute=chunk == 1)
        errors = (target - pred * weight).split(lengths)
        # A panel contributes one quarter of the update regardless of how many
        # cells are hidden, even when the four panels run in separate forwards.
        mse = [e.square().mean() for e in errors]
        cell = sum(mse) / 4
        att = sum(e.mean().square() for e in errors) / 4
        loss = (
            att
            if att_weight == "ATT_only"
            else (cell + att_weight * att) / (1 + att_weight)
        )
        loss.backward()
        totals += torch.stack((loss, cell, att)).detach()
        cells.extend(value.detach() for value in mse)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
    metrics = (*totals.tolist(), norm.item())
    if not all(map(math.isfinite, metrics)):
        raise FloatingPointError(
            f"Nonfinite loss or gradient before optimizer update {metrics}"
        )
    optimizer.step()
    return metrics, torch.stack(cells).tolist()


def _fit(
    *,
    model,
    start,
    device,
    base_path,
    output_dir,
    seed,
    epochs,
    generator,
    start_step,
    peak_lr,
    steps_per_epoch,
    max_steps,
    att_weight,
    microbatch_size,
    save_epochs,
):
    restart = model is not None
    epochs, steps_per_epoch = index(epochs), index(steps_per_epoch)
    seed, start_step = index(seed), index(start_step)
    total = epochs * steps_per_epoch
    limit = total if max_steps is None else index(max_steps)
    if epochs < 1 or steps_per_epoch < 1 or not 1 <= limit <= total:
        raise ValueError(
            "Use positive epochs and steps_per_epoch, and max_steps within the run"
        )
    if start_step < 0 or seed < 0:
        raise ValueError("seed and start_step must be nonnegative")
    if microbatch_size is not None:
        microbatch_size = index(microbatch_size)
        if not 1 <= microbatch_size <= 4:
            raise ValueError("microbatch_size must be between one and four")
    if att_weight != "ATT_only":
        att_weight = float(att_weight)
        if not math.isfinite(att_weight) or att_weight < 0:
            raise ValueError("att_weight must be nonnegative or 'ATT_only'")
    if peak_lr is None:
        peak_lr = (_RESTART_PEAK if restart else _PEAK)[start]
    peak_lr = float(peak_lr)
    if not math.isfinite(peak_lr) or peak_lr <= 0:
        raise ValueError("peak_lr must be finite and positive")

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    draw = mixed_batch if generator is None else generator.batch
    families = FAMILIES if generator is None else ()
    if restart:
        if device is not None:
            model = model.to(device)
    elif start == "warm":
        model = PanelFormer.from_base(path=base_path, device=device)
    else:
        model = PanelFormer.from_scratch(seed=seed, device=device)
    if microbatch_size is None and model.device.type == "cuda":
        microbatch_size = 1
    # Generator indices can restart or skip ahead. Count the updates actually
    # made across all runs separately from the index of the next data draw.
    source = model.training_info if restart else {}
    prior_steps = source.get("steps", 0)
    prior_panels = source.get("panels", 4 * prior_steps)
    prior_epochs = source.get(
        "epochs", prior_steps / source.get("steps_per_epoch", 250)
    )
    objective = (
        "ATT_only" if att_weight == "ATT_only" else "cell+ATT" if att_weight else "cell"
    )
    # Match the released zero-dropout forward while updating all parameters.
    net = model.network.requires_grad_(True).eval()
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=peak_lr,
        weight_decay=0.02,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=model.device.type in ("cuda", "xpu"),
    )
    with (dest / "training.csv").open("x", newline="", buffering=1) as stream:
        log = csv.writer(stream)
        log.writerow((*_FIELDS, *("cell_" + family for family in families)))
        run = {
            "start": start,
            "seed": seed,
            "peak_lr": peak_lr,
            "att_weight": att_weight,
            "loss": objective,
            "steps_per_epoch": steps_per_epoch,
            "restart": restart,
            "start_step": start_step,
            "planned_steps": total,
            "curriculum": "mixed" if generator is None else type(generator).__name__,
        }
        if restart:
            run["source"] = source
        for step in range(1, limit + 1):
            draw_step = start_step + step - 1
            y, mask = draw(seed, draw_step)
            lr = _learning_rate(step, peak_lr, total, restart)
            metrics, cells = _update(
                model, opt, y, mask, lr, att_weight, microbatch_size
            )
            if families:
                by_family = dict(zip(family_order(seed, draw_step), cells, strict=True))
                metrics += tuple(by_family[key] for key in families)
            log.writerow((step, 4 * step, *y.shape[1:], lr, *metrics))
            model.training_info = dict(
                run,
                steps=prior_steps + step,
                panels=prior_panels + 4 * step,
                epochs=prior_epochs + step / steps_per_epoch,
                last_loss=metrics[0],
                next_step=draw_step + 1,
            )
            epoch, remainder = divmod(step, steps_per_epoch)
            snapshot = not remainder and epoch in save_epochs
            if snapshot or step == limit:
                finite = torch.stack(
                    [torch.isfinite(p).all() for p in net.parameters()]
                )
                if not finite.all().item():
                    raise FloatingPointError(f"Nonfinite parameters after step {step}")
            if snapshot:
                model.save_pretrained(dest / f"epoch-{epoch}")
    net.zero_grad(set_to_none=True)
    model.save_pretrained(dest)
    return model


def train(
    *,
    start: Literal["warm", "cold"] = "warm",
    output_dir,
    seed: int = 7201,
    epochs: int = 50,
    device="auto",
    base_path=None,
    generator=None,
    steps_per_epoch: int = 250,
    max_steps: int | None = None,
    peak_lr: float | None = None,
    att_weight: float | Literal["ATT_only"] = 0.0,
    microbatch_size: int | None = None,
    save_epochs=_SAVE_EPOCHS,
) -> PanelFormer:
    """Train from released weights (warm) or seeded random initialization (cold).

    The default mixed curriculum draws four panels per step, 1,000 per epoch.
    Pass a fitted SeedPanel as generator to replace it. Both starts use the same
    panel stream for a given seed. Use max_steps to run a short prefix or set
    microbatch_size=1 to recompute activations (the default on CUDA).
    Each update minimizes average panel cell MSE. Set att_weight to a positive
    number to mix in squared panel mean error, or "ATT_only" to optimize it alone.

    Use a fresh output_dir. Each selected epoch is saved in epoch-N/, the step
    history in training.csv and the final loadable model in output_dir itself.
    """
    if start not in _PEAK or (start == "cold" and base_path is not None):
        raise ValueError(
            "Use start='warm' or 'cold'. Only warm starts accept base_path"
        )
    return _fit(
        model=None,
        start=start,
        device=device,
        base_path=base_path,
        output_dir=output_dir,
        seed=seed,
        epochs=epochs,
        generator=generator,
        start_step=0,
        peak_lr=peak_lr,
        steps_per_epoch=steps_per_epoch,
        max_steps=max_steps,
        att_weight=att_weight,
        microbatch_size=microbatch_size,
        save_epochs=save_epochs,
    )


def continue_training(
    model: PanelFormer,
    *,
    output_dir,
    epochs: int = 1,
    seed: int = 7201,
    generator=None,
    device=None,
    start_step: int | None = None,
    steps_per_epoch: int = 250,
    max_steps: int | None = None,
    peak_lr: float | None = None,
    att_weight: float | Literal["ATT_only"] = 0.0,
    microbatch_size: int | None = None,
    save_epochs=_SAVE_EPOCHS,
) -> PanelFormer:
    """Update model in place with fresh AdamW and a short warmup and cosine restart.

    For the same seed, draw the next unseen batch recorded in training_info.
    With a new seed, begin at zero. Set start_step to choose the generator's
    first index explicitly. The learning rate restarts at local step one in
    either case. Steps, panels and epochs count cumulative training. The saved
    next_step tracks the generator index. Use a fresh output_dir as in train.
    """
    info = model.training_info
    if start_step is None:
        start_step = (
            info.get("next_step", info.get("steps", 0))
            if info.get("seed") == seed
            else 0
        )
    return _fit(
        model=model,
        start=info.get("start", "warm"),
        device=device,
        base_path=None,
        output_dir=output_dir,
        seed=seed,
        epochs=epochs,
        generator=generator,
        start_step=start_step,
        peak_lr=peak_lr,
        steps_per_epoch=steps_per_epoch,
        max_steps=max_steps,
        att_weight=att_weight,
        microbatch_size=microbatch_size,
        save_epochs=save_epochs,
    )
