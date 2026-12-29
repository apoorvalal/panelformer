"""Frozen 78M inference and cache reuse for the full-grid comparisons.

From panel-ablation-plan:
    bash recipe.sh -m revision_test.networks manifest
    bash recipe.sh -m revision_test.networks score validation cpu
    bash recipe.sh -m revision_test.networks score prior cuda
    bash recipe_xpu.sh -m revision_test.networks score prior xpu

The two GPU workers can run concurrently. Each commits a full replication
(18 masks) at a time, with a lock shared across devices. For new data supply
the split name in place of 'prior' after freezing its bank.
"""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from . import bank

ROOT = bank.ROOT
OBS = bank.WORK / "observed"
D = bank.D
# Original archive states, without optimizer data. The release conversion
# records the exact warm source state in its config.json.
CHECKPOINTS = {
    "warm": ("work/links/weights/TabImpute-0-7201-50000.pt",
             "83f99e2bae7f82633831a6304d14bf4512e0e8b84ecb8bc5a285b67556651768"),
    "original": ("../panel-prior/huber100/runs/original/e100/weights.pt",
                 "79f444549cd199e56de6da0e74699128a008e2157eccc1d825af0af77fb3b24d"),
    "huber": ("../panel-prior/huber100/runs/huber/e100/weights.pt",
              "fea0ce16b41e8a29636f79cffbcaa4a9a852dcd44032eb5d956d7449da3661a3"),
    "continuous": ("work/cold-warm/weights/TabImpute-0-7201-50000.pt",
                   "17bc7fed31a60a563c36e531830c170931c7160ee30d3a361ef04b9b04962288"),
    "cold": ("work/links/weights/scratch-0-7201-50000.pt",
             "06743df72d880a5f54e8932ee6b035770e37050fbc67048dcc396477f51d069f"),
    "frozen": ("work/cold-warm/weights/TabImpute-0-7201-0.pt",
               "6c02573a8ce94b37bafb5046886fc121db29aa9d015740ec210be3482e8a14c3"),
}
OLD_BANKS = {
    "validation": "a39d8b1196f351406d339f36a7a5e83d43903b4af2a3c2fd360473321ed82670",
    "prior": "3f69ce1d7072a723e75b933a0b9ae0049dce02c6c07879ad13294cd5a6ca3840",
}
TAGS = {"warm": "warm-0", "huber": "huber-100", "original": "original-100"}


def verify(path, expected):
    if bank.sha(path) != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return path


def manifest():
    for path, sha in CHECKPOINTS.values():
        verify(ROOT / path, sha)
    return {key: dict(path=path, sha256=sha,
                      seed=7201 if key != "frozen" else None)
            for key, (path, sha) in CHECKPOINTS.items()}


def load(name, device="cpu"):
    """Instantiate one fixed fit. No network access or gradient updates."""
    import torch
    checkout = ROOT.parent / "panelformer/src"
    if checkout.exists() and str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))
    import panelformer
    from panelformer import PanelFormer
    path, sha = CHECKPOINTS[name]
    verify(Path(panelformer.__file__).with_name("bucket_means.npy"),
           "aa75a7cb3e771adff0d758dc899ccba2ba5c5ae1cb16635d9a3b2f14f9c6c45e")
    state = torch.load(verify(ROOT / path, sha), mmap=True, map_location="cpu", weights_only=True)
    model = PanelFormer._from_state(state, device=device, training_info={"source_sha256": sha})
    model.network.requires_grad_(False)
    if sum(p.numel() for p in model.network.parameters()) != 77998496:
        raise ValueError("Wrong architecture")
    return Predictor(model)


class Predictor:
    """Impute every NaN by default, or just the chosen hidden target cells.
    Visible values are returned unchanged. An unrequested natural gap stays NaN.
    """

    def __init__(self, model):
        self.model = model
        self.device = model.device
        self.tile = 32768 if self.device.type == "cuda" else 24576

    def predict(self, visible, targets=None, *, batch=True):
        panels = [np.asarray(p, dtype=np.float64) for p in visible]
        masks = [np.isnan(p) for p in panels] if targets is None else [np.asarray(m) for m in targets]
        out = []
        for y, m in zip(panels, masks, strict=True):
            if y.ndim != 2 or m.dtype != bool or y.shape != m.shape or not y.size:
                raise ValueError("Expected matrices and same-shape boolean masks")
            # Enforce redaction before computing any moment, even if a caller supplies labels.
            redacted = np.where(m, np.nan, y)
            if np.isinf(redacted).any() or not np.isfinite(redacted).any():
                raise ValueError("Invalid observations or no untreated support")
            out.append(redacted)
        # Only batch the same shapes, and never pad or crop to fit.
        pos = 0
        while pos < len(out):
            if not masks[pos].any():
                pos += 1
                continue
            n,t = out[pos].shape
            # Bound both activations and the potential unfused attention matrix.
            tokens = (n + 12) * (t + 12)
            limit = min(self.tile // tokens, 24000000 // (tokens * 16 * (max(n,t) + 12)))
            end = pos + 1
            while (batch and end < min(pos + limit, len(out)) and out[end].shape == (n,t)
                   and masks[end].any()):
                end += 1
            if end == pos + 1:
                # Released full-axis streaming inference. All keys and values,
                # including contemporaneous observations, remain in each softmax.
                out[pos] = self.model.impute(out[pos], masks[pos], tile_size=self.tile)
            else:
                self._many(out[pos:end], masks[pos:end])
            pos = end
        return out

    def _many(self, panels, masks):
        """Same preprocessing as PanelFormer.impute, separately within each draw."""
        import torch
        from panelformer._network import predict
        values = np.stack(panels)
        # A completely masked date uses the mean and SD of the visible panel.
        observed = np.isfinite(values).any(1)
        mu = np.broadcast_to(np.nanmean(values, axis=(1,2))[:,None], observed.shape).copy()
        sd = np.broadcast_to(np.nanstd(values, axis=(1,2))[:,None], observed.shape).copy()
        columns = values.transpose(0,2,1)[observed]
        mu[observed], sd[observed] = np.nanmean(columns, axis=1), np.nanstd(columns, axis=1)
        sd += 1e-16
        x = (values - mu[:,None]) / sd[:,None]
        mask = np.stack(masks)
        idx = np.flatnonzero(mask)
        kind = self.device.type
        amp = kind != "cpu" and getattr(torch,kind).is_bf16_supported()
        with torch.inference_mode(), torch.autocast(kind, enabled=amp, dtype=torch.bfloat16):
            z = predict(self.model.network, self.model.bucket_means,
                        torch.as_tensor(x, device=self.device, dtype=torch.float32),
                        torch.as_tensor(idx, device=self.device))
        rows, cols = idx // values[0].size, idx % values.shape[-1]
        pred = mu[rows,cols] + sd[rows,cols] * z.float().cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError("Nonfinite prediction")
        values[mask] = pred
        for dest, value in zip(panels, values, strict=True):
            dest[:] = value


def archived(cohort, name):
    """Read original per-case standardized errors only for a matching bank and fit."""
    out = {}
    def save(r, i, x):
        k = r["paper"], int(r["rep"]), int(i)
        a, c = float(x["att"]), float(x["cell"])
        if k in out or not np.isfinite([a,c]).all() or c < a*a - 1e-10:
            raise ValueError(f"Invalid archived error {k}")
        out[k] = dict(att=a, cell=c, hidden=int(x["hidden"]))
    sha = CHECKPOINTS[name][1]
    if name in TAGS:
        b = {"validation":"legacy", "final":"final", "replication_final":"replication_final"}[cohort]
        path = bank.HUB / "eval" / b / (TAGS[name] + ".csv")
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["weights"] != sha or meta["tag"] != TAGS[name]:
            raise ValueError("Incorrect archived model")
        with verify(path, meta["errors"]).open() as f:
            for r in csv.DictReader(f):
                if r["bank"] == ("original25" if b == "legacy" else b):
                    save(r, r["scenario"], r)
    elif cohort == "validation" and name == "continuous":
        h = hashlib.sha256()
        base = bank.WORK / "outcome-ablation/eval/continuous-mixture"
        for path in sorted(base.glob("*/*-7201.json")):
            data = path.read_bytes()
            h.update(data)
            r = json.loads(data)
            if r["weights"] != sha or r["panels"] != "9dbd923bf55fadee3ff5a9a76016d552ec4b80ebb78261f69de466dfafde5a08":
                raise ValueError("Incorrect outcome-ablation archive")
            save(r, r["i"], r)
        if h.hexdigest() != "97bee00fda09ad68fb3da37e18f9b0ea07bfca0a344b81ae1cc230693c3df66f":
            raise ValueError("Changed continuous archive")
    elif cohort == "validation" and name in ("cold", "frozen"):
        if name == "cold":
            p = verify(OBS/"errors.csv", "23639b8754a8937743272a79ac4083262155aa21d612f3567d6fa20bf7a75393")
        else:
            p = verify(OBS/"bench/baselines.csv", "ff803d05b61b1534924b1b2f44ca01aa9fed99d488cc4158378c23d7f00f5307")
        with p.open() as f:
            for r in csv.DictReader(f):
                if name == "cold" and r["start"] == "cold" and int(r["seed"]) == 7201:
                    if r["weights"] != sha:
                        raise ValueError("Incorrect cold fit")
                    save(r, r["i"], r)
                if name == "frozen" and r["method"] == "frozen":
                    raw = OBS / "bench/frozen" / r["paper"] / f"{r['rep']}-{r['i']}.json"
                    if json.loads(raw.read_text())["weights"] != sha:
                        raise ValueError("Incorrect frozen fit")
                    save(r, r["i"], r)
    else:
        raise KeyError((cohort, name))
    if len(out) != {"validation":4500,"final":2160,"replication_final":1440}[cohort]:
        raise ValueError("Incomplete archive")
    return out


def errors(net, y, masks, sd):
    """The only contact between the model and outcome data is via redacted matrices."""
    if not (sd > 0 and np.isfinite(sd) and np.isfinite(y[masks.any(axis=0)]).all()):
        raise ValueError("Invalid pre-period scale or missing target")
    # Archived held-out scoring used one matrix per forward pass. Avoid
    # small BF16 kernel-selection discrepancies from packing multiple draws.
    estimates = net.predict([np.where(m, np.nan, y) for m in masks], masks, batch=False)
    rows = []
    for j, (m, p) in enumerate(zip(masks, estimates, strict=True)):
        e = (y[m] - p[m]) / sd
        if not e.size or not np.isfinite(e).all():
            raise ValueError("Invalid error")
        rows.append(dict(i=j, att=float(e.mean()), cell=float(e @ e / e.size), hidden=e.size))
    return rows


def validate(rows, counts):
    if len(rows) != len(counts):
        raise ValueError("Wrong number of scenarios")
    for j, (row, hidden) in enumerate(zip(rows, counts)):
        if (row["i"] != j or row["hidden"] != hidden or not np.isfinite([row["att"],row["cell"]]).all()
            or row["cell"] < row["att"]**2 - 1e-10):
            raise ValueError("Invalid case")


def restore(split, items):
    """Only the original full-grid cases are eligible for historical scores."""
    verify(D / f"{split}-lock.json", OLD_BANKS[split])
    names = CHECKPOINTS.keys() if split == "validation" else TAGS.keys()
    if split == "validation":
        lookup = {name:archived(split, name) for name in names}
    else:
        lookup = {name:archived("final", name) | archived("replication_final", name) for name in names}
    for item in items:
        _, masks, _, _, _ = bank.load(item)
        counts = masks.sum((1,2))
        for name in names:
            rows = [dict(i=i, **lookup[name][item["paper"],item["rep"],i]) for i in range(18)]
            validate(rows, counts)
            dest = bank.dest(split, name, item)
            if dest.exists():
                if json.loads(dest.read_text()) != rows:
                    raise ValueError(f"Conflicting {dest.name}")
            else:
                bank.put(dest, rows)
    print(time.ctime(), split, "verified historical cases:", list(names), len(items)*18, flush=True)


def worker(split, device):
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device != "cpu":
        gpu = getattr(torch,device)
        if not gpu.is_available() or not gpu.is_bf16_supported():
            raise RuntimeError(f"Unavailable device {device}")
        print(device, torch.__version__, gpu.get_device_name(0), flush=True)
    items = bank.data_for(split)
    if split in OLD_BANKS:
        restore(split, items)
    names = [] if split == "validation" else [n for n in CHECKPOINTS if split != "prior" or n not in TAGS]
    # CUDA takes large-N cases first. Arc takes smaller problems first.
    ordered = sorted(((item,name) for item in items for name in names),
                     key=lambda a:(a[0]["n"]+12)*(a[0]["t"]+12)*(a[0]["n"]+a[0]["t"]+4300),
                     reverse=device!="xpu")
    loaded = {}
    start = time.monotonic()
    record = D / "logs" / f"{split}-{device}-models.jsonl"
    for item, name in ordered:
        dest = bank.dest(split, name, item)
        busy = D / "locks" / split / name / dest.with_suffix(".lock").name
        if dest.exists():
            continue
        busy.parent.mkdir(parents=True, exist_ok=True)
        with busy.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            if name not in loaded:
                loaded[name] = load(name, device)
            y, masks, _, _, sd = bank.load(item)
            before = time.monotonic()
            rows = errors(loaded[name], y, masks, sd)
            validate(rows, masks.sum((1,2)))
            bank.put(dest, rows)
            elapsed = time.monotonic() - before
            with record.open("a") as f:
                f.write(json.dumps(dict(method=name, file=dest.name, seconds=elapsed,
                      sha=bank.sha(dest), weights=CHECKPOINTS[name][1], bank=item["sha"])) + "\n")
            print(time.strftime("%H:%M:%S"), device, name, dest.stem, y.shape, "seconds",
                  round(elapsed,3), "elapsed", round(time.monotonic()-start), flush=True)
    print(time.ctime(), device, "queue scanned", flush=True)


def temperature(device):
    hw = Path("/sys/class/hwmon")
    sensors = {p.parent:p.read_text().strip() for p in hw.glob("hwmon*/name")}
    cpu_paths = [p for d,name in sensors.items() if name=="k10temp" for p in d.glob("temp*_input")]
    arc_paths = [p for d,name in sensors.items() if name=="xe" for p in d.glob("temp*_input")
                 if p.with_name(p.name.replace("input","label")).read_text().strip() in ("pkg","vram")]
    def read(paths):
        return max(int(p.read_text())/1000 for p in paths)
    def sample():
        cpu = read(cpu_paths)
        if not 0 < cpu < 90:
            raise RuntimeError(f"CPU temperature {cpu} C, stopping")
        if device=="xpu":
            gpu = read(arc_paths)
        elif device=="cuda":
            gpu = float(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits"],text=True, timeout=5))
        else:
            gpu = None
        if gpu is not None and not 0 < gpu < (82 if device=="cuda" else 88):
            raise RuntimeError(f"GPU temperature {gpu} C, stopping")
        return cpu,gpu
    return sample


def guarded(split, device, smoke=False):
    """Thermal monitor and exclusive lock only for this experiment's own processes."""
    import signal
    if device not in ("cuda","xpu","cpu"):
        raise ValueError(device)
    logs = D / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status = logs / f"{split}-{device}-guard.json"
    cmd = [sys.executable,"-Bu","-m","revision_test.test_networks",device] if smoke else [
        sys.executable,"-Bu","-m","revision_test.networks","_worker",split,device]
    def stop(*_):
        raise InterruptedError("Stopped by operator")
    signal.signal(signal.SIGTERM, stop)
    get = temperature(device)
    with (logs/f"network-{device}.lock").open("a") as h:
        fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p = None
        stat = dict(started=time.time(), device=device, split=split, max_cpu=0, max_gpu=0)
        try:
            while True:
                if (D/"PAUSE").exists():
                    raise RuntimeError("Operator pause")
                cpu, gpu = get()
                stat.update(cpu=cpu, gpu=gpu, max_cpu=max(stat["max_cpu"],cpu),
                            max_gpu=max(stat["max_gpu"],gpu or 0), updated=time.time())
                if p is None:
                    p = subprocess.Popen(cmd, cwd=ROOT)
                    stat.update(pid=p.pid, phase="running")
                if p.poll() is not None:
                    stat.update(exit=p.returncode, phase="complete" if not p.returncode else "error")
                    bank.put(status, stat)
                    return p.returncode
                if time.time()-stat.get("written",0)>4:
                    stat.update(written=time.time())
                    bank.put(status, stat)
                time.sleep(.75)
        except BaseException as e:
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
            stat.update(phase="stopped", reason=str(e))
            bank.put(status,stat)
            raise


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "manifest":
        print(json.dumps(manifest(),indent=2))
    elif sys.argv[1] == "score":
        sys.exit(guarded(*sys.argv[2:]))
    elif sys.argv[1] == "smoke":
        sys.exit(guarded("smoke", sys.argv[2], smoke=True))
    elif sys.argv[1] == "_worker":
        worker(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
