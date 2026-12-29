import hashlib, json, os, time, sys
from pathlib import Path
import numpy as np

BASE = Path(os.environ["HUBER_WORK"]).resolve()
OLD = BASE.parents[1] / "panel-ablation-plan"
MERGE = "1956606309f2df479aa49ee07e06e83fab32a239"
PRE = OLD / "work/links/weights/TabImpute-0-7201-50000.pt"
PRE_SHA = "83f99e2bae7f82633831a6304d14bf4512e0e8b84ecb8bc5a285b67556651768"
SEED = 7201
START = 12500
SAVES = sorted({25, *range(10, 101, 10)})
READS = [10, 25, 50, 100]
STEPS = 250
PLAN = dict(
    simulator=MERGE,
    seed=SEED,
    old_sha=PRE_SHA,
    offset=START,
    lr=1e-6,
    warmup=100,
    floor=0.1,
    optimizer="reset AdamW weight_decay .02 betas .9 .999 eps 1e-8",
    saves=SAVES,
    reads=READS,
    updates=25000,
    batch=4,
    objective="cell",
    small=True,
    seed_masks=568130,
    split_key="h100-independent-v1",
    width=768,
    params=77998496,
    eps_cell=[0.005, 0.025],
    eps_unit=[0.04, 0.12],
    k_cell=[4.0, 8.0],
    k_unit=[2.0, 4.0],
    repeats=4,
    ncap=96,
    tcap=36,
    min_n=10,
    min_t=5,
    decision_epoch=100,
)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(p):
    return json.loads(Path(p).read_text())


WIDTHS = (192, 384, 1248)
SHA = {
    192: "d6fb19266818e85af976ee88adcb0e4e486e099c35fd9df0103dc90dddd6d823",
    384: "6d3cb43939258c914b6e376391826c4dae079d4ffb849d15c4ceaae1aeb07d0e",
    1248: "2e5c2ff8f9eb9a498969e66276c423dabcd6f4eec5324559fc4c188960350ebc",
}
SHA[768] = PRE_SHA
SCHEDULE = "01c4ee55c5b2060fd661b235ab061c777b1694dff32ca1bce171c6acde951f1b"
WIDTH = {"huber": 768, "original": 768, "warm": 768, **{f"w{w}":w for w in WIDTHS}}


def initial_sha(width):
    # Lock independently reproduced states to a user-supplied digest.
    value = os.environ.get(f"HUBER_SHA_{width}", SHA[width])
    if value != SHA[width]:
        print(f"Local reproduction for width {width}, initial SHA256 {value}", file=sys.stderr)
    return value


def origin(width):
    folder = "large" if width == 1248 else "grid"
    p = PRE if width == 768 else OLD / "work/wombat" / folder / "weights" / f"w{width}-s{SEED}-50000.pt"
    if sha(p) != initial_sha(width):
        raise ValueError(f"Unexpected initial state for width {width}")
    return p


def check(width, device):
    if sha(BASE / "schedule.csv") != SCHEDULE:
        raise ValueError("Regenerate schedule with the pinned simulator and NumPy")
    spec = dict(plan=PLAN, initial=initial_sha(width), width=width, schedule=SCHEDULE, device=device)
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
