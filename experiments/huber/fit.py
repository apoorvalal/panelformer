"""One guarded segment of the warm or cold continuation, resumable from fixed checkpoints."""

from spec import *
import csv, random, math, tempfile, types
import torch
from adapter import lt, wt
from stream import Stream


def path(arm, e):
    return BASE / "runs" / arm / f"e{e:03}"


def rate(step, peak):
    u = step - START
    if u <= PLAN["warmup"]:
        return peak * u / PLAN["warmup"]
    progress = (u - PLAN["warmup"]) / (PLAN["updates"] - PLAN["warmup"])
    return peak * (
        PLAN["floor"] + (1 - PLAN["floor"]) * (0.5 + 0.5 * math.cos(math.pi * progress))
    )


def update_for(stream, track):
    def draw(seed, i):
        y, w = stream.batch(seed, i)
        h = hashlib.sha256(w.tobytes()).digest()
        track["masks"] = hashlib.sha256(track["masks"] + h).digest()
        track["outcomes"] = hashlib.sha256(
            track["outcomes"] + hashlib.sha256(y.tobytes()).digest()
        ).digest()
        return y, w

    proxy = types.SimpleNamespace(learning_rate=rate, objective=lt.tr.objective)
    return types.FunctionType(
        lt.update.__code__, dict(lt.update.__globals__, tr=proxy, mixed_batch=draw)
    )


def loaded(arm, epoch, fp):
    p = path(arm, epoch)
    meta = read(p / "metadata.json")
    assert meta["fp"] == fp and meta["step"] == epoch * STEPS and meta["arm"] == arm
    assert meta["weights"] == sha(p / "weights.pt") and meta["state"] == sha(
        p / "state.pt"
    )
    return meta


def load_model(device, width):
    model = lt.tr.FrozenModel(wt.config(width)).eval()
    assert sum(p.numel() for p in model.parameters()) == wt.PARAMS[width]
    model.load_state_dict(
        torch.load(origin(width), mmap=True, weights_only=True, map_location="cpu"), strict=True
    )
    return model.to(device), lt.tr.bucket_means("cpu").to(device)


def main(arm, end, device="cuda"):
    assert arm in ("huber", "original", "w192", "w384", "w1248") and end in READS
    assert device in ("xpu", "cuda")
    gpu = getattr(torch, device)
    assert gpu.is_available() and gpu.is_bf16_supported()
    width = WIDTH[arm]
    small = width == 768
    fp = check(width, device)
    torch.set_num_threads(2 if device == "xpu" else 1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = Stream("original" if arm == "original" else "huber")
    track = dict(masks=bytes(32), outcomes=bytes(32))
    update = update_for(stream, track)
    model, means = load_model(device, width)
    opt = wt.optimizer(model, PLAN["lr"])
    run = path(arm, 0).parent
    run.mkdir(exist_ok=True, parents=True)
    first = 0
    runtime = 0.0
    for e in reversed(SAVES):
        if path(arm, e).exists():
            m = loaded(arm, e, fp)
            if e >= end:
                return
            s = torch.load(
                path(arm, e) / "state.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
            first = s["step"]
            assert s["fp"] == fp and first == STEPS * e and s["arm"] == arm
            model.load_state_dict(s["model"])
            opt.load_state_dict(s["optimizer"])
            assert all(v["step"].item() == first for v in opt.state.values())
            torch.set_rng_state(s["torch_rng"])
            gpu.set_rng_state(s["gpu_rng"])
            random.setstate(s["python_rng"])
            np.random.set_state(tuple(s["numpy_rng"]))
            track.update({k: bytes.fromhex(m[k]) for k in track})
            runtime = m["seconds"]
            del s
            break
    log = run / "train.csv"
    lines = log.read_text().splitlines() if log.exists() else [lt.HEADER]
    assert len(lines) >= first + 1 and lines[0] == lt.HEADER
    if len(lines) > first + 1:
        log.rename(run / f"interrupted-{time.time_ns()}.csv")
    if not log.exists():
        log.write_text("\n".join(lines[: first + 1]) + "\n")
    if first:
        assert int(lines[first].split(",")[0]) == first
    start = time.monotonic()

    def elapsed():
        return runtime + time.monotonic() - start

    def save(step):
        assert all(v["step"].item() == step for v in opt.state.values())
        assert (
            torch.stack([torch.isfinite(p).all() for p in model.parameters()])
            .all()
            .item()
        )
        epoch = step // STEPS
        if arm != "huber":
            assert (
                track["masks"].hex()
                == read(path("huber", epoch) / "metadata.json")["masks"]
            )
            if width != 768:
                assert track["outcomes"].hex() == read(path("huber", epoch) / "metadata.json")["outcomes"]
        dst = path(arm, epoch)
        assert not dst.exists()
        tmp = Path(tempfile.mkdtemp(dir=run, prefix=".writing-"))
        ns = list(np.random.get_state())
        ns[1] = ns[1].tolist()
        state = dict(
            step=step,
            fp=fp,
            arm=arm,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            torch_rng=torch.get_rng_state(),
            gpu_rng=gpu.get_rng_state(),
            python_rng=random.getstate(),
            numpy_rng=ns,
            next_index=START + step,
        )
        torch.save(state, tmp / "state.pt")
        torch.save(state["model"], tmp / "weights.pt")
        ck = torch.load(
            tmp / "state.pt", map_location="cpu", mmap=True, weights_only=True
        )
        assert (
            ck["step"] == step and len(ck["optimizer"]["state"]) == len(opt.state) > 0
        )
        m = dict(
            step=step,
            epoch=epoch,
            arm=arm,
            fp=fp,
            weights=sha(tmp / "weights.pt"),
            state=sha(tmp / "state.pt"),
            seconds=elapsed(),
            updated=time.time(),
            torch=str(torch.__version__),
            device=gpu.get_device_name(),
            **{k: v.hex() for k, v in track.items()},
        )
        put(tmp / "metadata.json", m)
        for f in tmp.iterdir():
            f.chmod(0o400)
            with f.open("rb") as fd:
                os.fsync(fd.fileno())
        tmp.chmod(0o500)
        tmp.rename(dst)
        print(time.ctime(), arm, step, m["weights"], flush=True)

    with log.open("a", buffering=1) as f:
        writer = csv.writer(f)
        for j in range(first, end * STEPS):
            row = update(model, means, device, opt, PLAN["lr"], SEED, j + START, small)
            step = j + 1
            assert row[4] == rate(START + step, PLAN["lr"])
            writer.writerow((step, 4 * step, *row[2:]))
            if step % STEPS == 0 and step // STEPS in SAVES:
                f.flush()
                os.fsync(f.fileno())
                save(step)
            if step == first + 1 or step % 25 == 0:
                put(
                    run / "progress.json",
                    dict(
                        arm=arm,
                        epoch=step / STEPS,
                        step=step,
                        panels=step * 4,
                        seconds=elapsed(),
                        loss=row[5],
                        lr=row[4],
                        updated=time.time(),
                        fp=fp,
                    ),
                )
            if (BASE / "PAUSE").exists():
                raise RuntimeError("Paused by operator")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
