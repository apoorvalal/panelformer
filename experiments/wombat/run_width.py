"""Rebuild Appendix D fits with the package network and deterministic four-panel stream."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

from panelformer import PanelFormer
from panelformer._network import Network
from panelformer.curriculum import mixed_batch
from panelformer.training import _learning_rate, _update

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "width-config"


def read(path):
    return json.loads(path.read_text())


def network(width, seed, device):
    configs = read(SPEC / 'grid.json')['configs'] + read(SPEC / 'large.json')['configs']
    config = next(c for c in configs if c['embedding_size'] == width)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return PanelFormer(Network(config), device=device)


def run(width, seed, device, out, arm='fresh', profiles=None, resume=None, limit=None):
    row, = [r for r in read(SPEC/'fits.json') if (r['width'], r['seed']) == (width, seed)]
    peak = row['peak_lr']
    calibrated = arm in ('old', 'dependence', 'fitted')
    draw = mixed_batch
    if calibrated:
        if width not in (192, 768) or seed not in (7201, 7202) or resume:
            raise ValueError("Calibration requires a fresh five-epoch fit at 192 or 768")
        if arm != 'old':
            if not profiles:
                raise ValueError("Supply --profiles from panel-prior/calibrate.py")
            sys.path.insert(0, str(ROOT/'panel-prior'))
            from curriculum import Stream
            draw = Stream(arm, profiles=read(profiles)['profiles'])
    elif arm == 'replay' and (width != 192 or not resume):
        raise ValueError("Replay resumes width 192 at epoch 50")
    if resume and (seed != 7201 or width not in (192, 768, 1248)):
        raise ValueError("Continuation requires seed 7201 and width 192, 768 or 1248")
    model = network(width, seed, device)
    opt = torch.optim.AdamW(model.network.parameters(), lr=peak, weight_decay=.02,
                            betas=(.9,.999), eps=1e-8, fused=device != 'cpu')
    first = 0
    end = 1250 if calibrated else 12500
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if (state['width'], state['seed'], state['step'], state['arm']) != (width, seed, 12500, 'fresh'):
            raise ValueError("Wrong starting checkpoint")
        model.network.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        first = 12500
        end = 15000 if arm == 'replay' else 25000
        del state
    if limit is not None:
        if limit < 1 or limit > end - first:
            raise ValueError("Invalid prefix length")
        end = first + limit
    out.mkdir(parents=True, exist_ok=False)
    mask_hash = hashlib.sha256()
    small = row['small'] and not calibrated
    with (out/'training.csv').open('x', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(('step','panels','units','periods','lr','loss','cell','att','grad'))
        for i in range(first, end):
            y, w = draw(seed, i-first if arm=='replay' else i)
            lr = _learning_rate(min(i+1,12500), peak, 12500, False)
            metrics, _ = _update(model, opt, y, w, lr, 0., 1 if small else None)
            step = i+1
            writer.writerow((step,4*step,*y.shape[1:],lr,*metrics))
            if calibrated:
                mask_hash.update(w.tobytes() + (y!=y).tobytes())
            if (step==end or (resume and step%2500==0)
                    or (calibrated and step in (250,500,1000))):
                if calibrated and step==1250:
                    pins = read(ROOT/'panel-prior/provenance.json')
                    if mask_hash.hexdigest()!=pins['mask_sha256'][str(seed)]:
                        raise ValueError("Calibration assignments differ from the reference stream")
                target = out/f"step-{step}.pt"
                torch.save(dict(width=width, seed=seed, arm=arm, step=step,
                                model=model.network.state_dict(), optimizer=opt.state_dict()),target)
                print(target, flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("width", type=int, choices=(48,192,384,768,1248))
    cli.add_argument("out", type=Path)
    cli.add_argument("--seed", type=int, default=7201, choices=(7201,7202))
    cli.add_argument("--device", choices=("cpu","cuda","xpu"), default="cpu")
    cli.add_argument("--arm", choices=("fresh","replay","old","dependence","fitted"), default="fresh")
    cli.add_argument("--resume", type=Path, help="step-12500.pt, including AdamW state")
    cli.add_argument("--profiles", type=Path)
    cli.add_argument("--limit", type=int, help="prefix only, for a short CPU test")
    run(**vars(cli.parse_args()))
