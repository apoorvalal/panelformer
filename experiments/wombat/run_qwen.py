"""Refit the selected Qwen panel adapters on XPU, recording a checkpoint every ten epochs."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def run(which, out):
    os.umask(0o077)
    folder = 'wombat-qwen' if which=='small' else 'wombat-qwen-large'
    meta = json.loads((ROOT/'qwen-provenance.json').read_text())
    run = meta['models'][folder]
    sys.path.insert(0,str(ROOT/folder))
    import train
    import model
    if not torch.xpu.is_available() or not torch.xpu.is_bf16_supported():
        raise ValueError('Use the BF16 XPU build for the original Qwen runs')
    seed = meta['fit_seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train.BASE_LR = run['peak_lora'] or run['peak_backbone']
    train.HEAD_LR = run['peak_numeric']
    net = model.PanelQwen().to('xpu').eval()
    opt = train.optimize(net,'fresh')
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==run['trainable']
    out.mkdir(parents=True,exist_ok=False)
    chain = bytes(32)
    checkpoints = {r['step']: r for r in run['checkpoints']}
    with (out/'training.csv').open('x',newline='',buffering=1) as handle:
        log=csv.writer(handle)
        log.writerow(('step','panels','units','periods','lr','loss','cell','att','grad'))
        for i in range(250*run['epochs']):
            row,chain=train.step(net,opt,i,seed,chain)
            log.writerow(row[:9])
            if i+1 in checkpoints:
                record=checkpoints[i+1]
                if chain.hex()!=record['stream_hash']:
                    raise ValueError('The synthetic training stream changed')
                target=out/f"step-{i+1}.pt"
                torch.save(model.delta(net) if which=='large' else net.state_dict(),target)
                print(target,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('which',choices=('small','large'))
    cli.add_argument('out',type=Path)
    run(**vars(cli.parse_args()))
