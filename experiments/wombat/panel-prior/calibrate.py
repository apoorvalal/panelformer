"""Fit the seven simulation profiles locally using de-identified pre-adoption outcomes."""
import argparse
import json
from pathlib import Path
import numpy as np
from model import fit


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    args=cli.parse_args()
    profiles=[]
    for j in range(7):
        with np.load(args.inputs/f"{j}.npz",allow_pickle=False) as data:
            y, actual = data['y'], data['actual']
            source = int(data['source_rank'])
            assert actual.dtype==bool and actual.shape==y.shape and y.ndim==2
            y=np.where(actual,np.nan,y)
            keep=np.ix_(np.isfinite(y).any(1),np.isfinite(y).any(0))
            p=fit(y[keep],~actual[keep],264127+j)
            profiles.append(dict(source=source,**p['smm']))
    assert sorted(p['source'] for p in profiles)==list(range(7))
    with args.output.open('x') as f:
        json.dump(dict(profiles=profiles), f, allow_nan=False)


if __name__=="__main__":
    main()
