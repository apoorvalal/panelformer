"""Recreate the two California placebo designs in MatrixFormer Appendix D."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd

here = Path.cwd() / 'california'
source = here.parent/'cps/synthdid/data/california_prop99.csv'
assert sha256(source.read_bytes()).hexdigest()=='550d24c2f743507d097692d181bdbbf36c6168a39a0b6fc831cc89d98082f7de'
df = pd.read_csv(source, sep=';')
panel = df.pivot(index='State', columns='Year', values='PacksPerCapita').drop(index='California')
assert panel.shape==(38,31) and list(panel.columns)==list(range(1970,2001))
assert np.isfinite(panel.values).all()
rng = np.random.default_rng(261006753)
masks, designs, t0s = [], [], []
for d,k in [('simultaneous',8),('staggered',35)]:
    for t0 in [11,16,20,25,28]:
        for _ in range(100):
            selected = rng.choice(38,k,replace=False)
            first = np.full(38,31)
            first[selected] = t0 if k==8 else rng.integers(t0,31,k)
            mask = np.arange(31)[None,:] >= first[:,None]
            assert mask.any(axis=1).sum()==k
            masks.append(mask)
            designs.append(d)
            t0s.append(t0)
np.savez_compressed(here/'draws.npz', y=np.broadcast_to(panel.values,(1000,38,31)),
                    mask=masks, design=designs, t0=t0s, states=panel.index.values.astype(str))
print(panel.shape, np.array(masks).shape)
