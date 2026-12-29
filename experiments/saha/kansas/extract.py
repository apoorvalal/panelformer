"""Extract the R package's exact 50-state × 105-quarter calibration series."""
import hashlib
from pathlib import Path

import numpy as np
import pyreadr

base = Path.cwd() / 'kansas'
source = base / "kansas.rda"
assert hashlib.sha256(source.read_bytes()).hexdigest() == "2a8e67cb6b8aa49298ab04ff58b9c3c15a7e1eaf7a2562911dee3dae37397c64"
frame = pyreadr.read_r(str(source))["kansas"]
assert frame.shape == (5250, 32)
assert frame.loc[frame["treated"] == 1, "state"].unique().tolist() == ["Kansas"]
assert frame.loc[frame["treated"] == 1, "year_qtr"].tolist() == list(2012.25 + np.arange(16)/4)
y = frame.pivot(index="fips", columns="year_qtr", values="lngdpcapita").sort_index().sort_index(axis=1)
assert np.array_equal(y.columns.to_numpy(), 1990 + np.arange(105)/4)
assert y.shape == (50, 105) and np.isfinite(y.to_numpy()).all()
y.index = y.index.astype(int)
y.to_csv(base / "lngdpcapita.csv", float_format="%.17g")
