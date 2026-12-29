"""Innovation generator used by design.py."""
import numpy as np

def ar_draw(rng, rows, periods, rho, df=50):
    innovations = rng.standard_t(df, (rows, periods)) * np.sqrt((df-2)/df)
    values = innovations.copy()
    for t in range(1, periods):
        values[:, t] = rho * values[:, t-1] + np.sqrt(1-rho*rho) * innovations[:, t]
    return values
