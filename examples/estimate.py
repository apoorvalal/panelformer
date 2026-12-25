"""Estimate the ATT in a six-period panel with two adoption dates."""

import numpy as np

from panelformer import PanelFormer

Y = np.array([[10, 11, 12, 16, 17, 18],
              [ 6,  7,  8,  9, 10, 13],
              [ 4,  5,  6,  7,  8,  9],
              [ 7,  8,  9, 10, 11, 12]], dtype=float)
W = np.zeros_like(Y, dtype=bool)
W[0, 3:] = True
W[1, 5:] = True

model = PanelFormer.from_pretrained(device="cpu")
result = model.estimate_att(Y, W)
print(round(result.att, 3), result.n_treated)  # 3.533 4
