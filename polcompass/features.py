# Builds the per-receptor feature vector: relative intensity plus the
# normalised Stokes q = Q/I and u = U/I, so N receptors give 3N features.

import numpy as np


def features_from_channels(vals, eps=1e-6):
    i0, i45, i90, i135 = vals[:, 0], vals[:, 1], vals[:, 2], vals[:, 3]
    I = 0.5 * (i0 + i45 + i90 + i135)
    Q = i0 - i90
    U = i45 - i135
    q = Q / (I + eps)
    u = U / (I + eps)
    I_rel = I / (I.mean(axis=1, keepdims=True) + eps)
    return np.concatenate([I_rel, q, u], axis=1)
