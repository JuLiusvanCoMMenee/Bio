# Which pixels count as receptors for a given N. dra_indices is the main
# layout (a golden-spiral band near the zenith); the others are for reference.

import numpy as np

_GOLDEN = np.pi * (3.0 - np.sqrt(5.0))


def dra_indices(n, size, r_lo=0.45, r_hi=0.65):
    #N DRA-style receptors: golden-angle spiral in a zenith-centred band.

    # r_lo, r_hi are fractions of the image radius (0 = zenith, 1 = horizon),
    # so the default 0.45-0.65 is a band at roughly 40-58 deg zenith angle.
    c = (size - 1) / 2.0
    R = size / 2.0
    i = np.arange(n)
    frac = (i + 0.5) / max(n, 1)
    rr = (r_lo + frac * (r_hi - r_lo)) * R
    ang = i * _GOLDEN
    col = np.clip(np.round(c + rr * np.cos(ang)).astype(int), 0, size - 1)
    row = np.clip(np.round(c + rr * np.sin(ang)).astype(int), 0, size - 1)
    return np.unique(row * size + col)

 #N random receptors within the same DRA band (placement-robustness check)

def random_ring_indices(n, size, r_lo=0.45, r_hi=0.65, seed=0):
   
    rng = np.random.default_rng(seed)
    c = (size - 1) / 2.0
    R = size / 2.0
    rr = np.sqrt(rng.uniform(r_lo ** 2, r_hi ** 2, n)) * R
    ang = rng.uniform(0, 2 * np.pi, n)
    col = np.clip(np.round(c + rr * np.cos(ang)).astype(int), 0, size - 1)
    row = np.clip(np.round(c + rr * np.sin(ang)).astype(int), 0, size - 1)
    return np.unique(row * size + col)


def annulus_indices(size, r_lo=0.2, r_hi=0.9, n_sample=2500, seed=0):
    #Dense random sample over a wide annulusm the 'full image' reference
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    R = size / 2.0
    rho_n = (np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / R).ravel()
    band = np.where((rho_n >= r_lo) & (rho_n <= r_hi))[0]
    rng = np.random.default_rng(seed)
    if band.size > n_sample:
        band = np.sort(rng.choice(band, n_sample, replace=False))
    return band
