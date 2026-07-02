# The analytical (physics) baseline: fit the sun direction to the measured AoP
# field, no learning involved. This is the reference the networks compete with.

import numpy as np

from . import stokes
from . import sampling


def _pixel_geometry(size, handedness, sample_idx):

    sample_idx = np.asarray(sample_idx)
    cx = cy = (size - 1) / 2.0
    R = size / 2.0
    rows = sample_idx // size
    cols = sample_idx % size
    dx = cols - cx
    dy = rows - cy
    rho_n = np.sqrt(dx ** 2 + dy ** 2) / R

    phi = np.arctan2(handedness * dy, dx)                  # image azimuth
    z = np.clip(rho_n, 0, 1) * (np.pi / 2)                 # equidistant -> zenith

    d = np.stack([np.sin(z) * np.cos(phi),
                  np.sin(z) * np.sin(phi),
                  np.cos(z)])
    t_z = np.stack([np.cos(z) * np.cos(phi),
                    np.cos(z) * np.sin(phi),
                    -np.sin(z)])
    t_phi = np.stack([-np.sin(phi),
                      np.cos(phi),
                      np.zeros_like(phi)])
    return {"idx": sample_idx, "phi": phi, "z": z, "d": d, "t_z": t_z,
            "t_phi": t_phi, "size": size, "handedness": handedness}


def _predict_aop(geom, phi_sun, sun_el_deg):
    #Predicted instrumental AoP (radians) at the sample pixels
    z_s = np.pi / 2 - np.radians(sun_el_deg)
    s = np.array([np.sin(z_s) * np.cos(phi_sun),
                  np.sin(z_s) * np.sin(phi_sun),
                  np.cos(z_s)])
    d = geom["d"]
    # e = d x s, normalized
    e = np.stack([d[1] * s[2] - d[2] * s[1],
                  d[2] * s[0] - d[0] * s[2],
                  d[0] * s[1] - d[1] * s[0]])
    e /= (np.linalg.norm(e, axis=0) + 1e-12)
    e_rad = np.sum(e * geom["t_z"], axis=0)
    e_tan = np.sum(e * geom["t_phi"], axis=0)
    phi = geom["phi"]
    ex = e_rad * np.cos(phi) - e_tan * np.sin(phi)
    ey = e_rad * np.sin(phi) + e_tan * np.cos(phi)
    return np.arctan2(ey, ex)


def _circ_sq_diff(a, b):
    #Squared smallest difference between two AoP angles (mod pi), radians^2.
    d = (a - b + np.pi / 2) % np.pi - np.pi / 2
    return d * d


class AnalyticalCompass:
    #Forward-model AoP fit for sun-azimuth estimation.
    def __init__(self, size=224, handedness=1, az_step_deg=1.0,
                 el_grid_deg=(15, 30, 45, 60, 75), dop_thresh=0.10,
                 sample_idx=None, rho_lo=0.2, rho_hi=0.9, n_sample=2500,
                 seed=0):
        if sample_idx is None:
            sample_idx = sampling.annulus_indices(size, rho_lo, rho_hi,
                                                  n_sample, seed)
        self.geom = _pixel_geometry(size, handedness, sample_idx)
        self.handedness = handedness
        self.dop_thresh = dop_thresh
        self.az_grid = np.radians(np.arange(0.0, 360.0, az_step_deg))
        self.el_grid = np.asarray(el_grid_deg, dtype=float)

        # Precompute prediction table: (n_el, n_az, n_pix).
        n_pix = self.geom["idx"].size
        self.table = np.empty((self.el_grid.size, self.az_grid.size, n_pix),
                              dtype=np.float32)
        for ie, el in enumerate(self.el_grid):
            for ia, az in enumerate(self.az_grid):
                self.table[ie, ia] = _predict_aop(self.geom, az, el)

    def estimate(self, maps):
        #Estimate sun azimuth (degrees, in (-180, 180]) from one map.
        I, Q, U = stokes.to_stokes(maps)
        P = stokes.dop(I, Q, U)
        A = stokes.aop(Q, U)

        idx = self.geom["idx"]
        meas = A.ravel()[idx]
        w = P.ravel()[idx].astype(np.float64)
        w[w < self.dop_thresh] = 0.0
        wsum = w.sum() + 1e-12

        # Residual for every (el, az): weighted mean squared AoP difference.
        # table: (n_el, n_az, n_pix); meas: (n_pix,)
        diff = _circ_sq_diff(self.table, meas[None, None, :])
        resid = (diff * w[None, None, :]).sum(axis=2) / wsum     # (n_el, n_az)

        ie, ia = np.unravel_index(np.argmin(resid), resid.shape)
        az_raw = self.az_grid[ia]
        el = self.el_grid[ie]

        az = self._resolve_front_back(I, az_raw)
        return np.degrees(az), float(el), float(resid[ie, ia])

    def _resolve_front_back(self, I, az_raw):
        #Pick between az_raw and az_raw+180 using image intensity.

        # The AoP fit only fixes the meridian (mod 180). The sun hemisphere is
        # brighter, so whichever half-plane has higher mean intensity points at
        # the sun.
        
        idx = self.geom["idx"]
        phi = self.geom["phi"]
        Iv = I.ravel()[idx]
        near = np.cos(phi - az_raw) > 0
        far = ~near
        # At very low N a hemisphere can be empty; if so we cannot resolve
        # front/back from intensity, so keep the raw meridian end.
        if near.any() and far.any() and Iv[far].mean() > Iv[near].mean():
            az_raw = az_raw + np.pi
        # wrap to (-pi, pi]
        return (az_raw + np.pi) % (2 * np.pi) - np.pi
