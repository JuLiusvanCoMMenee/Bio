# Makes fake but physically plausible sky maps and labels, so the whole
# pipeline can be run without the real (large) dataset.

"""One synthetic (4, size, size) raw-intensity map for a given sun azimuth.

    Physically-grounded single-scattering Rayleigh sky: the E-vector is
    perpendicular to the scattering plane (the plane through the viewing
    direction and the sun), and the DoP follows sin^2(gamma)/(1+cos^2(gamma))
    where gamma is the scattering angle. The result is a *correct*
    instrumental-frame polarization map, so re-referencing its AoP to the
    local meridian (beta = pixel azimuth) reveals the symmetric 8-shape.
    Fisheye projection is equidistant (image radius proportional to zenith
    angle). This is still a single-scattering toy, not the Mie model behind
    the real data, but the polarization geometry is right.
    """

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from polcompass import stokes  # noqa: E402


def synth_map(sun_az_rad, size=224, p_max=0.7, sun_el_deg=45.0, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)

    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = (size - 1) / 2.0
    dx = xx - cx
    dy = yy - cy
    rho = np.sqrt(dx ** 2 + dy ** 2)
    R = size / 2.0
    inside = rho <= R

    phi = np.arctan2(dy, dx)                         # image/pixel azimuth
    z = np.clip(rho / R, 0, 1) * (np.pi / 2)         # equidistant fisheye -> zenith

    # Viewing direction d and sun direction s in a common 3D frame.
    dxr = np.sin(z) * np.cos(phi)
    dyr = np.sin(z) * np.sin(phi)
    dzr = np.cos(z)
    z_s = np.pi / 2 - np.radians(sun_el_deg)
    sx = np.sin(z_s) * np.cos(sun_az_rad)
    sy = np.sin(z_s) * np.sin(sun_az_rad)
    sz = np.cos(z_s)

    # E-vector: perpendicular to the scattering plane, e ~ d x s.
    ex3 = dyr * sz - dzr * sy
    ey3 = dzr * sx - dxr * sz
    ez3 = dxr * sy - dyr * sx
    norm = np.sqrt(ex3 ** 2 + ey3 ** 2 + ez3 ** 2) + 1e-12
    ex3 /= norm
    ey3 /= norm
    ez3 /= norm

    # Local tangent basis at the pixel: meridian (toward horizon) and azimuthal.
    mz_x = np.cos(z) * np.cos(phi)
    mz_y = np.cos(z) * np.sin(phi)
    mz_z = -np.sin(z)
    mphi_x = -np.sin(phi)
    mphi_y = np.cos(phi)
    # mphi_z = 0

    e_radial = ex3 * mz_x + ey3 * mz_y + ez3 * mz_z          # along local meridian
    e_tang = ex3 * mphi_x + ey3 * mphi_y                     # along azimuth

    # Orientation of E in the image frame.
    e_img_x = e_radial * np.cos(phi) - e_tang * np.sin(phi)
    e_img_y = e_radial * np.sin(phi) + e_tang * np.cos(phi)
    chi = np.arctan2(e_img_y, e_img_x)                       # instrumental AoP

    cosg = np.clip(dxr * sx + dyr * sy + dzr * sz, -1, 1)    # cos scattering angle
    p = p_max * (1 - cosg ** 2) / (1 + cosg ** 2)            # Rayleigh DoP

    # Smooth brightness: zenith brightening plus a glow toward the sun, so
    # the sun hemisphere is brighter (lets the front/back resolver be tested).
    Im = 0.2 + 0.5 * np.clip(1 - z / (np.pi / 2), 0, 1)
    Im = Im + 0.5 * np.clip(cosg, 0, 1) ** 3                 # sun glow
    Im = np.clip(Im + 0.02 * rng.standard_normal(Im.shape), 0.02, None)

    half = Im / 2.0
    i0 = half * (1 + p * np.cos(2 * chi))
    i45 = half * (1 + p * np.sin(2 * chi))
    i90 = half * (1 - p * np.cos(2 * chi))
    i135 = half * (1 - p * np.sin(2 * chi))

    m = np.stack([i0, i45, i90, i135]).astype(np.float32)
    m[:, ~inside] = 0.0
    return m


def make_split(out_dir, n, prefix, rng):
    angles = rng.uniform(-np.pi, np.pi, size=n)
    labels = stokes.encode_azimuth(angles).astype(np.float32)
    maps = np.stack([synth_map(a, rng=rng) for a in angles]).astype(np.float32)
    return angles, labels, maps


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_dummy", help="output directory")
    ap.add_argument("--n", type=int, default=40,
                    help="samples per domain (real and sim)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Real domain (range ~[0, 1]) + cloudiness, made bimodal like Figure 16.
    _, real_labels, real_maps = make_split(out, args.n, "real", rng)
    cl = np.where(
        rng.random(args.n) < 0.5,
        rng.normal(0.18, 0.04, args.n),
        rng.normal(0.78, 0.05, args.n),
    ).clip(0.04, 0.9).astype(np.float32)

    # Sim domain: same construction, then shifted to small absolute units
    # to mimic the real sim file (range ~[-0.02, 0.24]).
    _, sim_labels, sim_maps = make_split(out, args.n, "sim", rng)
    sim_maps = (sim_maps * 0.23).astype(np.float32)

    np.save(out / "maps.npy", real_maps)
    np.save(out / "labels.npy", real_labels)
    np.save(out / "cloudiness.npy", cl)
    np.save(out / "sim_cloud_maps.npy", sim_maps)
    np.save(out / "sim_cloud_labels.npy", sim_labels)

    print(f"Wrote synthetic dataset to {out}/ with {args.n} samples per domain.")
    print("Files:", ", ".join(sorted(p.name for p in out.glob("*.npy"))))
    print("\nThis is a SMOKE-TEST dataset, not a physical sky model.")
    print("Run:  python scripts/sanity_check.py --data-dir", out)


if __name__ == "__main__":
    main()
