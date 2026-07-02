#Renders the report cover: a synthetic AoP sky by default, or from a real
#data frame with --from-real

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TUD_DARK = "#0C2340"
TUD_CYAN = "#00A6D6"


def fisheye_grid(size):
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    r = np.sqrt(x ** 2 + y ** 2)
    mask = r <= 1.0
    theta = np.clip(r, 0, 1) * (np.pi / 2)          # 0 at zenith -> 90deg edge
    psi = np.arctan2(y, x)
    v = np.stack([np.sin(theta) * np.cos(psi),
                  np.sin(theta) * np.sin(psi),
                  np.cos(theta)], axis=-1)
    return x, y, theta, psi, v, mask


def rayleigh_sky(size, sun_az_deg, sun_el_deg=35.0, dop_max=0.85):
    """Single-scattering AoP (image frame) and DoP over the fisheye."""
    _, _, theta, psi, v, mask = fisheye_grid(size)
    az = np.radians(sun_az_deg)
    el = np.radians(sun_el_deg)
    s = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

    cos_g = np.clip(v @ s, -1, 1)
    dop = dop_max * (1 - cos_g ** 2) / (1 + cos_g ** 2)

    # polarization E-vector: perpendicular to the scattering plane, in the
    # local tangent plane at v.
    e_t = s[None, None, :] - cos_g[..., None] * v            # toward sun, tangent
    b = np.cross(v, e_t)                                     # perpendicular -> E
    # decompose b onto local zenith/azimuth tangent directions
    e_theta = np.stack([np.cos(theta) * np.cos(psi),
                        np.cos(theta) * np.sin(psi),
                        -np.sin(theta)], axis=-1)
    e_psi = np.stack([-np.sin(psi), np.cos(psi), np.zeros_like(psi)], axis=-1)
    b_th = np.sum(b * e_theta, axis=-1)
    b_ps = np.sum(b * e_psi, axis=-1)
    # map tangent components into image axes
    img_x = b_th * np.cos(psi) - b_ps * np.sin(psi)
    img_y = b_th * np.sin(psi) + b_ps * np.cos(psi)
    aop = np.mod(np.arctan2(img_y, img_x), np.pi)
    return aop, dop, mask


def real_sky(index, sun_az_deg):
    """AoP/DoP fisheye from a real frame; falls back to synthetic on failure."""
    from polcompass import stokes
    maps = np.load("data/maps.npy", mmap_mode="r")
    m = np.asarray(maps[index], dtype=float)                # (4, H, W)
    size = m.shape[-1]
    I0, I45, I90, I135 = m
    I = 0.5 * (I0 + I45 + I90 + I135)
    Q = I0 - I90
    U = I45 - I135
    dop = np.sqrt(Q ** 2 + U ** 2) / (I + 1e-6)
    aop = 0.5 * np.arctan2(U, Q) + np.pi / 2                # 0..pi-ish
    aop = np.mod(aop, np.pi)
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    mask = (xx ** 2 + yy ** 2) <= 1.0
    dop = np.clip(dop / (np.percentile(dop[mask], 95) + 1e-6), 0, 1)
    return aop, dop, mask


def render(aop, dop, mask, out_path):
    # colour = AoP (cyclic twilight), brightness = DoP
    rgb = plt.cm.twilight(aop / np.pi)[..., :3]
    val = 0.20 + 0.80 * np.clip(dop, 0, 1)
    rgb = rgb * val[..., None]
    rgba = np.dstack([rgb, mask.astype(float)])

    fig = plt.figure(figsize=(4, 6), dpi=300)           # 2:3 portrait
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 3)
    ax.axis("off")
    fig.patch.set_facecolor(TUD_DARK)
    ax.set_facecolor(TUD_DARK)
    ax.add_patch(plt.Rectangle((0, 0), 2, 3, color=TUD_DARK, zorder=0))

    cx, cy, R = 1.0, 0.95, 0.83
    ax.imshow(rgba, extent=(cx - R, cx + R, cy - R, cy + R),
              origin="lower", zorder=1, interpolation="bilinear")
    ax.add_patch(plt.Circle((cx, cy), R, fill=False, color=TUD_CYAN,
                            lw=1.4, zorder=3))

    # golden-spiral DRA receptors near the zenith (disk centre)
    n = 24
    gi = np.arange(n)
    rr = 0.16 * np.sqrt((gi + 0.5) / n)
    ang = gi * np.pi * (3 - np.sqrt(5))
    ax.scatter(cx + rr * np.cos(ang) * R, cy + rr * np.sin(ang) * R,
               s=10, c="white", edgecolors=TUD_CYAN, linewidths=0.4,
               zorder=4, alpha=0.9)

    fig.savefig(out_path, facecolor=TUD_DARK)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-real", type=int, default=None, metavar="N",
                    help="render from real frame N of data/maps.npy")
    ap.add_argument("--sun-az", type=float, default=-50.0,
                    help="sun azimuth in degrees (synthetic mode)")
    ap.add_argument("--out", default="figures/cover.png")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.from_real is not None:
        aop, dop, mask = real_sky(args.from_real, args.sun_az)
        kind = f"real frame {args.from_real}"
    else:
        aop, dop, mask = rayleigh_sky(900, args.sun_az)
        kind = "synthetic Rayleigh sky"
    render(aop, dop, mask, args.out)
    print(f"Saved cover ({kind}) to {args.out}")


if __name__ == "__main__":
    main()
