#Diagnostic for the frame / handedness convention of the maps

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from polcompass import PolarizationData, stokes  # noqa: E402


def pixel_geometry(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dx = xx - cx
    dy = yy - cy
    rho = np.sqrt(dx ** 2 + dy ** 2)
    R = min(h, w) / 2.0
    return dx, dy, rho / R, (rho <= R)


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def global_aop(Q, U, dx, dy, handedness):
    phi_pix = np.arctan2(handedness * dy, dx)
    return stokes.aop_global(Q, U, phi_pix), phi_pix


def draw_meridian(ax, phi_sun, R, color="k"):
    cx = cy = R - 0.5
    for ang in (phi_sun, phi_sun + np.pi):
        ax.plot([cx, cx + R * np.cos(ang)],
                [cy, cy + R * np.sin(ang)],
                color=color, lw=1.2, ls="--", alpha=0.8)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--index", type=int, default=None,
                    help="real-image index (default: clearest image)")
    ap.add_argument("--dop-thresh", type=float, default=0.10,
                    help="hide AoP where DoP is below this (noise floor)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kwargs = {"seed": args.seed}
    if args.data_dir is not None:
        kwargs["data_dir"] = args.data_dir
    data = PolarizationData(**kwargs)

    # Choose the clearest image unless told otherwise.
    if args.index is None:
        idx = int(np.argmin(np.asarray(data.real_cloudiness)))
    else:
        idx = args.index
    cl = float(data.real_cloudiness[idx])
    az = float(np.degrees(stokes.decode_azimuth(data.real_labels[idx])))
    print(f"Using real image #{idx}  (cloudiness={cl:.2f}, azimuth={az:.1f} deg)")
    if cl > 0.3:
        print("  WARNING: image is not clear")

    m = data.get_real_map(idx)
    I, Q, U, P, A = stokes.stokes_maps(m)
    H, W = I.shape
    dx, dy, rho_n, inside = pixel_geometry(H, W)
    R = min(H, W) / 2.0

    # Mask: outside disk, or DoP below the noise floor.
    show = inside & (P >= args.dop_thresh)

    def masked(arr):
        out = np.array(arr, dtype=np.float32)
        out[~show] = np.nan
        return out

    Adeg_inst = masked(np.degrees(A))

    g_pos, phi_pix = global_aop(Q, U, dx, dy, +1)
    g_neg, _ = global_aop(Q, U, dx, dy, -1)
    Aglob_pos = masked(np.degrees(g_pos))
    Aglob_neg = masked(np.degrees(g_neg))

    # figure 2 x 3
    fig, ax = plt.subplots(2, 3, figsize=(13, 9))

    Im = np.where(inside, I, np.nan)
    lo, hi = np.nanpercentile(Im, 1), np.nanpercentile(Im, 99)
    ax[0, 0].imshow(Im, cmap="gray", vmin=lo, vmax=max(hi, lo + 1e-6))
    ax[0, 0].set_title("Intensity  I")

    ax[0, 1].imshow(np.where(inside, P, np.nan), cmap="viridis", vmin=0, vmax=1)
    ax[0, 1].set_title("DoP")

    ax[0, 2].imshow(Adeg_inst, cmap="twilight", vmin=-90, vmax=90)
    ax[0, 2].set_title("Instrumental AoP\n(no clean symmetry expected)")

    phi_sun_pos = np.arctan2(+1 * data.real_labels[idx][1], data.real_labels[idx][0])
    phi_sun_neg = np.arctan2(-1 * data.real_labels[idx][1], data.real_labels[idx][0])

    im_p = ax[1, 0].imshow(Aglob_pos, cmap="twilight", vmin=-90, vmax=90)
    draw_meridian(ax[1, 0], phi_sun_pos, R)
    ax[1, 0].set_title("Global AoP, handedness +1\n(look for 8-shape sym. about line)")

    im_n = ax[1, 1].imshow(Aglob_neg, cmap="twilight", vmin=-90, vmax=90)
    draw_meridian(ax[1, 1], phi_sun_neg, R)
    ax[1, 1].set_title("Global AoP, handedness -1")

    for a, im in ((ax[0, 1], None), (ax[0, 2], None),
                  (ax[1, 0], im_p), (ax[1, 1], im_n)):
        if im is not None:
            fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    for a in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0], ax[1, 1]):
        a.set_xticks([])
        a.set_yticks([])

    ax_c = ax[1, 2]
    band = show & (rho_n > 0.25) & (rho_n < 0.85)
    sub = np.where(band.ravel())[0]
    if sub.size > 4000:
        sub = np.random.default_rng(0).choice(sub, 4000, replace=False)

    for hsign, gmap, phi_sun, color, lbl in (
        (+1, g_pos, phi_sun_pos, "#3366cc", "handedness +1"),
        (-1, g_neg, phi_sun_neg, "#cc6633", "handedness -1"),
    ):
        phi_pix_h = np.arctan2(hsign * dy, dx).ravel()
        psi = np.degrees(wrap_pi(phi_pix_h - phi_sun))[sub]
        aop_vals = np.degrees(gmap).ravel()[sub]
        ax_c.scatter(psi, aop_vals, s=2, alpha=0.25, color=color, label=lbl)

    ax_c.set_xlabel("angle from solar meridian (deg)")
    ax_c.set_ylabel("global AoP (deg)")
    ax_c.set_title("Collapse check\n(correct convention -> tight curve)")
    ax_c.legend(markerscale=4, fontsize=8, loc="upper right")
    ax_c.set_xlim(-180, 180)
    ax_c.set_ylim(-90, 90)

    fig.suptitle(
        f"Frame diagnostic -- real #{idx} (cloud={cl:.2f}, az={az:.0f} deg)",
        y=1.00,
    )
    fig.tight_layout()
    path = out_dir / "check_frame.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {path}")
    print("\nWhat to look for:")
    print("  - One of the two 'Global AoP' panels should be mirror-symmetric")
    print("    about its dashed solar-meridian line (the 8-shape).")
    print("  - The matching colour in the collapse plot should form a tight")
    print("    curve, not a cloud.")
    print("  - If BOTH stay messy, the channel order or a sign convention is")
    print("    wrong: edit CHANNEL_ORDER in polcompass/stokes.py and rerun.")


if __name__ == "__main__":
    main()
