# Quick look at the loaded data: label distributions and a few example maps.

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed; we save PNGs
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from polcompass import PolarizationData, stokes  # noqa: E402


def circular_mask_nan(arr, frac=1.0):
    #Set pixels outside the inscribed disk to NaN, for cleaner display
    h, w = arr.shape[-2:]
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    rho = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    R = frac * min(h, w) / 2.0
    out = arr.astype(np.float32).copy()
    out[..., rho > R] = np.nan
    return out


def plot_distributions(data, out_dir):
    th = np.degrees(stokes.decode_azimuth(data.real_labels))
    cl = np.asarray(data.real_cloudiness)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(th, bins=48, color="#4477aa", edgecolor="white", linewidth=0.3)
    ax[0].axvline(0, color="k", lw=0.8, ls="--")
    ax[0].set_title("Decoded sun azimuth\n(compare to paper Fig. 17)")
    ax[0].set_xlabel("azimuth (deg)")
    ax[0].set_ylabel("count")

    ax[1].hist(cl, bins=40, color="#aa6644", edgecolor="white", linewidth=0.3)
    ax[1].set_title("Cloudiness\n(compare to paper Fig. 16)")
    ax[1].set_xlabel("cloudiness")
    ax[1].set_ylabel("count")

    fig.tight_layout()
    path = out_dir / "sanity_distributions.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)

    neg = (th < 0).mean()
    print(f"  azimuth < 0 fraction : {neg:.2f}  "
          f"(paper Fig. 17")
    print(f"  saved {path}")
    return neg


def pick_indices_by_cloudiness(data, k=3):
    #Pick k real samples spanning the cloudiness range (low -> high
    cl = np.asarray(data.real_cloudiness)
    order = np.argsort(cl)
    if k == 1:
        return [int(order[len(order) // 2])]
    picks = np.linspace(0, len(order) - 1, k).round().astype(int)
    return [int(order[p]) for p in picks]


def plot_maps(data, out_dir, k=3):
    idx = pick_indices_by_cloudiness(data, k)
    # One extra row for a simulated example.
    n_rows = k + 1
    fig, axes = plt.subplots(n_rows, 3, figsize=(9, 3 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = ["Intensity  I", "DoP", "AoP (deg)"]

    def show_row(row, m, label_str):
        I, Q, U, P, A = stokes.stokes_maps(m)
        Im = circular_mask_nan(I)
        Pm = circular_mask_nan(P)
        Am = circular_mask_nan(np.degrees(A))

        # Robust intensity scaling (handles tiny sim values and the
        # near-zero corners without an all-black panel).
        lo, hi = np.nanpercentile(Im, 1), np.nanpercentile(Im, 99)
        if hi <= lo:
            hi = lo + 1e-6
        im0 = axes[row, 0].imshow(Im, cmap="gray", vmin=lo, vmax=hi)
        im1 = axes[row, 1].imshow(Pm, cmap="viridis", vmin=0, vmax=1)
        im2 = axes[row, 2].imshow(Am, cmap="twilight", vmin=-90, vmax=90)

        for c, im in zip(range(3), (im0, im1, im2)):
            axes[row, c].set_xticks([])
            axes[row, c].set_yticks([])
            fig.colorbar(im, ax=axes[row, c], fraction=0.046, pad=0.04)
        axes[row, 0].set_ylabel(label_str, fontsize=9)

    for r, i in enumerate(idx):
        cl = float(data.real_cloudiness[i])
        az = float(np.degrees(stokes.decode_azimuth(data.real_labels[i])))
        show_row(r, data.get_real_map(i),
                 f"real #{i}\ncloud={cl:.2f}\naz={az:.0f} deg")

    # Simulated example (lowest index is fine; sim is balanced).
    az_sim = float(np.degrees(stokes.decode_azimuth(data.sim_labels[0])))
    show_row(k, data.get_sim_map(0), f"sim #0\naz={az_sim:.0f} deg")

    for c in range(3):
        axes[0, c].set_title(col_titles[c])

    fig.suptitle("Stokes-derived maps  (compare to paper Fig. 3)", y=1.0)
    fig.tight_layout()
    path = out_dir / "sanity_maps.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data-dir", default=None,
                    help="dataset directory (default: ./data or "
                         "$POLCOMPASS_DATA_DIR)")
    ap.add_argument("--out", default="outputs", help="figure output directory")
    ap.add_argument("--k", type=int, default=3,
                    help="number of real maps to display (across cloudiness)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kwargs = {"seed": args.seed}
    if args.data_dir is not None:
        kwargs["data_dir"] = args.data_dir
    data = PolarizationData(**kwargs)

    print(data.summary())
    print()
    print("Checking label decoding against the paper:")
    plot_distributions(data, out_dir)
    print()
    print("Rendering Stokes maps:")
    plot_maps(data, out_dir, k=args.k)
    print()
    print("Done. Open the PNGs in", out_dir, "and check:")
    print("  - azimuth histogram: mass mostly at negative angles (Fig. 17)")
    print("  - cloudiness: bimodal, peaks ~0.2 and ~0.78 (Fig. 16)")
    print("  - AoP panels: smooth structured pattern, not noise (Fig. 3)")


if __name__ == "__main__":
    main()
