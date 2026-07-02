#Runs the analytical baseline across receptor counts N and saves the sweep

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from polcompass import PolarizationData, stokes              # noqa: E402
from polcompass.baseline import AnalyticalCompass             # noqa: E402
from polcompass import sampling                               # noqa: E402

N_GRID = [2, 8, 16, 60, 200]


def predict_azimuths(compass, data, indices):
    preds = np.empty(len(indices))
    for k, i in enumerate(indices):
        az, _, _ = compass.estimate(data.get_real_map(int(i)))
        preds[k] = az
    return preds


def both_errors(preds_deg, data, indices):
    az = np.empty(len(indices))
    mer = np.empty(len(indices))
    for k, i in enumerate(indices):
        pp = stokes.encode_azimuth(np.radians(preds_deg[k]))
        tp = data.real_labels[int(i)]
        az[k] = stokes.angular_error_deg(pp, tp)
        mer[k] = stokes.meridian_error_deg(pp, tp)
    return az, mer


def calibrate_handedness(data, n_clear=15, **kw):
    cl = np.asarray(data.real_cloudiness)[data.train_idx]
    clearest = data.train_idx[np.argsort(cl)[:n_clear]]
    size = data.real_maps.shape[-1]
    best, best_med = None, np.inf
    for h in (+1, -1):
        c = AnalyticalCompass(size=size, handedness=h, **kw)
        med = float(np.median(both_errors(predict_azimuths(c, data, clearest),
                                          data, clearest)[0]))
        if med < best_med:
            best, best_med = h, med
    print(f"  calibrated handedness = {best:+d}")
    return best


def run_one(data, test_idx, sample_idx, handedness, **kw):
    size = data.real_maps.shape[-1]
    c = AnalyticalCompass(size=size, handedness=handedness,
                          sample_idx=sample_idx, **kw)
    preds = predict_azimuths(c, data, test_idx)
    return both_errors(preds, data, test_idx)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--dop-thresh", type=float, default=0.10)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kw = {"seed": args.seed}
    if args.data_dir is not None:
        kw["data_dir"] = args.data_dir
    data = PolarizationData(**kw)
    size = data.real_maps.shape[-1]

    compass_kw = dict(dop_thresh=args.dop_thresh)
    print("Calibrating handedness:")
    handedness = calibrate_handedness(data, **compass_kw)

    test_idx = data.test_idx
    if args.max_test is not None:
        test_idx = test_idx[:args.max_test]
    cl = np.asarray(data.real_cloudiness)[test_idx]
    clear = cl < np.median(cl)
    print(f"Evaluating on {len(test_idx)} test images "
          f"({clear.sum()} clear / {(~clear).sum()} cloudy by median split)\n")

    rows = []  # (N, az_all, az_clear, az_cloudy, mer_all, mer_clear, mer_cloudy)
    for n in N_GRID:
        idx = sampling.dra_indices(n, size)
        az, mer = run_one(data, test_idx, idx, handedness, **compass_kw)
        rows.append((len(idx),
                     np.median(az), np.median(az[clear]), np.median(az[~clear]),
                     np.median(mer), np.median(mer[clear]), np.median(mer[~clear])))
        print(f"  DRA N={n:>3} (eff {len(idx):>3}): "
              f"azimuth median {np.median(az):5.1f} deg "
              f"(clear {np.median(az[clear]):4.1f}, cloudy {np.median(az[~clear]):5.1f}) | "
              f"meridian {np.median(mer):4.1f} deg")

    # Full-image reference.
    az_f, mer_f = run_one(data, test_idx, sampling.annulus_indices(size),
                          handedness, **compass_kw)
    full = (np.median(az_f), np.median(az_f[clear]), np.median(az_f[~clear]),
            np.median(mer_f), np.median(mer_f[clear]), np.median(mer_f[~clear]))
    print(f"  full image       : azimuth median {full[0]:5.1f} deg "
          f"(clear {full[1]:4.1f}, cloudy {full[2]:5.1f}) | "
          f"meridian {full[3]:4.1f} deg")

    rows = np.array(rows)
    np.savez(out_dir / "sweep_baseline.npz", N=rows[:, 0], stats=rows,
             full=np.array(full), handedness=handedness)

    #figure: error vs N, azimuth and meridian
    Ns = rows[:, 0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    panels = [
        (ax[0], "Azimuth error (mod 360)", (1, 2, 3), (full[0], full[1], full[2])),
        (ax[1], "Meridian error (mod 180)", (4, 5, 6), (full[3], full[4], full[5])),
    ]
    colors = {"all": "#222222", "clear": "#3366cc", "cloudy": "#cc6633"}
    for a, ttl, cols, fulls in panels:
        for ci, (lbl, col) in enumerate(zip(("all", "clear", "cloudy"), colors)):
            a.plot(Ns, rows[:, cols[ci]], "o-", color=colors[lbl], label=lbl)
            a.axhline(fulls[ci], color=colors[lbl], ls=":", lw=1, alpha=0.7)
        a.set_xscale("log")
        a.set_xticks(Ns)
        a.set_xticklabels([int(x) for x in Ns])
        a.set_xlabel("photoreceptors N (DRA band)")
        a.set_ylabel("median error (deg)")
        a.set_title(ttl)
        a.legend(title="dotted = full image")
    fig.suptitle("Analytical baseline vs photoreceptor count "
                 "(DRA layout). Lower-left = the floor a network must beat.",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "sweep_baseline.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved sweep figure and sweep_baseline.npz to {out_dir}/")


if __name__ == "__main__":
    main()
