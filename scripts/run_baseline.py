# Runs the analytical baseline on the DRA band and reports the error.

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from polcompass import PolarizationData, stokes          # noqa: E402
from polcompass.baseline import AnalyticalCompass         # noqa: E402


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
        pred_pair = stokes.encode_azimuth(np.radians(preds_deg[k]))
        true_pair = data.real_labels[int(i)]
        az[k] = stokes.angular_error_deg(pred_pair, true_pair)
        mer[k] = stokes.meridian_error_deg(pred_pair, true_pair)
    return az, mer


def calibrate_handedness(data, n_clear=15, **kw):
    # Return the handedness (+1/-1) whose fit best matches the labels.
    cl = np.asarray(data.real_cloudiness)[data.train_idx]
    clearest = data.train_idx[np.argsort(cl)[:n_clear]]
    size = data.real_maps.shape[-1]
    results = {}
    for h in (+1, -1):
        compass = AnalyticalCompass(size=size, handedness=h, **kw)
        preds = predict_azimuths(compass, data, clearest)
        az, _ = both_errors(preds, data, clearest)
        results[h] = float(np.median(az))
        print(f"  handedness {h:+d}: median azimuth error on {n_clear} "
              f"clearest train images = {results[h]:.1f} deg")
    best = min(results, key=results.get)
    print(f"  -> using handedness {best:+d}")
    return best


def summarize(name, err, cl):
    print(f"  {name}:")
    print(f"    median {np.median(err):.2f} deg   mean {err.mean():.2f} deg")
    edges = np.quantile(cl, [0, 1 / 3, 2 / 3, 1.0])
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (cl >= lo) & (cl <= hi)
        if m.any():
            print(f"    cloud {lo:.2f}-{hi:.2f}: median "
                  f"{np.median(err[m]):.1f} deg  (n={m.sum()})")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--dop-thresh", type=float, default=0.10)
    ap.add_argument("--az-step", type=float, default=1.0)
    ap.add_argument("--max-test", type=int, default=None)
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

    compass_kw = dict(az_step_deg=args.az_step, dop_thresh=args.dop_thresh)

    print("Calibrating handedness:")
    handedness = calibrate_handedness(data, **compass_kw)
    print()

    size = data.real_maps.shape[-1]
    compass = AnalyticalCompass(size=size, handedness=handedness, **compass_kw)

    test_idx = data.test_idx
    if args.max_test is not None:
        test_idx = test_idx[:args.max_test]

    print(f"Evaluating on {len(test_idx)} test images...")
    preds = predict_azimuths(compass, data, test_idx)
    az_err, mer_err = both_errors(preds, data, test_idx)
    cl_test = np.asarray(data.real_cloudiness)[test_idx]

    print("\nAnalytical baseline on real test set:")
    summarize("Azimuth error (mod 360)", az_err, cl_test)
    summarize("Meridian error (mod 180)", mer_err, cl_test)

    # Fraction of failures that are front/back flips.
    bad = az_err > 45
    fb = bad & (mer_err < 20)
    if bad.any():
        print(f"\n  of {bad.sum()} images with azimuth error > 45 deg, "
              f"{fb.sum()} ({100*fb.sum()/bad.sum():.0f}%) have meridian "
              f"error < 20 deg -> front/back flips, not meridian failures")

    np.savez(out_dir / "baseline_errors.npz",
             azimuth_error=az_err, meridian_error=mer_err,
             cloudiness=cl_test, test_idx=test_idx, handedness=handedness)

    #figure 1: azimuth vs meridian error, both vs cloudiness 
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for a, err, ttl, ymax in (
        (ax[0], az_err, "Azimuth error (mod 360)", 180),
        (ax[1], mer_err, "Meridian error (mod 180)", 90),
    ):
        a.scatter(cl_test, err, s=12, alpha=0.4, color="#3366cc")
        med = np.median(err)
        a.axhline(med, color="k", ls="--", lw=1, label=f"median {med:.1f} deg")
        a.set_xlabel("cloudiness")
        a.set_ylabel("error (deg)")
        a.set_ylim(0, ymax)
        a.set_title(ttl)
        a.legend(loc="upper left")
    fig.suptitle("Analytical baseline: error grows with cloud; the "
                 "azimuth-minus-meridian gap is front/back failure", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "baseline_error.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    #figure 2: example fit on the clearest test image
    j = int(np.argmin(cl_test))
    i = int(test_idx[j])
    m = data.get_real_map(i)
    I, Q, U = stokes.to_stokes(m)
    P = stokes.dop(I, Q, U)
    A = np.degrees(stokes.aop(Q, U))
    az_hat, _, _ = compass.estimate(m)
    az_true = float(np.degrees(stokes.decode_azimuth(data.real_labels[i])))

    H, W = I.shape
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    rho = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    R = min(H, W) / 2.0
    show = (rho <= R) & (P >= args.dop_thresh)
    Adisp = np.where(show, A, np.nan)

    fig2, ax2 = plt.subplots(figsize=(6, 6))
    ax2.imshow(Adisp, cmap="twilight", vmin=-90, vmax=90)

    def draw(angle_deg, color, label):
        a = np.radians(handedness * angle_deg)
        ax2.plot([cx, cx + R * np.cos(a)], [cy, cy + R * np.sin(a)],
                 color=color, lw=2, label=label)

    draw(az_true, "lime", f"true {az_true:.0f} deg")
    draw(az_hat, "red", f"estimate {az_hat:.0f} deg")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.legend(loc="lower right")
    ax2.set_title(f"Example fit, real #{i} (cloud={cl_test[j]:.2f})")
    fig2.tight_layout()
    fig2.savefig(out_dir / "baseline_example.png", dpi=130, bbox_inches="tight")
    plt.close(fig2)

    print(f"\nSaved figures and baseline_errors.npz to {out_dir}/")


if __name__ == "__main__":
    main()
