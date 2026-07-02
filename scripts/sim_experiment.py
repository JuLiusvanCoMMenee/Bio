#The two-part simulation study: train/test on sim (the achievable floor) and
#train-sim / test-real (the transfer). --check-frame diagnoses the transfer."""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from polcompass import PolarizationData, stokes, sampling      # noqa: E402
from polcompass.features import features_from_channels          # noqa: E402
from polcompass.models import FFNN                              # noqa: E402

N_GRID = [2, 8, 16, 60, 200]


def gather(accessor, indices, union):
    #Read each map once; return (len(indices), 4, len(union)) raw samples
    out = np.empty((len(indices), 4, len(union)), dtype=np.float32)
    for k, i in enumerate(indices):
        m = accessor(int(i))                       # (4, H, W)
        out[k] = m.reshape(4, -1)[:, union]
    return out


def errors(pred_xy, labels):
    az = np.empty(len(pred_xy))
    mer = np.empty(len(pred_xy))
    for k in range(len(pred_xy)):
        az[k] = stokes.angular_error_deg(pred_xy[k], labels[k])
        mer[k] = stokes.meridian_error_deg(pred_xy[k], labels[k])
    return az, mer


def dop_proxy(vals, eps=1e-6):
    # Per-image median DoP over the gathered band -> sky-clarity proxy
    i0, i45, i90, i135 = vals[:, 0], vals[:, 1], vals[:, 2], vals[:, 3]
    I = 0.5 * (i0 + i45 + i90 + i135)
    Q = i0 - i90
    U = i45 - i135
    dop = np.sqrt(Q ** 2 + U ** 2) / (I + eps)     # (B, n_pix)
    return np.median(dop, axis=1)                  # (B,)


def apply_align(pred_xy, s, delta_rad):
    # Map predicted angle theta -> s*theta + delta (handedness flip + offset)
    th = np.arctan2(pred_xy[:, 1], pred_xy[:, 0])
    t2 = s * th + delta_rad
    return np.stack([np.cos(t2), np.sin(t2)], axis=1)


def med_err(pred_xy, labels):
    return float(np.median(errors(pred_xy, labels)[0]))


def run_check_frame(data, union, pos, size, sim_tr, sim_te, real_te,
                    Ysim_tr, Yreal_te, real_clear, sim_clear, check_n, args,
                    out_dir):
    # Is the huge sim->real transfer error a fixed frame/handedness mismatch?

    # Fits the best (handedness, azimuth-offset) alignment on the real TRAIN
    # split, then reports the corrected transfer error on the real TEST split
    # (so the correction is not tuned on the number we report).
    
    real_tr = gather(data.get_real_map, data.train_idx, union)
    Yreal_tr = np.asarray(data.real_labels)[data.train_idx]

    cols = [pos[int(g)] for g in sampling.dra_indices(check_n, size)]
    Xs_tr = features_from_channels(sim_tr[:, :, cols])
    Xr_tr = features_from_channels(real_tr[:, :, cols])
    Xr_te = features_from_channels(real_te[:, :, cols])

    sim_d = dop_proxy(sim_te)
    real_d = dop_proxy(real_te)
    sim_dop_c = float(np.median(sim_d[sim_clear]))
    real_dop_c = float(np.median(real_d[real_clear]))
    print(f"=== frame / convention check at N={check_n} ===\n")
    print("median DRA-band DoP (polarization signal strength):")
    print("            all     clear")
    print(f"    sim    {np.median(sim_d):.3f}   {sim_dop_c:.3f}")
    print(f"    real   {np.median(real_d):.3f}   {real_dop_c:.3f}")
    if max(sim_dop_c, real_dop_c) > 3 * min(sim_dop_c, real_dop_c):
        print("  -> clear-to-clear, sim and real polarization differ by >3x: "
              "a feature-space (signal-strength) gap, not only a frame "
              "offset.\n")
    else:
        print("")

    nv = int(0.15 * len(Xs_tr))
    p = np.random.default_rng(args.seed).permutation(len(Xs_tr))
    vr, tr = p[:nv], p[nv:]
    ff = FFNN(Xs_tr.shape[1], args.hidden, seed=0).fit(
        Xs_tr[tr], Ysim_tr[tr], epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, X_val=Xs_tr[vr], Y_val=Ysim_tr[vr])
    pr_tr = ff.predict(Xr_tr)
    pr_te = ff.predict(Xr_te)

    raw = med_err(pr_te, Yreal_te)
    print(f"raw transfer error on real-test (no alignment): {raw:.1f} deg\n")

    print("canonical alignments (median error on real-train):")
    print("    s    offset :  err")
    for s in (1, -1):
        for d in (0, 90, 180, 270):
            e = med_err(apply_align(pr_tr, s, np.radians(d)), Yreal_tr)
            print(f"   {s:+d}    {d:>4} :  {e:6.1f}")

    best = (1, 0.0, np.inf)
    for s in (1, -1):
        for d in np.arange(0, 360, 5):
            e = med_err(apply_align(pr_tr, s, np.radians(float(d))), Yreal_tr)
            if e < best[2]:
                best = (s, float(d), e)
    s_b, d_b, e_b = best
    corr_all = med_err(apply_align(pr_te, s_b, np.radians(d_b)), Yreal_te)
    corr_clear = med_err(apply_align(pr_te, s_b, np.radians(d_b))[real_clear],
                         Yreal_te[real_clear])
    print(f"\nbest alignment (fit on real-train): s={s_b:+d}, "
          f"offset={d_b:.0f} deg  (real-train {e_b:.1f})")
    print(f"corrected transfer on real-test: all {corr_all:.1f} / "
          f"clear {corr_clear:.1f}  (was {raw:.1f})")
    if raw < 30:
        print("\n-> transfer already works (raw error is small); there is no "
              "frame mismatch to correct.")
    elif corr_all < 20:
        print(f"\n-> CONVENTION MISMATCH: alignment recovers usable accuracy "
              f"(corrected {corr_all:.1f} deg). sim and real differ by a fixed "
              "frame transform; the raw error was a convention artifact.")
    elif corr_all < raw - 20:
        print(f"\n-> PARTIAL: alignment helps (raw {raw:.1f} -> corrected "
              f"{corr_all:.1f} deg) but a large residual remains. There may be "
              "a frame component, but the corrected error is still far from "
              "usable -- the dominant problem is the signal-strength gap above. "
              "sim->real transfer does not give a working compass.")
    else:
        print("\n-> no alignment helps: sim and real do not share a feature "
              "space (the DoP gap above), so sim->real transfer is not "
              "meaningful for this dataset.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim-test-frac", type=float, default=0.15)
    ap.add_argument("--check-frame", action="store_true",
                    help="diagnose the sim->real transfer error: search for a "
                         "handedness/azimuth-offset alignment fit on real-train")
    ap.add_argument("--check-n", type=int, default=60,
                    help="photoreceptor count for the frame check")
    args = ap.parse_args()

    kw = {} if args.data_dir is None else {"data_dir": args.data_dir}
    data = PolarizationData(**kw)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    size = data.sim_maps.shape[-1]
    union = np.unique(np.concatenate([sampling.dra_indices(n, size)
                                      for n in N_GRID]))
    pos = {int(g): k for k, g in enumerate(union)}

    # --- sim train/test split (uniform azimuth -> a plain shuffled split) --
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(data.n_sim)
    n_te = int(args.sim_test_frac * data.n_sim)
    sim_te_idx, sim_tr_idx = perm[:n_te], perm[n_te:]

    print(f"Reading {len(sim_tr_idx)} sim-train + {len(sim_te_idx)} sim-test "
          f"+ {len(data.test_idx)} real-test maps over {len(union)} pixels...")
    sim_tr = gather(data.get_sim_map, sim_tr_idx, union)
    sim_te = gather(data.get_sim_map, sim_te_idx, union)
    real_te = gather(data.get_real_map, data.test_idx, union)

    Ysim_tr = np.asarray(data.sim_labels)[sim_tr_idx]
    Ysim_te = np.asarray(data.sim_labels)[sim_te_idx]
    Yreal_te = np.asarray(data.real_labels)[data.test_idx]


    sim_clarity = dop_proxy(sim_te)
    sim_thr = float(np.median(sim_clarity))
    sim_clear = sim_clarity >= sim_thr            # clearer half of sim test
    cl_real = np.asarray(data.real_cloudiness)[data.test_idx]
    real_clear = cl_real < np.median(cl_real)
    print(f"sim clarity proxy (DRA-band DoP): threshold {sim_thr:.3f}, "
          f"clear {int(sim_clear.sum())} / cloudy {int((~sim_clear).sum())}")
    print("(sim 'clear' = higher-DoP half; no sim cloudiness labels exist)\n")

    if args.check_frame:
        run_check_frame(data, union, pos, size, sim_tr, sim_te, real_te,
                        Ysim_tr, Yreal_te, real_clear, sim_clear, args.check_n,
                        args, out_dir)
        return

    rows = []   # N, ceil_all, ceil_clear, xfer_all, xfer_realclear
    for n in N_GRID:
        cols = [pos[int(g)] for g in sampling.dra_indices(n, size)]
        Xs_tr = features_from_channels(sim_tr[:, :, cols])
        Xs_te = features_from_channels(sim_te[:, :, cols])
        Xr_te = features_from_channels(real_te[:, :, cols])

        # val split off sim-train for early stopping
        nv = int(0.15 * len(Xs_tr))
        p = np.random.default_rng(args.seed).permutation(len(Xs_tr))
        vrows, trows = p[:nv], p[nv:]
        Xtr, Ytr = Xs_tr[trows], Ysim_tr[trows]
        Xval, Yval = Xs_tr[vrows], Ysim_tr[vrows]

        ca, cc, xa, xc = [], [], [], []
        for s in range(args.seeds):
            ff = FFNN(Xtr.shape[1], args.hidden, seed=s).fit(
                Xtr, Ytr, epochs=args.epochs, lr=args.lr,
                weight_decay=args.weight_decay, X_val=Xval, Y_val=Yval)
            az_s, _ = errors(ff.predict(Xs_te), Ysim_te)      # sim ceiling
            az_r, _ = errors(ff.predict(Xr_te), Yreal_te)     # transfer
            ca.append(az_s); cc.append(az_s[sim_clear])
            xa.append(az_r); xc.append(az_r[real_clear])
        ca = np.concatenate(ca); cc = np.concatenate(cc)
        xa = np.concatenate(xa); xc = np.concatenate(xc)
        rows.append((n, np.median(ca), np.median(cc),
                     np.median(xa), np.median(xc)))
        print(f"  N={n:>3}: sim-ceiling all {np.median(ca):4.1f} / "
              f"clear {np.median(cc):4.1f}  |  transfer->real all "
              f"{np.median(xa):5.1f} / clear {np.median(xc):4.1f}  (az deg)")

    rows = np.array(rows, dtype=float)
    np.savez(out_dir / "sim_experiment.npz", stats=rows, sim_thr=sim_thr,
             hidden=args.hidden)

    # references earlier runs
    real_ref = None
    tn = out_dir / "train_network.npz"
    if tn.exists():
        d = np.load(tn)
        real_ref = (d["ffnn"][:, 0], d["ffnn"][:, 2])    # N, az clear (real)
    base_ref = None
    bp = out_dir / "sweep_baseline.npz"
    if bp.exists():
        b = np.load(bp)
        base_ref = (b["N"], b["stats"][:, 2])            # N, az clear

    # figure: clear-sky floor (left), all-sky (right) 
    Ns = rows[:, 0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    ax[0].plot(Ns, rows[:, 2], "o-", color="#2ca02c", label="sim ceiling (test sim)")
    ax[0].plot(Ns, rows[:, 4], "^-.", color="#9467bd", label="transfer sim->real")
    if real_ref is not None:
        ax[0].plot(real_ref[0], real_ref[1], "s-", color="#3366cc",
                   label="real-trained (test real)")
    if base_ref is not None:
        ax[0].plot(base_ref[0], base_ref[1], "--", color="k", alpha=0.6,
                   label="analytical baseline")
    ax[0].set_title("Clear-sky azimuth error vs N")

    ax[1].plot(Ns, rows[:, 1], "o-", color="#2ca02c", label="sim ceiling (test sim)")
    ax[1].plot(Ns, rows[:, 3], "^-.", color="#9467bd", label="transfer sim->real")
    ax[1].set_title("All-sky azimuth error vs N")

    for a in ax:
        a.set_xscale("log")
        a.set_xticks(Ns)
        a.set_xticklabels([int(x) for x in Ns])
        a.set_xlabel("photoreceptors N (DRA band)")
        a.set_ylabel("median azimuth error (deg)")
        a.legend(fontsize=8)
    fig.suptitle("Simulation experiment: is the ~4 deg clear-sky floor the "
                 "data or the model?", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "sim_experiment.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved sim_experiment.png and sim_experiment.npz to {out_dir}/")


if __name__ == "__main__":
    main()
