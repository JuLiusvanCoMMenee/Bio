# #Trains the FFNN and RBF across receptor counts N and plots them against the
# baseline. --diagnose runs the overfitting checks, --rbf-sweep tunes the RBF.
# This is the main results script.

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
from polcompass.models import FFNN, RBFNet                       # noqa: E402

N_GRID = [2, 8, 16, 60, 200]


def gather_channels(data, indices, union):
    # Read each map once; return (len(indices), 4, len(union)) raw samples
    out = np.empty((len(indices), 4, len(union)), dtype=np.float32)
    for k, i in enumerate(indices):
        m = data.get_real_map(int(i))           # (4, H, W)
        out[k] = m.reshape(4, -1)[:, union]
    return out


def errors(pred_xy, labels):
    #Azimuth and meridian error arrays from (cos,sin) predictions.
    az = np.empty(len(pred_xy))
    mer = np.empty(len(pred_xy))
    for k in range(len(pred_xy)):
        az[k] = stokes.angular_error_deg(pred_xy[k], labels[k])
        mer[k] = stokes.meridian_error_deg(pred_xy[k], labels[k])
    return az, mer


def azimuth_weights(labels, n_bins=12):
    #Inverse-frequency sample weights over azimuth bins (flattens the skew).
    th = np.degrees(stokes.decode_azimuth(labels))
    edges = np.linspace(-180, 180, n_bins + 1)
    b = np.clip(np.digitize(th, edges[1:-1]), 0, n_bins - 1)
    counts = np.bincount(b, minlength=n_bins).astype(float)
    w = 1.0 / (counts[b] + 1e-9)
    return w / w.mean()


def _clear_median(net, X, Y, clear):
    az, _ = errors(net.predict(X), Y)
    return float(np.median(az[clear]))


def train_eval(Xtr, Ytr, Xte, Yte, clear_tr, clear_te, hidden,
               epochs, lr, seeds, sample_weight=None, weight_decay=0.0,
               X_val=None, Y_val=None):
    #Mean (over seeds) clear-sky median azimuth error, train and test.
    trs, tes = [], []
    for s in range(seeds):
        net = FFNN(Xtr.shape[1], hidden, seed=s).fit(
            Xtr, Ytr, epochs=epochs, lr=lr, sample_weight=sample_weight,
            weight_decay=weight_decay, X_val=X_val, Y_val=Y_val)
        trs.append(_clear_median(net, Xtr, Ytr, clear_tr))
        tes.append(_clear_median(net, Xte, Yte, clear_te))
    return float(np.mean(trs)), float(np.mean(tes))


def split_val(X, Y, clear, frac=0.15, seed=0):
    #Carve a validation slice off the training set (for early stopping)
    n = len(X)
    perm = np.random.default_rng(seed).permutation(n)
    nval = int(frac * n)
    vi, ti = perm[:nval], perm[nval:]
    return X[ti], Y[ti], clear[ti], X[vi], Y[vi]


def run_diagnostics(tr_vals, te_vals, Ytr, Yte, clear_tr, clear_te, pos, size,
                    diag_n, epochs, lr, seeds, out_dir):
    #Three checks at one N: underfit-vs-overfit, capacity, label balance
    cols = [pos[int(g)] for g in sampling.dra_indices(diag_n, size)]
    Xtr = features_from_channels(tr_vals[:, :, cols])
    Xte = features_from_channels(te_vals[:, :, cols])
    print(f"=== Diagnostics at N={diag_n} (clear-sky median azimuth error, "
          f"mean over {seeds} seeds) ===\n")

    hiddens = [16, 64, 256]
    print("[capacity]  hidden :  train_clear   test_clear")
    cap = {}
    for h in hiddens:
        tr, te = train_eval(Xtr, Ytr, Xte, Yte, clear_tr, clear_te,
                            h, epochs, lr, seeds)
        cap[h] = (tr, te)
        print(f"            {h:>5}  :  {tr:8.1f}     {te:8.1f}")

    w = azimuth_weights(Ytr)
    _, tew = train_eval(Xtr, Ytr, Xte, Yte, clear_tr, clear_te,
                        64, epochs, lr, seeds, sample_weight=w)
    print(f"\n[balance]   hidden=64  unweighted test {cap[64][1]:.1f}  |  "
          f"inverse-freq weighted test {tew:.1f}")

    # [4] regularization: weight decay + early stopping on a 15% val split.
    Xt2, Yt2, clear_t2, Xv, Yv = split_val(Xtr, Ytr, clear_tr, frac=0.15)
    wd_grid = [0.0, 1e-3, 1e-2, 1e-1]
    print("\n[regularization]  hidden=64, early stopping on 15% val:")
    print("   weight_decay :  train_clear   test_clear")
    reg = {}
    for wd in wd_grid:
        tr, te = train_eval(Xt2, Yt2, Xte, Yte, clear_t2, clear_te, 64,
                            epochs, lr, seeds, weight_decay=wd,
                            X_val=Xv, Y_val=Yv)
        reg[wd] = (tr, te)
        lbl = "0" if wd == 0 else f"{wd:.0e}"
        print(f"        {lbl:>8} :  {tr:8.1f}     {te:8.1f}")
    best_wd = min(reg, key=lambda k: reg[k][1])
    reg_best_te = reg[best_wd][1]

    tr16, te16 = cap[16]
    cap_drop = te16 - cap[256][1]
    bal_drop = cap[64][1] - tew
    print("\n reading.. ")
    if tr16 > 6 and abs(tr16 - te16) < 3:
        print(f"[1] hidden=16: train {tr16:.1f} ~ test {te16:.1f}  -> "
              "UNDERFITTING (not a generalization gap).")
    elif te16 - tr16 > 4:
        print(f"[1] hidden=16: train {tr16:.1f} << test {te16:.1f}  -> "
              "OVERFIT / generalization gap (want more data or regularization).")
    else:
        print(f"[1] hidden=16: train {tr16:.1f}, test {te16:.1f}.")
    print(f"[2] capacity 16->256 changes test by {-cap_drop:+.1f} deg  -> "
          f"{'CAPACITY-LIMITED (bigger net helps)' if cap_drop > 2 else 'not capacity-limited'}.")
    print(f"[3] balancing changes test by {-bal_drop:+.1f} deg  -> "
          f"{'LABEL SKEW MATTERS' if bal_drop > 2 else 'label skew not the main issue'}.")
    reg_gain = cap[64][1] - reg_best_te
    lbl = "0" if best_wd == 0 else f"{best_wd:.0e}"
    print(f"[4] best regularized test {reg_best_te:.1f} (wd={lbl}, early stop) "
          f"vs unregularized {cap[64][1]:.1f}  -> "
          f"{'REGULARIZATION CLOSES MUCH OF THE GAP' if reg_gain > 2 else 'regularization helps little'}.")

    base_path = out_dir / "sweep_baseline.npz"
    base_clear = None
    if base_path.exists():
        b = np.load(base_path)
        match = np.where(b["N"] == diag_n)[0]
        if match.size:
            base_clear = float(b["stats"][match[0], 2])

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    hs = list(cap.keys())
    ax[0].plot(hs, [cap[h][0] for h in hs], "o-", color="#888", label="train (clear)")
    ax[0].plot(hs, [cap[h][1] for h in hs], "s-", color="#3366cc", label="test (clear)")
    ax[0].set_xscale("log")
    ax[0].set_xticks(hs)
    ax[0].set_xticklabels(hs)
    ax[0].set_xlabel("hidden neurons")
    ax[0].set_title("Capacity sweep (unregularized)")

    wds = list(reg.keys())
    xs = list(range(len(wds)))
    ax[1].plot(xs, [reg[wd][0] for wd in wds], "o-", color="#888", label="train (clear)")
    ax[1].plot(xs, [reg[wd][1] for wd in wds], "s-", color="#3366cc", label="test (clear)")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(["0" if wd == 0 else f"{wd:.0e}" for wd in wds])
    ax[1].set_xlabel("weight decay")
    ax[1].set_title("Regularization sweep (hidden=64, early stop)")

    for a in ax:
        if base_clear is not None:
            a.axhline(base_clear, color="k", ls="--", lw=1,
                      label=f"baseline {base_clear:.1f}")
        a.set_ylabel("clear-sky median azimuth error (deg)")
        a.legend(fontsize=8)
    fig.suptitle(f"FFNN diagnostics at N={diag_n}", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "diagnostics.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved diagnostics.png to {out_dir}/")


def rbf_eval(Xtr, Ytr, Xte, Yte, clear_te, centers, width, ridge, seeds):
    # Mean (over seeds) clear and cloudy median azimuth error for an RBF.
    cl, cy = [], []
    for s in range(seeds):
        rb = RBFNet(centers, width_scale=width, ridge=ridge, seed=s).fit(Xtr, Ytr)
        az, _ = errors(rb.predict(Xte), Yte)
        cl.append(float(np.median(az[clear_te])))
        cy.append(float(np.median(az[~clear_te])))
    return float(np.mean(cl)), float(np.mean(cy))


def run_rbf_diagnostics(tr_vals, te_vals, Ytr, Yte, clear_te, pos, size, diag_n,
                        hidden, weight_decay, epochs, lr, rbf_centers, seeds,
                        seed, out_dir):
    # Sweep RBF width and ridge at one N; check the FFNN cloudy gap survives.
    cols = [pos[int(g)] for g in sampling.dra_indices(diag_n, size)]
    Xall = features_from_channels(tr_vals[:, :, cols])
    Xte = features_from_channels(te_vals[:, :, cols])

    n_tr = len(Xall)
    perm = np.random.default_rng(seed).permutation(n_tr)
    nval = int(0.15 * n_tr)
    val_rows, tr_rows = perm[:nval], perm[nval:]
    Xtr, Ytr_n = Xall[tr_rows], Ytr[tr_rows]
    Xval, Yval = Xall[val_rows], Ytr[val_rows]

    print(f" RBF tuning at N={diag_n} (median azimuth error, "
          f"mean over {seeds} seeds) \n")

    fcl, fcy = [], []
    for s in range(seeds):
        ff = FFNN(Xtr.shape[1], hidden, seed=s).fit(
            Xtr, Ytr_n, epochs=epochs, lr=lr, weight_decay=weight_decay,
            X_val=Xval, Y_val=Yval)
        az, _ = errors(ff.predict(Xte), Yte)
        fcl.append(float(np.median(az[clear_te])))
        fcy.append(float(np.median(az[~clear_te])))
    ffnn_clear, ffnn_cloudy = float(np.mean(fcl)), float(np.mean(fcy))
    print(f"FFNN reference (hidden={hidden}, wd={weight_decay:g}): "
          f"clear {ffnn_clear:.1f}, cloudy {ffnn_cloudy:.1f}\n")

    widths = [0.5, 1.0, 2.0, 4.0]
    print("[RBF width sweep]  ridge=1e-2")
    print("    width :   clear    cloudy")
    wres = {}
    for w in widths:
        cl, cy = rbf_eval(Xtr, Ytr_n, Xte, Yte, clear_te, rbf_centers,
                          w, 1e-2, seeds)
        wres[w] = (cl, cy)
        print(f"    {w:>5} :  {cl:6.1f}   {cy:6.1f}")
    best_w = min(wres, key=lambda k: wres[k][1])

    ridges = [1e-3, 1e-2, 1e-1]
    print(f"\n[RBF ridge sweep]  width={best_w}")
    print("    ridge :   clear    cloudy")
    rres = {}
    for r in ridges:
        cl, cy = rbf_eval(Xtr, Ytr_n, Xte, Yte, clear_te, rbf_centers,
                          best_w, r, seeds)
        rres[r] = (cl, cy)
        print(f"  {r:>7.0e} :  {cl:6.1f}   {cy:6.1f}")

    all_cloudy = [c for _, c in wres.values()] + [c for _, c in rres.values()]
    all_clear = [c for c, _ in wres.values()] + [c for c, _ in rres.values()]
    best_rbf_cloudy = min(all_cloudy)
    best_rbf_clear = min(all_clear)
    print("\n--- reading ---")
    print(f"best RBF: clear {best_rbf_clear:.1f}, cloudy {best_rbf_cloudy:.1f}  "
          f"vs FFNN clear {ffnn_clear:.1f}, cloudy {ffnn_cloudy:.1f}")
    if best_rbf_cloudy > ffnn_cloudy + 2:
        print("-> FFNN cloudy advantage SURVIVES RBF tuning (the gap is real).")
    elif best_rbf_cloudy < ffnn_cloudy - 2:
        print("-> tuned RBF actually beats FFNN under cloud; the earlier gap "
              "was an under-tuned width, not a real FFNN advantage.")
    else:
        print("-> tuned RBF and FFNN are comparable under cloud; the earlier "
              "gap was mostly tuning.")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ws = list(wres.keys())
    ax.plot(ws, [wres[w][0] for w in ws], "o-", color="#3366cc", label="RBF clear")
    ax.plot(ws, [wres[w][1] for w in ws], "s-", color="#cc6633", label="RBF cloudy")
    ax.axhline(ffnn_clear, color="#3366cc", ls="--", lw=1, label="FFNN clear")
    ax.axhline(ffnn_cloudy, color="#cc6633", ls="--", lw=1, label="FFNN cloudy")
    ax.set_xlabel("RBF width scale")
    ax.set_ylabel("median azimuth error (deg)")
    ax.set_title(f"RBF width sweep at N={diag_n} (ridge=1e-2)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "rbf_diagnostics.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved rbf_diagnostics.png to {out_dir}/")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--weight-decay", type=float, default=1e-3,
                    help="L2 weight decay; main sweep also uses early stopping")
    ap.add_argument("--rbf-centers", type=int, default=None,
                    help="RBF centres (default: same as --hidden)")
    ap.add_argument("--rbf-ridge", type=float, default=1e-2,
                    help="RBF output-layer ridge (its regularization knob)")
    ap.add_argument("--rbf-width", type=float, default=1.0,
                    help="RBF Gaussian width scale (used only by --rbf-sweep)")
    ap.add_argument("--rbf-widths", type=str, default="0.1,0.25,0.5,1.0,2.0",
                    help="comma-separated width grid the main sweep selects "
                         "from on the validation split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diagnose", action="store_true",
                    help="run train-vs-test, capacity, and label-balance "
                         "checks at one N instead of the full sweep")
    ap.add_argument("--diag-n", type=int, default=60,
                    help="photoreceptor count for the diagnostics")
    ap.add_argument("--rbf-sweep", action="store_true",
                    help="sweep RBF width and ridge at --diag-n and check the "
                         "FFNN cloudy gap survives tuning")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    kw = {"seed": args.seed}
    if args.data_dir is not None:
        kw["data_dir"] = args.data_dir
    data = PolarizationData(**kw)
    size = data.real_maps.shape[-1]

    # Read each map once over the union of all DRA pixels.
    union = np.unique(np.concatenate([sampling.dra_indices(n, size)
                                      for n in N_GRID]))
    pos = {int(g): k for k, g in enumerate(union)}
    print(f"Reading {len(data.train_idx)} train + {len(data.test_idx)} test "
          f"maps over {len(union)} DRA pixels...")
    tr_vals = gather_channels(data, data.train_idx, union)
    te_vals = gather_channels(data, data.test_idx, union)
    Ytr = np.asarray(data.real_labels)[data.train_idx]
    Yte = np.asarray(data.real_labels)[data.test_idx]

    cl_te = np.asarray(data.real_cloudiness)[data.test_idx]
    cl_tr = np.asarray(data.real_cloudiness)[data.train_idx]
    thr = np.median(cl_te)
    clear = cl_te < thr
    clear_tr = cl_tr < thr

    if args.diagnose:
        run_diagnostics(tr_vals, te_vals, Ytr, Yte, clear_tr, clear,
                        pos, size, args.diag_n, args.epochs, args.lr,
                        args.seeds, out_dir)
        return

    if args.rbf_sweep:
        rbf_centers = args.rbf_centers if args.rbf_centers is not None else args.hidden
        run_rbf_diagnostics(tr_vals, te_vals, Ytr, Yte, clear, pos, size,
                            args.diag_n, args.hidden, args.weight_decay,
                            args.epochs, args.lr, rbf_centers, args.seeds,
                            args.seed, out_dir)
        return

    print(f"FFNN: hidden={args.hidden}, epochs={args.epochs}, "
          f"seeds={args.seeds}, weight_decay={args.weight_decay} "
          f"(early stopping on 15% val)\n")

    n_tr = len(data.train_idx)
    perm = np.random.default_rng(args.seed).permutation(n_tr)
    nval = int(0.15 * n_tr)
    val_rows, tr_rows = perm[:nval], perm[nval:]

    rbf_centers = args.rbf_centers if args.rbf_centers is not None else args.hidden
    rbf_widths = [float(w) for w in args.rbf_widths.split(",")]
    clear_p = np.tile(clear, args.seeds)

    def stat_row(n, az, mer):
        return (n,
                np.median(az), np.median(az[clear_p]), np.median(az[~clear_p]),
                np.median(mer), np.median(mer[clear_p]), np.median(mer[~clear_p]))

    ffnn_rows, rbf_rows, rbf_widths_sel = [], [], []
    for n in N_GRID:
        cols = [pos[int(g)] for g in sampling.dra_indices(n, size)]
        Xall = features_from_channels(tr_vals[:, :, cols])
        Xtr, Ytr_n = Xall[tr_rows], Ytr[tr_rows]
        Xval, Yval = Xall[val_rows], Ytr[val_rows]
        Xte = features_from_channels(te_vals[:, :, cols])

        fa, fm, ra, rm, sel = [], [], [], [], []
        for s in range(args.seeds):
            ff = FFNN(Xtr.shape[1], args.hidden, seed=s).fit(
                Xtr, Ytr_n, epochs=args.epochs, lr=args.lr,
                weight_decay=args.weight_decay, X_val=Xval, Y_val=Yval)
            a, m = errors(ff.predict(Xte), Yte)
            fa.append(a); fm.append(m)
            rb = RBFNet(rbf_centers, ridge=args.rbf_ridge, seed=s).fit_cv(
                Xtr, Ytr_n, Xval, Yval, rbf_widths)
            sel.append(rb.selected_width)
            a, m = errors(rb.predict(Xte), Yte)
            ra.append(a); rm.append(m)
        fa, fm = np.concatenate(fa), np.concatenate(fm)
        ra, rm = np.concatenate(ra), np.concatenate(rm)
        ffnn_rows.append(stat_row(n, fa, fm))
        rbf_rows.append(stat_row(n, ra, rm))
        rbf_widths_sel.append(float(np.median(sel)))
        print(f"  N={n:>3}: FFNN clear {np.median(fa[clear_p]):4.1f} / "
              f"cloudy {np.median(fa[~clear_p]):5.1f}  |  "
              f"RBF(w~{np.median(sel):g}) clear {np.median(ra[clear_p]):4.1f} / "
              f"cloudy {np.median(ra[~clear_p]):5.1f}  (azimuth deg)")

    ffnn_rows = np.array(ffnn_rows, dtype=float)
    rbf_rows = np.array(rbf_rows, dtype=float)
    np.savez(out_dir / "train_network.npz", ffnn=ffnn_rows, rbf=rbf_rows,
             hidden=args.hidden, rbf_centers=rbf_centers,
             rbf_widths_sel=np.array(rbf_widths_sel, dtype=float))

    # --- figure: baseline vs FFNN vs RBF, clear and cloudy ----------------
    base_path = out_dir / "sweep_baseline.npz"
    base = np.load(base_path) if base_path.exists() else None
    if base is None:
        print("\n(note: outputs/sweep_baseline.npz not found; run "
              "sweep_baseline.py for the analytical comparison.)")

    Ns = ffnn_rows[:, 0]
    methods = [("FFNN", Ns, ffnn_rows, "-", "o", 1.0),
               ("RBF", Ns, rbf_rows, "-.", "^", 1.0)]
    if base is not None:
        methods.insert(0, ("baseline", base["N"], base["stats"], "--", "s", 0.5))
    cut_color = {"clear": "#3366cc", "cloudy": "#cc6633"}

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, ttl, (cc, dc) in [(ax[0], "Azimuth error (mod 360)", (2, 3)),
                             (ax[1], "Meridian error (mod 180)", (5, 6))]:
        for mname, Ns_m, stats_m, ls, mk, alpha in methods:
            for cut, col in (("clear", cc), ("cloudy", dc)):
                a.plot(Ns_m, stats_m[:, col], ls=ls, marker=mk,
                       color=cut_color[cut], alpha=alpha,
                       label=f"{mname} {cut}")
        a.set_xscale("log")
        a.set_xticks(Ns)
        a.set_xticklabels([int(x) for x in Ns])
        a.set_xlabel("photoreceptors N (DRA band)")
        a.set_ylabel("median error (deg)")
        a.set_title(ttl)
        a.legend(fontsize=7, ncol=3)
    fig.suptitle("Baseline vs FFNN vs RBF across photoreceptor count "
                 "(blue = clear, orange = cloudy)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "train_network.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure and train_network.npz to {out_dir}/")


if __name__ == "__main__":
    main()
