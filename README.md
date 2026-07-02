# polcompass

My project for AE4350 (Bio-inspired Intelligence) at TU Delft. It's a small
polarization compass: work out which way you're facing from the polarization
pattern of the sky, the way desert ants (*Cataglyphis*) and AntBot do with only
a handful of UV photoreceptors.

The reference point is the IMAV 2024 paper by Yadala Chanchu et al., which gets
about 4 degrees of median heading error from a ResNet-18 on full polarization
images. That's the "throw a big network at it" answer. I wanted the opposite
one: how few photoreceptors, and how small a model, can you get away with before
heading estimation falls apart? Everything here is plain NumPy rather than
PyTorch, partly because the inputs are tiny and partly because it keeps the
models small enough to actually reason about.

## Running it

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on mac/linux)
pip install -r requirements.txt
```

You need the five data files in a `data/` folder at the repo root. They're
git-ignored (the two map files are ~2 GB each, so don't commit them):

| file | shape | what it is |
|---|---|---|
| `maps.npy` | (2618, 4, 224, 224) | real intensities I0, I45, I90, I135 |
| `labels.npy` | (2618, 2) | (cos, sin) of the sun azimuth |
| `cloudiness.npy` | (2618,) | cloudiness in [0, 1] |
| `sim_cloud_maps.npy` | (2500, 4, 224, 224) | simulated intensities |
| `sim_cloud_labels.npy` | (2500, 2) | (cos, sin) of the sun azimuth |

The map files are memory-mapped, so they never get read into RAM in full.

One thing that cost me a while: the data is in the camera's instrumental frame,
not a sky-referenced one, and there's no fisheye calibration. So the analytical
baseline has to *find* the solar meridian itself instead of assuming a reference
direction. The networks don't care, they never need a calibration. Channel order
is (I0, I45, I90, I135) — I checked that with the dataset provider and against
the data (the AoP recovers the expected symmetric pattern, and the baseline hits
sub-degree error on clear skies, neither of which works if the order is wrong).

## Checking it works

You can run the whole pipeline on a synthetic dataset without the real files:

```bash
python scripts/make_dummy_data.py --out data_dummy --n 40
python scripts/sanity_check.py --data-dir data_dummy --out outputs_test
```

With the real data in `data/`:

```bash
python scripts/sanity_check.py
```

That writes histograms and a few example maps to `outputs/`. If the azimuth
histogram is mostly negative and the AoP maps look smooth and structured rather
than like noise, the data is being read correctly.

## The main runs

Order matters: the network and simulation scripts overlay the baseline, so run
that first.

```bash
python scripts/sweep_baseline.py                                # analytical floor across N
python scripts/train_network.py --hidden 64 --weight-decay 1e-2 # FFNN + RBF vs baseline
python scripts/sim_experiment.py                                # sim ceiling + transfer
```

The diagnostic modes I used while debugging:

```bash
python scripts/train_network.py --diagnose --diag-n 60          # why clear-sky error was flat
python scripts/train_network.py --rbf-sweep --diag-n 60 --hidden 64
python scripts/sim_experiment.py --check-frame --check-n 60     # why sim->real transfer failed
```

And the report cover:

```bash
python scripts/make_cover.py                # synthetic sky
python scripts/make_cover.py --from-real 0  # from a real frame
```

## What's where

`polcompass/` (the package):

- `stokes.py` — Stokes math, AoP/DoP, azimuth (cos, sin) encode/decode.
- `data.py` — loads the dataset, memory-maps the big files, builds the
  stratified train/test split.
- `sampling.py` — which pixels count as receptors for a given N (the DRA band,
  plus a couple of reference layouts).
- `features.py` — per-receptor features (relative intensity + normalised q, u).
- `models.py` — the FFNN and the RBF net, both written from scratch.
- `baseline.py` — the analytical (physics) estimator.

`scripts/`:

- `make_dummy_data.py`, `sanity_check.py`, `check_frame.py` — synthetic data and
  the data/frame sanity checks.
- `run_baseline.py`, `sweep_baseline.py` — the analytical baseline, full DRA and
  across N.
- `train_network.py` — the main results script (FFNN + RBF sweep, plus the
  diagnostic modes above).
- `sim_experiment.py` — the two-part simulation study.
- `make_cover.py` — the report cover image.

`report/` — the LaTeX report (TU Delft template).
