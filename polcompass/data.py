# Loads the dataset. The big map files are memory-mapped, so read samples one
# at a time with get_real_map(i) / get_sim_map(i) instead of fancy-indexing the
# whole thing into RAM. Also builds the stratified train/test split."""

import os
from pathlib import Path

import numpy as np

from . import stokes

DEFAULT_DATA_DIR = os.environ.get("POLCOMPASS_DATA_DIR", "data")

FILES = {
    "real_maps": "maps.npy",
    "real_labels": "labels.npy",
    "real_cloudiness": "cloudiness.npy",
    "sim_maps": "sim_cloud_maps.npy",
    "sim_labels": "sim_cloud_labels.npy",
}

#  Loads the five dataset files and builds a stratified split.

#data_dir : str or Path
#  Directory containing the five .npy files.
#seed : int
#  Controls the train/test shuffle. Same seed -> same split.
#test_frac : float
#  Fraction of each stratum held out for testing.
#n_cloud_bins, n_azimuth_bins : int
#   Number of bins per axis used for stratification only (they do not
#         affect anything downstream except which samples land in train vs
#         test).

class PolarizationData:

    def __init__(self, data_dir=DEFAULT_DATA_DIR, seed=0, test_frac=0.15,
                 n_cloud_bins=4, n_azimuth_bins=4):
        self.data_dir = Path(data_dir)
        self.seed = seed
        self.test_frac = test_frac

        # Small arrays: load fully into memory.
        self.real_labels = self._load("real_labels")
        self.real_cloudiness = self._load("real_cloudiness")
        self.sim_labels = self._load("sim_labels")

        # Large arrays: memory-map, read lazily per sample.
        self.real_maps = self._load("real_maps", mmap=True)
        self.sim_maps = self._load("sim_maps", mmap=True)

        self.n_real = int(len(self.real_labels))
        self.n_sim = int(len(self.sim_labels))

        self._check_shapes()

        self.train_idx, self.test_idx = self._stratified_split(
            n_cloud_bins, n_azimuth_bins
        )

    # loading...

    def _load(self, key, mmap=False):
        path = self.data_dir / FILES[key]
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find {path}.\n"
                f"Put the five .npy files in '{self.data_dir}/' or set the "
                f"POLCOMPASS_DATA_DIR environment variable. See README.md.\n"
                f"To smoke-test without the real data, run "
                f"scripts/make_dummy_data.py first and pass that directory."
            )
        return np.load(path, mmap_mode="r" if mmap else None)

    def _check_shapes(self):
        if self.real_maps.shape[0] != self.n_real:
            raise ValueError(
                f"maps.npy has {self.real_maps.shape[0]} samples but "
                f"labels.npy has {self.n_real}."
            )
        if self.sim_maps.shape[0] != self.n_sim:
            raise ValueError(
                f"sim_cloud_maps.npy has {self.sim_maps.shape[0]} samples "
                f"but sim_cloud_labels.npy has {self.n_sim}."
            )
        if self.real_maps.shape[1] != 4:
            raise ValueError(
                f"Expected 4 channels in maps.npy, got "
                f"{self.real_maps.shape[1]}. Channel order is assumed to be "
                f"{stokes.CHANNEL_ORDER}; see stokes.py."
            )


    def _stratified_split(self, n_cloud_bins, n_azimuth_bins):
        rng = np.random.default_rng(self.seed)

        theta = stokes.decode_azimuth(self.real_labels)  # radians (-pi, pi]
        az_edges = np.linspace(-np.pi, np.pi, n_azimuth_bins + 1)
        az_bin = np.digitize(theta, az_edges[1:-1])

        cl = np.asarray(self.real_cloudiness)
        cl_edges = np.quantile(cl, np.linspace(0, 1, n_cloud_bins + 1))
        cl_bin = np.digitize(cl, cl_edges[1:-1])

        strata = az_bin.astype(np.int64) * (n_cloud_bins + 1) + cl_bin
        train, test = [], []
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            rng.shuffle(idx)
            n_test = int(round(self.test_frac * len(idx)))
            n_test = min(max(n_test, 1), len(idx))  # at least 1, never all-but-zero on singletons
            test.extend(idx[:n_test].tolist())
            train.extend(idx[n_test:].tolist())
        return np.sort(np.array(train, dtype=np.int64)), np.sort(np.array(test, dtype=np.int64))


    def get_real_map(self, i):
        """Real raw-intensity map i as an in-memory (4, H, W) float32 array."""
        return np.asarray(self.real_maps[i], dtype=np.float32)

    def get_sim_map(self, i):
        """Simulated raw-intensity map i as an in-memory (4, H, W) float32 array."""
        return np.asarray(self.sim_maps[i], dtype=np.float32)

    @staticmethod
    def normalize_map(m, eps=1e-8):
        #Per-map intensity normalization (divide by the map's own mean).

        # Brings the real maps (8-bit, range ~[0, 1]) and the simulated maps
        # (absolute physical units, much smaller) onto a comparable scale for
        # use as raw network input. Because all four channels are divided by
        # the same scalar, the derived Stokes maps; and DoP and AoP in
        # particular are unchanged (they are scale-invariant). Only matters
        # when feeding raw intensities to a network, not for the sanity check.
        
        return m / (float(np.mean(m)) + eps)


    def summary(self):
        th = np.degrees(stokes.decode_azimuth(self.real_labels))
        cl = np.asarray(self.real_cloudiness)
        lines = [
            "PolarizationData summary",
            f"data_dir              : {self.data_dir}",
            f"real samples          : {self.n_real}  "
            f"(maps {tuple(self.real_maps.shape)})",
            f"sim samples           : {self.n_sim}  "
            f"(maps {tuple(self.sim_maps.shape)})",
            f"channel order assumed : {stokes.CHANNEL_ORDER}",
            f"train / test          : {len(self.train_idx)} / {len(self.test_idx)} "
            f"(test_frac={self.test_frac}, seed={self.seed})",
            f"real azimuth (deg)    : min {th.min():.1f}  max {th.max():.1f}  "
            f"mean {th.mean():.1f}",
            f"real cloudiness       : min {cl.min():.3f}  max {cl.max():.3f}  "
            f"mean {cl.mean():.3f}",
        ]
        return "\n".join(lines)
