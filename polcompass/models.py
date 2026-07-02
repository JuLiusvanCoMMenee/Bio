# The two models, written from scratch in numpy: a one-hidden-layer FFNN
# (Adam, weight decay, early stopping) and an RBF net (k-means centres, ridge
# least-squares output). Both predict (cos, sin) of the azimuth.

import numpy as np


class FFNN:
    #Single-hidden-layer feedforward network (tanh hidden, linear output)

    def __init__(self, n_in, n_hidden, n_out=2, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(1.0 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(1.0 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.mu = None
        self.sd = None
        self._params = ("W1", "b1", "W2", "b2")

    def _standardize(self, X, fit=False):
        if fit:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-8
        return (X - self.mu) / self.sd

    def _forward(self, Xs):
        Z1 = Xs @ self.W1 + self.b1
        A1 = np.tanh(Z1)
        Y = A1 @ self.W2 + self.b2
        return A1, Y

    def fit(self, X, Y, epochs=600, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8,
            sample_weight=None, weight_decay=0.0, X_val=None, Y_val=None,
            patience=60):
        #Train with Adam. Optional L2 weight decay and early stopping.

        # weight_decay : L2 penalty coefficient on W1, W2 (not biases).
        # X_val, Y_val : if given, training stops when validation MSE has not
        #                improved for ``patience`` epochs, and the best-by-val
        #                weights are restored.
        
        Xs = self._standardize(X, fit=True)
        n = X.shape[0]
        if sample_weight is None:
            wcol = np.full((n, 1), 1.0 / n)
        else:
            sw = np.asarray(sample_weight, dtype=float)
            wcol = (sw / sw.sum())[:, None]
        use_val = X_val is not None and Y_val is not None
        if use_val:
            Xvs = (X_val - self.mu) / self.sd
        m = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        v = {p: np.zeros_like(getattr(self, p)) for p in self._params}
        best_val, best, since = np.inf, None, 0
        for t in range(1, epochs + 1):
            A1, Yp = self._forward(Xs)
            dY = (Yp - Y) * wcol
            gW2 = A1.T @ dY + weight_decay * self.W2
            gb2 = dY.sum(axis=0)
            dZ1 = (dY @ self.W2.T) * (1 - A1 ** 2)
            gW1 = Xs.T @ dZ1 + weight_decay * self.W1
            gb1 = dZ1.sum(axis=0)
            grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
            for p in self._params:
                m[p] = beta1 * m[p] + (1 - beta1) * grads[p]
                v[p] = beta2 * v[p] + (1 - beta2) * grads[p] ** 2
                mhat = m[p] / (1 - beta1 ** t)
                vhat = v[p] / (1 - beta2 ** t)
                setattr(self, p,
                        getattr(self, p) - lr * mhat / (np.sqrt(vhat) + eps))
            if use_val:
                _, Yvp = self._forward(Xvs)
                val = float(((Yvp - Y_val) ** 2).mean())
                if val < best_val - 1e-7:
                    best_val, since = val, 0
                    best = {p: getattr(self, p).copy() for p in self._params}
                else:
                    since += 1
                    if since >= patience:
                        break
        if best is not None:
            for p in self._params:
                setattr(self, p, best[p])
        return self

    def predict(self, X):
        _, Y = self._forward(self._standardize(X, fit=False))
        return Y


def _dist2(A, B):
    """Pairwise squared Euclidean distances between rows of A and B."""
    return ((A ** 2).sum(1)[:, None] - 2.0 * A @ B.T
            + (B ** 2).sum(1)[None, :])


class RBFNet:
    #Radial basis function network.

    # Hidden units are Gaussian bumps centred at points found by k-means; each
    # responds only to inputs *near* its centre (local approximation, in
    # contrast to the FFNN's global tanh units: slide 28). The
    # output layer is linear and solved in closed form by ridge least squares,
    # so there is no gradient training. The ridge term is the RBF's
    # regularization knob (analogous to the FFNN's weight decay).
    

    def __init__(self, n_centers=64, width_scale=1.0, ridge=1e-2, seed=0):
        self.n_centers = n_centers
        self.width_scale = width_scale
        self.ridge = ridge
        self.seed = seed
        self.mu = None
        self.sd = None

    def _standardize(self, X, fit=False):
        if fit:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-8
        return (X - self.mu) / self.sd

    def _kmeans(self, X, k, iters=30):
        rng = np.random.default_rng(self.seed)
        C = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(iters):
            assign = _dist2(X, C).argmin(axis=1)
            newC = C.copy()
            for j in range(k):
                mask = assign == j
                if mask.any():
                    newC[j] = X[mask].mean(axis=0)
            if np.allclose(newC, C):
                break
            C = newC
        return C

    def _design(self, Xs):
        d2 = _dist2(Xs, self.centers)
        Phi = np.exp(-d2 / (2.0 * self.sigma ** 2))
        return np.hstack([Phi, np.ones((len(Xs), 1))])    # bias column

    def _fit_centers(self, Xs):
        k = min(self.n_centers, len(Xs))
        self.centers = self._kmeans(Xs, k)
        dc2 = _dist2(self.centers, self.centers)
        np.fill_diagonal(dc2, np.nan)
        self.base_dist = float(np.sqrt(np.nanmean(dc2)))   # width-independent

    def _solve(self, Xs, Y):
        self.sigma = self.width_scale * self.base_dist + 1e-8
        Phi = self._design(Xs)
        A = Phi.T @ Phi + self.ridge * np.eye(Phi.shape[1])
        self.Wb = np.linalg.solve(A, Phi.T @ Y)

    def fit(self, X, Y):
        Xs = self._standardize(X, fit=True)
        self._fit_centers(Xs)
        self._solve(Xs, Y)
        self.selected_width = self.width_scale
        return self

    def fit_cv(self, X, Y, X_val, Y_val, widths):
        # Fit centres once, then pick the width that minimises validation MSE.

        # Mirrors the FFNN's validation-based early stopping so the two models
        # are regularized on the same held-out data (no test-set tuning).
        
        Xs = self._standardize(X, fit=True)
        self._fit_centers(Xs)
        best_val, best = np.inf, None
        for w in widths:
            self.width_scale = w
            self._solve(Xs, Y)
            val = float(((self.predict(X_val) - Y_val) ** 2).mean())
            if val < best_val:
                best_val = val
                best = (w, self.sigma, self.Wb.copy())
        self.width_scale, self.sigma, self.Wb = best
        self.selected_width = best[0]
        return self

    def predict(self, X):
        return self._design(self._standardize(X, fit=False)) @ self.Wb
