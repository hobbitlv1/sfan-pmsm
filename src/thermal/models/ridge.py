"""Closed-form multi-target ridge regression on standardised features, accumulated profile by profile.

Model: yhat = X w + b. Fitting minimises, per target o,

    sum_t (y_t,o - b_o - x_t^T w_o)^2 + alpha * n * ||D w_o||^2,    D = diag(sigma) (feature std)

i.e. ordinary ridge on z-scored features with the penalty scaled by the number of samples n (so
``alpha`` is dimensionless and comparable across folds). Sufficient statistics (n, sum x, sum y, X^T X,
X^T Y in float64, centred on a provisional shift for numerical accuracy) are accumulated with ``add`` so
that the full design matrix is never materialised; ``solve`` then returns the weights for a whole alpha
path from one eigendecomposition of the standardised Gram matrix:

    G = V diag(lambda) V^T,   w_std(alpha) = V diag(1 / (lambda + alpha n)) V^T c,   w = w_std / sigma,
    b = ybar - mu^T w.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RidgeSolution:
    """Weights of one alpha: ``W`` [F, O], ``b`` [O]."""

    alpha: float
    W: np.ndarray
    b: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        """yhat = X W + b, [T, O] float64."""
        return np.asarray(X, dtype=np.float64) @ self.W + self.b


class StreamingRidge:
    """Accumulates the ridge sufficient statistics over batches of rows (e.g. one profile at a time)."""

    def __init__(self, n_features: int, n_targets: int) -> None:
        self.F, self.O = int(n_features), int(n_targets)
        self.n = 0
        self.shift_x: np.ndarray | None = None
        self.shift_y: np.ndarray | None = None
        self.sx = np.zeros(self.F)
        self.sy = np.zeros(self.O)
        self.xx = np.zeros((self.F, self.F))
        self.xy = np.zeros((self.F, self.O))

    def add(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Accumulate rows ``X`` [T, F] and targets ``Y`` [T, O]."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(X.shape[0], -1)
        if X.shape[1] != self.F or Y.shape[1] != self.O:
            raise ValueError(f"expected [T, {self.F}] / [T, {self.O}], got {X.shape} / {Y.shape}")
        if self.shift_x is None:
            self.shift_x, self.shift_y = X.mean(axis=0), Y.mean(axis=0)
        Xc, Yc = X - self.shift_x, Y - self.shift_y
        self.n += X.shape[0]
        self.sx += Xc.sum(axis=0)
        self.sy += Yc.sum(axis=0)
        self.xx += Xc.T @ Xc
        self.xy += Xc.T @ Yc

    def solve(self, alphas: np.ndarray | list[float]) -> list[RidgeSolution]:
        """Ridge weights for every alpha (see the module docstring)."""
        if self.n == 0 or self.shift_x is None or self.shift_y is None:
            raise RuntimeError("no data added")
        n = float(self.n)
        mu_c = self.sx / n                                  # mean of the shifted features
        yb_c = self.sy / n
        cov = self.xx - n * np.outer(mu_c, mu_c)            # centred X^T X
        cxy = self.xy - n * np.outer(mu_c, yb_c)
        sig = np.sqrt(np.clip(np.diag(cov) / n, 0.0, None))
        sig = np.where(sig > 1e-12, sig, 1.0)
        G = cov / np.outer(sig, sig)
        c = cxy / sig[:, None]
        lam, V = np.linalg.eigh((G + G.T) / 2.0)
        Vc = V.T @ c
        mu = mu_c + self.shift_x
        yb = yb_c + self.shift_y
        out = []
        for a in np.atleast_1d(np.asarray(alphas, dtype=np.float64)):
            w_std = V @ (Vc / (lam + a * n)[:, None])
            W = w_std / sig[:, None]
            out.append(RidgeSolution(float(a), W, yb - mu @ W))
        return out
