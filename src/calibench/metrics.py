from __future__ import annotations

import numpy as np

from .calibrators import EPS, logit


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS); y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(y, p, n_bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(n_bins) if (b == k).any()))


def citl(y, p):
    """Calibration-in-the-large: mean predicted risk minus observed rate (positive = over-predicts)."""
    return float(np.mean(p) - np.mean(y))


def slope(y, p):
    """Calibration slope (logistic fit of the label on logit(p)); 1 is ideal, below 1 means too extreme."""
    from scipy.optimize import minimize
    z, y = logit(p), np.asarray(y, float)
    if y.min() == y.max():
        return float("nan")
    f = lambda t: float(np.sum(np.logaddexp(0, t[0] + t[1] * z) - y * (t[0] + t[1] * z)))
    return float(minimize(f, [0.0, 1.0], method="L-BFGS-B", bounds=[(-20, 20), (-20, 20)]).x[1])
