"""Post-hoc recalibration maps, each fitted on (predicted probability, label) pairs from the new site.

none         keep the model's probabilities
intercept    logit' = logit + a            (recalibration-in-the-large: fixes the overall risk level)
temperature  logit' = b * logit            (fixes over- or under-confidence, not the level)
platt        logit' = a + b * logit        (logistic recalibration: level and spread)
isotonic     any monotone map              (non-parametric)
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def _nll(z, y):
    return float(np.sum(np.logaddexp(0, z) - y * z))


def _fit_affine(z, y, use_a: bool, use_b: bool):
    # small ridge toward the identity map (a=0, b=1) keeps fits finite when a sample has one class only
    def f(t):
        a = t[0] if use_a else 0.0
        b = t[1] if use_b else 1.0
        return _nll(a + b * z, y) + 0.5 * (a ** 2 + (b - 1) ** 2) * 1e-2
    r = minimize(f, np.array([0.0, 1.0]), method="L-BFGS-B", bounds=[(-10, 10), (0.05, 10)])
    a = r.x[0] if use_a else 0.0
    b = r.x[1] if use_b else 1.0
    return lambda p: sigmoid(a + b * logit(p))


def fit(method: str, p, y) -> Callable:
    p, y = np.asarray(p, float), np.asarray(y, float)
    z = logit(p)
    if method == "none":
        return lambda q: np.asarray(q, float)
    if method == "intercept":
        return _fit_affine(z, y, True, False)
    if method == "temperature":
        return _fit_affine(z, y, False, True)
    if method == "platt":
        return _fit_affine(z, y, True, True)
    if method == "isotonic":
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
        return lambda q: np.clip(iso.predict(np.asarray(q, float)), 0.01, 0.99)
    raise ValueError(method)


METHODS = ("none", "intercept", "temperature", "platt", "isotonic")
