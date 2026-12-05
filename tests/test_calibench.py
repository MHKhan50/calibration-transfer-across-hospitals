import numpy as np
import pandas as pd

from calibench.calibrators import METHODS, fit, logit, sigmoid
from calibench.experiment import run
from calibench import metrics as M


def test_affine_maps_recover_a_known_miscalibration():
    r = np.random.default_rng(0)
    z = r.normal(0, 1.5, 4000); y = (r.random(4000) < sigmoid(z)).astype(float)
    p_bad = sigmoid(0.8 + 2.0 * z)          # too high and too extreme
    for m in ("platt", "isotonic"):
        q = fit(m, p_bad, y)(p_bad)
        assert M.brier(y, q) < M.brier(y, p_bad) and abs(M.citl(y, q)) < 0.02
    q = fit("intercept", p_bad, y)(p_bad)
    assert abs(M.citl(y, q)) < 0.03
    assert 0.4 < M.slope(y, p_bad) < 0.6


def test_fits_survive_tiny_one_class_samples():
    p = np.array([0.2, 0.7, 0.9]); y = np.ones(3)
    for m in METHODS:
        q = fit(m, p, y)(np.linspace(0.01, 0.99, 7))
        assert np.all(np.isfinite(q)) and np.all((q > 0) & (q < 1))


def test_end_to_end_on_synthetic_sites(tmp_path):
    r = np.random.default_rng(1); parts = []
    for i, (site, n, shift) in enumerate([("A", 300, 0), ("B", 280, 0.8), ("C", 120, 1.5), ("D", 200, -0.5)]):
        d = pd.DataFrame({"age": r.integers(30, 78, n), "trestbps": r.normal(130, 17, n), "chol": r.normal(245, 50, n),
                          "thalach": r.normal(150, 22, n), "oldpeak": r.exponential(1, n), "sex": r.integers(0, 2, n),
                          "cp": r.integers(1, 5, n), "fbs": r.integers(0, 2, n), "restecg": r.integers(0, 3, n),
                          "exang": r.integers(0, 2, n)}).astype(float)
        z = 0.05 * (d.age - 54) + d.exang + 0.6 * d.oldpeak - 0.6 + shift
        d["target"] = (r.random(n) < sigmoid(z)).astype(int); d["site"] = site
        parts.append(d)
    res = run(pd.concat(parts, ignore_index=True), str(tmp_path), draws=3)
    s = pd.DataFrame(res["budgets"])
    assert set(s.method) == set(METHODS)
    assert (s[s.site == "C"].budget.max() == 50)          # 120 - 100 < 50 remaining, so n=100 is skipped
    assert (tmp_path / "brier_by_budget.svg").exists()
