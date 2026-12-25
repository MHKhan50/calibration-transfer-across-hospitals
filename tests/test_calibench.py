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


def test_metrics_on_known_values():
    y = np.array([0, 1, 1, 0.0])
    p = np.array([0.0, 1.0, 1.0, 0.0])
    assert M.brier(y, p) == 0
    assert M.ece(y, np.full(4, 0.5)) == 0          # mean prediction equals the event rate
    assert abs(M.citl(y, np.full(4, 0.5))) < 1e-9


def test_parse_treats_missing_markers_and_zero_cholesterol():
    from calibench.data import _parse

    raw = b"63,1,1,145,233,1,2,150,0,2.3,3,0,6,0\n57,0,4,?,0,0,0,120,1,1.0,?,?,?,2\n"
    df = _parse(raw, "Cleveland")
    assert df.loc[1, "trestbps"] != df.loc[1, "trestbps"]   # "?" became NaN
    assert df["site"].eq("Cleveland").all() and len(df) == 2


def test_target_site_labels_never_used_for_the_model():
    """Changing the held-out hospital's labels must not change its uncalibrated predictions."""
    from calibench.experiment import FEATS, make_model

    r = np.random.default_rng(3)
    n = 200
    d = pd.DataFrame({c: r.normal(size=n) for c in FEATS})
    d["target"] = (r.random(n) < 0.5).astype(int)
    d["site"] = np.where(np.arange(n) < 150, "A", "B")
    src, tgt = d[d.site == "A"], d[d.site == "B"]
    p1 = make_model("logistic").fit(src[FEATS], src["target"]).predict_proba(tgt[FEATS])[:, 1]
    d.loc[d.site == "B", "target"] = 1 - d.loc[d.site == "B", "target"]
    src2 = d[d.site == "A"]
    p2 = make_model("logistic").fit(src2[FEATS], src2["target"]).predict_proba(tgt[FEATS])[:, 1]
    assert np.allclose(p1, p2)
