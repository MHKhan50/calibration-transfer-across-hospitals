"""Leave-one-hospital-out recalibration study on the UCI Heart Disease data.

For each target hospital, a model is trained on the other three. Its probabilities at the target are then either
used as they are, recalibrated on held-out source data ("source"), or recalibrated on n labelled target patients
(n = 10, 25, 50, 100), drawn at random 200 times. Every method in a draw is scored on the same remaining target
patients, so methods are compared on paired data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import metrics as M
from .calibrators import METHODS, fit
from .data import MODEL_CATEGORICAL, MODEL_NUMERIC

FEATS = MODEL_NUMERIC + MODEL_CATEGORICAL
BUDGETS = (10, 25, 50, 100)
MIN_EVAL = 50          # a budget is used only if at least this many target patients remain for scoring


def make_model(kind: str):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), MODEL_NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
         MODEL_CATEGORICAL)])
    est = (LogisticRegression(max_iter=2000) if kind == "logistic"
           else RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1))
    return make_pipeline(pre, est)


def score(y, p) -> Dict:
    return {"brier": M.brier(y, p), "log_loss": M.log_loss(y, p), "ece": M.ece(y, p), "citl": M.citl(y, p)}


def run_site(df: pd.DataFrame, target: str, kind: str, draws: int, seed: int) -> List[Dict]:
    src, tgt = df[df.site != target], df[df.site == target].reset_index(drop=True)
    model = make_model(kind).fit(src[FEATS], src["target"])
    p_t, y_t = model.predict_proba(tgt[FEATS])[:, 1], tgt["target"].to_numpy()
    # source-side calibration: cross-fitted source probabilities, as a developer would do before deployment
    p_s = cross_val_predict(make_model(kind), src[FEATS], src["target"], cv=5, method="predict_proba")[:, 1]
    rows = []
    base = {"model": kind, "site": target, "n_target": len(tgt), "prevalence": float(y_t.mean())}
    full = dict(base, budget=0, draw=-1, method="none", **score(y_t, p_t), slope=M.slope(y_t, p_t))
    rows.append(full)
    for m in ("platt", "isotonic"):
        q = fit(m, p_s, src["target"].to_numpy())(p_t)
        rows.append(dict(base, budget=0, draw=-1, method=f"source-{m}", **score(y_t, q), slope=M.slope(y_t, q)))
    rng = np.random.default_rng(seed)
    for n in BUDGETS:
        if len(tgt) - n < MIN_EVAL:
            continue
        for d in range(draws):
            idx = rng.permutation(len(tgt)); cal, ev = idx[:n], idx[n:]
            for m in METHODS:
                q = fit(m, p_t[cal], y_t[cal])(p_t[ev])
                rows.append(dict(base, budget=n, draw=d, method=m, **score(y_t[ev], q)))
    return rows


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    """Median scores per (model, site, budget, method), and how often a method beat 'none' on the same draw."""
    rec = r[r.budget > 0]
    none = rec[rec.method == "none"].set_index(["model", "site", "budget", "draw"])["brier"]
    rows = []
    for (mo, si, b, me), g in rec.groupby(["model", "site", "budget", "method"], sort=False):
        ref = none.loc[[(mo, si, b, d) for d in g.draw]].to_numpy()
        rows.append({"model": mo, "site": si, "budget": b, "method": me, "brier": g.brier.median(),
                     "log_loss": g.log_loss.median(), "ece": g.ece.median(), "abs_citl": g.citl.abs().median(),
                     "d_brier_vs_none": float(np.median(g.brier.to_numpy() - ref)),
                     "beats_none": float(np.mean(g.brier.to_numpy() < ref - 1e-12))})
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, out: str, draws: int = 200, seed: int = 2026) -> Dict:
    o = Path(out); o.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ("logistic", "random_forest"):
        for i, site in enumerate(df.site.unique()):
            rows += run_site(df, site, kind, draws, seed + i)
    r = pd.DataFrame(rows)
    s = summarise(r)
    r[r.budget == 0].to_csv(o / "no_target_labels.csv", index=False)
    s.to_csv(o / "budget_summary.csv", index=False)
    chart(s, str(o / "brier_by_budget.svg"))
    (o / "summary.md").write_text(markdown(r, s, draws))
    res = {"draws": draws, "no_target_labels": r[r.budget == 0].to_dict("records"), "budgets": s.to_dict("records")}
    (o / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def markdown(r: pd.DataFrame, s: pd.DataFrame, draws: int) -> str:
    L = ["## Without target labels (whole target hospital)", "",
         "| Model | Site | n | Prevalence | Method | Brier | ECE | Mean risk − rate | Slope |", "|---|---|---|---|---|---|---|---|---|"]
    for x in r[r.budget == 0].itertuples():
        L.append(f"| {x.model} | {x.site} | {x.n_target} | {x.prevalence:.2f} | {x.method} | {x.brier:.3f} | {x.ece:.3f} | "
                 f"{x.citl:+.3f} | {x.slope:.2f} |")
    L += ["", f"## With n labelled target patients ({draws} random draws; median Brier on the remaining patients; "
          "share of draws that beat no recalibration in brackets)", ""]
    for kind in s.model.unique():
        L += [f"### {kind}", "", "| Site | n | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
        g = s[s.model == kind]
        for (si, b), h in g.groupby(["site", "budget"], sort=False):
            h = h.set_index("method")
            cells = [f"{h.loc[m, 'brier']:.3f}" + ("" if m == "none" else f" ({h.loc[m, 'beats_none']*100:.0f}%)") for m in METHODS]
            L.append(f"| {si} | {b} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L) + "\n"


COLORS = {"intercept": "#1F4E9C", "temperature": "#E3A800", "platt": "#C8102E", "isotonic": "#5FA65A"}


def chart(s: pd.DataFrame, path: str, kind: str = "logistic") -> None:
    """Median change in Brier versus no recalibration, averaged over hospitals, by label budget."""
    g = s[(s.model == kind) & (s.method != "none")]
    n_sites = g.site.nunique()
    per = g.groupby("budget").site.nunique()
    budgets = sorted(b for b in per.index if per[b] == n_sites)     # only budgets every hospital can afford
    g = g[g.budget.isin(budgets)]
    avg = g.groupby(["method", "budget"]).d_brier_vs_none.mean()
    W, H, L, R, T, B = 760, 400, 80, 150, 60, 60
    lo, hi = min(avg.min(), -0.01), max(avg.max(), 0.01)
    pad = (hi - lo) * 0.1; lo, hi = lo - pad, hi + pad
    X = lambda i: L + i * (W - L - R) / max(len(budgets) - 1, 1)
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{L}" y="26" font-size="15" font-weight="bold" fill="#1a1a1a">Change in Brier score versus no recalibration ({kind} model)</text>',
         f'<text x="{L}" y="44" fill="#666" font-size="12">Median over draws, averaged over the {n_sites} hospitals. Below zero is better.</text>']
    ends = []
    step = 0.005 if hi - lo < 0.04 else 0.01
    for t in np.arange(np.ceil(lo / step) * step, hi, step):
        o.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#e5e5e5"/><text x="{L-8}" y="{Y(t)+4:.1f}" text-anchor="end" fill="#666">{t:+.3f}</text>')
    o.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#333" stroke-dasharray="4 3"/>')
    for i, b in enumerate(budgets):
        o.append(f'<text x="{X(i):.1f}" y="{H-B+20}" text-anchor="middle" fill="#333">{b}</text>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-12}" text-anchor="middle" fill="#666">labelled patients from the new hospital</text>')
    for m, c in COLORS.items():
        pts = [(X(i), Y(avg[(m, b)])) for i, b in enumerate(budgets) if (m, b) in avg]
        o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{c}" stroke-width="2"/>')
        o += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{c}" stroke="white" stroke-width="2"/>' for x, y in pts]
        ends.append([pts[-1][1] + 4, pts[-1][0] + 10, m])
    ends.sort()
    for i in range(1, len(ends)):                      # keep end labels at least 15 px apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    o += [f'<text x="{x:.1f}" y="{y:.1f}" fill="#1a1a1a">{m}</text>' for y, x, m in ends]
    o.append("</svg>")
    Path(path).write_text("\n".join(o))
