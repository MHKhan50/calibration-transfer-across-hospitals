# Probability Calibration Benchmark

**A risk model moves to a new hospital. Which recalibration method should you use, and how many local labelled
patients do you need before it helps rather than hurts?**

Version `0.1.0` · Python 3.9+ · numpy, pandas, scipy, scikit-learn · CPU, a few minutes

A clinical model's ranking (AUROC) often survives a move to a new hospital, but its probabilities do not: disease
prevalence, case mix and measurement practice differ, so a predicted 30% risk no longer means 30%. Clinical
prediction guidance recommends *updating* the model with local data (Steyerberg, 2019; Van Calster et al., 2019),
from a simple intercept shift to a full recalibration. Machine-learning practice often reaches for isotonic regression or
temperature scaling instead. This benchmark compares them on real multi-hospital data, as a function of how many
labelled patients the new hospital can provide.

## Methods compared
| Method | Map from model logit *z* to new logit | Fixes |
|---|---|---|
| none | *z* | nothing |
| intercept | *z + a* | overall risk level (recalibration-in-the-large) |
| temperature | *b·z* | over- or under-confidence, not the level |
| platt | *a + b·z* | level and spread (logistic recalibration) |
| isotonic | any monotone map | anything monotone; needs more data |

The affine maps are fitted by maximum likelihood with a very small ridge toward the identity, so that they stay finite
when a small sample has only one class.

Two further baselines use **no** target labels: Platt and isotonic fitted on cross-fitted predictions from the
*source* hospitals, which is what a developer can do before deployment.

## Data and design
**UCI Heart Disease** (Janosi, Steinbrunn, Pfisterer and Detrano, 1988; UCI Machine Learning Repository,
doi:10.24432/C52P4X; CC BY 4.0): Cleveland (303), Hungary (294), Switzerland (123), VA Long Beach (200). The
attributes are the ten that are mostly complete at all four sites. The data is downloaded from UCI on first use and
cached, and is not committed.

- **Leave one hospital out:** for each target hospital, a logistic regression and a random forest are trained on
  the other three.
- **Label budgets:** *n* = 10, 25, 50 and 100 target patients are drawn at random 200 times. Each method is fitted on
  them and scored on the *remaining* target patients, and all methods in a draw share the same patients (paired). A
  budget is skipped if fewer than 50 patients would remain, so Switzerland has no *n* = 100.
- **Scores:** the primary score is Brier, a proper scoring rule. Log loss, ECE (10 equal-width bins) and
  calibration-in-the-large are also reported. "Beats none" is the share of draws in which a method's Brier is lower than
  that of the unrecalibrated model on the same patients.

## Results
To be filled after the run.

## Run
```bash
bash scripts/run_heart.sh
```
Outputs: `results/summary.md`, `summary.json`, `budget_summary.csv`, `no_target_labels.csv`, `brier_by_budget.svg`.

## References
- Steyerberg, E. W. (2019). *Clinical Prediction Models* (2nd ed.), chapter 20 (updating). Springer.
- Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L. and Steyerberg, E. W. (2019). Calibration: the Achilles
  heel of predictive analytics. *BMC Medicine*, 17, 230.
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Zadrozny, B. and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. KDD.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.

## Licence and citation
Code: MIT. See `CITATION.cff`. The UCI data keeps its own licence (CC BY 4.0).
