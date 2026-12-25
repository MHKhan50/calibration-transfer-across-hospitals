# Recalibrating a Clinical Risk Model at a New Hospital

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128599.svg)](https://doi.org/10.5281/zenodo.25128599)
[![tests](https://github.com/MHKhan50/calibration-transfer-across-hospitals/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/calibration-transfer-across-hospitals/actions/workflows/tests.yml)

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

Full tables are in `results/summary.md`.

![Brier by budget](results/brier_by_budget.svg)

The average in the chart is pulled down by Switzerland, where every recalibration helps a lot. The per-site table
below is the fairer view.

**Logistic model:** median Brier on the remaining patients. The share of 200 draws that beat no recalibration is in
brackets.

| Site (prevalence) | n | none | intercept | temperature | platt | isotonic |
|---|---|---|---|---|---|---|
| Cleveland (0.46) | 10 | 0.158 | 0.159 (47%) | 0.165 (9%) | 0.187 (12%) | 0.192 (4%) |
| Cleveland | 50 | 0.158 | 0.154 (82%) | 0.159 (28%) | 0.155 (62%) | 0.165 (22%) |
| Cleveland | 100 | 0.158 | 0.152 (92%) | 0.158 (30%) | 0.152 (83%) | 0.158 (55%) |
| Hungary (0.36) | 10 | 0.148 | 0.131 (76%) | 0.154 (4%) | 0.156 (38%) | 0.157 (32%) |
| Hungary | 50 | 0.148 | 0.127 (98%) | 0.148 (12%) | 0.127 (98%) | 0.138 (82%) |
| Switzerland (0.93) | 10 | 0.186 | **0.067** (100%) | 0.193 (17%) | 0.069 (98%) | 0.069 (98%) |
| VA Long Beach (0.74) | 10 | 0.165 | 0.173 (26%) | 0.168 (36%) | 0.189 (16%) | 0.195 (6%) |
| VA Long Beach | 100 | 0.165 | 0.167 (54%) | 0.162 (70%) | 0.161 (70%) | 0.165 (52%) |

Without any target labels, Platt or isotonic calibration fitted on the source hospitals made the Brier score worse at
three of four hospitals for the logistic model (for example Hungary 0.147 → 0.158). The exception was VA Long
Beach (none 0.165, Platt 0.164, isotonic 0.157).

What this shows:
1. **Calibrating before deployment does not travel.** A model calibrated on its own source data is calibrated for
   those hospitals, not for the next one.
2. **With few local labels, fix the level first.** The intercept-only update was the best or joint-best method at 10
   to 50 labels in almost every setting. With 10 labelled patients it beat no update in 76% of draws in Hungary and in
   all draws in Switzerland, where the Brier score fell from 0.186 to 0.067. The model under-predicted badly there,
   because 93% of the patients had disease.
3. **Isotonic regression needs about 100 labels.** At 10 labels it was worse than doing nothing in 94–96% of draws in
   Cleveland and VA Long Beach.
4. **Temperature scaling alone rarely helped** (it beat no update in only 4–48% of draws at 10–25 labels), because the main
   problem across hospitals was the risk level, not over-confidence.
5. **When the level is already right, small updates can only hurt.** At VA Long Beach the mean risk was within 1.4
   points of the observed rate, but the calibration slope was 0.61. Intercept updates with 10–25 labels made things
   worse, and slope-fixing methods (temperature, Platt) began to help at 50 labels or more.

The random forest showed the same pattern (`results/summary.md`).

## Limitations
- There are four small hospitals, and Switzerland (123 patients, 93% with disease) is extreme. Each target hospital
  has one draw of its population, so the draws vary which patients are labelled, not which hospital it is.
- There are two model types, both on ten attributes.
- Labelled patients are drawn at random. A real hospital may label a biased subset (for example, only the patients
  who were referred on).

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

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
