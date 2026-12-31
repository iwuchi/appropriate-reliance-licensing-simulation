"""Classification, fairness, calibration, and reliance metrics.

Conventions:
- All fairness gaps are defined as (Group B) - (Group A).
- "Positive" gap = Group B has a higher rate than Group A on that metric.
- For FNR gap specifically: positive = Group B wrong-rejected more (bad).
- Hand-rolled where defensible; sklearn used only for cross-checks.

Definitions in docs/data_dictionary.md and docs/analysis_plan.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ helpers
def _safe_div(num, den):
    """num/den, or NaN if den == 0. Never divides by zero."""
    return float(num) / float(den) if den > 0 else float("nan")


# ----------------------------------------------------------- confusion table
def confusion_binary(y_true, y_pred) -> dict:
    """Return {'tp','fp','fn','tn'} for binary predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
    }


def tpr(cm): return _safe_div(cm["tp"], cm["tp"] + cm["fn"])
def fnr(cm): return _safe_div(cm["fn"], cm["tp"] + cm["fn"])
def fpr(cm): return _safe_div(cm["fp"], cm["fp"] + cm["tn"])
def tnr(cm): return _safe_div(cm["tn"], cm["fp"] + cm["tn"])
def ppv(cm): return _safe_div(cm["tp"], cm["tp"] + cm["fp"])
def npv(cm): return _safe_div(cm["tn"], cm["tn"] + cm["fn"])
def accuracy(cm): return _safe_div(cm["tp"] + cm["tn"], sum(cm.values()))
def balanced_accuracy(cm): return 0.5 * (tpr(cm) + tnr(cm))
def selection_rate(y_pred): return float(np.mean(np.asarray(y_pred).astype(int)))


# ------------------------------------------------------------------ fairness
def demographic_parity_difference(y_pred, group):
    """P(Ŷ=1 | B) - P(Ŷ=1 | A)."""
    y_pred = np.asarray(y_pred).astype(int)
    group = np.asarray(group)
    return _safe_div(y_pred[group == "B"].sum(), (group == "B").sum()) - \
           _safe_div(y_pred[group == "A"].sum(), (group == "A").sum())


def equal_opportunity_difference(y_true, y_pred, group):
    """TPR gap: P(Ŷ=1 | Y=1, B) - P(Ŷ=1 | Y=1, A)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    group = np.asarray(group)
    tpr_a = _safe_div(y_pred[(group == "A") & (y_true == 1)].sum(),
                      ((group == "A") & (y_true == 1)).sum())
    tpr_b = _safe_div(y_pred[(group == "B") & (y_true == 1)].sum(),
                      ((group == "B") & (y_true == 1)).sum())
    return tpr_b - tpr_a


def equalized_odds_difference(y_true, y_pred, group):
    """max(|TPR gap|, |FPR gap|)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    group = np.asarray(group)
    tpr_gap = equal_opportunity_difference(y_true, y_pred, group)
    fpr_a = _safe_div(y_pred[(group == "A") & (y_true == 0)].sum(),
                      ((group == "A") & (y_true == 0)).sum())
    fpr_b = _safe_div(y_pred[(group == "B") & (y_true == 0)].sum(),
                      ((group == "B") & (y_true == 0)).sum())
    return max(abs(tpr_gap), abs(fpr_b - fpr_a))


def predictive_parity_difference(y_true, y_pred, group):
    """PPV gap: P(Y=1 | Ŷ=1, B) - P(Y=1 | Ŷ=1, A)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    group = np.asarray(group)
    ppv_a = _safe_div(y_true[(group == "A") & (y_pred == 1)].sum(),
                      ((group == "A") & (y_pred == 1)).sum())
    ppv_b = _safe_div(y_true[(group == "B") & (y_pred == 1)].sum(),
                      ((group == "B") & (y_pred == 1)).sum())
    return ppv_b - ppv_a


def fnr_gap(y_true, y_pred, group):
    """Primary metric: FNR gap (B - A) among truly eligible applicants.

    FNR = 1 - TPR, so FNR_gap = -TPR_gap = -equal_opportunity_difference.
    Positive FNR gap = Group B wrongly rejected more (bad).
    """
    return -equal_opportunity_difference(y_true, y_pred, group)


# ---------------------------------------------------------------- calibration
def brier_score(y_true, proba):
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    return float(np.mean((y_true - proba) ** 2))


def log_loss_safe(y_true, proba, eps=1e-15):
    y_true = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def expected_calibration_error(y_true, proba, n_bins=10):
    """ECE: weighted average |mean_predicted - mean_observed| across probability bins."""
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    n = len(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (proba >= lo) & (proba < hi)
        else:
            mask = (proba >= lo) & (proba <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(y_true[mask].mean() - proba[mask].mean())
    return float(ece)


def reliability_curve(y_true, proba, n_bins=10):
    """Return lists for plotting: mean_predicted, mean_observed, count per bin."""
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, mean_obs, counts = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (proba >= lo) & (proba < hi)
        else:
            mask = (proba >= lo) & (proba <= hi)
        if mask.sum() == 0:
            continue
        mean_pred.append(float(proba[mask].mean()))
        mean_obs.append(float(y_true[mask].mean()))
        counts.append(int(mask.sum()))
    return {"mean_predicted": mean_pred, "mean_observed": mean_obs, "count": counts}


# ------------------------------------------------------------------ reliance
def reliance_metrics(y_true, h, f, y_hat, deferred=None):
    """RAIR, RSR, overreliance, underreliance, switch rates.

    Denominator logic (do not confuse these):
    - RAIR: P(F == Ŷ | H wrong AND Ŷ == Y) — trust correct AI when human was wrong.
    - RSR:  P(F == H | H right AND Ŷ != Y) — retain correct human when AI was wrong.
    - overreliance  = 1 - RSR in the same denominator.
    - underreliance = 1 - RAIR in the same denominator.
    """
    y_true = np.asarray(y_true).astype(int)
    h = np.asarray(h).astype(int)
    f = np.asarray(f).astype(int)
    y_hat = np.asarray(y_hat).astype(int)
    if deferred is None:
        deferred = np.zeros(len(y_true), dtype=int)
    deferred = np.asarray(deferred).astype(int)
    decided = deferred == 0
    y_true = y_true[decided]
    h = h[decided]
    f = f[decided]
    y_hat = y_hat[decided]

    denom_rair = (h != y_true) & (y_hat == y_true)
    denom_rsr = (h == y_true) & (y_hat != y_true)

    rair = _safe_div(((f == y_hat) & denom_rair).sum(), denom_rair.sum())
    rsr = _safe_div(((f == h) & denom_rsr).sum(), denom_rsr.sum())
    
    overreliance = _safe_div(((f == y_hat) & denom_rsr).sum(), denom_rsr.sum())
    underreliance = _safe_div(((f != y_hat) & denom_rair).sum(), denom_rair.sum())

    return {
        "switch_rate": float(np.mean(f != h)),
        "ai_agreement": float(np.mean(f == y_hat)),
        "override_rate": float(np.mean(f != y_hat)),
        "beneficial_switch": float(np.mean((h != y_true) & (f == y_true))),
        "harmful_switch": float(np.mean((h == y_true) & (f != y_true))),
        "rair": rair,
        "rsr": rsr,
        "overreliance": overreliance,
        "underreliance": underreliance,
        "n_rair_denom": int(denom_rair.sum()),
        "n_rsr_denom": int(denom_rsr.sum()),
        "n_total": int(len(decided)),
        "n_decided": int(decided.sum()),
        "n_deferred": int((~decided).sum()),
        "defer_rate": float((~decided).mean()) if len(decided) else float("nan"),
        "coverage": float(decided.mean()) if len(decided) else float("nan"),
    }

# ------------------------------------------------------------------ reliance
def calibration_intercept_slope(y_true, proba):
    """Fit logit(P(Y=1)) = a + b * logit(proba) by simple Newton steps.

    Perfect calibration on the logit scale is a = 0 and b = 1.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p))
    X = np.column_stack([np.ones(len(y)), x])
    beta = np.array([0.0, 1.0], dtype=float)
    for _ in range(50):
        eta = X @ beta
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-9, None)
        grad = X.T @ (y - mu)
        hess = X.T @ (X * w[:, None])
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"intercept": float(beta[0]), "slope": float(beta[1])}


def calibration_by_group(y_true, proba, group, n_bins=10):
    """Binned calibration table separately for Group A and Group B."""
    y_true = np.asarray(y_true, dtype=float)
    proba = np.asarray(proba, dtype=float)
    group = np.asarray(group)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for g in ["A", "B"]:
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            if i < n_bins - 1:
                mask = (group == g) & (proba >= lo) & (proba < hi)
            else:
                mask = (group == g) & (proba >= lo) & (proba <= hi)
            rows.append({
                "group": g,
                "bin": i,
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "n": int(mask.sum()),
                "mean_predicted": float(proba[mask].mean()) if mask.sum() else float("nan"),
                "mean_observed": float(y_true[mask].mean()) if mask.sum() else float("nan"),
            })
    return pd.DataFrame(rows)
