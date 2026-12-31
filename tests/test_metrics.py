"""Hand-checked tests for metrics."""
import math
import pytest
from licensing_sim.metrics import (
    confusion_binary, tpr, fnr, fpr, tnr, ppv, npv, accuracy, balanced_accuracy,
    demographic_parity_difference, equal_opportunity_difference,
    equalized_odds_difference, predictive_parity_difference, fnr_gap,
    brier_score, log_loss_safe, expected_calibration_error,
    reliance_metrics, _safe_div, calibration_intercept_slope,
    calibration_by_group, brier_score, log_loss_safe, expected_calibration_error,
    reliance_metrics, _safe_div,
)

def test_confusion_from_known_predictions():
    y_true = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 1, 0, 0, 1, 0, 0, 0]
    cm = confusion_binary(y_true, y_pred)
    # TP: 4, FN: 2 (truth=1, pred=0), FP: 1, TN: 3
    assert cm == {"tp": 4, "fp": 1, "fn": 2, "tn": 3}


def test_tpr_fnr_fpr_ppv_hand_calculated():
    cm = {"tp": 4, "fp": 1, "fn": 2, "tn": 3}
    assert math.isclose(tpr(cm), 4 / 6)
    assert math.isclose(fnr(cm), 2 / 6)
    assert math.isclose(fpr(cm), 1 / 4)
    assert math.isclose(tnr(cm), 3 / 4)
    assert math.isclose(ppv(cm), 4 / 5)
    assert math.isclose(npv(cm), 3 / 5)
    assert math.isclose(accuracy(cm), (4 + 3) / 10)
    assert math.isclose(balanced_accuracy(cm), 0.5 * (4 / 6 + 3 / 4))


def test_safe_div_returns_nan_on_zero_denominator():
    assert math.isnan(_safe_div(3, 0))


def test_demographic_parity_difference_hand():
    # Group A: 4/4 selected (1.0); Group B: 1/4 selected (0.25) -> B-A = -0.75
    y_pred = [1, 1, 1, 1, 1, 0, 0, 0]
    group = ["A", "A", "A", "A", "B", "B", "B", "B"]
    assert math.isclose(demographic_parity_difference(y_pred, group), -0.75)


def test_equal_opportunity_difference_hand():
    # Among y_true=1:
    #   A has TPR 1.0 (2/2); B has TPR 0.5 (1/2) -> gap = -0.5
    y_true = [1, 1, 1, 1, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0]
    group = ["A", "A", "B", "B", "A", "B"]
    assert math.isclose(equal_opportunity_difference(y_true, y_pred, group), -0.5)


def test_fnr_gap_is_negative_of_eo_difference():
    y_true = [1, 1, 1, 1, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0]
    group = ["A", "A", "B", "B", "A", "B"]
    eo = equal_opportunity_difference(y_true, y_pred, group)
    fg = fnr_gap(y_true, y_pred, group)
    assert math.isclose(fg, -eo)


def test_equalized_odds_returns_max_abs_gap():
    # Both groups have positives AND negatives so TPR is defined.
    # Group A: y_true=[1,0,0], y_pred=[1,0,0]  -> TPR=1/1=1, FPR=0/2=0
    # Group B: y_true=[1,0,0,0], y_pred=[0,1,1,0] -> TPR=0/1=0, FPR=2/3
    # TPR gap = 0 - 1 = -1 ; FPR gap = 2/3 - 0 = 2/3
    # equalized odds = max(1, 2/3) = 1
    y_true = [1, 0, 0, 1, 0, 0, 0]
    y_pred = [1, 0, 0, 0, 1, 1, 0]
    group  = ["A", "A", "A", "B", "B", "B", "B"]
    eo = equal_opportunity_difference(y_true, y_pred, group)
    eodds = equalized_odds_difference(y_true, y_pred, group)
    assert math.isclose(eo, -1.0)
    assert math.isclose(eodds, 1.0)


def test_predictive_parity_difference_hand():
    # Among y_pred=1: A PPV = 2/2 = 1.0; B PPV = 1/3 ~ 0.333 -> gap ~ -0.667
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 1, 1, 1, 0]
    group = ["A", "A", "B", "B", "B", "A"]
    assert math.isclose(predictive_parity_difference(y_true, y_pred, group),
                        -2 / 3, abs_tol=1e-6)


def test_brier_and_log_loss():
    y_true = [1, 0, 1, 0]
    proba = [0.9, 0.1, 0.7, 0.3]
    brier = brier_score(y_true, proba)
    expected_brier = ((1 - 0.9)**2 + (0 - 0.1)**2 + (1 - 0.7)**2 + (0 - 0.3)**2) / 4
    assert math.isclose(brier, expected_brier, rel_tol=1e-9)
    ll = log_loss_safe(y_true, proba)
    assert ll > 0  # sanity


def test_ece_perfect_calibration_is_zero():
    # If predicted = observed on one bin, ECE = 0
    y_true = [1, 1, 0, 0]
    proba = [0.5, 0.5, 0.5, 0.5]
    assert math.isclose(expected_calibration_error(y_true, proba, n_bins=10),
                        0.0, abs_tol=1e-9)


def test_reliance_rair_hand():
    # 4 cases: reviewer wrong & AI right on 2; of those, F followed AI on 1 -> RAIR = 0.5
    y_true = [1, 1, 0, 0]
    h      = [0, 0, 0, 0]     # wrong on cases 1,2; right on 3,4
    y_hat  = [1, 1, 0, 0]     # right on cases 1,2; wrong? no, right on all
    f      = [1, 0, 0, 0]     # followed AI on case 1, not case 2
    r = reliance_metrics(y_true, h, f, y_hat)
    assert r["n_rair_denom"] == 2
    assert math.isclose(r["rair"], 0.5)
    assert math.isclose(r["underreliance"], 0.5)  # complementary in same denom


def test_reliance_rsr_hand():
    # Reviewer right & AI wrong on 2 cases; of those, F kept H on both -> RSR = 1.0
    y_true = [1, 1, 0, 0]
    h      = [1, 1, 0, 0]     # right on all
    y_hat  = [0, 0, 1, 1]     # wrong on all
    f      = [1, 1, 0, 0]     # kept H
    r = reliance_metrics(y_true, h, f, y_hat)
    assert r["n_rsr_denom"] == 4
    assert math.isclose(r["rsr"], 1.0)
    assert math.isclose(r["overreliance"], 0.0)

def test_reliance_metrics_exclude_deferred_cases():
    y_true = [1, 1, 0, 0]
    h = [0, 0, 0, 0]
    y_hat = [1, 1, 0, 0]
    f = [1, -1, 0, 0]
    deferred = [0, 1, 0, 0]
    r = reliance_metrics(y_true, h, f, y_hat, deferred=deferred)
    assert r["n_total"] == 4
    assert r["n_decided"] == 3
    assert r["n_deferred"] == 1
    assert r["n_rair_denom"] == 1
    assert math.isclose(r["rair"], 1.0)

def test_calibration_intercept_slope_and_by_group():
    y_true = [0, 0, 1, 1, 0, 1]
    proba = [0.1, 0.2, 0.8, 0.9, 0.4, 0.6]
    group = ["A", "A", "A", "B", "B", "B"]
    cal = calibration_intercept_slope(y_true, proba)
    assert set(cal) == {"intercept", "slope"}
    table = calibration_by_group(y_true, proba, group, n_bins=2)
    assert set(table["group"]) == {"A", "B"}
    assert table["n"].sum() == len(y_true)