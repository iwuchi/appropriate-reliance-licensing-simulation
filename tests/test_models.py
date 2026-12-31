"""Tests for model feature-set hygiene and basic behaviour."""
import numpy as np
import pytest

from licensing_sim.models import (
    ORACLE_FEATURES,
    HISTORICAL_FEATURES_NO_PROXY,
    HISTORICAL_FEATURES_WITH_PROXY,
    FORBIDDEN_FEATURES, fit_platt_scaler, apply_platt_scaler,
)


def test_no_group_or_label_in_any_feature_set():
    """The single most important test in Stage 3: no leakage."""
    for features in (
        ORACLE_FEATURES,
        HISTORICAL_FEATURES_NO_PROXY,
        HISTORICAL_FEATURES_WITH_PROXY,
    ):
        for bad in FORBIDDEN_FEATURES:
            assert bad not in features, f"leak: {bad} appears in {features}"


def test_oracle_and_no_proxy_use_same_features():
    """Oracle and historical-without-proxy differ only in the training label."""
    assert ORACLE_FEATURES == HISTORICAL_FEATURES_NO_PROXY


def test_with_proxy_adds_only_proxy():
    assert set(HISTORICAL_FEATURES_WITH_PROXY) - set(HISTORICAL_FEATURES_NO_PROXY) == {"proxy"}


def test_oracle_uses_observed_documentation_not_true():
    """The oracle cannot peek at latent documentation_true."""
    assert "documentation_observed" in ORACLE_FEATURES
    assert "documentation_true" not in ORACLE_FEATURES

def test_platt_scaler_returns_probabilities_in_range():
    proba = np.array([0.05, 0.20, 0.40, 0.60, 0.80, 0.95])
    y = np.array([0, 0, 0, 1, 1, 1])
    scaler = fit_platt_scaler(proba, y)
    calibrated = apply_platt_scaler(scaler, proba)
    assert calibrated.shape == proba.shape
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    assert np.all(np.diff(calibrated) >= 0.0)