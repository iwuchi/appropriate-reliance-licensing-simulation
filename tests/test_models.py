"""Tests for model feature-set hygiene and basic behaviour."""
import pytest
from licensing_sim.models import (
    ORACLE_FEATURES,
    HISTORICAL_FEATURES_NO_PROXY,
    HISTORICAL_FEATURES_WITH_PROXY,
    FORBIDDEN_FEATURES,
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
