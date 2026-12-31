"""Unit tests for the data-generating process."""
import numpy as np
import pandas as pd
import pytest
import copy

from licensing_sim.config import load_config
from licensing_sim.simulate import simulate


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/default.yaml")


@pytest.fixture(scope="module")
def df(cfg):
    return simulate(cfg)


def test_same_seed_same_data(cfg):
    df1 = simulate(cfg, seed=42)
    df2 = simulate(cfg, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_different_seed_different_data(cfg):
    df1 = simulate(cfg, seed=42)
    df2 = simulate(cfg, seed=43)
    assert not np.allclose(
        df1["documentation_observed"].to_numpy(),
        df2["documentation_observed"].to_numpy(),
    )


def test_probabilities_in_range(df):
    assert df["p_true"].between(0.0, 1.0).all()
    assert df["p_hist"].between(0.0, 1.0).all()


def test_split_sizes(df, cfg):
    counts = df["split"].value_counts().to_dict()
    assert counts["train"] == cfg["data"]["n_train"]
    assert counts["val"] == cfg["data"]["n_validation"]
    assert counts["test"] == cfg["data"]["n_test"]


def test_equal_true_base_rates_in_main_scenario(df):
    """Main scenario: equal true qualification distributions across groups."""
    rates = df.groupby("group")["y_true"].mean()
    gap = abs(rates["A"] - rates["B"])
    assert gap < 0.03, (
        f"true base rate gap {gap:.4f} too large — is group in eta_true?"
    )


def test_historical_penalty_hurts_group_b(df):
    """Planted Group B penalty must reduce historical approvals."""
    rates = df.groupby("group")["y_hist"].mean()
    assert rates["B"] < rates["A"], (
        f"expected y_hist rate B ({rates['B']:.3f}) < A ({rates['A']:.3f})"
    )


def test_measurement_bias_direction(df):
    """Observed documentation for B must be lower than true documentation for B."""
    mean_true_b = df.loc[df["is_group_b"] == 1, "documentation_true"].mean()
    mean_obs_b = df.loc[df["is_group_b"] == 1, "documentation_observed"].mean()
    assert mean_obs_b < mean_true_b, (
        f"expected observed ({mean_obs_b:.3f}) < true ({mean_true_b:.3f}) for B"
    )


def test_proxy_correlated_with_group(df):
    """Proxy is correlated with group; direction is B < A (B disadvantaged)."""
    means = df.groupby("group")["proxy"].mean()
    assert means["B"] < means["A"], (
        f"expected proxy mean B ({means['B']:.3f}) < A ({means['A']:.3f})"
    )

def test_zero_bias_channels_recover_true_probability(cfg):
    cfg0 = copy.deepcopy(cfg)
    cfg0["measurement_bias"]["documentation_shift_group_b"] = 0.0
    cfg0["measurement_bias"]["documentation_noise_sd"] = 0.0
    cfg0["historical_decision"]["group_b_penalty"] = 0.0
    cfg0["historical_decision"]["proxy_coefficient"] = 0.0
    df0 = simulate(cfg0, seed=42)
    assert np.allclose(df0["p_hist"].to_numpy(), df0["p_true"].to_numpy())


def test_group_b_penalty_shifts_historical_logit_exactly(cfg):
    cfg0 = copy.deepcopy(cfg)
    cfg0["measurement_bias"]["documentation_shift_group_b"] = 0.0
    cfg0["measurement_bias"]["documentation_noise_sd"] = 0.0
    cfg0["historical_decision"]["proxy_coefficient"] = 0.0
    cfg0["historical_decision"]["group_b_penalty"] = -0.80
    df0 = simulate(cfg0, seed=42)
    logit_true = np.log(df0["p_true"] / (1 - df0["p_true"]))
    logit_hist = np.log(df0["p_hist"] / (1 - df0["p_hist"]))
    diff = (logit_hist - logit_true).to_numpy()
    assert np.allclose(diff[df0["is_group_b"].to_numpy() == 0], 0.0)
    assert np.allclose(diff[df0["is_group_b"].to_numpy() == 1], -0.80)