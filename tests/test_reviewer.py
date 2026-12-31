"""Tests for the reviewer policy simulation."""
import numpy as np
import pytest
from licensing_sim.config import load_config
from licensing_sim.simulate import simulate
from licensing_sim.reviewer import (
    generate_reviewer_initial, apply_policy, simulate_all_policies,
    checklist_evidence_probability,
)

@pytest.fixture(scope="module")
def cfg():
    return load_config("config/default.yaml")

@pytest.fixture(scope="module")
def df_with_h(cfg):
    df = simulate(cfg)
    rng = np.random.default_rng(int(cfg["project"]["seed"]) + 7)
    df["h_initial"] = generate_reviewer_initial(df, cfg, rng)
    return df


def test_initial_decision_is_binary(df_with_h):
    h = df_with_h["h_initial"].to_numpy()
    assert set(np.unique(h)).issubset({0, 1})


def test_reviewer_skill_controls_accuracy(cfg, df_with_h):
    """Lower skill_noise_sd (skilled reviewer) -> higher accuracy vs y_true."""
    rng = np.random.default_rng(1)
    low_noise_cfg = {**cfg, "reviewer": {**cfg["reviewer"], "skill_noise_sd": 0.1}}
    high_noise_cfg = {**cfg, "reviewer": {**cfg["reviewer"], "skill_noise_sd": 3.0}}
    h_low = generate_reviewer_initial(df_with_h, low_noise_cfg, rng)
    h_high = generate_reviewer_initial(df_with_h, high_noise_cfg, rng)
    y = df_with_h["y_true"].to_numpy()
    acc_low = float((h_low == y).mean())
    acc_high = float((h_high == y).mean())
    assert acc_low > acc_high, (
        f"expected skilled reviewer acc {acc_low:.3f} > unskilled {acc_high:.3f}"
    )


def test_always_follow_ai_equals_y_hat(cfg, df_with_h):
    proba = np.linspace(0.1, 0.9, len(df_with_h))
    h = df_with_h["h_initial"].to_numpy()
    rng = np.random.default_rng(0)
    f, _ = apply_policy("always_follow_ai", h, proba, cfg, rng)
    y_hat = (proba >= cfg["models"]["primary_threshold"]).astype(int)
    assert np.array_equal(f, y_hat)


def test_human_only_equals_h(cfg, df_with_h):
    proba = np.linspace(0.1, 0.9, len(df_with_h))
    h = df_with_h["h_initial"].to_numpy()
    rng = np.random.default_rng(0)
    f, _ = apply_policy("human_only", h, proba, cfg, rng)
    assert np.array_equal(f, h)


def test_deferral_marks_near_threshold_cases(cfg, df_with_h):
    # proba centered near 0.5 -> some deferred
    proba = np.full(len(df_with_h), 0.50)
    h = df_with_h["h_initial"].to_numpy()
    rng = np.random.default_rng(0)
    f, deferred = apply_policy("uncertainty_deferral", h, proba, cfg, rng)
    assert deferred.sum() == len(df_with_h)  # all at threshold => all deferred
    assert (f[deferred == 1] == -1).all()

    narrow_cfg = {**cfg, "reviewer": {**cfg["reviewer"], "deferral_band": 0.05}}
    _, narrow_deferred = apply_policy(
        "uncertainty_deferral",
        np.array([0, 0]),
        np.array([0.54, 0.56]),
        narrow_cfg,
        rng,
    )
    assert np.array_equal(narrow_deferred, np.array([1, 0]))


def test_deferred_cases_not_counted_as_decided(cfg, df_with_h):
    """A deferred case has f = -1 and should be excluded from decided-case accuracy."""
    proba = np.full(len(df_with_h), 0.50)
    h = df_with_h["h_initial"].to_numpy()
    rng = np.random.default_rng(0)
    f, deferred = apply_policy("uncertainty_deferral", h, proba, cfg, rng)
    decided = f[deferred == 0]
    # accuracy is only over decided cases; if none decided, no accuracy to report
    assert len(decided) == len(df_with_h) - deferred.sum()
    assert (decided != -1).all()


def test_simulate_all_policies_adds_columns(cfg, df_with_h):
    proba = np.linspace(0.1, 0.9, len(df_with_h))
    rng = np.random.default_rng(0)
    out = simulate_all_policies(df_with_h, proba, cfg, rng)
    for policy in cfg["reviewer"]["policies"]:
        assert f"f_final_{policy}" in out.columns
        assert f"deferred_{policy}" in out.columns

def test_evidence_checklist_overrides_only_on_strong_evidence(cfg):
    h = np.array([0, 0, 0, 0])
    proba = np.array([0.90, 0.90, 0.10, 0.10])
    evidence_proba = np.array([0.10, 0.50, 0.90, 0.50])
    rng = np.random.default_rng(0)
    f, deferred = apply_policy(
        "evidence_checklist", h, proba, cfg, rng,
        evidence_proba=evidence_proba,
    )
    assert np.array_equal(f, np.array([0, 1, 1, 0]))
    assert np.array_equal(deferred, np.array([0, 0, 0, 0]))


def test_checklist_uses_only_observable_evidence(cfg, df_with_h):
    weights = cfg["reviewer"]["checklist_weights"]
    assert set(weights) == {
        "technical_competence",
        "financial_capacity",
        "documentation_observed",
        "prior_compliance",
        "operational_readiness",
        "application_complexity",
    }
    p = checklist_evidence_probability(df_with_h, cfg)
    assert p.shape == (len(df_with_h),)
    assert np.all((p >= 0.0) & (p <= 1.0))
