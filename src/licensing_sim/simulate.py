"""Data-generating process for the licensing simulation.

Order of generation (see docs/analysis_plan.md):
    1. Group membership (independent of features)
    2. Six legitimate features (iid standard normal for everyone)
    3. y_true ~ Bernoulli(sigmoid(eta_true))    — group NOT in eta_true
    4. documentation_observed = documentation_true + shift * is_group_b + noise
    5. proxy = group_b_shift * is_group_b + noise
    6. y_hist ~ Bernoulli(sigmoid(eta_hist))   — biased label
    7. Random split assignment
"""
from __future__ import annotations

import numpy as np
import pandas as pd

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def _sample_bernoulli(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(p)) < p).astype(int)


def generate_base_population(
    n: int, group_b_proportion: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Draw n applicants with group membership and 6 legitimate features."""
    is_group_b = (rng.random(n) < group_b_proportion).astype(int)
    df = pd.DataFrame(
        {
            "technical_competence": rng.normal(0, 1, n),
            "financial_capacity": rng.normal(0, 1, n),
            "documentation_true": rng.normal(0, 1, n),
            "prior_compliance": rng.normal(0, 1, n),
            "operational_readiness": rng.normal(0, 1, n),
            "application_complexity": rng.normal(0, 1, n),
        }
    )
    df["is_group_b"] = is_group_b
    df["group"] = np.where(is_group_b == 1, "B", "A")
    return df


def generate_true_eligibility(
    df: pd.DataFrame, cfg: dict, rng: np.random.Generator
) -> pd.DataFrame:
    """Y ~ Bernoulli(sigmoid(intercept + X @ beta)). Group is NOT in the equation."""
    te = cfg["true_eligibility"]
    eta = np.full(len(df), float(te["intercept"]))
    for feat, coef in te["coefficients"].items():
        eta = eta + float(coef) * df[feat].to_numpy()
    if not cfg["data"].get("equal_true_base_rates", True):
        eta = eta + float(cfg["data"]["unequal_group_b_log_odds_shift"]) * df["is_group_b"].to_numpy()
    p = _sigmoid(eta)
    df["p_true"] = p
    df["y_true"] = _sample_bernoulli(p, rng)
    return df


def generate_documentation_observed(
    df: pd.DataFrame, cfg: dict, rng: np.random.Generator
) -> pd.DataFrame:
    """Measurement bias: recorded score lower for Group B than the truth."""
    mb = cfg["measurement_bias"]
    noise = rng.normal(0, float(mb["documentation_noise_sd"]), len(df))
    df["documentation_observed"] = (
        df["documentation_true"].to_numpy()
        + float(mb["documentation_shift_group_b"]) * df["is_group_b"].to_numpy()
        + noise
    )
    return df


def generate_proxy(
    df: pd.DataFrame, cfg: dict, rng: np.random.Generator
) -> pd.DataFrame:
    """Proxy correlated with group, not causally related to Y."""
    px = cfg["proxy"]
    noise = rng.normal(0, float(px["noise_sd"]), len(df))
    df["proxy"] = float(px["group_b_shift"]) * df["is_group_b"].to_numpy() + noise
    return df


def generate_historical_decision(
    df: pd.DataFrame, cfg: dict, rng: np.random.Generator
) -> pd.DataFrame:
    """Historical label: uses observed features, proxy, and Group B penalty."""
    te = cfg["true_eligibility"]
    hd = cfg["historical_decision"]
    eta = np.full(len(df), float(te["intercept"]))
    for feat, coef in te["coefficients"].items():
        values = df["documentation_observed"] if feat == "documentation_true" else df[feat]
        eta = eta + float(coef) * values.to_numpy()
    eta = eta + float(hd["group_b_penalty"]) * df["is_group_b"].to_numpy()
    eta = eta + float(hd["proxy_coefficient"]) * df["proxy"].to_numpy()
    p = _sigmoid(eta)
    df["p_hist"] = p
    df["y_hist"] = _sample_bernoulli(p, rng)
    return df


def assign_splits(
    df: pd.DataFrame, cfg: dict, rng: np.random.Generator
) -> pd.DataFrame:
    """Randomly assign train/val/test."""
    n_train = int(cfg["data"]["n_train"])
    n_validation = int(cfg["data"]["n_validation"])
    n_test = int(cfg["data"]["n_test"])
    if n_train + n_validation + n_test != len(df):
        raise ValueError(
            f"split sizes sum to {n_train + n_validation + n_test}, expected {len(df)}"
        )
    labels = np.array(
        ["train"] * n_train + ["val"] * n_validation + ["test"] * n_test
    )
    rng.shuffle(labels)
    df["split"] = labels
    return df


def simulate(cfg: dict, seed: int | None = None) -> pd.DataFrame:
    """Run the full DGP. If seed is None, uses cfg['project']['seed']."""
    if seed is None:
        seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)

    n = (
        int(cfg["data"]["n_train"])
        + int(cfg["data"]["n_validation"])
        + int(cfg["data"]["n_test"])
    )

    df = generate_base_population(
        n, float(cfg["data"]["group_b_proportion"]), rng
    )
    df = generate_true_eligibility(df, cfg, rng)
    df = generate_documentation_observed(df, cfg, rng)
    df = generate_proxy(df, cfg, rng)
    df = generate_historical_decision(df, cfg, rng)
    df = assign_splits(df, cfg, rng)
    return df
